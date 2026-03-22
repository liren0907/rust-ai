use candle_core::{Result, Tensor};
use candle_nn::{Module, VarBuilder};
use tracing;

use super::super::config::{ModelConfig, Task};
use super::super::models::{
    backbone::{
        csp_darknet::{C3k2, ConvBlock},
        yolo11_backbone::YOLOv11Backbone,
    },
    heads::unified::{UnifiedHead, UnifiedHeadOut},
    neck::pan::Upsample,
};

/// YOLOv11-specific PAN neck with C3k2 blocks
pub struct YOLOv11Neck {
    up: Upsample,
    n1: C3k2,     // model.13: C3k2(p5+p4, 256*w, c3k=false, e=0.5)
    n2: C3k2,     // model.16: C3k2(n1+p3, 128*w, c3k=false, e=0.5)
    n3: ConvBlock, // model.17: Conv(128*w, 128*w, s=2)
    n4: C3k2,     // model.19: C3k2(n3+n1, 256*w, c3k=false, e=0.5)
    n5: ConvBlock, // model.20: Conv(256*w, 256*w, s=2)
    n6: C3k2,     // model.22: C3k2(n5+p5, 512*w, c3k=true, e=0.5)
    span: tracing::Span,
}

impl YOLOv11Neck {
    pub fn load(vb: VarBuilder, config: &ModelConfig, use_onnx_naming: bool) -> Result<Self> {
        let up = Upsample::new(2)?;
        let w = config.channels.width;

        // Width-scaled channel dimensions
        let p3_ch = (512. * w) as usize;   // 256 for S (model.4/6 output)
        let p5_ch = (1024. * w) as usize;  // 512 for S (model.10 output)
        let n2_out = (256. * w) as usize;  // 128 for S (model.16 output)
        let n1_out = (512. * w) as usize;  // 256 for S (model.13 output)
        let n4_out = (512. * w) as usize;  // 256 for S (model.19 output)
        let n6_out = (1024. * w) as usize; // 512 for S (model.22 output)

        // Neck depth (all C3k2 blocks use n=2 base, depth-scaled)
        let n = usize::max((2.0 * config.channels.depth).round() as usize, 1);

        // PyTorch sequential indices for neck layers
        let (n1_name, n2_name, n3_name, n4_name, n5_name, n6_name) = if use_onnx_naming {
            ("12", "15", "18", "19", "22", "23")
        } else {
            ("13", "16", "17", "19", "20", "22")
        };

        // Top-down path
        // model.13: C3k2(cat(upsample(p5), p4)=p5+p3_ch, n1_out)
        let n1 = C3k2::load(
            vb.pp(n1_name),
            p5_ch + p3_ch, n1_out, n, false, false, 0.5,
        )?;

        // model.16: C3k2(cat(upsample(n1), p3)=n1_out+p3_ch, n2_out)
        let n2 = C3k2::load(
            vb.pp(n2_name),
            n1_out + p3_ch, n2_out, n, false, false, 0.5,
        )?;

        // Bottom-up path
        // model.17: Conv(n2_out, n2_out, k=3, s=2)
        let n3 = ConvBlock::load(
            vb.pp(n3_name),
            n2_out, n2_out, 3, 2, Some(1),
        )?;

        // model.19: C3k2(cat(n3, n1)=n2_out+n1_out, n4_out)
        let n4 = C3k2::load(
            vb.pp(n4_name),
            n2_out + n1_out, n4_out, n, false, false, 0.5,
        )?;

        // model.20: Conv(n4_out, n4_out, k=3, s=2)
        let n5 = ConvBlock::load(
            vb.pp(n5_name),
            n4_out, n4_out, 3, 2, Some(1),
        )?;

        // model.22: C3k2(cat(n5, p5)=n4_out+p5_ch, n6_out, c3k=true)
        let n6 = C3k2::load(
            vb.pp(n6_name),
            n4_out + p5_ch, n6_out, n, false, true, 0.5,
        )?;

        Ok(Self {
            up,
            n1,
            n2,
            n3,
            n4,
            n5,
            n6,
            span: tracing::span!(tracing::Level::TRACE, "yolo11-neck"),
        })
    }

    pub fn forward(
        &self,
        p3: &Tensor,
        p4: &Tensor,
        p5: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let _enter = self.span.enter();

        // Top-down path
        let x_up = self.up.forward(p5)?;                          // p5 upsampled to 1/16
        let x = self.n1.forward(&Tensor::cat(&[&x_up, p4], 1)?)?; // cat(p5_up, p4) → n1

        let x_up2 = self.up.forward(&x)?;                                 // n1 upsampled to 1/8
        let head_1 = self.n2.forward(&Tensor::cat(&[&x_up2, p3], 1)?)?;   // cat(n1_up, p3) → n2 (128ch)

        // Bottom-up path
        let y = self.n3.forward(&head_1)?;                                // n2 downsampled (stride 2)
        let head_2 = self.n4.forward(&Tensor::cat(&[&y, &x], 1)?)?;      // cat(n3, n1) → n4 (256ch)

        let z = self.n5.forward(&head_2)?;                                // n4 downsampled (stride 2)
        let head_3 = self.n6.forward(&Tensor::cat(&[&z, p5], 1)?)?;      // cat(n5, p5) → n6 (512ch)

        Ok((head_1, head_2, head_3))
    }
}

/// YOLOv11 model with detection task
pub struct YOLOv11Detect {
    net: YOLOv11Backbone,
    fpn: YOLOv11Neck,
    head: UnifiedHead,
    span: tracing::Span,
}

impl YOLOv11Detect {
    pub fn load(vb: VarBuilder, config: ModelConfig) -> Result<Self> {
        Self::load_with_naming(vb, config, false)
    }

    pub fn load_with_naming(
        vb: VarBuilder,
        config: ModelConfig,
        use_onnx_naming: bool,
    ) -> Result<Self> {
        assert_eq!(config.family, super::super::config::ModelFamily::YOLOv11);
        assert_eq!(config.task, Task::Detect);

        let model_prefix = if use_onnx_naming { "net" } else { "model" };
        let model_vb = vb.pp(model_prefix);
        let net = YOLOv11Backbone::load_with_naming(model_vb.clone(), &config, use_onnx_naming)?;
        let fpn = YOLOv11Neck::load(model_vb.clone(), &config, use_onnx_naming)?;
        let head = UnifiedHead::load(model_vb, &config)?;

        Ok(Self {
            net,
            fpn,
            head,
            span: tracing::span!(tracing::Level::TRACE, "yolo11-detect"),
        })
    }
}

impl YOLOv11Detect {
    pub fn forward_unified(&self, xs: &Tensor) -> Result<UnifiedHeadOut> {
        let _enter = self.span.enter();
        let (p3, p4, _, p5) = self.net.forward(xs)?;
        let (xs1, xs2, xs3) = self.fpn.forward(&p3, &p4, &p5)?;
        self.head.forward(&xs1, &xs2, &xs3)
    }
}

impl Module for YOLOv11Detect {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let output = self.forward_unified(xs)?;
        Ok(output.pred().clone())
    }
}

/// YOLOv11 model with pose estimation task
pub struct YOLOv11Pose {
    net: YOLOv11Backbone,
    fpn: YOLOv11Neck,
    head: UnifiedHead,
    span: tracing::Span,
}

impl YOLOv11Pose {
    pub fn load(vb: VarBuilder, config: ModelConfig) -> Result<Self> {
        Self::load_with_naming(vb, config, false)
    }

    pub fn load_with_naming(
        vb: VarBuilder,
        config: ModelConfig,
        use_onnx_naming: bool,
    ) -> Result<Self> {
        assert_eq!(config.family, super::super::config::ModelFamily::YOLOv11);
        assert_eq!(config.task, Task::Pose);

        let model_prefix = if use_onnx_naming { "net" } else { "model" };
        let model_vb = vb.pp(model_prefix);
        let net = YOLOv11Backbone::load_with_naming(model_vb.clone(), &config, use_onnx_naming)?;
        let fpn = YOLOv11Neck::load(model_vb.clone(), &config, use_onnx_naming)?;
        let head = UnifiedHead::load(model_vb, &config)?;

        Ok(Self {
            net,
            fpn,
            head,
            span: tracing::span!(tracing::Level::TRACE, "yolo11-pose"),
        })
    }
}

impl YOLOv11Pose {
    pub fn forward_unified(&self, xs: &Tensor) -> Result<UnifiedHeadOut> {
        let _enter = self.span.enter();
        let (p3, p4, _, p5) = self.net.forward(xs)?;
        let (xs1, xs2, xs3) = self.fpn.forward(&p3, &p4, &p5)?;
        self.head.forward(&xs1, &xs2, &xs3)
    }
}

impl Module for YOLOv11Pose {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let output = self.forward_unified(xs)?;
        Ok(output.pred().clone())
    }
}

/// YOLOv11 model with segmentation task
pub struct YOLOv11Segment {
    net: YOLOv11Backbone,
    fpn: YOLOv11Neck,
    head: UnifiedHead,
    span: tracing::Span,
}

impl YOLOv11Segment {
    pub fn load(vb: VarBuilder, config: ModelConfig) -> Result<Self> {
        Self::load_with_naming(vb, config, false)
    }

    pub fn load_with_naming(
        vb: VarBuilder,
        config: ModelConfig,
        use_onnx_naming: bool,
    ) -> Result<Self> {
        assert_eq!(config.family, super::super::config::ModelFamily::YOLOv11);
        assert_eq!(config.task, Task::Segment);

        let model_prefix = if use_onnx_naming { "net" } else { "model" };
        let model_vb = vb.pp(model_prefix);
        let net = YOLOv11Backbone::load_with_naming(model_vb.clone(), &config, use_onnx_naming)?;
        let fpn = YOLOv11Neck::load(model_vb.clone(), &config, use_onnx_naming)?;
        let head = UnifiedHead::load(model_vb, &config)?;

        Ok(Self {
            net,
            fpn,
            head,
            span: tracing::span!(tracing::Level::TRACE, "yolo11-segment"),
        })
    }
}

impl YOLOv11Segment {
    pub fn forward_unified(&self, xs: &Tensor) -> Result<UnifiedHeadOut> {
        let _enter = self.span.enter();
        let (p3, p4, _, p5) = self.net.forward(xs)?;
        let (xs1, xs2, xs3) = self.fpn.forward(&p3, &p4, &p5)?;
        self.head.forward(&xs1, &xs2, &xs3)
    }
}

impl Module for YOLOv11Segment {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let output = self.forward_unified(xs)?;
        Ok(output.pred().clone())
    }
}
