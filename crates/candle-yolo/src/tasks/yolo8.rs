use candle_core::Result;
use candle_nn::{Module, VarBuilder};
use tracing;

use super::super::config::{ModelConfig, Task};
use super::super::models::{
    backbone::csp_darknet::CSPDarkNet,
    heads::unified::{UnifiedHead, UnifiedHeadOut},
    neck::pan::PANNeck,
};

/// YOLOv8 model with detection task
#[derive(Debug)]
pub struct YOLOv8Detect {
    net: CSPDarkNet,
    fpn: PANNeck,
    head: UnifiedHead,
    span: tracing::Span,
}

impl YOLOv8Detect {
    pub fn load(vb: VarBuilder, config: ModelConfig) -> Result<Self> {
        Self::load_with_naming(vb, config, false) // Default to PyTorch naming
    }

    pub fn load_with_naming(
        vb: VarBuilder,
        config: ModelConfig,
        use_onnx_naming: bool,
    ) -> Result<Self> {
        assert_eq!(config.family, super::super::config::ModelFamily::YOLOv8);
        assert_eq!(config.task, Task::Detect);

        // Add appropriate prefix based on naming convention
        let model_prefix = if use_onnx_naming { "net" } else { "model" };
        let model_vb = vb.pp(model_prefix);
        let net = CSPDarkNet::load_with_naming(model_vb.clone(), &config, use_onnx_naming)?;
        let fpn = PANNeck::load(model_vb.clone(), &config)?;
        let head = UnifiedHead::load(model_vb, &config)?;

        Ok(Self {
            net,
            fpn,
            head,
            span: tracing::span!(tracing::Level::TRACE, "yolo-v8-detect"),
        })
    }
}

impl YOLOv8Detect {
    pub fn forward_unified(&self, xs: &candle_core::Tensor) -> Result<UnifiedHeadOut> {
        let _enter = self.span.enter();
        let (xs1, xs2, xs3) = self.net.forward(xs)?;
        let (xs1, xs2, xs3) = self.fpn.forward(&xs1, &xs2, &xs3)?;
        self.head.forward(&xs1, &xs2, &xs3)
    }
}

impl Module for YOLOv8Detect {
    fn forward(&self, xs: &candle_core::Tensor) -> Result<candle_core::Tensor> {
        let output = self.forward_unified(xs)?;
        Ok(output.pred().clone())
    }
}

/// YOLOv8 model with pose estimation task
#[derive(Debug)]
pub struct YOLOv8Pose {
    net: CSPDarkNet,
    fpn: PANNeck,
    head: UnifiedHead,
    span: tracing::Span,
}

impl YOLOv8Pose {
    pub fn load(vb: VarBuilder, config: ModelConfig) -> Result<Self> {
        Self::load_with_naming(vb, config, false) // Default to PyTorch naming
    }

    pub fn load_with_naming(
        vb: VarBuilder,
        config: ModelConfig,
        use_onnx_naming: bool,
    ) -> Result<Self> {
        assert_eq!(config.family, super::super::config::ModelFamily::YOLOv8);
        assert_eq!(config.task, Task::Pose);

        // Add appropriate prefix based on naming convention
        let model_prefix = if use_onnx_naming { "net" } else { "model" };
        let model_vb = vb.pp(model_prefix);
        let net = CSPDarkNet::load_with_naming(model_vb.clone(), &config, use_onnx_naming)?;
        let fpn = PANNeck::load(model_vb.clone(), &config)?;
        let head = UnifiedHead::load(model_vb, &config)?;

        Ok(Self {
            net,
            fpn,
            head,
            span: tracing::span!(tracing::Level::TRACE, "yolo-v8-pose"),
        })
    }
}

impl YOLOv8Pose {
    pub fn forward_unified(&self, xs: &candle_core::Tensor) -> Result<UnifiedHeadOut> {
        let _enter = self.span.enter();
        let (xs1, xs2, xs3) = self.net.forward(xs)?;
        let (xs1, xs2, xs3) = self.fpn.forward(&xs1, &xs2, &xs3)?;
        self.head.forward(&xs1, &xs2, &xs3)
    }
}

impl Module for YOLOv8Pose {
    fn forward(&self, xs: &candle_core::Tensor) -> Result<candle_core::Tensor> {
        let output = self.forward_unified(xs)?;
        Ok(output.pred().clone())
    }
}

/// YOLOv8 model with segmentation task
#[derive(Debug)]
pub struct YOLOv8Segment {
    net: CSPDarkNet,
    fpn: PANNeck,
    head: UnifiedHead,
    span: tracing::Span,
}

impl YOLOv8Segment {
    pub fn load(vb: VarBuilder, config: ModelConfig) -> Result<Self> {
        Self::load_with_naming(vb, config, false) // Default to PyTorch naming
    }

    pub fn load_with_naming(
        vb: VarBuilder,
        config: ModelConfig,
        use_onnx_naming: bool,
    ) -> Result<Self> {
        assert_eq!(config.family, super::super::config::ModelFamily::YOLOv8);
        assert_eq!(config.task, Task::Segment);

        // Add appropriate prefix based on naming convention
        let model_prefix = if use_onnx_naming { "net" } else { "model" };
        let model_vb = vb.pp(model_prefix);
        let net = CSPDarkNet::load_with_naming(model_vb.clone(), &config, use_onnx_naming)?;
        let fpn = PANNeck::load(model_vb.clone(), &config)?;
        let head = UnifiedHead::load(model_vb, &config)?;

        Ok(Self {
            net,
            fpn,
            head,
            span: tracing::span!(tracing::Level::TRACE, "yolo-v8-segment"),
        })
    }
}

impl YOLOv8Segment {
    pub fn forward_unified(&self, xs: &candle_core::Tensor) -> Result<UnifiedHeadOut> {
        let _enter = self.span.enter();
        let (xs1, xs2, xs3) = self.net.forward(xs)?;
        let (xs1, xs2, xs3) = self.fpn.forward(&xs1, &xs2, &xs3)?;
        self.head.forward(&xs1, &xs2, &xs3)
    }
}

impl Module for YOLOv8Segment {
    fn forward(&self, xs: &candle_core::Tensor) -> Result<candle_core::Tensor> {
        let output = self.forward_unified(xs)?;
        Ok(output.pred().clone())
    }
}
