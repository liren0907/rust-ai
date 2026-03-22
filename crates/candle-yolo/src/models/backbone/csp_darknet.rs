use candle_core::{Result, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, Module, VarBuilder};
use tracing;

/// Load a Conv2d with optional BatchNorm fusion.
/// If BN weights (bn.weight, bn.bias, bn.running_mean, bn.running_var) exist
/// under `vb.pp("bn")`, they are fused into the conv weight and bias at load time.
pub fn load_conv_with_bn(
    vb: VarBuilder,
    c1: usize,
    c2: usize,
    k: usize,
    cfg: Conv2dConfig,
) -> Result<Conv2d> {
    let ws = vb
        .pp("conv")
        .get((c2, c1 / cfg.groups, k, k), "weight")?;

    // Try to load and fuse BatchNorm parameters
    let bn_vb = vb.pp("bn");
    if let (Ok(gamma), Ok(beta), Ok(mean), Ok(var)) = (
        bn_vb.get(c2, "weight"),
        bn_vb.get(c2, "bias"),
        bn_vb.get(c2, "running_mean"),
        bn_vb.get(c2, "running_var"),
    ) {
        // Ultralytics uses eps=0.001 for BatchNorm (not PyTorch's default 1e-5)
        let eps = 1e-3f64;
        let scale = (&gamma / ((&var + eps)?.sqrt()?))?;
        let scale_reshape = scale.reshape((c2, 1, 1, 1))?;
        let fused_ws = ws.broadcast_mul(&scale_reshape)?;
        let fused_bias = (&beta - mean.broadcast_mul(&scale)?)?;
        Ok(Conv2d::new(fused_ws, Some(fused_bias), cfg))
    } else {
        // No BN found — use raw conv without bias
        Ok(Conv2d::new(ws, None, cfg))
    }
}

/// Basic convolutional block with SiLU activation
#[derive(Debug, Clone)]
pub struct ConvBlock {
    pub conv: Conv2d,
    pub span: tracing::Span,
}

impl ConvBlock {
    pub fn load(
        vb: VarBuilder,
        c1: usize,
        c2: usize,
        k: usize,
        stride: usize,
        padding: Option<usize>,
    ) -> Result<Self> {
        let padding = padding.unwrap_or(k / 2);
        let cfg = Conv2dConfig {
            padding,
            stride,
            groups: 1,
            dilation: 1,
            cudnn_fwd_algo: None,
        };

        let conv = load_conv_with_bn(vb, c1, c2, k, cfg)?;

        Ok(Self {
            conv,
            span: tracing::span!(tracing::Level::TRACE, "conv-block"),
        })
    }

    /// Load conv block with groups support (for depthwise convolutions)
    pub fn load_with_groups(
        vb: VarBuilder,
        c1: usize,
        c2: usize,
        k: usize,
        stride: usize,
        padding: Option<usize>,
        groups: usize,
    ) -> Result<Self> {
        let padding = padding.unwrap_or(k / 2);
        let cfg = Conv2dConfig {
            padding,
            stride,
            groups,
            dilation: 1,
            cudnn_fwd_algo: None,
        };

        let conv = load_conv_with_bn(vb, c1, c2, k, cfg)?;

        Ok(Self {
            conv,
            span: tracing::span!(tracing::Level::TRACE, "conv-block"),
        })
    }
}

impl Module for ConvBlock {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let xs = self.conv.forward(xs)?;
        candle_nn::ops::silu(&xs)
    }
}

/// Bottleneck block for CSP connections
#[derive(Debug, Clone)]
pub struct Bottleneck {
    cv1: ConvBlock,
    cv2: ConvBlock,
    residual: bool,
    span: tracing::Span,
}

impl Bottleneck {
    pub fn load(vb: VarBuilder, c1: usize, c2: usize, shortcut: bool) -> Result<Self> {
        Self::load_with_e(vb, c1, c2, shortcut, 1.0)
    }

    pub fn load_with_e(vb: VarBuilder, c1: usize, c2: usize, shortcut: bool, e: f64) -> Result<Self> {
        let c_ = (c2 as f64 * e) as usize;
        let cv1 = ConvBlock::load(vb.pp("cv1"), c1, c_, 3, 1, None)?;
        let cv2 = ConvBlock::load(vb.pp("cv2"), c_, c2, 3, 1, None)?;
        let residual = c1 == c2 && shortcut;
        Ok(Self {
            cv1,
            cv2,
            residual,
            span: tracing::span!(tracing::Level::TRACE, "bottleneck"),
        })
    }
}

impl Module for Bottleneck {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let ys = self.cv2.forward(&self.cv1.forward(xs)?)?;
        if self.residual {
            xs + ys
        } else {
            Ok(ys)
        }
    }
}

/// C2f block - CSP bottleneck with 2 convolutions
#[derive(Debug, Clone)]
pub struct C2f {
    cv1: ConvBlock,
    cv2: ConvBlock,
    bottleneck: Vec<Bottleneck>,
    span: tracing::Span,
}

/// C3k module - C3 variant with inner bottlenecks for YOLOv11
#[derive(Debug, Clone)]
pub struct C3k {
    cv1: ConvBlock,
    cv2: ConvBlock,
    cv3: ConvBlock,
    m: Vec<Bottleneck>,
    span: tracing::Span,
}

/// C3k2 block - Enhanced CSP bottleneck for YOLOv11
pub struct C3k2 {
    cv1: ConvBlock,
    cv2: ConvBlock,
    m: Vec<Box<dyn Module + Send + Sync>>, // Can contain Bottlenecks or C3k blocks
    span: tracing::Span,
}

/// C2PSA block - C2f with Position-wise Spatial Attention for YOLOv11
#[derive(Debug)]
pub struct C2PSA {
    cv1: ConvBlock,
    cv2: ConvBlock,
    m: Vec<super::attention::PSABlock>,
    span: tracing::Span,
}

impl C2f {
    pub fn load(vb: VarBuilder, c1: usize, c2: usize, n: usize, shortcut: bool) -> Result<Self> {
        let c = (c2 as f64 * 0.5) as usize;
        let cv1 = ConvBlock::load(vb.pp("cv1"), c1, 2 * c, 1, 1, None)?;
        let cv2 = ConvBlock::load(vb.pp("cv2"), (2 + n) * c, c2, 1, 1, None)?;
        let mut bottleneck = Vec::with_capacity(n);
        for idx in 0..n {
            // Try "bottleneck.X" first (original), then "m.X" (ONNX)
            let b_result = Bottleneck::load(vb.pp(&format!("bottleneck.{idx}")), c, c, shortcut);
            let b = match b_result {
                Ok(b) => b,
                Err(_) => Bottleneck::load(vb.pp(&format!("m.{idx}")), c, c, shortcut)?,
            };
            bottleneck.push(b)
        }
        Ok(Self {
            cv1,
            cv2,
            bottleneck,
            span: tracing::span!(tracing::Level::TRACE, "c2f"),
        })
    }
}

impl Module for C2f {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let ys = self.cv1.forward(xs)?;
        let mut ys = ys.chunk(2, 1)?;
        for m in self.bottleneck.iter() {
            ys.push(m.forward(ys.last().unwrap())?)
        }
        let zs = Tensor::cat(ys.as_slice(), 1)?;
        self.cv2.forward(&zs)
    }
}

impl C3k {
    pub fn load(vb: VarBuilder, c1: usize, c2: usize, n: usize) -> Result<Self> {
        let c_ = (c2 as f64 * 0.5) as usize;
        let cv1 = ConvBlock::load(vb.pp("cv1"), c1, c_, 1, 1, None)?;
        let cv2 = ConvBlock::load(vb.pp("cv2"), c1, c_, 1, 1, None)?;
        let cv3 = ConvBlock::load(vb.pp("cv3"), 2 * c_, c2, 1, 1, None)?;
        let mut m = Vec::with_capacity(n);
        for idx in 0..n {
            m.push(Bottleneck::load(
                vb.pp(&format!("m.{idx}")),
                c_,
                c_,
                true,
            )?);
        }
        Ok(Self {
            cv1,
            cv2,
            cv3,
            m,
            span: tracing::span!(tracing::Level::TRACE, "c3k"),
        })
    }
}

impl Module for C3k {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let mut x = self.cv1.forward(xs)?;
        for m in &self.m {
            x = m.forward(&x)?;
        }
        let y = self.cv2.forward(xs)?;
        self.cv3.forward(&Tensor::cat(&[&x, &y], 1)?)
    }
}

impl C3k2 {
    pub fn load(
        vb: VarBuilder,
        c1: usize,
        c2: usize,
        n: usize,
        shortcut: bool,
        c3k: bool,
        e: f64,
    ) -> Result<Self> {
        let c = (c2 as f64 * e) as usize;
        let cv1 = ConvBlock::load(vb.pp("cv1"), c1, 2 * c, 1, 1, None)?;
        let cv2 = ConvBlock::load(vb.pp("cv2"), (2 + n) * c, c2, 1, 1, None)?;

        let mut m: Vec<Box<dyn Module + Send + Sync>> = Vec::new();
        for idx in 0..n {
            if c3k {
                let block = C3k::load(vb.pp(&format!("m.{idx}")), c, c, 2)?;
                m.push(Box::new(block));
            } else {
                let b = Bottleneck::load_with_e(vb.pp(&format!("m.{idx}")), c, c, shortcut, 0.5)?;
                m.push(Box::new(b));
            }
        }

        Ok(Self {
            cv1,
            cv2,
            m,
            span: tracing::span!(tracing::Level::TRACE, "c3k2"),
        })
    }
}

impl Module for C3k2 {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();

        let y1 = self.cv1.forward(xs)?;
        let mut y_parts = y1.chunk(2, 1)?;

        for m in self.m.iter() {
            let last_part = y_parts.last().unwrap();
            y_parts.push(m.forward(last_part)?);
        }

        let y_concat = Tensor::cat(y_parts.as_slice(), 1)?;
        self.cv2.forward(&y_concat)
    }
}

impl C2PSA {
    pub fn load(vb: VarBuilder, c1: usize, c2: usize, n: usize) -> Result<Self> {
        let c = (c1 as f64 * 0.5) as usize;
        let cv1 = ConvBlock::load(vb.pp("cv1"), c1, 2 * c, 1, 1, None)?;
        let cv2 = ConvBlock::load(vb.pp("cv2"), 2 * c, c2, 1, 1, None)?;

        let num_heads = usize::max(c / 64, 1);
        let mut m = Vec::new();
        for idx in 0..n {
            m.push(super::attention::PSABlock::load(
                vb.pp(&format!("m.{idx}")),
                c,
                num_heads,
                0.5,
            )?);
        }

        Ok(Self {
            cv1,
            cv2,
            m,
            span: tracing::span!(tracing::Level::TRACE, "c2psa"),
        })
    }
}

impl Module for C2PSA {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let y = self.cv1.forward(xs)?;
        let chunks = y.chunk(2, 1)?;
        let a = &chunks[0];
        let mut b = chunks[1].clone();
        for block in &self.m {
            b = block.forward(&b)?;
        }
        self.cv2.forward(&Tensor::cat(&[a, &b], 1)?)
    }
}

/// SPPF block - Spatial Pyramid Pooling Fast
#[derive(Debug)]
pub struct Sppf {
    pub cv1: ConvBlock,
    pub cv2: ConvBlock,
    pub k: usize,
    pub span: tracing::Span,
}

impl Sppf {
    pub fn load(vb: VarBuilder, c1: usize, c2: usize, k: usize) -> Result<Self> {
        let cv1 = ConvBlock::load(vb.pp("cv1"), c1, c1 / 2, 1, 1, None)?;
        let cv2 = ConvBlock::load(vb.pp("cv2"), (c1 / 2) * 4, c2, 1, 1, None)?;
        Ok(Self {
            cv1,
            cv2,
            k,
            span: tracing::span!(tracing::Level::TRACE, "sppf"),
        })
    }
}

impl Module for Sppf {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let (_, _, _, _) = xs.dims4()?;
        let xs = self.cv1.forward(xs)?;
        let xs2 = xs
            .pad_with_zeros(2, self.k / 2, self.k / 2)?
            .pad_with_zeros(3, self.k / 2, self.k / 2)?
            .max_pool2d_with_stride(self.k, 1)?;
        let xs3 = xs2
            .pad_with_zeros(2, self.k / 2, self.k / 2)?
            .pad_with_zeros(3, self.k / 2, self.k / 2)?
            .max_pool2d_with_stride(self.k, 1)?;
        let xs4 = xs3
            .pad_with_zeros(2, self.k / 2, self.k / 2)?
            .pad_with_zeros(3, self.k / 2, self.k / 2)?
            .max_pool2d_with_stride(self.k, 1)?;
        self.cv2.forward(&Tensor::cat(&[&xs, &xs2, &xs3, &xs4], 1)?)
    }
}

/// CSP-DarkNet backbone network
#[derive(Debug)]
pub struct CSPDarkNet {
    b1_0: ConvBlock,
    b1_1: ConvBlock,
    b2_0: C2f,
    b2_1: ConvBlock,
    b2_2: C2f,
    b3_0: ConvBlock,
    b3_1: C2f,
    b4_0: ConvBlock,
    b4_1: C2f,
    b5: Sppf,
    span: tracing::Span,
}

impl CSPDarkNet {
    pub fn load(vb: VarBuilder, config: &crate::config::ModelConfig) -> Result<Self> {
        Self::load_with_naming(vb, config, false)
    }

    pub fn load_with_naming(
        vb: VarBuilder,
        config: &crate::config::ModelConfig,
        use_onnx_naming: bool,
    ) -> Result<Self> {
        let ch = &config.channels;
        let layers = config.get_backbone_layers();

        let path = |name: &str| {
            if use_onnx_naming {
                name.to_string()
            } else {
                match name {
                    "b1.0" => "0",
                    "b1.1" => "1",
                    "b2.0" => "2",
                    "b2.1" => "3",
                    "b2.2" => "4",
                    "b3.0" => "5",
                    "b3.1" => "6",
                    "b4.0" => "7",
                    "b4.1" => "8",
                    "b5.0" => "9",
                    _ => name,
                }
                .to_string()
            }
        };

        let b1_0 = ConvBlock::load(
            vb.pp(&path("b1.0")),
            3,
            (64. * ch.width) as usize,
            3,
            2,
            Some(1),
        )?;
        let b1_1 = ConvBlock::load(
            vb.pp(&path("b1.1")),
            (64. * ch.width) as usize,
            (128. * ch.width) as usize,
            3,
            2,
            Some(1),
        )?;
        let b2_0 = C2f::load(
            vb.pp(&path("b2.0")),
            (128. * ch.width) as usize,
            (128. * ch.width) as usize,
            layers[0],
            true,
        )?;
        let b2_1 = ConvBlock::load(
            vb.pp(&path("b2.1")),
            (128. * ch.width) as usize,
            (256. * ch.width) as usize,
            3,
            2,
            Some(1),
        )?;
        let b2_2 = C2f::load(
            vb.pp(&path("b2.2")),
            (256. * ch.width) as usize,
            (256. * ch.width) as usize,
            layers[1],
            true,
        )?;
        let b3_0 = ConvBlock::load(
            vb.pp(&path("b3.0")),
            (256. * ch.width) as usize,
            (512. * ch.width) as usize,
            3,
            2,
            Some(1),
        )?;
        let b3_1 = C2f::load(
            vb.pp(&path("b3.1")),
            (512. * ch.width) as usize,
            (512. * ch.width) as usize,
            layers[2],
            true,
        )?;
        let b4_0 = ConvBlock::load(
            vb.pp(&path("b4.0")),
            (512. * ch.width) as usize,
            (512. * ch.width * ch.ratio) as usize,
            3,
            2,
            Some(1),
        )?;
        let b4_1 = C2f::load(
            vb.pp(&path("b4.1")),
            (512. * ch.width * ch.ratio) as usize,
            (512. * ch.width * ch.ratio) as usize,
            layers[3],
            true,
        )?;
        let b5 = Sppf::load(
            vb.pp(&path("b5.0")),
            (512. * ch.width * ch.ratio) as usize,
            (512. * ch.width * ch.ratio) as usize,
            5,
        )?;
        Ok(Self {
            b1_0,
            b1_1,
            b2_0,
            b2_1,
            b2_2,
            b3_0,
            b3_1,
            b4_0,
            b4_1,
            b5,
            span: tracing::span!(tracing::Level::TRACE, "csp-darknet"),
        })
    }

    pub fn forward(&self, xs: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let _enter = self.span.enter();
        let x1 = self.b1_1.forward(&self.b1_0.forward(xs)?)?;
        let x2 = self
            .b2_2
            .forward(&self.b2_1.forward(&self.b2_0.forward(&x1)?)?)?;
        let x3 = self.b3_1.forward(&self.b3_0.forward(&x2)?)?;
        let x4 = self.b4_1.forward(&self.b4_0.forward(&x3)?)?;
        let x5 = self.b5.forward(&x4)?;
        Ok((x2, x3, x5))
    }
}
