use candle_core::{Result, Tensor};
use candle_nn::{Module, VarBuilder};
use tracing;

use super::super::backbone::csp_darknet::{C2f, ConvBlock};

/// Nested C2f block for YOLOv11 - each bottleneck contains another C2f
#[derive(Debug)]
pub struct NestedC2f {
    cv1: ConvBlock,
    cv2: ConvBlock,
    nested_bottlenecks: Vec<NestedBottleneck>,
    span: tracing::Span,
}

#[derive(Debug, Clone)]
pub struct NestedBottleneck {
    cv1: ConvBlock,
    cv2: ConvBlock,
    nested_c2f: Option<C2f>, // Optional nested C2f inside bottleneck
    residual: bool,
    span: tracing::Span,
}

impl NestedBottleneck {
    pub fn load(
        vb: VarBuilder,
        c1: usize,
        c2: usize,
        shortcut: bool,
        nested_depth: usize,
    ) -> Result<Self> {
        let channel_factor = 1.;
        let c_ = (c2 as f64 * channel_factor) as usize;
        let cv1 = ConvBlock::load(vb.pp("cv1"), c1, c_, 3, 1, None)?;
        let cv2 = ConvBlock::load(vb.pp("cv2"), c_, c2, 3, 1, None)?;

        // Create nested C2f if nested_depth > 0
        let nested_c2f = if nested_depth > 0 {
            Some(C2f::load(vb.pp("nested"), c_, c_, nested_depth, shortcut)?)
        } else {
            None
        };

        let residual = c1 == c2 && shortcut;
        Ok(Self {
            cv1,
            cv2,
            nested_c2f,
            residual,
            span: tracing::span!(tracing::Level::TRACE, "nested_bottleneck"),
        })
    }
}

impl Module for NestedBottleneck {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let ys = if let Some(nested) = &self.nested_c2f {
            // Use nested C2f for more complex processing
            nested.forward(&self.cv1.forward(xs)?)?
        } else {
            // Simple bottleneck without nesting
            self.cv2.forward(&self.cv1.forward(xs)?)?
        };

        if self.residual {
            xs + ys
        } else {
            Ok(ys)
        }
    }
}

impl NestedC2f {
    pub fn load(
        vb: VarBuilder,
        c1: usize,
        c2: usize,
        n: usize,
        shortcut: bool,
        nested_depth: usize,
    ) -> Result<Self> {
        let c = (c2 as f64 * 0.5) as usize;
        let cv1 = ConvBlock::load(vb.pp("cv1"), c1, 2 * c, 1, 1, None)?;
        let cv2 = ConvBlock::load(vb.pp("cv2"), (2 + n) * c, c2, 1, 1, None)?;

        let mut nested_bottlenecks = Vec::with_capacity(n);
        for idx in 0..n {
            // Try different naming patterns for nested structures
            let b_result = NestedBottleneck::load(
                vb.pp(&format!("bottleneck.{idx}")),
                c,
                c,
                shortcut,
                nested_depth,
            );
            let b = match b_result {
                Ok(b) => b,
                Err(_) => NestedBottleneck::load(
                    vb.pp(&format!("m.{idx}")),
                    c,
                    c,
                    shortcut,
                    nested_depth,
                )?,
            };
            nested_bottlenecks.push(b)
        }

        Ok(Self {
            cv1,
            cv2,
            nested_bottlenecks,
            span: tracing::span!(tracing::Level::TRACE, "nested_c2f"),
        })
    }
}

impl Module for NestedC2f {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let ys = self.cv1.forward(xs)?;
        let mut ys = ys.chunk(2, 1)?;
        for m in self.nested_bottlenecks.iter() {
            ys.push(m.forward(ys.last().unwrap())?)
        }
        let zs = Tensor::cat(ys.as_slice(), 1)?;
        self.cv2.forward(&zs)
    }
}

/// YOLOv11-specific C2f with attention integration
#[derive(Debug, Clone)]
pub struct AttentionC2f {
    pub cv1: ConvBlock,
    pub cv2: ConvBlock,
    pub bottlenecks: Vec<NestedBottleneck>,
    pub attention: Option<super::super::backbone::attention::AttentionBlock>,
    pub span: tracing::Span,
}

impl AttentionC2f {
    pub fn load(
        vb: VarBuilder,
        c1: usize,
        c2: usize,
        n: usize,
        shortcut: bool,
        use_attention: bool,
        attention_dim: Option<usize>,
    ) -> Result<Self> {
        let c = (c2 as f64 * 0.5) as usize;
        let cv1 = ConvBlock::load(vb.pp("cv1"), c1, 2 * c, 1, 1, None)?;
        let cv2 = ConvBlock::load(vb.pp("cv2"), (2 + n) * c, c2, 1, 1, None)?;

        let mut bottlenecks = Vec::with_capacity(n);
        for idx in 0..n {
            let b = NestedBottleneck::load(
                vb.pp(&format!("bottleneck.{idx}")),
                c,
                c,
                shortcut,
                0, // No nested depth for attention C2f
            )?;
            bottlenecks.push(b)
        }

        // Optional attention block
        let attention = if use_attention {
            let dim = attention_dim.unwrap_or(c2);
            // Assume H=W=8 for attention (this would be dynamic in practice)
            Some(super::super::backbone::attention::AttentionBlock::load(
                vb.pp("attention"),
                dim,
                8, // num_heads
                8, // h
                8, // w
            )?)
        } else {
            None
        };

        Ok(Self {
            cv1,
            cv2,
            bottlenecks,
            attention,
            span: tracing::span!(tracing::Level::TRACE, "attention_c2f"),
        })
    }
}

impl Module for AttentionC2f {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let ys = self.cv1.forward(xs)?;
        let mut ys = ys.chunk(2, 1)?;
        for m in self.bottlenecks.iter() {
            ys.push(m.forward(ys.last().unwrap())?)
        }
        let zs = Tensor::cat(ys.as_slice(), 1)?;
        let mut out = self.cv2.forward(&zs)?;

        // Apply attention if present
        if let Some(attn) = &self.attention {
            out = attn.forward(&out)?;
        }

        Ok(out)
    }
}
