use candle_core::Result;
use candle_nn::{Module, VarBuilder};
use tracing;

use super::super::backbone::csp_darknet::{C2f, ConvBlock};

/// Upsample layer for PAN neck
#[derive(Debug, Clone)]
pub struct Upsample {
    scale_factor: usize,
    span: tracing::Span,
}

impl Upsample {
    pub fn new(scale_factor: usize) -> Result<Self> {
        Ok(Self {
            scale_factor,
            span: tracing::span!(tracing::Level::TRACE, "upsample"),
        })
    }
}

impl Module for Upsample {
    fn forward(&self, xs: &candle_core::Tensor) -> candle_core::Result<candle_core::Tensor> {
        let _enter = self.span.enter();
        let (_b_size, _channels, h, w) = xs.dims4()?;
        xs.upsample_nearest2d(self.scale_factor * h, self.scale_factor * w)
    }
}

/// PAN (Path Aggregation Network) neck for YOLOv8
#[derive(Debug)]
pub struct PANNeck {
    up: Upsample,
    n1: C2f,
    n2: C2f,
    n3: ConvBlock,
    n4: C2f,
    n5: ConvBlock,
    n6: C2f,
    span: tracing::Span,
}

impl PANNeck {
    pub fn load(vb: VarBuilder, config: &crate::config::ModelConfig) -> Result<Self> {
        let up = Upsample::new(2)?;
        let ch = &config.channels;
        let (n1_depth, n2_depth, n6_depth) = config.get_neck_config();

        // Try loading neck layers with sequential naming first (ONNX models), then nX naming (original)
        let n1_result = C2f::load(
            vb.pp("12"),
            (512. * ch.width * (1. + ch.ratio)) as usize,
            (512. * ch.width) as usize,
            n1_depth,
            false,
        );
        let n1 = match n1_result {
            Ok(n1) => n1,
            Err(_) => C2f::load(
                vb.pp("n1"),
                (512. * ch.width * (1. + ch.ratio)) as usize,
                (512. * ch.width) as usize,
                n1_depth,
                false,
            )?,
        };

        let n2_result = C2f::load(
            vb.pp("15"),
            (768. * ch.width) as usize,
            (256. * ch.width) as usize,
            n2_depth,
            false,
        );
        let n2 = match n2_result {
            Ok(n2) => n2,
            Err(_) => C2f::load(
                vb.pp("n2"),
                (768. * ch.width) as usize,
                (256. * ch.width) as usize,
                n2_depth,
                false,
            )?,
        };

        let n3_result = ConvBlock::load(
            vb.pp("16"),
            (256. * ch.width) as usize,
            (256. * ch.width) as usize,
            3,
            2,
            Some(1),
        );
        let n3 = match n3_result {
            Ok(n3) => n3,
            Err(_) => ConvBlock::load(
                vb.pp("n3"),
                (256. * ch.width) as usize,
                (256. * ch.width) as usize,
                3,
                2,
                Some(1),
            )?,
        };

        let n4_result = C2f::load(
            vb.pp("18"),
            (768. * ch.width) as usize,
            (512. * ch.width) as usize,
            n1_depth,
            false,
        );
        let n4 = match n4_result {
            Ok(n4) => n4,
            Err(_) => C2f::load(
                vb.pp("n4"),
                (768. * ch.width) as usize,
                (512. * ch.width) as usize,
                n1_depth,
                false,
            )?,
        };

        let n5_result = ConvBlock::load(
            vb.pp("19"),
            (512. * ch.width) as usize,
            (512. * ch.width) as usize,
            3,
            2,
            Some(1),
        );
        let n5 = match n5_result {
            Ok(n5) => n5,
            Err(_) => ConvBlock::load(
                vb.pp("n5"),
                (512. * ch.width) as usize,
                (512. * ch.width) as usize,
                3,
                2,
                Some(1),
            )?,
        };

        let n6_result = C2f::load(
            vb.pp("21"),
            (512. * ch.width * (1. + ch.ratio)) as usize,
            (512. * ch.width * ch.ratio) as usize,
            n6_depth,
            false,
        );
        let n6 = match n6_result {
            Ok(n6) => n6,
            Err(_) => C2f::load(
                vb.pp("n6"),
                (512. * ch.width * (1. + ch.ratio)) as usize,
                (512. * ch.width * ch.ratio) as usize,
                n6_depth,
                false,
            )?,
        };

        Ok(Self {
            up,
            n1,
            n2,
            n3,
            n4,
            n5,
            n6,
            span: tracing::span!(tracing::Level::TRACE, "pan-neck"),
        })
    }

    pub fn forward(
        &self,
        p3: &candle_core::Tensor,
        p4: &candle_core::Tensor,
        p5: &candle_core::Tensor,
    ) -> Result<(
        candle_core::Tensor,
        candle_core::Tensor,
        candle_core::Tensor,
    )> {
        let _enter = self.span.enter();
        let x = self
            .n1
            .forward(&candle_core::Tensor::cat(&[&self.up.forward(p5)?, p4], 1)?)?;
        let head_1 = self
            .n2
            .forward(&candle_core::Tensor::cat(&[&self.up.forward(&x)?, p3], 1)?)?;
        let head_2 = self.n4.forward(&candle_core::Tensor::cat(
            &[&self.n3.forward(&head_1)?, &x],
            1,
        )?)?;
        let head_3 = self.n6.forward(&candle_core::Tensor::cat(
            &[&self.n5.forward(&head_2)?, p5],
            1,
        )?)?;
        Ok((head_1, head_2, head_3))
    }
}
