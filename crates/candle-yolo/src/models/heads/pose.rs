use candle_core::{IndexOp, Result, Tensor, D};
use candle_nn::{conv2d, Module, VarBuilder};
use tracing;

use crate::config::ModelConfig;

/// Pose estimation head for YOLOv8
#[derive(Debug)]
pub struct PoseHead {
    detect: super::detect::DetectionHead,
    cv4: [(
        super::super::backbone::csp_darknet::ConvBlock,
        super::super::backbone::csp_darknet::ConvBlock,
        candle_nn::Conv2d,
    ); 3],
    kpt: (usize, usize),
    span: tracing::Span,
}

impl PoseHead {
    /// kpt: keypoints, (17, 3) for COCO pose
    /// nc: num-classes, usually 1 for pose
    pub fn load(vb: VarBuilder, config: &ModelConfig) -> Result<Self> {
        let detect = super::detect::DetectionHead::load(vb.clone(), config)?;
        let nk = config.num_keypoints.unwrap_or(17) * 3; // x, y, confidence for each keypoint
        let filters = config.channels.filters;
        let c4 = usize::max(filters.0 / 4, nk);

        let cv4 = [
            Self::load_cv4(vb.pp("cv4.0"), c4, nk, filters.0)?,
            Self::load_cv4(vb.pp("cv4.1"), c4, nk, filters.1)?,
            Self::load_cv4(vb.pp("cv4.2"), c4, nk, filters.2)?,
        ];

        Ok(Self {
            detect,
            cv4,
            kpt: (config.num_keypoints.unwrap_or(17), 3),
            span: tracing::span!(tracing::Level::TRACE, "pose-head"),
        })
    }

    fn load_cv4(
        vb: VarBuilder,
        c1: usize,
        nc: usize,
        filter: usize,
    ) -> Result<(
        super::super::backbone::csp_darknet::ConvBlock,
        super::super::backbone::csp_darknet::ConvBlock,
        candle_nn::Conv2d,
    )> {
        use super::super::backbone::csp_darknet::ConvBlock;
        let block0 = ConvBlock::load(vb.pp("0"), filter, c1, 3, 1, None)?;
        let block1 = ConvBlock::load(vb.pp("1"), c1, c1, 3, 1, None)?;
        let conv = conv2d(c1, nc, 1, Default::default(), vb.pp("2"))?;
        Ok((block0, block1, conv))
    }

    pub fn forward(&self, xs0: &Tensor, xs1: &Tensor, xs2: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let d = self.detect.forward(xs0, xs1, xs2)?;
        let forward_cv = |xs: &Tensor, i: usize| {
            let (b_sz, _, h, w) = xs.dims4()?;
            let xs = self.cv4[i].0.forward(xs)?;
            let xs = self.cv4[i].1.forward(&xs)?;
            let xs = self.cv4[i].2.forward(&xs)?;
            xs.reshape((b_sz, self.kpt.0 * self.kpt.1, h * w))
        };
        let xs0 = forward_cv(xs0, 0)?;
        let xs1 = forward_cv(xs1, 1)?;
        let xs2 = forward_cv(xs2, 2)?;
        let xs = Tensor::cat(&[xs0, xs1, xs2], D::Minus1)?;
        let (b_sz, _nk, hw) = xs.dims3()?;
        let xs = xs.reshape((b_sz, self.kpt.0, self.kpt.1, hw))?;

        let ys01 = ((xs.i((.., .., 0..2))? * 2.)?.broadcast_add(&d.anchors)? - 0.5)?
            .broadcast_mul(&d.strides)?;
        let ys2 = candle_nn::ops::sigmoid(&xs.i((.., .., 2..3))?)?;
        let ys = Tensor::cat(&[ys01, ys2], 2)?.flatten(1, 2)?;
        Tensor::cat(&[d.pred, ys], 1)
    }
}
