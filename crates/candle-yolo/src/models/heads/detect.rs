use candle_core::{DType, IndexOp, Result, Tensor, D};
use candle_nn::{conv2d, conv2d_no_bias, Conv2d, Module, VarBuilder};
use tracing;

use crate::config::ModelConfig;

/// DFL (Distribution Focal Loss) layer for precise bounding box prediction
#[derive(Debug)]
pub struct Dfl {
    conv: Conv2d,
    num_classes: usize,
    span: tracing::Span,
}

impl Dfl {
    pub fn load(vb: VarBuilder, num_classes: usize) -> Result<Self> {
        let conv = conv2d_no_bias(num_classes, 1, 1, Default::default(), vb.pp("conv"))?;
        Ok(Self {
            conv,
            num_classes,
            span: tracing::span!(tracing::Level::TRACE, "dfl"),
        })
    }
}

impl Module for Dfl {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let (b_sz, _channels, anchors) = xs.dims3()?;
        let xs = xs
            .reshape((b_sz, 4, self.num_classes, anchors))?
            .transpose(2, 1)?;
        let xs = candle_nn::ops::softmax(&xs, 1)?;
        self.conv.forward(&xs)?.reshape((b_sz, 4, anchors))
    }
}

/// Detection head output containing predictions, anchors, and strides
#[derive(Debug)]
pub struct DetectionHeadOut {
    pub pred: Tensor,
    pub anchors: Tensor,
    pub strides: Tensor,
}

/// DW-separable convolution block for YOLO11 classification head
#[derive(Debug)]
pub struct DWSepCv3 {
    dw0: super::super::backbone::csp_darknet::ConvBlock,
    pw0: super::super::backbone::csp_darknet::ConvBlock,
    dw1: super::super::backbone::csp_darknet::ConvBlock,
    pw1: super::super::backbone::csp_darknet::ConvBlock,
    final_conv: Conv2d,
}

/// Detection head for YOLO models
#[derive(Debug)]
pub struct DetectionHead {
    dfl: Option<Dfl>,
    cv2: Option<
        [(
            super::super::backbone::csp_darknet::ConvBlock,
            super::super::backbone::csp_darknet::ConvBlock,
            Conv2d,
        ); 3],
    >,
    cv3: Option<
        [(
            super::super::backbone::csp_darknet::ConvBlock,
            super::super::backbone::csp_darknet::ConvBlock,
            Conv2d,
        ); 3],
    >,
    cv3_dw: Option<[DWSepCv3; 3]>,
    ch: usize,
    no: usize,
    span: tracing::Span,
}

impl DetectionHead {
    pub fn load(vb: VarBuilder, config: &ModelConfig) -> Result<Self> {
        let ch = 16;
        let nc = config.num_classes;
        let filters = config.channels.filters;

        // Try loading DFL
        let dfl = match Dfl::load(vb.pp("22").pp("dfl"), ch) {
            Ok(dfl) => Some(dfl),
            Err(_) => match Dfl::load(vb.pp("23").pp("dfl"), ch) {
                Ok(dfl) => Some(dfl),
                Err(_) => match Dfl::load(vb.pp("dfl"), ch) {
                    Ok(dfl) => Some(dfl),
                    Err(_) => None,
                },
            },
        };

        let c1 = usize::max(filters.0, nc);
        let c2 = usize::max(filters.0 / 4, ch * 4);

        // Try loading standard cv3
        let cv3 = Self::try_load_cv3_with_prefix(&vb, "22", c1, nc, &filters)
            .or_else(|| Self::try_load_cv3_with_prefix(&vb, "23", c1, nc, &filters))
            .or_else(|| {
                match (
                    Self::load_cv3(vb.pp("cv3.0"), c1, nc, filters.0),
                    Self::load_cv3(vb.pp("cv3.1"), c1, nc, filters.1),
                    Self::load_cv3(vb.pp("cv3.2"), c1, nc, filters.2),
                ) {
                    (Ok(cv3_0), Ok(cv3_1), Ok(cv3_2)) => Some([cv3_0, cv3_1, cv3_2]),
                    _ => None,
                }
            });

        // Try DW-separable cv3 if standard cv3 failed (YOLO11)
        let cv3_dw = if cv3.is_none() {
            Self::try_load_cv3_dw_with_prefix(&vb, "23", c1, nc, &filters)
                .or_else(|| Self::try_load_cv3_dw_with_prefix(&vb, "22", c1, nc, &filters))
        } else {
            None
        };

        // Try loading cv2
        let cv2 = Self::try_load_cv2_with_prefix(&vb, "22", c2, ch, &filters)
            .or_else(|| Self::try_load_cv2_with_prefix(&vb, "23", c2, ch, &filters))
            .or_else(|| {
                match (
                    Self::load_cv2(vb.pp("cv2.0"), c2, ch, filters.0),
                    Self::load_cv2(vb.pp("cv2.1"), c2, ch, filters.1),
                    Self::load_cv2(vb.pp("cv2.2"), c2, ch, filters.2),
                ) {
                    (Ok(cv2_0), Ok(cv2_1), Ok(cv2_2)) => Some([cv2_0, cv2_1, cv2_2]),
                    _ => None,
                }
            });

        // Calculate no based on available components
        let has_cv3 = cv3.is_some() || cv3_dw.is_some();
        let no = match (&cv2, has_cv3) {
            (Some(_), true) => nc + ch * 4,
            (Some(_), false) => ch * 4,
            _ => nc,
        };

        Ok(Self {
            dfl,
            cv2,
            cv3,
            cv3_dw,
            ch,
            no,
            span: tracing::span!(tracing::Level::TRACE, "detection-head"),
        })
    }

    fn try_load_cv3_with_prefix(
        vb: &VarBuilder,
        prefix: &str,
        c1: usize,
        nc: usize,
        filters: &(usize, usize, usize),
    ) -> Option<
        [(
            super::super::backbone::csp_darknet::ConvBlock,
            super::super::backbone::csp_darknet::ConvBlock,
            Conv2d,
        ); 3],
    > {
        match (
            Self::load_cv3(vb.pp(prefix).pp("cv3").pp("0"), c1, nc, filters.0),
            Self::load_cv3(vb.pp(prefix).pp("cv3").pp("1"), c1, nc, filters.1),
            Self::load_cv3(vb.pp(prefix).pp("cv3").pp("2"), c1, nc, filters.2),
        ) {
            (Ok(cv3_0), Ok(cv3_1), Ok(cv3_2)) => Some([cv3_0, cv3_1, cv3_2]),
            _ => None,
        }
    }

    fn try_load_cv3_dw_with_prefix(
        vb: &VarBuilder,
        prefix: &str,
        c3: usize,
        nc: usize,
        filters: &(usize, usize, usize),
    ) -> Option<[DWSepCv3; 3]> {
        match (
            Self::load_cv3_dw(vb.pp(prefix).pp("cv3").pp("0"), c3, nc, filters.0),
            Self::load_cv3_dw(vb.pp(prefix).pp("cv3").pp("1"), c3, nc, filters.1),
            Self::load_cv3_dw(vb.pp(prefix).pp("cv3").pp("2"), c3, nc, filters.2),
        ) {
            (Ok(a), Ok(b), Ok(c)) => Some([a, b, c]),
            _ => None,
        }
    }

    fn try_load_cv2_with_prefix(
        vb: &VarBuilder,
        prefix: &str,
        c2: usize,
        ch: usize,
        filters: &(usize, usize, usize),
    ) -> Option<
        [(
            super::super::backbone::csp_darknet::ConvBlock,
            super::super::backbone::csp_darknet::ConvBlock,
            Conv2d,
        ); 3],
    > {
        match (
            Self::load_cv2(vb.pp(prefix).pp("cv2").pp("0"), c2, ch, filters.0),
            Self::load_cv2(vb.pp(prefix).pp("cv2").pp("1"), c2, ch, filters.1),
            Self::load_cv2(vb.pp(prefix).pp("cv2").pp("2"), c2, ch, filters.2),
        ) {
            (Ok(cv2_0), Ok(cv2_1), Ok(cv2_2)) => Some([cv2_0, cv2_1, cv2_2]),
            _ => None,
        }
    }

    fn load_cv3(
        vb: VarBuilder,
        c1: usize,
        nc: usize,
        filter: usize,
    ) -> Result<(
        super::super::backbone::csp_darknet::ConvBlock,
        super::super::backbone::csp_darknet::ConvBlock,
        Conv2d,
    )> {
        use super::super::backbone::csp_darknet::ConvBlock;
        let block0 = ConvBlock::load(vb.pp("0"), filter, c1, 3, 1, None)?;
        let block1 = ConvBlock::load(vb.pp("1"), c1, c1, 3, 1, None)?;
        let conv = conv2d(c1, nc, 1, Default::default(), vb.pp("2"))?;
        Ok((block0, block1, conv))
    }

    fn load_cv3_dw(
        vb: VarBuilder,
        c3: usize,
        nc: usize,
        filter: usize,
    ) -> Result<DWSepCv3> {
        use super::super::backbone::csp_darknet::ConvBlock;
        // block0: Sequential(DWConv(filter, filter, 3), Conv(filter, c3, 1))
        let dw0 = ConvBlock::load_with_groups(
            vb.pp("0").pp("0"), filter, filter, 3, 1, None, filter,
        )?;
        let pw0 = ConvBlock::load(vb.pp("0").pp("1"), filter, c3, 1, 1, None)?;
        // block1: Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1))
        let dw1 = ConvBlock::load_with_groups(
            vb.pp("1").pp("0"), c3, c3, 3, 1, None, c3,
        )?;
        let pw1 = ConvBlock::load(vb.pp("1").pp("1"), c3, c3, 1, 1, None)?;
        // final: Conv2d(c3, nc, 1) with bias
        let final_conv = conv2d(c3, nc, 1, Default::default(), vb.pp("2"))?;
        Ok(DWSepCv3 {
            dw0,
            pw0,
            dw1,
            pw1,
            final_conv,
        })
    }

    fn load_cv2(
        vb: VarBuilder,
        c2: usize,
        ch: usize,
        filter: usize,
    ) -> Result<(
        super::super::backbone::csp_darknet::ConvBlock,
        super::super::backbone::csp_darknet::ConvBlock,
        Conv2d,
    )> {
        use super::super::backbone::csp_darknet::ConvBlock;
        let block0 = ConvBlock::load(vb.pp("0"), filter, c2, 3, 1, None)?;
        let block1 = ConvBlock::load(vb.pp("1"), c2, c2, 3, 1, None)?;
        let conv = conv2d(c2, 4 * ch, 1, Default::default(), vb.pp("2"))?;
        Ok((block0, block1, conv))
    }

    pub fn forward(&self, xs0: &Tensor, xs1: &Tensor, xs2: &Tensor) -> Result<DetectionHeadOut> {
        let _enter = self.span.enter();

        match (&self.cv2, &self.cv3, &self.cv3_dw) {
            (Some(cv2), Some(cv3), _) => {
                // Standard head with both cv2 and cv3
                let forward_cv = |xs: &Tensor, i: usize| -> Result<Tensor> {
                    let xs_2 = cv2[i].0.forward(xs)?;
                    let xs_2 = cv2[i].1.forward(&xs_2)?;
                    let xs_2 = cv2[i].2.forward(&xs_2)?;
                    let xs_3 = cv3[i].0.forward(xs)?;
                    let xs_3 = cv3[i].1.forward(&xs_3)?;
                    let xs_3 = cv3[i].2.forward(&xs_3)?;
                    Tensor::cat(&[&xs_2, &xs_3], 1)
                };
                let xs0 = forward_cv(xs0, 0)?;
                let xs1 = forward_cv(xs1, 1)?;
                let xs2 = forward_cv(xs2, 2)?;
                self.process_predictions(&xs0, &xs1, &xs2)
            }
            (Some(cv2), None, Some(cv3_dw)) => {
                // YOLO11-style head with DW-separable cv3
                let forward_cv = |xs: &Tensor, i: usize| -> Result<Tensor> {
                    let xs_2 = cv2[i].0.forward(xs)?;
                    let xs_2 = cv2[i].1.forward(&xs_2)?;
                    let xs_2 = cv2[i].2.forward(&xs_2)?;
                    let xs_3 = cv3_dw[i].pw0.forward(&cv3_dw[i].dw0.forward(xs)?)?;
                    let xs_3 = cv3_dw[i].pw1.forward(&cv3_dw[i].dw1.forward(&xs_3)?)?;
                    let xs_3 = cv3_dw[i].final_conv.forward(&xs_3)?;
                    Tensor::cat(&[&xs_2, &xs_3], 1)
                };
                let xs0 = forward_cv(xs0, 0)?;
                let xs1 = forward_cv(xs1, 1)?;
                let xs2 = forward_cv(xs2, 2)?;
                self.process_predictions(&xs0, &xs1, &xs2)
            }
            (Some(cv2), None, None) => {
                // Head with only cv2 (box predictions)
                let forward_cv = |xs: &Tensor, i: usize| -> Result<Tensor> {
                    let xs_2 = cv2[i].0.forward(xs)?;
                    let xs_2 = cv2[i].1.forward(&xs_2)?;
                    cv2[i].2.forward(&xs_2)
                };
                let xs0 = forward_cv(xs0, 0)?;
                let xs1 = forward_cv(xs1, 1)?;
                let xs2 = forward_cv(xs2, 2)?;
                self.process_predictions(&xs0, &xs1, &xs2)
            }
            _ => {
                // Fallback: create dummy predictions
                let device = xs0.device();
                let (b0, _, h0, w0) = xs0.dims4()?;
                let (_b1, _, h1, w1) = xs1.dims4()?;
                let (_b2, _, h2, w2) = xs2.dims4()?;
                let total = h0 * w0 + h1 * w1 + h2 * w2;
                let pred = Tensor::zeros((b0, self.no, total), DType::F32, device)?;
                let anchors = Tensor::zeros((3, total, 4), DType::F32, device)?;
                let strides = Tensor::zeros((3, total), DType::F32, device)?;
                Ok(DetectionHeadOut {
                    pred,
                    anchors,
                    strides,
                })
            }
        }
    }

    fn process_predictions(
        &self,
        xs0: &Tensor,
        xs1: &Tensor,
        xs2: &Tensor,
    ) -> Result<DetectionHeadOut> {
        let (anchors, strides) = make_anchors(xs0, xs1, xs2, (8, 16, 32), 0.5)?;
        let anchors = anchors.transpose(0, 1)?.unsqueeze(0)?;
        let strides = strides.transpose(0, 1)?;

        let reshape = |xs: &Tensor| {
            let d = xs.dim(0)?;
            let el = xs.elem_count();
            xs.reshape((d, self.no, el / (d * self.no)))
        };
        let ys0 = reshape(xs0)?;
        let ys1 = reshape(xs1)?;
        let ys2 = reshape(xs2)?;

        let x_cat = Tensor::cat(&[ys0, ys1, ys2], 2)?;

        let (box_, cls) = if self.no > self.ch * 4 {
            let box_ = x_cat.i((.., ..self.ch * 4))?;
            let cls = x_cat.i((.., self.ch * 4..))?;
            (box_, Some(cls))
        } else {
            (x_cat, None)
        };

        let dbox = match &self.dfl {
            Some(dfl) => dist2bbox(&dfl.forward(&box_)?, &anchors)?,
            None => {
                if box_.dim(1)? == self.ch * 4 {
                    let (b, _, a) = box_.dims3()?;
                    let box_reshaped = box_.reshape((b, 4, self.ch, a))?.mean(2)?;
                    dist2bbox(&box_reshaped, &anchors)?
                } else {
                    dist2bbox(&box_, &anchors)?
                }
            }
        };

        let dbox = dbox.broadcast_mul(&strides)?;

        let pred = match cls {
            Some(cls) => Tensor::cat(&[dbox, candle_nn::ops::sigmoid(&cls)?], 1)?,
            None => dbox,
        };

        Ok(DetectionHeadOut {
            pred,
            anchors,
            strides,
        })
    }
}

/// Helper functions for anchor generation and bbox transformation
pub fn make_anchors(
    xs0: &Tensor,
    xs1: &Tensor,
    xs2: &Tensor,
    (s0, s1, s2): (usize, usize, usize),
    grid_cell_offset: f64,
) -> Result<(Tensor, Tensor)> {
    let dev = xs0.device();
    let mut anchor_points = vec![];
    let mut stride_tensor = vec![];
    for (xs, stride) in [(xs0, s0), (xs1, s1), (xs2, s2)] {
        let (_, _, h, w) = xs.dims4()?;
        let sx = (Tensor::arange(0, w as u32, dev)?.to_dtype(DType::F32)? + grid_cell_offset)?;
        let sy = (Tensor::arange(0, h as u32, dev)?.to_dtype(DType::F32)? + grid_cell_offset)?;
        let sx = sx
            .reshape((1, sx.elem_count()))?
            .repeat((h, 1))?
            .flatten_all()?;
        let sy = sy
            .reshape((sy.elem_count(), 1))?
            .repeat((1, w))?
            .flatten_all()?;
        anchor_points.push(Tensor::stack(&[&sx, &sy], D::Minus1)?);
        stride_tensor.push((Tensor::ones(h * w, DType::F32, dev)? * stride as f64)?);
    }
    let anchor_points = Tensor::cat(anchor_points.as_slice(), 0)?;
    let stride_tensor = Tensor::cat(stride_tensor.as_slice(), 0)?.unsqueeze(1)?;
    Ok((anchor_points, stride_tensor))
}

pub fn dist2bbox(distance: &Tensor, anchor_points: &Tensor) -> Result<Tensor> {
    let chunks = distance.chunk(2, 1)?;
    let lt = &chunks[0];
    let rb = &chunks[1];
    let x1y1 = anchor_points.sub(lt)?;
    let x2y2 = anchor_points.add(rb)?;
    let c_xy = ((&x1y1 + &x2y2)? * 0.5)?;
    let wh = (&x2y2 - &x1y1)?;
    Tensor::cat(&[c_xy, wh], 1)
}
