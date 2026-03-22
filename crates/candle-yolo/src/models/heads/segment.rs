use candle_core::{IndexOp, Result, Tensor};
use candle_nn::{Module, VarBuilder};
use tracing;

use crate::config::ModelConfig;

/// Segmentation head for YOLO models
/// Predicts mask coefficients that are combined with bounding boxes
#[derive(Debug)]
pub struct SegmentationHead {
    detect: super::detect::DetectionHead,
    mask_proto: MaskProto,
    mask_coeff: MaskCoeff,
    num_masks: usize,
    span: tracing::Span,
}

#[derive(Debug)]
pub struct MaskProto {
    convs: Vec<super::super::backbone::csp_darknet::ConvBlock>,
    span: tracing::Span,
}

#[derive(Debug)]
pub struct MaskCoeff {
    convs: Vec<super::super::backbone::csp_darknet::ConvBlock>,
    span: tracing::Span,
}

impl MaskProto {
    pub fn load(vb: VarBuilder, num_masks: usize) -> Result<Self> {
        let mut convs = Vec::new();

        // Standard mask prototype network: 4 conv blocks
        let c1 = 256;
        let c2 = 256;
        let c3 = 256;
        let c4 = num_masks;

        convs.push(super::super::backbone::csp_darknet::ConvBlock::load(
            vb.pp("0"),
            c1,
            c2,
            3,
            1,
            None,
        )?);
        convs.push(super::super::backbone::csp_darknet::ConvBlock::load(
            vb.pp("1"),
            c2,
            c3,
            3,
            1,
            None,
        )?);
        convs.push(super::super::backbone::csp_darknet::ConvBlock::load(
            vb.pp("2"),
            c3,
            c3,
            3,
            1,
            None,
        )?);
        convs.push(super::super::backbone::csp_darknet::ConvBlock::load(
            vb.pp("3"),
            c3,
            c4,
            1,
            1,
            None,
        )?);

        Ok(Self {
            convs,
            span: tracing::span!(tracing::Level::TRACE, "mask_proto"),
        })
    }

    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let mut x = xs.clone();
        for conv in &self.convs {
            x = conv.forward(&x)?;
        }
        Ok(x)
    }
}

impl MaskCoeff {
    pub fn load(vb: VarBuilder, num_classes: usize, num_masks: usize) -> Result<Self> {
        let mut convs = Vec::new();

        // Mask coefficient prediction: 3 conv blocks
        let c1 = num_classes + 4; // bbox + classes
        let c2 = 256;
        let c3 = 256;
        let c4 = num_masks;

        convs.push(super::super::backbone::csp_darknet::ConvBlock::load(
            vb.pp("0"),
            c1,
            c2,
            3,
            1,
            None,
        )?);
        convs.push(super::super::backbone::csp_darknet::ConvBlock::load(
            vb.pp("1"),
            c2,
            c3,
            3,
            1,
            None,
        )?);
        convs.push(super::super::backbone::csp_darknet::ConvBlock::load(
            vb.pp("2"),
            c3,
            c4,
            1,
            1,
            None,
        )?);

        Ok(Self {
            convs,
            span: tracing::span!(tracing::Level::TRACE, "mask_coeff"),
        })
    }

    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let mut x = xs.clone();
        for conv in &self.convs {
            x = conv.forward(&x)?;
        }
        Ok(x)
    }
}

impl SegmentationHead {
    pub fn load(vb: VarBuilder, config: &ModelConfig) -> Result<Self> {
        let detect = super::detect::DetectionHead::load(vb.clone(), config)?;
        let num_masks = 32; // Standard number of mask prototypes
        let mask_proto = MaskProto::load(vb.pp("proto"), num_masks)?;
        let mask_coeff = MaskCoeff::load(vb.pp("coeff"), config.num_classes, num_masks)?;

        Ok(Self {
            detect,
            mask_proto,
            mask_coeff,
            num_masks,
            span: tracing::span!(tracing::Level::TRACE, "segmentation_head"),
        })
    }

    pub fn forward(&self, xs0: &Tensor, xs1: &Tensor, xs2: &Tensor) -> Result<SegmentationHeadOut> {
        let _enter = self.span.enter();

        // Get detection results
        let detect_out = self.detect.forward(xs0, xs1, xs2)?;

        // Generate mask prototypes from the largest feature map (xs2)
        let proto = self.mask_proto.forward(xs2)?;

        // Generate mask coefficients from detection features
        let coeff0 = self.mask_coeff.forward(xs0)?;
        let coeff1 = self.mask_coeff.forward(xs1)?;
        let coeff2 = self.mask_coeff.forward(xs2)?;

        // Concatenate coefficients from all scales
        let coeffs = Tensor::cat(&[coeff0, coeff1, coeff2], 2)?;

        Ok(SegmentationHeadOut {
            detect: detect_out,
            proto,
            coeffs,
            num_masks: self.num_masks,
        })
    }
}

/// Segmentation head output containing detection results, prototypes, and coefficients
#[derive(Debug)]
pub struct SegmentationHeadOut {
    pub detect: super::detect::DetectionHeadOut,
    pub proto: Tensor,  // Mask prototypes [B, num_masks, H, W]
    pub coeffs: Tensor, // Mask coefficients [B, num_masks, num_anchors]
    pub num_masks: usize,
}

/// Post-processing for segmentation masks
pub struct SegmentationPostProcess {
    conf_threshold: f32,
    mask_threshold: f32,
    nms_threshold: f32,
}

impl SegmentationPostProcess {
    pub fn new(conf_threshold: f32, mask_threshold: f32, nms_threshold: f32) -> Self {
        Self {
            conf_threshold,
            mask_threshold,
            nms_threshold,
        }
    }

    /// Process segmentation predictions into final masks
    pub fn process_masks(
        &self,
        proto: &Tensor,
        coeffs: &Tensor,
        boxes: &Tensor,
        scores: &Tensor,
    ) -> Result<Vec<SegmentationResult>> {
        let proto = proto.to_device(&candle_core::Device::Cpu)?;
        let coeffs = coeffs.to_device(&candle_core::Device::Cpu)?;
        let boxes = boxes.to_device(&candle_core::Device::Cpu)?;
        let scores = scores.to_device(&candle_core::Device::Cpu)?;

        let mut results = Vec::new();

        // For each detection, combine coefficients with prototypes
        let (batch_size, num_masks, num_anchors) = coeffs.dims3()?;
        let (_, _num_masks_proto, h, w) = proto.dims4()?;

        for batch_idx in 0..batch_size {
            let batch_coeffs = coeffs.i(batch_idx)?;
            let batch_proto = proto.i(batch_idx)?;

            // Process each anchor
            for anchor_idx in 0..num_anchors {
                let coeff = batch_coeffs.i((.., anchor_idx))?;
                let confidence = scores.i(anchor_idx)?.to_scalar::<f32>()?;

                if confidence < self.conf_threshold {
                    continue;
                }

                // Generate mask: proto * coeff
                let mut mask = Tensor::zeros((h, w), proto.dtype(), proto.device())?;
                for mask_idx in 0..num_masks {
                    let proto_slice = batch_proto.i(mask_idx)?;
                    let coeff_val = coeff.i(mask_idx)?.to_scalar::<f32>()?;
                    let coeff_tensor =
                        Tensor::from_vec(vec![coeff_val], (1,), proto_slice.device())?;
                    let weighted_proto = proto_slice.mul(&coeff_tensor)?;
                    mask = mask.add(&weighted_proto)?;
                }

                // Apply sigmoid and threshold
                let mask = candle_nn::ops::sigmoid(&mask)?;
                let mask = mask.ge(self.mask_threshold)?;

                let bbox = boxes.i(anchor_idx)?;
                let bbox_vals = bbox.to_vec1::<f32>()?;

                results.push(SegmentationResult {
                    bbox: [bbox_vals[0], bbox_vals[1], bbox_vals[2], bbox_vals[3]],
                    confidence,
                    mask,
                });
            }
        }

        // Apply NMS on masks (simplified - in practice you'd want proper mask NMS)
        self.apply_mask_nms(&mut results);

        Ok(results)
    }

    fn apply_mask_nms(&self, results: &mut Vec<SegmentationResult>) {
        // Sort by confidence
        results.sort_by(|a, b| b.confidence.partial_cmp(&a.confidence).unwrap());

        let mut keep = Vec::new();

        for (i, result) in results.iter().enumerate() {
            let mut should_keep = true;

            for &j in &keep {
                let other: &SegmentationResult = &results[j];

                // Calculate IoU between bounding boxes
                let iou = self.calculate_bbox_iou(&result.bbox, &other.bbox);
                if iou > self.nms_threshold {
                    should_keep = false;
                    break;
                }
            }

            if should_keep {
                keep.push(i);
            }
        }

        // Keep only the selected results
        let mut filtered = Vec::new();
        for &idx in &keep {
            filtered.push(results[idx].clone());
        }
        *results = filtered;
    }

    fn calculate_bbox_iou(&self, bbox1: &[f32; 4], bbox2: &[f32; 4]) -> f32 {
        let x1 = bbox1[0].max(bbox2[0]);
        let y1 = bbox1[1].max(bbox2[1]);
        let x2 = bbox1[2].min(bbox2[2]);
        let y2 = bbox1[3].min(bbox2[3]);

        let intersection = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
        let area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1]);
        let area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1]);
        let union = area1 + area2 - intersection;

        if union > 0.0 {
            intersection / union
        } else {
            0.0
        }
    }
}

/// Final segmentation result
#[derive(Debug, Clone)]
pub struct SegmentationResult {
    pub bbox: [f32; 4], // [x1, y1, x2, y2]
    pub confidence: f32,
    pub mask: Tensor, // Binary mask tensor
}
