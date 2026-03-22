use candle_core::{IndexOp, Result};
use candle_nn::VarBuilder;

use super::{detect::DetectionHead, pose::PoseHead, segment::SegmentationHead};
use crate::config::{ModelConfig, Task};

/// Unified head interface for all YOLO tasks
#[derive(Debug)]
pub enum UnifiedHead {
    Detect(DetectionHead),
    Pose(PoseHead),
    Segment(SegmentationHead),
}

impl UnifiedHead {
    /// Create a head based on the task type
    pub fn load(vb: VarBuilder, config: &ModelConfig) -> Result<Self> {
        match config.task {
            Task::Detect => {
                let head = DetectionHead::load(vb, config)?;
                Ok(Self::Detect(head))
            }
            Task::Pose => {
                let head = PoseHead::load(vb, config)?;
                Ok(Self::Pose(head))
            }
            Task::Segment => {
                let head = SegmentationHead::load(vb, config)?;
                Ok(Self::Segment(head))
            }
        }
    }

    /// Forward pass through the appropriate head
    pub fn forward(
        &self,
        xs0: &candle_core::Tensor,
        xs1: &candle_core::Tensor,
        xs2: &candle_core::Tensor,
    ) -> Result<UnifiedHeadOut> {
        match self {
            Self::Detect(head) => {
                let out = head.forward(xs0, xs1, xs2)?;
                Ok(UnifiedHeadOut::Detect(out))
            }
            Self::Pose(head) => {
                let pred = head.forward(xs0, xs1, xs2)?;
                Ok(UnifiedHeadOut::Pose(pred))
            }
            Self::Segment(head) => {
                let out = head.forward(xs0, xs1, xs2)?;
                Ok(UnifiedHeadOut::Segment(out))
            }
        }
    }
}

/// Unified head output for all task types
#[derive(Debug)]
pub enum UnifiedHeadOut {
    Detect(super::detect::DetectionHeadOut),
    Pose(candle_core::Tensor), // Pose predictions
    Segment(super::segment::SegmentationHeadOut),
}

impl UnifiedHeadOut {
    /// Get the underlying prediction tensor (for compatibility)
    pub fn pred(&self) -> &candle_core::Tensor {
        match self {
            Self::Detect(out) => &out.pred,
            Self::Pose(pred) => pred,
            Self::Segment(out) => &out.detect.pred,
        }
    }

    /// Get the task type
    pub fn task(&self) -> Task {
        match self {
            Self::Detect(_) => Task::Detect,
            Self::Pose(_) => Task::Pose,
            Self::Segment(_) => Task::Segment,
        }
    }
}

/// Task-specific post-processing interface
pub trait TaskPostProcess {
    fn process(
        &self,
        output: &UnifiedHeadOut,
        img_width: usize,
        img_height: usize,
    ) -> Result<TaskResult>;
}

/// Detection post-processing
pub struct DetectPostProcess {
    conf_threshold: f32,
    nms_threshold: f32,
}

impl DetectPostProcess {
    pub fn new(conf_threshold: f32, nms_threshold: f32) -> Self {
        Self {
            conf_threshold,
            nms_threshold,
        }
    }

    fn apply_nms(&self, detections: &mut Vec<Detection>) {
        detections.sort_by(|a, b| b.confidence.partial_cmp(&a.confidence).unwrap());

        let mut keep = Vec::new();

        for (i, det) in detections.iter().enumerate() {
            let mut should_keep = true;

            for &j in &keep {
                let other: &Detection = &detections[j];
                let iou = self.calculate_iou(&det.bbox, &other.bbox);
                if iou > self.nms_threshold {
                    should_keep = false;
                    break;
                }
            }

            if should_keep {
                keep.push(i);
            }
        }

        let mut filtered = Vec::new();
        for &idx in &keep {
            filtered.push(detections[idx].clone());
        }
        *detections = filtered;
    }

    fn calculate_iou(&self, bbox1: &[f32; 4], bbox2: &[f32; 4]) -> f32 {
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

impl TaskPostProcess for DetectPostProcess {
    fn process(
        &self,
        output: &UnifiedHeadOut,
        _img_width: usize,
        _img_height: usize,
    ) -> Result<TaskResult> {
        match output {
            UnifiedHeadOut::Detect(detect_out) => {
                // Use existing detection processing logic
                let pred = detect_out.pred.to_device(&candle_core::Device::Cpu)?;
                let (pred_size, npreds) = pred.dims2()?;
                let nclasses = pred_size - 4;

                let mut results = Vec::new();

                // Extract detections
                for index in 0..npreds {
                    let pred_vec = pred.i((.., index))?.to_vec1::<f32>()?;
                    let confidence = pred_vec[4..]
                        .iter()
                        .cloned()
                        .fold(f32::NEG_INFINITY, f32::max);

                    if confidence > self.conf_threshold {
                        let mut class_index = 0;
                        for i in 0..nclasses {
                            if pred_vec[4 + i] > pred_vec[4 + class_index] {
                                class_index = i;
                            }
                        }

                        let bbox = [
                            pred_vec[0] - pred_vec[2] / 2.0, // x1
                            pred_vec[1] - pred_vec[3] / 2.0, // y1
                            pred_vec[0] + pred_vec[2] / 2.0, // x2
                            pred_vec[1] + pred_vec[3] / 2.0, // y2
                        ];

                        results.push(Detection {
                            bbox,
                            confidence,
                            class_id: class_index,
                            class_name: format!("class_{}", class_index), // Would map to actual names
                        });
                    }
                }

                // Apply NMS
                self.apply_nms(&mut results);

                Ok(TaskResult::Detect(results))
            }
            _ => Err(candle_core::Error::msg("Expected detection output")),
        }
    }
}

/// Pose post-processing
pub struct PosePostProcess {
    conf_threshold: f32,
    _nms_threshold: f32,
}

impl PosePostProcess {
    pub fn new(conf_threshold: f32, nms_threshold: f32) -> Self {
        Self {
            conf_threshold,
            _nms_threshold: nms_threshold,
        }
    }
}

impl TaskPostProcess for PosePostProcess {
    fn process(
        &self,
        output: &UnifiedHeadOut,
        _img_width: usize,
        _img_height: usize,
    ) -> Result<TaskResult> {
        match output {
            UnifiedHeadOut::Pose(pred) => {
                let pred = pred.to_device(&candle_core::Device::Cpu)?;
                let (pred_size, npreds) = pred.dims2()?;

                if pred_size != 17 * 3 + 4 + 1 {
                    return Err(candle_core::Error::msg("Unexpected pose prediction size"));
                }

                let mut results = Vec::new();

                for index in 0..npreds {
                    let pred_vec = pred.i((.., index))?.to_vec1::<f32>()?;
                    let confidence = pred_vec[4];

                    if confidence > self.conf_threshold {
                        let mut keypoints = Vec::new();
                        for i in 0..17 {
                            let x = pred_vec[3 * i + 5];
                            let y = pred_vec[3 * i + 6];
                            let mask = pred_vec[3 * i + 7];
                            keypoints.push(Keypoint {
                                x,
                                y,
                                confidence: mask,
                            });
                        }

                        let bbox = [
                            pred_vec[0] - pred_vec[2] / 2.0,
                            pred_vec[1] - pred_vec[3] / 2.0,
                            pred_vec[0] + pred_vec[2] / 2.0,
                            pred_vec[1] + pred_vec[3] / 2.0,
                        ];

                        results.push(Pose {
                            bbox,
                            confidence,
                            keypoints,
                        });
                    }
                }

                Ok(TaskResult::Pose(results))
            }
            _ => Err(candle_core::Error::msg("Expected pose output")),
        }
    }
}

/// Segmentation post-processing
pub struct SegmentPostProcess {
    conf_threshold: f32,
    mask_threshold: f32,
    nms_threshold: f32,
}

impl SegmentPostProcess {
    pub fn new(conf_threshold: f32, mask_threshold: f32, nms_threshold: f32) -> Self {
        Self {
            conf_threshold,
            mask_threshold,
            nms_threshold,
        }
    }
}

impl TaskPostProcess for SegmentPostProcess {
    fn process(
        &self,
        output: &UnifiedHeadOut,
        _img_width: usize,
        _img_height: usize,
    ) -> Result<TaskResult> {
        match output {
            UnifiedHeadOut::Segment(seg_out) => {
                let post_process = super::segment::SegmentationPostProcess::new(
                    self.conf_threshold,
                    self.mask_threshold,
                    self.nms_threshold,
                );

                let results = post_process.process_masks(
                    &seg_out.proto,
                    &seg_out.coeffs,
                    &seg_out.detect.pred.i((.., ..4))?, // bbox part
                    &seg_out.detect.pred.i((.., 4..))?, // confidence/class part
                )?;

                Ok(TaskResult::Segment(results))
            }
            _ => Err(candle_core::Error::msg("Expected segmentation output")),
        }
    }
}

/// Unified result types
#[derive(Debug)]
pub enum TaskResult {
    Detect(Vec<Detection>),
    Pose(Vec<Pose>),
    Segment(Vec<super::segment::SegmentationResult>),
}

#[derive(Debug, Clone)]
pub struct Detection {
    pub bbox: [f32; 4], // [x1, y1, x2, y2]
    pub confidence: f32,
    pub class_id: usize,
    pub class_name: String,
}

#[derive(Debug, Clone)]
pub struct Pose {
    pub bbox: [f32; 4], // [x1, y1, x2, y2]
    pub confidence: f32,
    pub keypoints: Vec<Keypoint>,
}

#[derive(Debug, Clone)]
pub struct Keypoint {
    pub x: f32,
    pub y: f32,
    pub confidence: f32,
}
