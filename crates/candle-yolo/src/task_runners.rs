use candle_core::{Result, Tensor};
use image::DynamicImage;

use crate::reporting;

/// Unified task interface using the factory pattern
pub trait TaskRunner {
    fn report(
        pred: &Tensor,
        img: DynamicImage,
        w: usize,
        h: usize,
        confidence_threshold: f32,
        nms_threshold: f32,
        legend_size: u32,
        image_name: &str,
    ) -> Result<DynamicImage>;
}

/// Detection task implementation
pub struct DetectTask;

impl TaskRunner for DetectTask {
    fn report(
        pred: &Tensor,
        img: DynamicImage,
        w: usize,
        h: usize,
        confidence_threshold: f32,
        nms_threshold: f32,
        legend_size: u32,
        image_name: &str,
    ) -> Result<DynamicImage> {
        reporting::report_detect(
            pred,
            img,
            w,
            h,
            confidence_threshold,
            nms_threshold,
            legend_size,
            image_name,
        )
    }
}

/// Pose estimation task implementation
pub struct PoseTask;

impl TaskRunner for PoseTask {
    fn report(
        pred: &Tensor,
        img: DynamicImage,
        w: usize,
        h: usize,
        confidence_threshold: f32,
        nms_threshold: f32,
        legend_size: u32,
        image_name: &str,
    ) -> Result<DynamicImage> {
        reporting::report_pose(
            pred,
            img,
            w,
            h,
            confidence_threshold,
            nms_threshold,
            legend_size,
            image_name,
        )
    }
}
