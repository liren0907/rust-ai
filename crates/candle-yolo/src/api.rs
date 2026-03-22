use candle_core::Tensor;
use image::DynamicImage;
use std::path::Path;

use crate::{
    config::{ModelConfig, ModelFamily, ModelSize, Task},
    factory::{ModelFactory, ModelInstance},
    models::heads::unified::{
        DetectPostProcess, PosePostProcess, SegmentPostProcess, TaskPostProcess,
    },
};

/// Unified YOLO API - Single entry point for all YOLO operations
pub struct YOLO {
    model: ModelInstance,
    config: ModelConfig,
    post_processor: Box<dyn TaskPostProcess>,
}

impl YOLO {
    /// Load YOLO model from file with auto-detection
    pub fn load<P: AsRef<Path>>(model_path: P) -> anyhow::Result<Self> {
        Self::load_with_config(model_path, None, None, None)
    }

    /// Load YOLO model with explicit configuration
    pub fn load_with_config<P: AsRef<Path>>(
        model_path: P,
        family: Option<ModelFamily>,
        task: Option<Task>,
        size: Option<ModelSize>,
    ) -> anyhow::Result<Self> {
        let model_path = model_path.as_ref();

        // Try auto-detection first
        let mut config = ModelConfig::from_safetensors(model_path)?;

        // Override with explicit parameters if provided
        if let Some(family) = family {
            config.family = family;
        }
        if let Some(task) = task {
            config.task = task;
        }
        if let Some(size) = size {
            config.size = size;
        }

        // Create appropriate number of classes based on task
        config.num_classes = match config.task {
            Task::Detect | Task::Segment => 80, // COCO classes
            Task::Pose => 1,                    // Single class for pose
        };

        let model = ModelFactory::create(config.clone(), unsafe {
            candle_nn::VarBuilder::from_mmaped_safetensors(
                &[model_path],
                candle_core::DType::F32,
                &candle_core::Device::Cpu,
            )?
        })?;

        let post_processor: Box<dyn TaskPostProcess> = match config.task {
            Task::Detect => Box::new(DetectPostProcess::new(0.25, 0.45)),
            Task::Pose => Box::new(PosePostProcess::new(0.25, 0.45)),
            Task::Segment => Box::new(SegmentPostProcess::new(0.25, 0.8, 0.45)),
        };

        Ok(Self {
            model,
            config,
            post_processor,
        })
    }

    /// Load YOLOv8 detection model
    pub fn load_yolov8_detect<P: AsRef<Path>>(
        model_path: P,
        size: ModelSize,
    ) -> anyhow::Result<Self> {
        Self::load_with_config(
            model_path,
            Some(ModelFamily::YOLOv8),
            Some(Task::Detect),
            Some(size),
        )
    }

    /// Load YOLOv8 pose estimation model
    pub fn load_yolov8_pose<P: AsRef<Path>>(
        model_path: P,
        size: ModelSize,
    ) -> anyhow::Result<Self> {
        Self::load_with_config(
            model_path,
            Some(ModelFamily::YOLOv8),
            Some(Task::Pose),
            Some(size),
        )
    }

    /// Load YOLOv8 segmentation model
    pub fn load_yolov8_segment<P: AsRef<Path>>(
        model_path: P,
        size: ModelSize,
    ) -> anyhow::Result<Self> {
        Self::load_with_config(
            model_path,
            Some(ModelFamily::YOLOv8),
            Some(Task::Segment),
            Some(size),
        )
    }

    /// Load YOLOv11 detection model
    pub fn load_yolov11_detect<P: AsRef<Path>>(
        model_path: P,
        size: ModelSize,
    ) -> anyhow::Result<Self> {
        Self::load_with_config(
            model_path,
            Some(ModelFamily::YOLOv11),
            Some(Task::Detect),
            Some(size),
        )
    }

    /// Load YOLOv11 pose estimation model
    pub fn load_yolov11_pose<P: AsRef<Path>>(
        model_path: P,
        size: ModelSize,
    ) -> anyhow::Result<Self> {
        Self::load_with_config(
            model_path,
            Some(ModelFamily::YOLOv11),
            Some(Task::Pose),
            Some(size),
        )
    }

    /// Load YOLOv11 segmentation model
    pub fn load_yolov11_segment<P: AsRef<Path>>(
        model_path: P,
        size: ModelSize,
    ) -> anyhow::Result<Self> {
        Self::load_with_config(
            model_path,
            Some(ModelFamily::YOLOv11),
            Some(Task::Segment),
            Some(size),
        )
    }

    /// Run inference on an image
    pub fn predict(
        &self,
        image: &DynamicImage,
    ) -> anyhow::Result<super::models::heads::unified::TaskResult> {
        // Preprocess image
        let (tensor, width, height) = self.preprocess_image(image)?;

        // Run model and post-process results
        let output = self.model.forward_unified(&tensor)?;
        Ok(self.post_processor.process(&output, width, height)?)
    }

    /// Set confidence threshold
    pub fn with_confidence_threshold(mut self, threshold: f32) -> Self {
        // Update post processor with new threshold
        self.post_processor = match self.config.task {
            Task::Detect => Box::new(DetectPostProcess::new(threshold, 0.45)),
            Task::Pose => Box::new(PosePostProcess::new(threshold, 0.45)),
            Task::Segment => Box::new(SegmentPostProcess::new(threshold, 0.8, 0.45)),
        };
        self
    }

    /// Set NMS threshold
    pub fn with_nms_threshold(mut self, threshold: f32) -> Self {
        // Update post processor with new NMS threshold
        self.post_processor = match self.config.task {
            Task::Detect => Box::new(DetectPostProcess::new(0.25, threshold)),
            Task::Pose => Box::new(PosePostProcess::new(0.25, threshold)),
            Task::Segment => Box::new(SegmentPostProcess::new(0.25, 0.8, threshold)),
        };
        self
    }

    /// Get model configuration
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Get model task type
    pub fn task(&self) -> Task {
        self.config.task
    }

    /// Get model family
    pub fn family(&self) -> ModelFamily {
        self.config.family
    }

    /// Get model size
    pub fn size(&self) -> ModelSize {
        self.config.size
    }

    // Private helper methods
    fn preprocess_image(
        &self,
        image: &DynamicImage,
    ) -> anyhow::Result<(candle_core::Tensor, usize, usize)> {
        let (initial_h, initial_w) = (image.height() as usize, image.width() as usize);
        let (target_w, target_h) = if initial_w < initial_h {
            let scaled_w = usize::max(32, (initial_w * 640 / initial_h / 32) * 32);
            (scaled_w, 640)
        } else {
            let scaled_h = usize::max(32, (initial_h * 640 / initial_w / 32) * 32);
            (640, scaled_h)
        };

        let img = image.resize_exact(
            target_w as u32,
            target_h as u32,
            image::imageops::FilterType::CatmullRom,
        );
        let data = img.to_rgb8().into_raw();
        let tensor = (Tensor::from_vec(data, (target_h, target_w, 3), &candle_core::Device::Cpu)?
            .permute((2, 0, 1))?
            .unsqueeze(0)?
            .to_dtype(candle_core::DType::F32)?
            * (1. / 255.))?; // The multiplication returns a Result

        Ok((tensor, target_w, target_h))
    }
}

/// Convenience functions for common use cases
pub mod convenience {
    use super::*;
    use std::path::Path;

    /// Detect objects in an image using YOLOv8
    pub fn detect<P: AsRef<Path>>(
        model_path: P,
        image: &DynamicImage,
    ) -> anyhow::Result<Vec<super::super::models::heads::unified::Detection>> {
        let model = YOLO::load_yolov8_detect(model_path, ModelSize::M)?;
        match model.predict(image)? {
            super::super::models::heads::unified::TaskResult::Detect(detections) => Ok(detections),
            _ => Err(anyhow::anyhow!("Expected detection results")),
        }
    }

    /// Estimate poses in an image using YOLOv8
    pub fn pose<P: AsRef<Path>>(
        model_path: P,
        image: &DynamicImage,
    ) -> anyhow::Result<Vec<super::super::models::heads::unified::Pose>> {
        let model = YOLO::load_yolov8_pose(model_path, ModelSize::M)?;
        match model.predict(image)? {
            super::super::models::heads::unified::TaskResult::Pose(poses) => Ok(poses),
            _ => Err(anyhow::anyhow!("Expected pose results")),
        }
    }

    /// Segment objects in an image using YOLOv8
    pub fn segment<P: AsRef<Path>>(
        model_path: P,
        image: &DynamicImage,
    ) -> anyhow::Result<Vec<super::super::models::heads::segment::SegmentationResult>> {
        let model = YOLO::load_yolov8_segment(model_path, ModelSize::M)?;
        match model.predict(image)? {
            super::super::models::heads::unified::TaskResult::Segment(masks) => Ok(masks),
            _ => Err(anyhow::anyhow!("Expected segmentation results")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_yolo_config() {
        let config = ModelConfig::new(ModelFamily::YOLOv8, Task::Detect, ModelSize::M, 80);
        assert_eq!(config.family, ModelFamily::YOLOv8);
        assert_eq!(config.task, Task::Detect);
        assert_eq!(config.size, ModelSize::M);
    }

    #[test]
    fn test_api_creation() {
        // This would require actual model files to test fully
        // For now just test that the API compiles
        assert!(true);
    }
}
