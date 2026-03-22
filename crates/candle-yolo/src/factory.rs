use candle_core::Result;
use candle_nn::{Module, VarBuilder};

use crate::{
    config::{ModelConfig, ModelFamily, Task},
    models::heads::unified::UnifiedHeadOut,
};

/// Unified model instance enum
pub enum ModelInstance {
    YOLOv8Detect(super::tasks::yolo8::YOLOv8Detect),
    YOLOv8Pose(super::tasks::yolo8::YOLOv8Pose),
    YOLOv8Segment(super::tasks::yolo8::YOLOv8Segment),
    YOLOv11Detect(super::tasks::yolo11::YOLOv11Detect),
    YOLOv11Pose(super::tasks::yolo11::YOLOv11Pose),
    YOLOv11Segment(super::tasks::yolo11::YOLOv11Segment),
}

impl ModelInstance {
    /// Forward pass through the model
    pub fn forward(&self, xs: &candle_core::Tensor) -> Result<candle_core::Tensor> {
        match self {
            ModelInstance::YOLOv8Detect(model) => model.forward(xs),
            ModelInstance::YOLOv8Pose(model) => model.forward(xs),
            ModelInstance::YOLOv8Segment(model) => model.forward(xs),
            ModelInstance::YOLOv11Detect(model) => model.forward(xs),
            ModelInstance::YOLOv11Pose(model) => model.forward(xs),
            ModelInstance::YOLOv11Segment(model) => model.forward(xs),
        }
    }

    /// Forward pass that preserves task-specific outputs
    pub fn forward_unified(&self, xs: &candle_core::Tensor) -> Result<UnifiedHeadOut> {
        match self {
            ModelInstance::YOLOv8Detect(model) => model.forward_unified(xs),
            ModelInstance::YOLOv8Pose(model) => model.forward_unified(xs),
            ModelInstance::YOLOv8Segment(model) => model.forward_unified(xs),
            ModelInstance::YOLOv11Detect(model) => model.forward_unified(xs),
            ModelInstance::YOLOv11Pose(model) => model.forward_unified(xs),
            ModelInstance::YOLOv11Segment(model) => model.forward_unified(xs),
        }
    }
}

/// Model factory for creating YOLO models
pub struct ModelFactory;

impl ModelFactory {
    /// Create a model instance from configuration
    pub fn create(config: ModelConfig, vb: VarBuilder) -> anyhow::Result<ModelInstance> {
        Self::create_with_naming(config, vb, false) // Default to PyTorch naming
    }

    /// Create a model instance from configuration with naming convention
    pub fn create_with_naming(
        config: ModelConfig,
        vb: VarBuilder,
        use_onnx_naming: bool,
    ) -> anyhow::Result<ModelInstance> {
        match (config.family, config.task) {
            (ModelFamily::YOLOv8, Task::Detect) => {
                let model = super::tasks::yolo8::YOLOv8Detect::load_with_naming(
                    vb,
                    config,
                    use_onnx_naming,
                )?;
                Ok(ModelInstance::YOLOv8Detect(model))
            }
            (ModelFamily::YOLOv8, Task::Pose) => {
                let model =
                    super::tasks::yolo8::YOLOv8Pose::load_with_naming(vb, config, use_onnx_naming)?;
                Ok(ModelInstance::YOLOv8Pose(model))
            }
            (ModelFamily::YOLOv8, Task::Segment) => {
                let model = super::tasks::yolo8::YOLOv8Segment::load_with_naming(
                    vb,
                    config,
                    use_onnx_naming,
                )?;
                Ok(ModelInstance::YOLOv8Segment(model))
            }
            (ModelFamily::YOLOv11, Task::Detect) => {
                let model = super::tasks::yolo11::YOLOv11Detect::load_with_naming(
                    vb,
                    config,
                    use_onnx_naming,
                )?;
                Ok(ModelInstance::YOLOv11Detect(model))
            }
            (ModelFamily::YOLOv11, Task::Pose) => {
                let model = super::tasks::yolo11::YOLOv11Pose::load_with_naming(
                    vb,
                    config,
                    use_onnx_naming,
                )?;
                Ok(ModelInstance::YOLOv11Pose(model))
            }
            (ModelFamily::YOLOv11, Task::Segment) => {
                let model = super::tasks::yolo11::YOLOv11Segment::load_with_naming(
                    vb,
                    config,
                    use_onnx_naming,
                )?;
                Ok(ModelInstance::YOLOv11Segment(model))
            }
        }
    }

    /// Auto-detect model configuration and create instance
    pub fn create_auto(path: &std::path::Path, vb: VarBuilder) -> anyhow::Result<ModelInstance> {
        let config = ModelConfig::from_safetensors(path)?;
        Self::create(config, vb)
    }

    /// Create model with explicit parameters
    pub fn create_with_params(
        family: ModelFamily,
        task: Task,
        size: crate::config::ModelSize,
        num_classes: usize,
        vb: VarBuilder,
    ) -> anyhow::Result<ModelInstance> {
        Self::create_with_naming_params(family, task, size, num_classes, vb, false)
        // Default to PyTorch naming
    }

    /// Create model with explicit parameters and naming convention
    pub fn create_with_naming_params(
        family: ModelFamily,
        task: Task,
        size: crate::config::ModelSize,
        num_classes: usize,
        vb: VarBuilder,
        use_onnx_naming: bool,
    ) -> anyhow::Result<ModelInstance> {
        let config = ModelConfig::new(family, task, size, num_classes);
        Self::create_with_naming(config, vb, use_onnx_naming)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ModelFamily, ModelSize, Task};

    #[test]
    fn test_model_factory_config() {
        let config = ModelConfig::new(ModelFamily::YOLOv8, Task::Detect, ModelSize::S, 80);
        assert_eq!(config.family, ModelFamily::YOLOv8);
        assert_eq!(config.task, Task::Detect);
        assert_eq!(config.size, ModelSize::S);
        assert_eq!(config.num_classes, 80);
    }

    #[test]
    fn test_model_factory_pose_config() {
        let config = ModelConfig::new(ModelFamily::YOLOv8, Task::Pose, ModelSize::S, 1);
        assert_eq!(config.task, Task::Pose);
        assert_eq!(config.num_keypoints, Some(17));
    }

    #[test]
    fn test_channel_config_yolov11() {
        let config = ModelConfig::new(ModelFamily::YOLOv11, Task::Detect, ModelSize::S, 80);
        assert_eq!(config.family, ModelFamily::YOLOv11);
        // YOLOv11 S uses (0.50, 0.50, 2.0) matching actual YOLO11 yaml
        assert_eq!(config.channels.depth, 0.50);
        assert_eq!(config.channels.width, 0.50);
        assert_eq!(config.channels.filters, (128, 256, 512));
    }
}
