use std::path::Path;

/// Model family (YOLOv8, YOLOv11)
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ModelFamily {
    YOLOv8,
    YOLOv11,
}

/// Task type (Detect, Segment, Pose)
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Task {
    Detect,
    Segment,
    Pose,
}

/// Model size variant (N, S, M, L, X)
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ModelSize {
    N,
    S,
    M,
    L,
    X,
}

/// Channel configuration for different model sizes
#[derive(Debug, Clone)]
pub struct ChannelConfig {
    pub depth: f64,
    pub width: f64,
    pub ratio: f64,
    pub filters: (usize, usize, usize), // (f1, f2, f3)
}

impl ChannelConfig {
    pub fn new(family: ModelFamily, size: ModelSize) -> Self {
        let (depth, width, ratio) = match (family, size) {
            // YOLOv8 configurations
            (ModelFamily::YOLOv8, ModelSize::N) => (0.33, 0.25, 2.0),
            (ModelFamily::YOLOv8, ModelSize::S) => (0.33, 0.50, 2.0),
            (ModelFamily::YOLOv8, ModelSize::M) => (0.67, 0.75, 1.5),
            (ModelFamily::YOLOv8, ModelSize::L) => (1.00, 1.00, 1.0),
            (ModelFamily::YOLOv8, ModelSize::X) => (1.00, 1.25, 1.0),
            // YOLOv11 configurations - corrected based on actual model dimensions
            (ModelFamily::YOLOv11, ModelSize::N) => (0.50, 0.25, 2.0),
            (ModelFamily::YOLOv11, ModelSize::S) => (0.50, 0.50, 2.0),
            (ModelFamily::YOLOv11, ModelSize::M) => (1.0, 1.25, 1.5),
            (ModelFamily::YOLOv11, ModelSize::L) => (1.0, 1.50, 1.0),
            (ModelFamily::YOLOv11, ModelSize::X) => (1.0, 1.75, 1.0),
        };

        let f1 = (256. * width) as usize;
        let f2 = (512. * width) as usize;
        let f3 = (512. * width * ratio) as usize;

        Self {
            depth,
            width,
            ratio,
            filters: (f1, f2, f3),
        }
    }
}

/// Main model configuration
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub family: ModelFamily,
    pub task: Task,
    pub size: ModelSize,
    pub channels: ChannelConfig,
    pub num_classes: usize,
    pub num_keypoints: Option<usize>, // For pose estimation
}

impl ModelConfig {
    /// Create configuration from model family, task, and size
    pub fn new(family: ModelFamily, task: Task, size: ModelSize, num_classes: usize) -> Self {
        let channels = ChannelConfig::new(family, size);
        let num_keypoints = if task == Task::Pose { Some(17) } else { None };

        Self {
            family,
            task,
            size,
            channels,
            num_classes,
            num_keypoints,
        }
    }

    /// Auto-detect model configuration from safetensors metadata
    pub fn from_safetensors(path: &Path) -> anyhow::Result<Self> {
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();

        let family = infer_family(&file_name).unwrap_or(ModelFamily::YOLOv8);
        let task = infer_task(&file_name);
        let size = infer_size(&file_name, family).unwrap_or(ModelSize::S);
        let num_classes = match task {
            Task::Detect | Task::Segment => 80,
            Task::Pose => 1,
        };

        Ok(Self::new(family, task, size, num_classes))
    }

    /// Get layer counts for backbone based on model size
    pub fn get_backbone_layers(&self) -> Vec<usize> {
        // Hardcoded values matching the original YOLOv8 models
        match (self.family, self.size) {
            // YOLOv8 configurations (exact values from original models)
            (ModelFamily::YOLOv8, ModelSize::N) => vec![1, 2, 2, 1],
            (ModelFamily::YOLOv8, ModelSize::S) => vec![1, 2, 2, 1],
            (ModelFamily::YOLOv8, ModelSize::M) => vec![2, 4, 4, 2], // b2.0=2, b2.2=4, b3.1=4, b4.1=2
            (ModelFamily::YOLOv8, ModelSize::L) => vec![3, 6, 2, 1],
            (ModelFamily::YOLOv8, ModelSize::X) => vec![4, 8, 2, 1],

            // YOLOv11 configurations (different layer counts)
            (ModelFamily::YOLOv11, ModelSize::N) => vec![1, 1, 1, 1],
            (ModelFamily::YOLOv11, ModelSize::S) => vec![1, 1, 1, 1],
            (ModelFamily::YOLOv11, ModelSize::M) => vec![1, 1, 1, 1],
            (ModelFamily::YOLOv11, ModelSize::L) => vec![2, 2, 2, 2],
            (ModelFamily::YOLOv11, ModelSize::X) => vec![2, 2, 2, 2],
        }
    }

    /// Get neck configuration
    pub fn get_neck_config(&self) -> (usize, usize, usize) {
        // Returns (n1_depth, n2_depth, n6_depth) for neck layers
        // Original YOLOv8 used (3 * depth).round() for all neck layers
        let depth = self.channels.depth;
        let n = (3. * depth).round() as usize;
        (n, n, n)
    }
}

fn infer_family(name: &str) -> Option<ModelFamily> {
    if name.contains("yolov11") || name.contains("yolo11") {
        Some(ModelFamily::YOLOv11)
    } else if name.contains("yolov8") || name.contains("yolo8") {
        Some(ModelFamily::YOLOv8)
    } else {
        None
    }
}

fn infer_task(name: &str) -> Task {
    if name.contains("pose") {
        Task::Pose
    } else if name.contains("segment") || name.contains("seg") || name.contains("mask") {
        Task::Segment
    } else {
        Task::Detect
    }
}

fn infer_size(name: &str, family: ModelFamily) -> Option<ModelSize> {
    let markers: Vec<&str> = match family {
        ModelFamily::YOLOv8 => vec!["yolov8"],
        ModelFamily::YOLOv11 => vec!["yolov11", "yolo11"],
    };

    for marker in markers {
        if let Some(pos) = name.find(marker) {
            if let Some(size_char) = name.chars().nth(pos + marker.len()) {
                if let Some(size) = match_size(size_char) {
                    return Some(size);
                }
            }
        }
    }
    None
}

fn match_size(ch: char) -> Option<ModelSize> {
    match ch {
        'n' => Some(ModelSize::N),
        's' => Some(ModelSize::S),
        'm' => Some(ModelSize::M),
        'l' => Some(ModelSize::L),
        'x' => Some(ModelSize::X),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_channel_config() {
        let config = ChannelConfig::new(ModelFamily::YOLOv8, ModelSize::S);
        assert_eq!(config.depth, 0.33);
        assert_eq!(config.width, 0.50);
        assert_eq!(config.filters.0, 128); // 256 * 0.5
        assert_eq!(config.filters.1, 256); // 512 * 0.5
        assert_eq!(config.filters.2, 512); // 512 * 0.5 * 2.0
    }

    #[test]
    fn test_model_config() {
        let config = ModelConfig::new(ModelFamily::YOLOv8, Task::Detect, ModelSize::M, 80);
        assert_eq!(config.family, ModelFamily::YOLOv8);
        assert_eq!(config.task, Task::Detect);
        assert_eq!(config.size, ModelSize::M);
        assert_eq!(config.num_classes, 80);
        assert_eq!(config.num_keypoints, None);
    }

    #[test]
    fn test_pose_config() {
        let config = ModelConfig::new(ModelFamily::YOLOv8, Task::Pose, ModelSize::S, 1);
        assert_eq!(config.task, Task::Pose);
        assert_eq!(config.num_keypoints, Some(17));
    }
}
