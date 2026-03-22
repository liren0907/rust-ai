use clap::{Parser, ValueEnum};

#[derive(Clone, Copy, ValueEnum, Debug)]
pub enum Which {
    N,
    S,
    M,
    L,
    X,
}

#[derive(Clone, Copy, ValueEnum, Debug)]
pub enum YoloVersion {
    V8,
    V11,
}

#[derive(Clone, Copy, ValueEnum, Debug)]
pub enum YoloTask {
    Detect,
    Pose,
    Segment,
}

#[derive(Clone, Copy, ValueEnum, Debug)]
pub enum NamingConvention {
    /// ONNX-style naming (net.b1.0.conv.weight)
    Onnx,
    /// PyTorch-style naming (model.0.conv.weight)
    Pytorch,
}

#[derive(Parser, Debug)]
#[command(author, about, long_about = None)]
pub struct Args {
    /// Run on CPU rather than on GPU.
    #[arg(long)]
    pub cpu: bool,

    /// Enable tracing (generates a trace-timestamp.json file).
    #[arg(long)]
    pub tracing: bool,

    /// Model weights, in safetensors format.
    #[arg(long)]
    pub model: Option<String>,

    /// Which model variant to use.
    #[arg(long, value_enum, default_value_t = Which::S)]
    pub which: Which,

    pub images: Vec<String>,

    /// Threshold for the model confidence level (0.0-1.0 or 0-100 for percentages).
    #[arg(long, default_value_t = 0.001)]
    pub confidence_threshold: f32,

    /// Threshold for non-maximum suppression.
    #[arg(long, default_value_t = 0.45)]
    pub nms_threshold: f32,

    /// The task to be run.
    #[arg(long, default_value = "detect")]
    pub task: YoloTask,

    /// YOLO version to use.
    #[arg(long, default_value = "v8")]
    pub version: YoloVersion,

    /// Safetensors naming convention (auto-detect if not specified).
    #[arg(long, value_enum)]
    pub naming: Option<NamingConvention>,

    /// The size for the legend, 0 means no legend.
    #[arg(long, default_value_t = 14)]
    pub legend_size: u32,

    /// Use new unified API (simplified interface).
    #[arg(long)]
    pub api: bool,
}

impl Args {
    pub fn model(&self) -> anyhow::Result<std::path::PathBuf> {
        let path = match &self.model {
            Some(model) => std::path::PathBuf::from(model),
            None => {
                let api = hf_hub::api::sync::Api::new()?;
                let api = api.model("lmz/candle-yolo-v8".to_string());
                let size = match self.which {
                    Which::N => "n",
                    Which::S => "s",
                    Which::M => "m",
                    Which::L => "l",
                    Which::X => "x",
                };
                let task = match self.task {
                    YoloTask::Pose => "-pose",
                    YoloTask::Detect => "",
                    YoloTask::Segment => "-seg",
                };
                api.get(&format!("yolov8{size}{task}.safetensors"))?
            }
        };
        Ok(path)
    }
}
