use clap::Parser;

pub use candle_yolo::cli::{NamingConvention, Which, YoloTask, YoloVersion};

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
pub struct Args {
    /// Run with webcam live video stream.
    #[arg(long)]
    pub live: bool,

    /// Run with video file.
    #[arg(long)]
    pub video: Option<String>,

    /// Run benchmark loop.
    #[arg(long)]
    pub benchmark: bool,

    #[command(flatten)]
    pub inner: candle_yolo::cli::Args,
}
