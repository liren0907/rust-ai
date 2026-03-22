pub mod capture;
pub mod convert;
pub mod display;
pub mod draw;

// Re-export OpenCV types and traits for consumers
pub use opencv::core::Mat;
pub use opencv::prelude::*;
pub use opencv::videoio::VideoCapture;
