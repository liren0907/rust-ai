use anyhow::Result;
use opencv::prelude::*;
use opencv::videoio;

pub fn open_camera(index: i32) -> Result<videoio::VideoCapture> {
    let cap = videoio::VideoCapture::new(index, videoio::CAP_ANY)?;
    if !videoio::VideoCapture::is_opened(&cap)? {
        anyhow::bail!("Unable to open camera at index {index}");
    }
    Ok(cap)
}

pub fn open_video(path: &str) -> Result<videoio::VideoCapture> {
    let cap = videoio::VideoCapture::from_file(path, videoio::CAP_ANY)?;
    if !videoio::VideoCapture::is_opened(&cap)? {
        anyhow::bail!("Unable to open video file: {path}");
    }
    Ok(cap)
}

pub fn read_frame(cap: &mut videoio::VideoCapture) -> Result<Option<opencv::core::Mat>> {
    let mut frame = opencv::core::Mat::default();
    cap.read(&mut frame)?;
    if frame.size()?.width == 0 {
        return Ok(None);
    }
    Ok(Some(frame))
}
