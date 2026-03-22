use anyhow::Result;
use opencv::{core, highgui};

pub fn create_window(name: &str) -> Result<()> {
    highgui::named_window(name, highgui::WINDOW_AUTOSIZE)?;
    Ok(())
}

pub fn show(name: &str, mat: &core::Mat) -> Result<()> {
    highgui::imshow(name, mat)?;
    Ok(())
}

pub fn wait_key(delay_ms: i32) -> Result<i32> {
    let key = highgui::wait_key(delay_ms)?;
    Ok(key)
}
