use anyhow::Result;
use opencv::{core, imgproc, prelude::*};

pub struct RgbFrame {
    pub data: Vec<u8>,
    pub width: usize,
    pub height: usize,
}

pub fn mat_to_rgb(mat: &core::Mat) -> Result<RgbFrame> {
    let mut rgb = core::Mat::default();
    imgproc::cvt_color(
        mat,
        &mut rgb,
        imgproc::COLOR_BGR2RGB,
        0,
        core::AlgorithmHint::ALGO_HINT_DEFAULT,
    )?;
    let data = rgb.data_bytes()?.to_vec();
    let width = rgb.cols() as usize;
    let height = rgb.rows() as usize;
    Ok(RgbFrame {
        data,
        width,
        height,
    })
}

/// Convert a BGR Mat to an RGB frame resized with 32-pixel alignment for YOLO input.
/// Returns (resized_frame, original_width, original_height).
pub fn mat_to_rgb_resized(
    mat: &core::Mat,
    target_size: usize,
) -> Result<(RgbFrame, usize, usize)> {
    let mut rgb = core::Mat::default();
    imgproc::cvt_color(
        mat,
        &mut rgb,
        imgproc::COLOR_BGR2RGB,
        0,
        core::AlgorithmHint::ALGO_HINT_DEFAULT,
    )?;

    let orig_w = rgb.cols() as usize;
    let orig_h = rgb.rows() as usize;

    let (width, height) = if orig_w < orig_h {
        let w = orig_w * target_size / orig_h;
        (w / 32 * 32, target_size)
    } else {
        let h = orig_h * target_size / orig_w;
        (target_size, h / 32 * 32)
    };

    let mut resized = core::Mat::default();
    imgproc::resize(
        &rgb,
        &mut resized,
        core::Size::new(width as i32, height as i32),
        0.0,
        0.0,
        imgproc::INTER_LINEAR,
    )?;

    let data = resized.data_bytes()?.to_vec();
    Ok((
        RgbFrame {
            data,
            width,
            height,
        },
        orig_w,
        orig_h,
    ))
}
