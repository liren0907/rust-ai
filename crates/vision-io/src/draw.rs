use anyhow::Result;
use opencv::{core, imgproc};

pub struct Color {
    pub b: f64,
    pub g: f64,
    pub r: f64,
    pub a: f64,
}

impl Color {
    pub fn new(b: f64, g: f64, r: f64, a: f64) -> Self {
        Self { b, g, r, a }
    }

    fn to_scalar(&self) -> core::Scalar {
        core::Scalar::new(self.b, self.g, self.r, self.a)
    }
}

pub fn rect(
    mat: &mut core::Mat,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    color: Color,
    thickness: i32,
) -> Result<()> {
    imgproc::rectangle(
        mat,
        core::Rect::new(x, y, w, h),
        color.to_scalar(),
        thickness,
        imgproc::LINE_8,
        0,
    )?;
    Ok(())
}

pub fn text(
    mat: &mut core::Mat,
    text: &str,
    x: i32,
    y: i32,
    scale: f64,
    color: Color,
    thickness: i32,
) -> Result<()> {
    imgproc::put_text(
        mat,
        text,
        core::Point::new(x, y),
        imgproc::FONT_HERSHEY_SIMPLEX,
        scale,
        color.to_scalar(),
        thickness,
        imgproc::LINE_8,
        false,
    )?;
    Ok(())
}

pub fn circle(
    mat: &mut core::Mat,
    center: (i32, i32),
    radius: i32,
    color: Color,
    thickness: i32,
) -> Result<()> {
    imgproc::circle(
        mat,
        core::Point::new(center.0, center.1),
        radius,
        color.to_scalar(),
        thickness,
        imgproc::LINE_8,
        0,
    )?;
    Ok(())
}

pub fn line(
    mat: &mut core::Mat,
    p1: (i32, i32),
    p2: (i32, i32),
    color: Color,
    thickness: i32,
) -> Result<()> {
    imgproc::line(
        mat,
        core::Point::new(p1.0, p1.1),
        core::Point::new(p2.0, p2.1),
        color.to_scalar(),
        thickness,
        imgproc::LINE_8,
        0,
    )?;
    Ok(())
}
