#[cfg(feature = "accelerate")]
extern crate accelerate_src;

use clap::Parser;
use rust_ai::cli::Args;
use tracing_chrome::ChromeLayerBuilder;
use tracing_subscriber::prelude::*;

pub fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    let _guard = if args.inner.tracing {
        let (chrome_layer, guard) = ChromeLayerBuilder::new().build();
        tracing_subscriber::registry().with(chrome_layer).init();
        Some(guard)
    } else {
        None
    };

    let Args {
        live,
        video,
        benchmark: _,
        inner,
    } = args;

    if live || video.is_some() {
        rust_ai::live::run_live(live, video, inner)?;
    } else if inner.api {
        candle_yolo::runners::run_api(inner)?;
    } else {
        candle_yolo::runners::run_legacy(inner)?;
    }
    Ok(())
}
