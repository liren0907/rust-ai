use clap::Parser;
use tracing_chrome::ChromeLayerBuilder;
use tracing_subscriber::prelude::*;

use candle_yolo::cli::Args;
use candle_yolo::runners::{run_api, run_legacy};

pub fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    let _guard = if args.tracing {
        let (chrome_layer, guard) = ChromeLayerBuilder::new().build();
        tracing_subscriber::registry().with(chrome_layer).init();
        Some(guard)
    } else {
        None
    };

    if args.api {
        run_api(args)?;
    } else {
        // Default is legacy mode
        run_legacy(args)?;
    }
    Ok(())
}
