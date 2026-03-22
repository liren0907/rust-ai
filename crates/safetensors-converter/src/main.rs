use clap::{Parser, Subcommand};
use safetensors_converter::ModelConverter;

#[derive(Parser)]
#[command(author, version, about, long_about = None)]
struct Args {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect the contents of a safetensors model file
    Inspect {
        /// Path to the safetensors file to inspect
        safetensors_path: String,

        /// Optional output file to save inspection results
        #[arg(short, long)]
        output_file: Option<String>,
    },
    /// Convert model formats (provides guidance)
    Convert {
        /// Path to the model file to convert
        model_path: String,
    },
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let converter = ModelConverter::new();

    match args.command {
        Commands::Inspect {
            safetensors_path,
            output_file,
        } => {
            converter.inspect_safetensors(&safetensors_path, output_file)?;
        }
        Commands::Convert { model_path } => {
            converter.load_model_auto(&model_path)?;
        }
    }

    Ok(())
}
