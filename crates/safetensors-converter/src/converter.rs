use safetensors::tensor::TensorView;
use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use tract_onnx::prelude::*;

use crate::utils::{
    datum_type_to_safetensors_dtype, dtype_size_bytes, extract_layer_depth, format_bytes,
    format_number, truncate_string,
};

/// Simple tensor information for analysis
#[derive(Debug, Clone)]
pub struct SimpleTensorInfo {
    pub dtype: safetensors::Dtype,
    pub shape: Vec<usize>,
}

/// Model converter for handling different model formats
/// Currently provides framework for future ONNX conversion when dependencies are compatible
pub struct ModelConverter;

impl ModelConverter {
    pub fn new() -> Self {
        Self
    }

    /// Automatically detect model format and provide conversion guidance
    pub fn convert_to_safetensors(
        &self,
        model_path: &str,
    ) -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
        let path = Path::new(model_path);

        match path.extension().and_then(|s| s.to_str()) {
            Some("onnx") => {
                // Currently we can't convert ONNX due to dependency conflicts
                // But we provide the framework and guidance
                println!("📋 ONNX Model Detected: {}", model_path);
                println!(
                    "⚠️  Direct Rust ONNX conversion is not available due to dependency conflicts."
                );
                println!("   Please use Python conversion:");
                println!("   pip install ultralytics safetensors");
                println!("   python -c \"from ultralytics import YOLO; YOLO('{}').model.save('{}.safetensors')\"",
                         path.file_name().unwrap().to_str().unwrap(),
                         path.file_stem().unwrap().to_str().unwrap());

                Err("ONNX conversion not implemented - use Python conversion".into())
            }
            Some("safetensors") => {
                println!("✅ Model is already in safetensors format");
                Ok(path.to_path_buf())
            }
            Some("pt") | Some("pth") => {
                println!("📋 PyTorch Model Detected: {}", model_path);
                println!("⚠️  Direct PyTorch conversion requires complex parsing.");
                println!("   Please convert to ONNX first, then use Python conversion:");
                println!("   pip install ultralytics safetensors");
                println!("   python -c \"from ultralytics import YOLO; YOLO('{}').model.save('{}.safetensors')\"",
                         path.file_name().unwrap().to_str().unwrap(),
                         path.file_stem().unwrap().to_str().unwrap());

                Err("PyTorch conversion not implemented - convert to ONNX first".into())
            }
            _ => Err(format!("Unsupported model format: {:?}", path.extension()).into()),
        }
    }

    /// Convert ONNX model to safetensors format
    pub fn convert_onnx_to_safetensors(
        &self,
        onnx_path: &str,
        safetensors_path: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        println!(
            "🔄 Converting ONNX model: {} -> {}",
            onnx_path, safetensors_path
        );

        // Load ONNX model with tract
        let model = tract_onnx::onnx()
            .model_for_path(onnx_path)?
            .into_typed()?
            .into_decluttered()?;

        println!("📊 Loaded ONNX model with {} nodes", model.nodes.len());

        // Extract weights from the model
        let mut tensor_views = Vec::new();
        let mut tensor_data_store = Vec::new();
        let mut tensor_count = 0;

        // First pass: collect all tensor data
        for node in &model.nodes {
            if let Some(const_op) = node.op.downcast_ref::<tract_core::ops::konst::Const>() {
                let tensor = const_op.val().clone().into_tensor();
                let original_name = &node.name;
                let mapped_name = self.map_onnx_to_yolov8_name(original_name);
                let shape: Vec<usize> = tensor.shape().iter().map(|&x| x as usize).collect();

                // Store the tensor data
                let data_start = tensor_data_store.len();
                tensor_data_store.extend_from_slice(&tensor.as_bytes());

                // Store view info for later
                tensor_views.push((
                    mapped_name,
                    datum_type_to_safetensors_dtype(&tensor.datum_type())?,
                    shape,
                    data_start,
                    tensor.as_bytes().len(),
                ));

                tensor_count += 1;
                if tensor_count % 50 == 0 {
                    println!("🔄 Processed {} tensors...", tensor_count);
                }
            }
        }

        // Second pass: create tensor views
        let mut tensors = HashMap::new();
        for (name, dtype, shape, data_start, data_len) in tensor_views {
            let data_slice = &tensor_data_store[data_start..data_start + data_len];
            let view = TensorView::new(dtype, shape, data_slice)?;
            tensors.insert(name, view);
        }

        println!("✅ Extracted {} tensors from ONNX model", tensor_count);

        // Save as safetensors
        let output_path = std::path::Path::new(safetensors_path);
        safetensors::serialize_to_file(&tensors, None, output_path)?;
        println!("💾 Successfully saved safetensors to: {}", safetensors_path);

        Ok(())
    }

    /// Map ONNX layer names to YOLOv8/Candle naming convention
    /// This function is ready for when ONNX conversion is implemented
    pub fn map_onnx_to_yolov8_name(&self, onnx_name: &str) -> String {
        // YOLOv8 naming patterns based on the model structure
        // This is a simplified mapping - you may need to adjust based on your specific model

        let name = onnx_name.to_string();

        // Common YOLOv8 layer patterns
        if name.contains("model.0.conv") {
            return name.replace("model.0.conv", "net.0.conv");
        }
        if name.contains("model.1.conv") {
            return name.replace("model.1.conv", "net.1.conv");
        }
        if name.contains("model.2.cv1.conv") {
            return name.replace("model.2.cv1.conv", "net.2.cv1.conv");
        }
        if name.contains("model.2.cv2.conv") {
            return name.replace("model.2.cv2.conv", "net.2.cv2.conv");
        }
        if name.contains("model.2.cv3.conv") {
            return name.replace("model.2.cv3.conv", "net.2.cv3.conv");
        }

        // FPN/Neck layers
        if name.contains("model.9.cv1.conv") {
            return name.replace("model.9.cv1.conv", "fpn.n1.conv");
        }
        if name.contains("model.12.cv1.conv") {
            return name.replace("model.12.cv1.conv", "fpn.n2.conv");
        }

        // Detection head
        if name.contains("model.15.cv2.conv") {
            return name.replace("model.15.cv2.conv", "head.cv2.conv");
        }
        if name.contains("model.15.cv3.conv") {
            return name.replace("model.15.cv3.conv", "head.cv3.conv");
        }

        // Default: keep original name but ensure it's valid
        name.replace(".", "_").replace("/", "_")
    }

    /// Load model with automatic format detection and conversion guidance
    pub fn load_model_auto(&self, model_path: &str) -> Result<(), Box<dyn std::error::Error>> {
        // First check format and provide guidance
        let _ = self.convert_to_safetensors(model_path)?;

        println!("🎯 Use the converted safetensors file with:");
        println!(
            "   cargo run --release -- --model {}.safetensors assets/bike.jpg",
            model_path
        );

        Ok(())
    }

    /// Inspect and display contents of a safetensors model file
    pub fn inspect_safetensors(
        &self,
        safetensors_path: &str,
        output_file: Option<String>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        // Setup output writer
        let mut output: Box<dyn std::io::Write> = if let Some(file_path) = output_file {
            Box::new(std::fs::File::create(&file_path)?)
        } else {
            Box::new(std::io::stdout())
        };

        writeln!(
            output,
            "🔍 Inspecting safetensors file: {}",
            safetensors_path
        )?;
        writeln!(output, "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")?;

        // Load the safetensors file
        let data = std::fs::read(safetensors_path)?;
        let tensors = safetensors::SafeTensors::deserialize(&data)?;

        // Collect tensor information
        let mut tensor_info: Vec<(String, SimpleTensorInfo)> = Vec::new();
        let mut total_params = 0u64;
        let mut total_size_bytes = 0u64;

        for (name, tensor_view) in tensors.tensors() {
            let shape = tensor_view.shape();
            let dtype = tensor_view.dtype();
            let num_params = shape.iter().product::<usize>() as u64;
            let size_bytes = num_params * dtype_size_bytes(dtype) as u64;

            // Create a simple info struct for our analysis
            let info = SimpleTensorInfo {
                dtype,
                shape: shape.to_vec(),
            };

            tensor_info.push((name.clone(), info));
            total_params += num_params;
            total_size_bytes += size_bytes;
        }

        // Sort by tensor name for consistent output
        tensor_info.sort_by(|a, b| a.0.cmp(&b.0));

        // Display summary
        writeln!(output, "📊 Model Summary:")?;
        writeln!(output, "   Total tensors: {}", tensor_info.len())?;
        writeln!(
            output,
            "   Total parameters: {}",
            format_number(total_params)
        )?;
        writeln!(
            output,
            "   Model size: {} ({:.2} MB)",
            format_bytes(total_size_bytes),
            total_size_bytes as f64 / (1024.0 * 1024.0)
        )?;
        writeln!(output)?;

        // Display tensor details
        writeln!(output, "📋 Tensor Details:")?;
        writeln!(
            output,
            "{:<50} {:<15} {:<20} {:<12}",
            "Name", "Shape", "Dtype", "Parameters"
        )?;
        writeln!(output, "{}", "─".repeat(100))?;

        for (name, info) in &tensor_info {
            let shape_str = format!("{:?}", info.shape);
            let dtype_str = format!("{:?}", info.dtype);
            let num_params = info.shape.iter().product::<usize>();

            writeln!(
                output,
                "{:<50} {:<15} {:<20} {:<12}",
                truncate_string(name, 48),
                truncate_string(&shape_str, 13),
                dtype_str,
                format_number(num_params as u64)
            )?;
        }

        // Analyze model structure
        self.analyze_model_structure_to_writer(&tensor_info, &mut output)?;

        writeln!(output)?;
        writeln!(output, "✅ Inspection complete!")?;

        Ok(())
    }

    /// Analyze and display model architecture insights (prints to stdout)
    #[allow(dead_code)]
    fn analyze_model_structure(&self, tensor_info: &[(String, SimpleTensorInfo)]) {
        println!();
        println!("🏗️  Model Architecture Analysis:");

        // Count different layer types
        let mut conv_layers = 0;
        let mut bn_layers = 0;
        let mut linear_layers = 0;
        let mut other_layers = 0;

        // Analyze shapes and naming patterns
        let mut layer_depths = std::collections::HashMap::new();

        for (name, _) in tensor_info {
            // Count layer types by weight tensor patterns
            if name.contains("conv") && name.contains("weight") {
                conv_layers += 1;
                // Extract layer depth from naming pattern
                if let Some(depth) = extract_layer_depth(name) {
                    *layer_depths.entry(depth).or_insert(0) += 1;
                }
            } else if name.contains("bn") || name.contains("batch_norm") {
                bn_layers += 1;
            } else if name.contains("linear") && name.contains("weight") {
                linear_layers += 1;
            } else {
                other_layers += 1;
            }
        }

        println!("   Convolutional layers: {}", conv_layers);
        println!("   Batch normalization layers: {}", bn_layers);
        println!("   Linear layers: {}", linear_layers);
        println!("   Other tensors: {}", other_layers);

        if !layer_depths.is_empty() {
            println!("   Layer depth distribution:");
            let mut depths: Vec<_> = layer_depths.iter().collect();
            depths.sort_by_key(|(k, _)| *k);
            for (depth, count) in depths {
                println!("     Depth {}: {} layers", depth, count);
            }
        }

        // Estimate model type
        let model_type = self.infer_model_type(tensor_info);
        println!("   Estimated model type: {}", model_type);
    }

    /// Analyze and display model architecture insights to a writer
    fn analyze_model_structure_to_writer(
        &self,
        tensor_info: &[(String, SimpleTensorInfo)],
        writer: &mut dyn Write,
    ) -> Result<(), Box<dyn std::error::Error>> {
        writeln!(writer)?;
        writeln!(writer, "🏗️  Model Architecture Analysis:")?;

        // Count different layer types
        let mut conv_layers = 0;
        let mut bn_layers = 0;
        let mut linear_layers = 0;
        let mut other_layers = 0;

        // Analyze shapes and naming patterns
        let mut layer_depths = std::collections::HashMap::new();

        for (name, _) in tensor_info {
            // Count layer types by weight tensor patterns
            if name.contains("conv") && name.contains("weight") {
                conv_layers += 1;
                // Extract layer depth from naming pattern
                if let Some(depth) = extract_layer_depth(name) {
                    *layer_depths.entry(depth).or_insert(0) += 1;
                }
            } else if name.contains("bn") || name.contains("batch_norm") {
                bn_layers += 1;
            } else if name.contains("linear") && name.contains("weight") {
                linear_layers += 1;
            } else {
                other_layers += 1;
            }
        }

        writeln!(writer, "   Convolutional layers: {}", conv_layers)?;
        writeln!(writer, "   Batch normalization layers: {}", bn_layers)?;
        writeln!(writer, "   Linear layers: {}", linear_layers)?;
        writeln!(writer, "   Other tensors: {}", other_layers)?;

        if !layer_depths.is_empty() {
            writeln!(writer, "   Layer depth distribution:")?;
            let mut depths: Vec<_> = layer_depths.iter().collect();
            depths.sort_by_key(|(k, _)| *k);
            for (depth, count) in depths {
                writeln!(writer, "     Depth {}: {} layers", depth, count)?;
            }
        }

        // Estimate model type
        let model_type = self.infer_model_type(tensor_info);
        writeln!(writer, "   Estimated model type: {}", model_type)?;

        Ok(())
    }

    /// Infer model type from tensor naming patterns and structure
    fn infer_model_type(&self, tensor_info: &[(String, SimpleTensorInfo)]) -> String {
        let mut yolo_patterns = 0;
        let mut darknet_patterns = 0;
        let mut transformer_patterns = 0;

        for (name, _) in tensor_info {
            let name_lower = name.to_lowercase();

            // YOLO patterns
            if name_lower.contains("model.")
                && (name_lower.contains("cv") || name_lower.contains("detect"))
            {
                yolo_patterns += 1;
            }

            // DarkNet patterns (net.b1.0, net.b2.0, etc.)
            if name_lower.contains("net.b") && name_lower.contains("conv") {
                darknet_patterns += 1;
            }

            // Transformer patterns
            if name_lower.contains("attention")
                || name_lower.contains("encoder")
                || name_lower.contains("decoder")
            {
                transformer_patterns += 1;
            }
        }

        // Determine model type based on pattern dominance
        let total_patterns = yolo_patterns + darknet_patterns + transformer_patterns;

        if total_patterns == 0 {
            return "Unknown".to_string();
        }

        if darknet_patterns > yolo_patterns && darknet_patterns > transformer_patterns {
            "DarkNet-style (YOLOv11)".to_string()
        } else if yolo_patterns > darknet_patterns && yolo_patterns > transformer_patterns {
            "YOLOv8-style".to_string()
        } else if transformer_patterns > yolo_patterns && transformer_patterns > darknet_patterns {
            "Transformer-based".to_string()
        } else {
            "Mixed architecture".to_string()
        }
    }
}
