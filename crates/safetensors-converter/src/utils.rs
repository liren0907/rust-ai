use safetensors::tensor::Dtype;

/// Convert tract DatumType to safetensors Dtype
pub fn datum_type_to_safetensors_dtype(
    dtype: &tract_onnx::prelude::DatumType,
) -> Result<Dtype, anyhow::Error> {
    match dtype {
        tract_onnx::prelude::DatumType::F32 => Ok(Dtype::F32),
        tract_onnx::prelude::DatumType::F64 => Ok(Dtype::F64),
        tract_onnx::prelude::DatumType::I32 => Ok(Dtype::I32),
        tract_onnx::prelude::DatumType::I64 => Ok(Dtype::I64),
        tract_onnx::prelude::DatumType::U8 => Ok(Dtype::U8),
        tract_onnx::prelude::DatumType::Bool => Ok(Dtype::BOOL),
        _ => Err(anyhow::anyhow!("Unsupported data type: {:?}", dtype)),
    }
}

/// Extract layer depth from tensor names (e.g., "net.b2.1.conv" -> 2)
pub fn extract_layer_depth(name: &str) -> Option<usize> {
    // Look for patterns like net.b{depth}.{sub}.conv
    if let Some(b_pos) = name.find("net.b") {
        let after_b = &name[b_pos + 5..]; // Skip "net.b"
        if let Some(dot_pos) = after_b.find('.') {
            let depth_str = &after_b[..dot_pos];
            return depth_str.parse::<usize>().ok();
        }
    }
    None
}

/// Get byte size for different data types
pub fn dtype_size_bytes(dtype: safetensors::Dtype) -> usize {
    match dtype {
        safetensors::Dtype::F64 => 8,
        safetensors::Dtype::F32 => 4,
        safetensors::Dtype::F16 => 2,
        safetensors::Dtype::BF16 => 2,
        safetensors::Dtype::I64 => 8,
        safetensors::Dtype::I32 => 4,
        safetensors::Dtype::I16 => 2,
        safetensors::Dtype::I8 => 1,
        safetensors::Dtype::U8 => 1,
        safetensors::Dtype::BOOL => 1,
        _ => 1, // Default fallback
    }
}

/// Format large numbers with commas
pub fn format_number(num: u64) -> String {
    let num_str = num.to_string();
    let mut result = String::new();

    for (i, c) in num_str.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            result.push(',');
        }
        result.push(c);
    }

    result.chars().rev().collect()
}

/// Format byte sizes
pub fn format_bytes(bytes: u64) -> String {
    const UNITS: &[&str] = &["B", "KB", "MB", "GB", "TB"];
    let mut size = bytes as f64;
    let mut unit_index = 0;

    while size >= 1024.0 && unit_index < UNITS.len() - 1 {
        size /= 1024.0;
        unit_index += 1;
    }

    format!("{:.2} {}", size, UNITS[unit_index])
}

/// Truncate string with ellipsis if too long
pub fn truncate_string(s: &str, max_len: usize) -> String {
    if s.len() <= max_len {
        s.to_string()
    } else {
        format!("{}...", &s[..max_len.saturating_sub(3)])
    }
}
