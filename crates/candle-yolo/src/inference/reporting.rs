use candle_core::{Device, IndexOp, Result, Tensor};
use candle_transformers::object_detection::{non_maximum_suppression, Bbox, KeyPoint};
use image::DynamicImage;

use crate::common::coco_classes;

/// Print detection results to console
pub fn print_detection_results(
    bboxes: &[Vec<Bbox<Vec<KeyPoint>>>],
    image_name: &str,
    w_ratio: f32,
    h_ratio: f32,
) {
    println!("\n📊 Detection Results for {}:", image_name);
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");

    let mut total_detections = 0;
    for (class_index, bboxes_for_class) in bboxes.iter().enumerate() {
        for bbox in bboxes_for_class.iter() {
            total_detections += 1;
            let class_name = coco_classes::NAMES[class_index];
            let confidence_pct = bbox.confidence * 100.0;

            // Convert model coordinates to original image coordinates
            let x = (bbox.xmin * w_ratio).round() as i32;
            let y = (bbox.ymin * h_ratio).round() as i32;
            let width = ((bbox.xmax - bbox.xmin) * w_ratio).round() as i32;
            let height = ((bbox.ymax - bbox.ymin) * h_ratio).round() as i32;

            // Use emojis for common classes
            let emoji = match class_name {
                "person" => "👤",
                "bicycle" => "🚴",
                "car" => "🚗",
                "motorcycle" => "🏍️",
                "bus" => "🚌",
                "truck" => "🚚",
                "dog" => "🐕",
                "cat" => "🐱",
                "bird" => "🐦",
                "horse" => "🐎",
                _ => "📦",
            };

            // Format confidence: show 3 decimal places if < 1%, otherwise 1 decimal place
            let confidence_str = if confidence_pct < 1.0 {
                format!("{:.3}", confidence_pct)
            } else {
                format!("{:.1}", confidence_pct)
            };

            println!(
                "{} {} ({}%) at [x: {}, y: {}, w: {}, h: {}]",
                emoji, class_name, confidence_str, x, y, width, height
            );
        }
    }

    if total_detections == 0 {
        println!("❌ No objects detected");
    } else {
        println!(
            "\n📈 Summary: {} object{} detected",
            total_detections,
            if total_detections == 1 { "" } else { "s" }
        );
    }
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");
}

// Keypoints as reported by ChatGPT :)
// Nose
// Left Eye
// Right Eye
// Left Ear
// Right Ear
// Left Shoulder
// Right Shoulder
// Left Elbow
// Right Elbow
// Left Wrist
// Right Wrist
// Left Hip
// Right Hip
// Left Knee
// Right Knee
// Left Ankle
// Right Ankle
pub const KP_CONNECTIONS: [(usize, usize); 16] = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 11),
    (6, 12),
    (11, 12),
    (5, 7),
    (6, 8),
    (7, 9),
    (8, 10),
    (11, 13),
    (12, 14),
    (13, 15),
    (14, 16),
];

/// Convert bounding boxes from xywh to xyxy format
#[allow(dead_code)]
fn xywh2xyxy(x: &Tensor) -> Result<Tensor> {
    let ndims = x.shape().dims().len();
    assert_eq!(
        x.shape().dims()[ndims - 1],
        4,
        "Last dimension must be 4 for xywh format"
    );

    // Split into centers and half-sizes
    let xy = x.i((.., .., ..2))?; // centers: [x, y]
    let wh = x.i((.., .., 2..))?; // sizes: [w, h]
    let wh_half = wh.affine(0.5f64, 0.0f64)?; // Multiply by 0.5 (divide by 2)

    // Calculate corners
    let x1y1 = xy.sub(&wh_half)?; // top-left: [x - w/2, y - h/2]
    let x2y2 = xy.add(&wh_half)?; // bottom-right: [x + w/2, y + h/2]

    Tensor::cat(&[&x1y1, &x2y2], ndims - 1)
}

/// Simplified post-processing similar to original implementation but with better NMS
fn process_detections(
    prediction: &Tensor,
    conf_thres: f32,
    iou_thres: f32,
    max_det: usize,
) -> Result<Vec<Vec<f32>>> {
    // prediction shape: (num_classes + 4, num_boxes)
    let nc = prediction.shape().dim(0)? - 4; // number of classes
    let nb = prediction.shape().dim(1)?; // number of boxes

    let mut detections = vec![];

    // Process each prediction
    for box_idx in 0..nb {
        let pred = prediction.i((.., box_idx))?; // (C,) - all channels for this box
        let pred_vec = pred.to_vec1::<f32>()?;

        // Find max confidence across all classes (already sigmoid'd by model)
        let confidence = pred_vec[4..]
            .iter()
            .cloned()
            .fold(0.0f32, f32::max);

        // Apply confidence threshold
        if confidence > conf_thres {
            // Find best class (scores already sigmoid'd by model)
            let mut class_index = 0;
            let mut max_score = pred_vec[4];
            for i in 1..nc {
                let score = pred_vec[4 + i];
                if score > max_score {
                    max_score = score;
                    class_index = i;
                }
            }

            // Convert xywh to xyxy
            let x = pred_vec[0];
            let y = pred_vec[1];
            let w = pred_vec[2];
            let h = pred_vec[3];

            let x1 = x - w / 2.0;
            let y1 = y - h / 2.0;
            let x2 = x + w / 2.0;
            let y2 = y + h / 2.0;

            detections.push(vec![x1, y1, x2, y2, confidence, class_index as f32]);
        }
    }

    // Apply NMS
    let kept_indices = nms_class_aware(
        &detections
            .iter()
            .map(|d| vec![d[0], d[1], d[2], d[3]])
            .collect::<Vec<_>>(),
        &detections.iter().map(|d| d[4]).collect::<Vec<_>>(),
        &detections.iter().map(|d| d[5]).collect::<Vec<_>>(),
        iou_thres,
        max_det,
    );

    let final_detections = kept_indices
        .into_iter()
        .map(|idx| detections[idx].clone())
        .collect();

    Ok(final_detections)
}

/// Ultralytics-style non-maximum suppression
fn ultralytics_nms(
    prediction: &Tensor,
    conf_thres: f32,
    iou_thres: f32,
    max_det: usize,
) -> Result<Vec<Vec<Vec<f32>>>> {
    // prediction shape: (num_classes + 4, num_boxes) - no batch dimension
    let detections = process_detections(prediction, conf_thres, iou_thres, max_det)?;
    Ok(vec![detections])
}

/// Class-aware non-maximum suppression with class offsets
fn nms_class_aware(
    boxes: &[Vec<f32>],
    scores: &[f32],
    classes: &[f32],
    iou_threshold: f32,
    max_det: usize,
) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..boxes.len()).collect();

    // Sort by score (highest first)
    indices.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());

    let mut keep = vec![];

    while !indices.is_empty() {
        let current = indices[0];
        keep.push(current);

        if keep.len() >= max_det {
            break;
        }

        // Calculate IoU with remaining boxes
        let mut to_remove = vec![];
        let current_box = &boxes[current];
        let current_class = classes[current];

        for (_i, &other_idx) in indices.iter().enumerate().skip(1) {
            let other_box = &boxes[other_idx];
            let other_class = classes[other_idx];

            // Only suppress if same class (class-aware NMS)
            if (current_class - other_class).abs() < 0.1 {
                let iou = calculate_iou(current_box, other_box);
                if iou > iou_threshold {
                    to_remove.push(other_idx);
                }
            }
        }

        // Remove current box and suppressed boxes from indices
        indices.retain(|&idx| idx != current && !to_remove.contains(&idx));
    }

    keep
}

/// Calculate IoU between two boxes in xyxy format
fn calculate_iou(box1: &[f32], box2: &[f32]) -> f32 {
    let x1 = box1[0].max(box2[0]);
    let y1 = box1[1].max(box2[1]);
    let x2 = box1[2].min(box2[2]);
    let y2 = box1[3].min(box2[3]);

    let intersection = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let area1 = (box1[2] - box1[0]) * (box1[3] - box1[1]);
    let area2 = (box2[2] - box2[0]) * (box2[3] - box2[1]);
    let union = area1 + area2 - intersection;

    if union > 0.0 {
        intersection / union
    } else {
        0.0
    }
}

pub fn report_detect(
    pred: &Tensor,
    img: DynamicImage,
    w: usize,
    h: usize,
    confidence_threshold: f32,
    nms_threshold: f32,
    legend_size: u32,
    image_name: &str,
) -> Result<DynamicImage> {
    let pred = pred.to_device(&Device::Cpu)?;

    // Apply Ultralytics-style NMS (pred should already have batch dimension)
    let detections = ultralytics_nms(&pred, confidence_threshold, nms_threshold, 300)?;

    // Letterbox de-scaling: compute scale and padding used during preprocessing
    let (initial_h, initial_w) = (img.height(), img.width());
    let scale = (w as f32 / initial_w as f32).min(h as f32 / initial_h as f32);
    let pad_w = (w as f32 - initial_w as f32 * scale) / 2.0;
    let pad_h = (h as f32 - initial_h as f32 * scale) / 2.0;

    // Convert detections to Bbox format for visualization
    let mut bboxes: Vec<Vec<Bbox<Vec<KeyPoint>>>> = (0..80).map(|_| vec![]).collect(); // 80 COCO classes

    for detection in &detections[0] {
        let x1 = (detection[0] - pad_w) / scale;
        let y1 = (detection[1] - pad_h) / scale;
        let x2 = (detection[2] - pad_w) / scale;
        let y2 = (detection[3] - pad_h) / scale;
        let confidence = detection[4];
        let class_id = detection[5] as usize;

        let bbox = Bbox {
            xmin: x1,
            ymin: y1,
            xmax: x2,
            ymax: y2,
            confidence,
            data: vec![],
        };

        if class_id < bboxes.len() {
            bboxes[class_id].push(bbox);
        }
    }

    // Note: NMS is already applied in ultralytics_nms, so we skip the second NMS call

    // Annotate the original image and print boxes information.
    let (_initial_h, _initial_w) = (img.height(), img.width());

    // Print detection results to console (detections are already in original image coordinates)
    print_detection_results(&bboxes, image_name, 1.0, 1.0);

    let mut img = img.to_rgb8();
    let font = Vec::from(include_bytes!("../../fonts/roboto-mono-stripped.ttf") as &[u8]);
    let font = ab_glyph::FontRef::try_from_slice(&font).map_err(candle_core::Error::wrap)?;
    for (class_index, bboxes_for_class) in bboxes.iter().enumerate() {
        for b in bboxes_for_class.iter() {
            // Detections are already in original image coordinates
            let xmin = b.xmin.round() as i32;
            let ymin = b.ymin.round() as i32;
            let xmax = b.xmax.round() as i32;
            let ymax = b.ymax.round() as i32;
            let width = (xmax - xmin) as u32;
            let height = (ymax - ymin) as u32;

            if width > 0 && height > 0 {
                imageproc::drawing::draw_hollow_rect_mut(
                    &mut img,
                    imageproc::rect::Rect::at(xmin, ymin).of_size(width, height),
                    image::Rgb([255, 0, 0]),
                );
            }
            if legend_size > 0 {
                imageproc::drawing::draw_filled_rect_mut(
                    &mut img,
                    imageproc::rect::Rect::at(xmin, ymin).of_size(width.min(200), legend_size), // Limit width
                    image::Rgb([170, 0, 0]),
                );
                let legend = format!(
                    "{}   {:.0}%",
                    coco_classes::NAMES[class_index],
                    100. * b.confidence
                );
                imageproc::drawing::draw_text_mut(
                    &mut img,
                    image::Rgb([255, 255, 255]),
                    xmin,
                    ymin,
                    ab_glyph::PxScale {
                        x: legend_size as f32 - 1.,
                        y: legend_size as f32 - 1.,
                    },
                    &font,
                    &legend,
                )
            }
        }
    }
    Ok(DynamicImage::ImageRgb8(img))
}

pub fn report_pose(
    pred: &Tensor,
    img: DynamicImage,
    w: usize,
    h: usize,
    confidence_threshold: f32,
    nms_threshold: f32,
    legend_size: u32,
    _image_name: &str,
) -> Result<DynamicImage> {
    let pred = pred.to_device(&Device::Cpu)?;
    let (pred_size, npreds) = pred.dims2()?;
    if pred_size != 17 * 3 + 4 + 1 {
        candle_core::bail!("unexpected pred-size {pred_size}");
    }
    let mut bboxes = vec![];
    // Extract the bounding boxes for which confidence is above the threshold.
    for index in 0..npreds {
        let pred = Vec::<f32>::try_from(pred.i((.., index))?)?;
        let confidence = pred[4];
        if confidence > confidence_threshold {
            let keypoints = (0..17)
                .map(|i| KeyPoint {
                    x: pred[3 * i + 5],
                    y: pred[3 * i + 6],
                    mask: pred[3 * i + 7],
                })
                .collect::<Vec<_>>();
            let bbox = Bbox {
                xmin: pred[0] - pred[2] / 2.,
                ymin: pred[1] - pred[3] / 2.,
                xmax: pred[0] + pred[2] / 2.,
                ymax: pred[1] + pred[3] / 2.,
                confidence,
                data: keypoints,
            };
            bboxes.push(bbox)
        }
    }

    let mut bboxes = vec![bboxes];
    non_maximum_suppression(&mut bboxes, nms_threshold);
    let bboxes = &bboxes[0];
    let font = Vec::from(include_bytes!("../../fonts/roboto-mono-stripped.ttf") as &[u8]);
    let font: ab_glyph::FontRef =
        ab_glyph::FontRef::try_from_slice(&font).map_err(candle_core::Error::wrap)?;

    // Letterbox de-scaling for pose coordinates
    let (initial_h, initial_w) = (img.height(), img.width());
    let scale = (w as f32 / initial_w as f32).min(h as f32 / initial_h as f32);
    let pad_w = (w as f32 - initial_w as f32 * scale) / 2.0;
    let pad_h = (h as f32 - initial_h as f32 * scale) / 2.0;
    let mut img = img.to_rgb8();
    for b in bboxes.iter() {
        println!("{b:?}");
        let xmin = ((b.xmin - pad_w) / scale) as i32;
        let ymin = ((b.ymin - pad_h) / scale) as i32;
        let dx = (b.xmax - b.xmin) / scale;
        let dy = (b.ymax - b.ymin) / scale;
        if dx >= 0. && dy >= 0. {
            imageproc::drawing::draw_hollow_rect_mut(
                &mut img,
                imageproc::rect::Rect::at(xmin, ymin).of_size(dx as u32, dy as u32),
                image::Rgb([255, 0, 0]),
            );

            let legend = format!(
                "{}:{:.2}%",
                coco_classes::NAMES[0], //just input1
                100. * b.confidence
            );
            imageproc::drawing::draw_text_mut(
                &mut img,
                image::Rgb([255, 255, 255]),
                xmin,
                ymin,
                ab_glyph::PxScale {
                    x: (legend_size as f32),
                    y: (legend_size as f32) * 2.0 - 10.,
                },
                &font,
                &legend,
            )
        }
        for kp in b.data.iter() {
            if kp.mask < 0.6 {
                continue;
            }
            let x = ((kp.x - pad_w) / scale) as i32;
            let y = ((kp.y - pad_h) / scale) as i32;
            imageproc::drawing::draw_filled_circle_mut(
                &mut img,
                (x, y),
                2,
                image::Rgb([0, 255, 0]),
            );
        }

        for &(idx1, idx2) in KP_CONNECTIONS.iter() {
            let kp1 = &b.data[idx1];
            let kp2 = &b.data[idx2];
            if kp1.mask < 0.6 || kp2.mask < 0.6 {
                continue;
            }
            imageproc::drawing::draw_line_segment_mut(
                &mut img,
                ((kp1.x - pad_w) / scale, (kp1.y - pad_h) / scale),
                ((kp2.x - pad_w) / scale, (kp2.y - pad_h) / scale),
                image::Rgb([255, 255, 0]),
            );
        }
    }
    Ok(DynamicImage::ImageRgb8(img))
}
