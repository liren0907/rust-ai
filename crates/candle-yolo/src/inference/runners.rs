use candle_core::{DType, Tensor};
use candle_nn::VarBuilder;

use crate::cli::{Args, NamingConvention, Which, YoloTask, YoloVersion};
use crate::config::{ModelFamily, ModelSize, Task};
use crate::factory::ModelFactory;
use crate::inference::task_runners::{DetectTask, PoseTask, TaskRunner};

pub fn run_legacy(args: Args) -> anyhow::Result<()> {
    let device = crate::device(args.cpu)?;

    // Create model configuration
    let family = match args.version {
        YoloVersion::V8 => ModelFamily::YOLOv8,
        YoloVersion::V11 => ModelFamily::YOLOv11,
    };
    let task = match args.task {
        YoloTask::Detect => Task::Detect,
        YoloTask::Pose => Task::Pose,
        YoloTask::Segment => Task::Segment,
    };
    let size = match args.which {
        Which::N => ModelSize::N,
        Which::S => ModelSize::S,
        Which::M => ModelSize::M,
        Which::L => ModelSize::L,
        Which::X => ModelSize::X,
    };
    let num_classes = match task {
        Task::Detect => 80,  // COCO classes
        Task::Pose => 1,     // Single class for pose
        Task::Segment => 80, // COCO classes for segmentation
    };

    // Load model using factory
    let model_path = args.model()?;
    let vb =
        unsafe { VarBuilder::from_mmaped_safetensors(&[model_path.clone()], DType::F32, &device)? };

    // Handle different naming conventions
    let (vb, use_pytorch_naming) = match args.naming {
        Some(NamingConvention::Pytorch) => {
            println!("🔧 Using PyTorch naming convention");
            (vb, true)
        }
        Some(NamingConvention::Onnx) => {
            println!("🔧 Using ONNX naming convention");
            (vb, false)
        }
        None => {
            // For YOLOv8, use ONNX naming by default
            if family == ModelFamily::YOLOv8 {
                println!("🔍 Using ONNX naming convention (for YOLOv8 compatibility)");
                (vb, false)
            } else {
                println!("🔍 Using PyTorch naming convention");
                (vb, true)
            }
        }
    };

    // Try loading the model
    let model = ModelFactory::create_with_naming_params(
        family,
        task,
        size,
        num_classes,
        vb,
        !use_pytorch_naming,
    )?;
    println!("model loaded");

    for image_name in args.images.iter() {
        println!("processing {image_name}");
        let mut image_name = std::path::PathBuf::from(image_name);
        let original_image = image::ImageReader::open(&image_name)?
            .decode()
            .map_err(candle_core::Error::wrap)?;
        let target = 640usize;
        let (width, height) = (target, target);
        let image_t = {
            let (orig_w, orig_h) = (original_image.width() as usize, original_image.height() as usize);

            // Scale to fit within target, maintaining aspect ratio
            let scale = (target as f32 / orig_w as f32).min(target as f32 / orig_h as f32);
            let new_w = (orig_w as f32 * scale).round() as u32;
            let new_h = (orig_h as f32 * scale).round() as u32;

            // Padding to center resized image on canvas
            let pad_w = ((target as u32 - new_w) / 2) as i64;
            let pad_h = ((target as u32 - new_h) / 2) as i64;

            // Resize
            let img = original_image.resize_exact(
                new_w,
                new_h,
                image::imageops::FilterType::CatmullRom,
            );

            // Create 640x640 gray canvas and paste resized image
            let mut canvas = image::RgbImage::from_pixel(
                target as u32,
                target as u32,
                image::Rgb([114, 114, 114]),
            );
            image::imageops::overlay(&mut canvas, &img.to_rgb8(), pad_w, pad_h);

            let data = canvas.into_raw();
            Tensor::from_vec(data, (target, target, 3), &device)?
                .permute((2, 0, 1))?
        };
        let image_t = (image_t.unsqueeze(0)?.to_dtype(DType::F32)? * (1. / 255.))?;
        let predictions = model.forward(&image_t)?.squeeze(0)?;
        println!("generated predictions {predictions:?}");

        // Generate output based on task
        let image_name_str = image_name.to_string_lossy();

        // Handle confidence threshold units - auto-detect format
        let confidence_threshold = if args.confidence_threshold > 1.0 {
            // Values > 1.0 are treated as percentages (e.g., 25 = 25%)
            args.confidence_threshold / 100.0
        } else if args.confidence_threshold >= 0.0 && args.confidence_threshold <= 1.0 {
            // Values 0.0-1.0 are treated as decimals (e.g., 0.25 = 25%)
            args.confidence_threshold
        } else {
            // Invalid value, use default
            println!(
                "Warning: Invalid confidence threshold {}, using default 0.25",
                args.confidence_threshold
            );
            0.25
        };

        let image_t = match task {
            Task::Detect => DetectTask::report(
                &predictions,
                original_image,
                width,
                height,
                confidence_threshold,
                args.nms_threshold,
                args.legend_size,
                &image_name_str,
            )?,
            Task::Pose => PoseTask::report(
                &predictions,
                original_image,
                width,
                height,
                confidence_threshold,
                args.nms_threshold,
                args.legend_size,
                &image_name_str,
            )?,
            Task::Segment => {
                // For segmentation, we would need to implement mask visualization
                // For now, just show bounding boxes from the segmentation predictions
                DetectTask::report(
                    &predictions,
                    original_image,
                    width,
                    height,
                    confidence_threshold,
                    args.nms_threshold,
                    args.legend_size,
                    &image_name_str,
                )?
            }
        };

        image_name.set_extension("pp.jpg");
        println!("writing {image_name:?}");
        image_t.save(image_name)?
    }

    Ok(())
}

/// Run inference using the new unified API
pub fn run_api(args: Args) -> anyhow::Result<()> {
    use crate::api::YOLO;

    for image_name in args.images.iter() {
        println!("Processing {} with unified API", image_name);

        let image = image::ImageReader::open(image_name)?
            .decode()
            .map_err(candle_core::Error::wrap)?;

        let model_path = args.model()?;

        // Create YOLO model based on task
        match args.task {
            YoloTask::Detect => {
                let model = YOLO::load_yolov8_detect(
                    &model_path,
                    match args.which {
                        Which::N => ModelSize::N,
                        Which::S => ModelSize::S,
                        Which::M => ModelSize::M,
                        Which::L => ModelSize::L,
                        Which::X => ModelSize::X,
                    },
                )?;
                match model.predict(&image)? {
                    crate::models::heads::unified::TaskResult::Detect(detections) => {
                        println!("Found {} detections", detections.len());
                        for det in &detections {
                            println!(
                                "  {}: {:.2}% at [{:.1}, {:.1}, {:.1}, {:.1}]",
                                det.class_name,
                                det.confidence * 100.0,
                                det.bbox[0],
                                det.bbox[1],
                                det.bbox[2],
                                det.bbox[3]
                            );
                        }
                    }
                    _ => println!("No detections found"),
                }
            }
            YoloTask::Pose => {
                let model = YOLO::load_yolov8_pose(
                    &model_path,
                    match args.which {
                        Which::N => ModelSize::N,
                        Which::S => ModelSize::S,
                        Which::M => ModelSize::M,
                        Which::L => ModelSize::L,
                        Which::X => ModelSize::X,
                    },
                )?;
                match model.predict(&image)? {
                    crate::models::heads::unified::TaskResult::Pose(poses) => {
                        println!("Found {} poses", poses.len());
                        for pose in &poses {
                            println!(
                                "  Pose with {} keypoints, confidence: {:.2}%",
                                pose.keypoints.len(),
                                pose.confidence * 100.0
                            );
                        }
                    }
                    _ => println!("No poses found"),
                }
            }
            YoloTask::Segment => {
                let model = YOLO::load_yolov8_segment(
                    &model_path,
                    match args.which {
                        Which::N => ModelSize::N,
                        Which::S => ModelSize::S,
                        Which::M => ModelSize::M,
                        Which::L => ModelSize::L,
                        Which::X => ModelSize::X,
                    },
                )?;
                match model.predict(&image)? {
                    crate::models::heads::unified::TaskResult::Segment(masks) => {
                        println!("Found {} segmentation masks", masks.len());
                        for mask in &masks {
                            println!(
                                "  Mask: confidence {:.2}% at [{:.1}, {:.1}, {:.1}, {:.1}]",
                                mask.confidence * 100.0,
                                mask.bbox[0],
                                mask.bbox[1],
                                mask.bbox[2],
                                mask.bbox[3]
                            );
                        }
                    }
                    _ => println!("No segmentation masks found"),
                }
            }
        }

        // Save output image (simplified - just show we processed it)
        let mut output_name = std::path::PathBuf::from(image_name);
        output_name.set_extension("api.jpg");
        image.save(&output_name)?;
        println!("Saved result to {:?}", output_name);
    }

    Ok(())
}
