use candle::{DType, Device, IndexOp, Result, Tensor};
use candle_transformers::object_detection::{non_maximum_suppression, Bbox, KeyPoint};
use candle_yolo::cli::Args as YoloArgs;
use candle_yolo::config::{ModelFamily, ModelSize, Task};
use candle_yolo::factory::{ModelFactory, ModelInstance};
use vision_io::draw::Color;
use vision_io::MatTraitConst;

use crate::cli::{NamingConvention, Which, YoloTask, YoloVersion};

// Keypoint skeleton connections (16 edges)
const KP_CONNECTIONS: [(usize, usize); 16] = [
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

pub fn process_detect(
    pred: &Tensor,
    confidence_threshold: f32,
    nms_threshold: f32,
) -> Result<Vec<Vec<Bbox<Vec<KeyPoint>>>>> {
    let pred = pred.to_device(&Device::Cpu)?;
    let (pred_size, npreds) = pred.dims2()?;
    let nclasses = pred_size - 4;
    let mut bboxes: Vec<Vec<Bbox<Vec<KeyPoint>>>> = (0..nclasses).map(|_| vec![]).collect();
    for index in 0..npreds {
        let pred = Vec::<f32>::try_from(pred.i((.., index))?)?;
        let confidence = *pred[4..].iter().max_by(|x, y| x.total_cmp(y)).unwrap();
        if confidence > confidence_threshold {
            let mut class_index = 0;
            for i in 0..nclasses {
                if pred[4 + i] > pred[4 + class_index] {
                    class_index = i
                }
            }
            if pred[class_index + 4] > 0. {
                let bbox = Bbox {
                    xmin: pred[0] - pred[2] / 2.,
                    ymin: pred[1] - pred[3] / 2.,
                    xmax: pred[0] + pred[2] / 2.,
                    ymax: pred[1] + pred[3] / 2.,
                    confidence,
                    data: vec![],
                };
                bboxes[class_index].push(bbox)
            }
        }
    }
    non_maximum_suppression(&mut bboxes, nms_threshold);
    Ok(bboxes)
}

pub fn process_pose(
    pred: &Tensor,
    confidence_threshold: f32,
    nms_threshold: f32,
) -> Result<Vec<Bbox<Vec<KeyPoint>>>> {
    let pred = pred.to_device(&Device::Cpu)?;
    let (pred_size, npreds) = pred.dims2()?;
    if pred_size != 17 * 3 + 4 + 1 {
        candle::bail!("unexpected pred-size {pred_size}");
    }
    let mut bboxes = vec![];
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
    Ok(bboxes.into_iter().next().unwrap())
}

fn draw_detections_live(
    pred: &Tensor,
    frame: &mut vision_io::Mat,
    w: usize,
    h: usize,
    confidence_threshold: f32,
    nms_threshold: f32,
) -> anyhow::Result<()> {
    let bboxes = process_detect(pred, confidence_threshold, nms_threshold)?;
    let initial_w = frame.cols();
    let initial_h = frame.rows();
    let w_ratio = initial_w as f32 / w as f32;
    let h_ratio = initial_h as f32 / h as f32;

    for (class_index, bboxes_for_class) in bboxes.iter().enumerate() {
        for b in bboxes_for_class.iter() {
            let xmin = (b.xmin * w_ratio) as i32;
            let ymin = (b.ymin * h_ratio) as i32;
            let dx = (b.xmax - b.xmin) * w_ratio;
            let dy = (b.ymax - b.ymin) * h_ratio;

            if dx >= 0. && dy >= 0. {
                vision_io::draw::rect(
                    frame,
                    xmin,
                    ymin,
                    dx as i32,
                    dy as i32,
                    Color::new(0., 0., 255., 255.),
                    2,
                )?;
            }

            let legend = format!(
                "{} {:.0}%",
                candle_yolo::coco_classes::NAMES[class_index],
                100. * b.confidence
            );

            vision_io::draw::text(
                frame,
                &legend,
                xmin,
                ymin - 5,
                0.5,
                Color::new(255., 255., 255., 255.),
                1,
            )?;
        }
    }
    Ok(())
}

fn draw_poses_live(
    pred: &Tensor,
    frame: &mut vision_io::Mat,
    w: usize,
    h: usize,
    confidence_threshold: f32,
    nms_threshold: f32,
) -> anyhow::Result<()> {
    let bboxes = process_pose(pred, confidence_threshold, nms_threshold)?;
    let initial_w = frame.cols();
    let initial_h = frame.rows();
    let w_ratio = initial_w as f32 / w as f32;
    let h_ratio = initial_h as f32 / h as f32;

    for b in bboxes.iter() {
        let xmin = (b.xmin * w_ratio) as i32;
        let ymin = (b.ymin * h_ratio) as i32;
        let dx = (b.xmax - b.xmin) * w_ratio;
        let dy = (b.ymax - b.ymin) * h_ratio;

        if dx >= 0. && dy >= 0. {
            vision_io::draw::rect(
                frame,
                xmin,
                ymin,
                dx as i32,
                dy as i32,
                Color::new(0., 0., 255., 255.),
                2,
            )?;
        }

        for kp in b.data.iter() {
            if kp.mask < 0.6 {
                continue;
            }
            let x = (kp.x * w_ratio) as i32;
            let y = (kp.y * h_ratio) as i32;
            vision_io::draw::circle(
                frame,
                (x, y),
                2,
                Color::new(0., 255., 0., 255.),
                -1,
            )?;
        }

        for &(idx1, idx2) in KP_CONNECTIONS.iter() {
            let kp1 = &b.data[idx1];
            let kp2 = &b.data[idx2];
            if kp1.mask < 0.6 || kp2.mask < 0.6 {
                continue;
            }
            let p1 = ((kp1.x * w_ratio) as i32, (kp1.y * h_ratio) as i32);
            let p2 = ((kp2.x * w_ratio) as i32, (kp2.y * h_ratio) as i32);

            vision_io::draw::line(frame, p1, p2, Color::new(0., 255., 255., 255.), 1)?;
        }
    }
    Ok(())
}

fn load_model(args: &YoloArgs) -> anyhow::Result<(ModelInstance, Device, Task)> {
    let device = candle_yolo::device(args.cpu)?;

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
        Task::Detect | Task::Segment => 80,
        Task::Pose => 1,
    };

    let model_path = args.model()?;
    let vb = unsafe {
        candle_nn::VarBuilder::from_mmaped_safetensors(&[model_path], DType::F32, &device)?
    };

    let use_onnx_naming = match args.naming {
        Some(NamingConvention::Onnx) => true,
        Some(NamingConvention::Pytorch) => false,
        None => family == ModelFamily::YOLOv8,
    };

    let model =
        ModelFactory::create_with_naming_params(family, task, size, num_classes, vb, use_onnx_naming)?;
    println!("model loaded");

    Ok((model, device, task))
}

pub fn run_live(
    live: bool,
    video: Option<String>,
    args: YoloArgs,
) -> anyhow::Result<()> {
    let (model, device, task) = load_model(&args)?;

    let mut cap = match video {
        Some(ref filename) => vision_io::capture::open_video(filename)?,
        None if live => vision_io::capture::open_camera(0)?,
        None => anyhow::bail!("Either --live or --video is required"),
    };

    vision_io::display::create_window("Live")?;

    loop {
        let Some(mut frame) = vision_io::capture::read_frame(&mut cap)? else {
            break;
        };

        let (rgb, _, _) = vision_io::convert::mat_to_rgb_resized(&frame, 640)?;

        let image_t = Tensor::from_slice(&rgb.data, (rgb.height, rgb.width, 3), &device)?
            .permute((2, 0, 1))?;
        let image_t = (image_t.unsqueeze(0)?.to_dtype(DType::F32)? * (1. / 255.))?;

        let predictions = model.forward(&image_t)?.squeeze(0)?;

        match task {
            Task::Detect | Task::Segment => draw_detections_live(
                &predictions,
                &mut frame,
                rgb.width,
                rgb.height,
                args.confidence_threshold,
                args.nms_threshold,
            )?,
            Task::Pose => draw_poses_live(
                &predictions,
                &mut frame,
                rgb.width,
                rgb.height,
                args.confidence_threshold,
                args.nms_threshold,
            )?,
        }

        vision_io::display::show("Live", &frame)?;
        if vision_io::display::wait_key(1)? == 27 {
            break;
        }
    }

    Ok(())
}
