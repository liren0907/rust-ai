#[cfg(feature = "accelerate")]
extern crate accelerate_src;

use candle::{DType, Tensor};
use candle_yolo::cli::Args as YoloArgs;
use candle_yolo::config::{ModelFamily, ModelSize, Task};
use candle_yolo::factory::{ModelFactory, ModelInstance};
use clap::Parser;
use rust_ai::cli::{NamingConvention, Which, YoloTask, YoloVersion};
use std::sync::mpsc;
use std::time::Instant;
use vision_io::VideoCapture;

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Parser, Debug)]
#[command(author, version, about = "Multi-mode YOLOv8 benchmark")]
struct BenchArgs {
    #[command(flatten)]
    inner: YoloArgs,

    /// Run with webcam live video stream (unused, required for Args compat).
    #[arg(long)]
    live: bool,

    /// Run with video file.
    #[arg(long)]
    video: Option<String>,

    /// Run all modes and print a comparison table
    #[arg(long)]
    all: bool,

    /// Batch sizes to benchmark (comma-separated)
    #[arg(long, default_value = "4,8,16", value_delimiter = ',')]
    batch_sizes: Vec<usize>,

    /// Only run specific modes (comma-separated: sequential,batched,pipeline,pipeline-batched)
    #[arg(long, value_delimiter = ',')]
    modes: Vec<String>,

    /// Repeat each mode N times and show standard deviation
    #[arg(long, default_value_t = 1)]
    repeat: usize,
}

// ---------------------------------------------------------------------------
// Result struct
// ---------------------------------------------------------------------------

struct BenchmarkResult {
    mode: String,
    frame_count: u64,
    call_times_ms: Vec<f64>,
    frames_per_call: Vec<usize>,
    preprocess_times_ms: Vec<f64>,
    wall_elapsed_secs: f64,
    cpu_user_sys_secs: f64,
}

impl BenchmarkResult {
    fn per_frame_normalized(&self) -> Vec<f64> {
        self.call_times_ms
            .iter()
            .zip(self.frames_per_call.iter())
            .map(|(&t, &n)| t / n as f64)
            .collect()
    }

    fn avg_ms(&self) -> f64 {
        let norm = self.per_frame_normalized();
        if norm.is_empty() {
            return 0.0;
        }
        let sum: f64 = norm.iter().sum();
        sum / norm.len() as f64
    }

    fn min_ms(&self) -> f64 {
        self.per_frame_normalized()
            .iter()
            .cloned()
            .fold(f64::INFINITY, f64::min)
    }

    fn max_ms(&self) -> f64 {
        self.per_frame_normalized()
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max)
    }

    fn median_ms(&self) -> f64 {
        let mut sorted = self.per_frame_normalized();
        if sorted.is_empty() {
            return 0.0;
        }
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mid = sorted.len() / 2;
        if sorted.len() % 2 == 0 {
            (sorted[mid - 1] + sorted[mid]) / 2.0
        } else {
            sorted[mid]
        }
    }

    fn p95_ms(&self) -> f64 {
        let mut sorted = self.per_frame_normalized();
        if sorted.is_empty() {
            return 0.0;
        }
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let idx = ((sorted.len() as f64 * 0.95).ceil() as usize).min(sorted.len()) - 1;
        sorted[idx]
    }

    fn avg_preprocess_ms(&self) -> f64 {
        if self.preprocess_times_ms.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.preprocess_times_ms.iter().sum();
        sum / self.preprocess_times_ms.len() as f64
    }

    fn inf_fps(&self) -> f64 {
        let avg = self.avg_ms();
        if avg > 0.0 {
            1000.0 / avg
        } else {
            0.0
        }
    }

    fn wall_fps(&self) -> f64 {
        if self.wall_elapsed_secs > 0.0 {
            self.frame_count as f64 / self.wall_elapsed_secs
        } else {
            0.0
        }
    }

    fn cpu_percent(&self) -> f64 {
        if self.wall_elapsed_secs > 0.0 {
            (self.cpu_user_sys_secs / self.wall_elapsed_secs) * 100.0
        } else {
            0.0
        }
    }
}

// ---------------------------------------------------------------------------
// Aggregated result for --repeat
// ---------------------------------------------------------------------------

struct AggregatedResult {
    representative: BenchmarkResult,
    avg_ms_runs: Vec<f64>,
}

impl AggregatedResult {
    fn std_dev(&self) -> f64 {
        if self.avg_ms_runs.len() < 2 {
            return 0.0;
        }
        let mean: f64 = self.avg_ms_runs.iter().sum::<f64>() / self.avg_ms_runs.len() as f64;
        let variance: f64 = self.avg_ms_runs.iter().map(|x| (x - mean).powi(2)).sum::<f64>()
            / (self.avg_ms_runs.len() - 1) as f64;
        variance.sqrt()
    }
}

// ---------------------------------------------------------------------------
// CPU time measurement via libc::getrusage
// ---------------------------------------------------------------------------

fn get_cpu_time_secs() -> f64 {
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut usage);
        let user = usage.ru_utime.tv_sec as f64 + usage.ru_utime.tv_usec as f64 * 1e-6;
        let sys = usage.ru_stime.tv_sec as f64 + usage.ru_stime.tv_usec as f64 * 1e-6;
        user + sys
    }
}

// ---------------------------------------------------------------------------
// Preprocessing helper
// ---------------------------------------------------------------------------

fn preprocess_frame(
    cap: &mut VideoCapture,
    device: &candle::Device,
) -> anyhow::Result<Option<(Tensor, f64)>> {
    let pre_start = Instant::now();

    let Some(frame) = vision_io::capture::read_frame(cap)? else {
        return Ok(None);
    };

    let (rgb, _, _) = vision_io::convert::mat_to_rgb_resized(&frame, 640)?;

    let image_t =
        Tensor::from_slice(&rgb.data, (rgb.height, rgb.width, 3), device)?.permute((2, 0, 1))?;
    let image_t = (image_t.unsqueeze(0)?.to_dtype(DType::F32)? * (1. / 255.))?;

    let pre_ms = pre_start.elapsed().as_secs_f64() * 1000.0;
    Ok(Some((image_t, pre_ms)))
}

fn open_video(path: &str) -> anyhow::Result<VideoCapture> {
    vision_io::capture::open_video(path)
}

// ---------------------------------------------------------------------------
// Mode 1: Sequential (baseline)
// ---------------------------------------------------------------------------

fn run_sequential(
    model: &ModelInstance,
    video_path: &str,
    device: &candle::Device,
    quiet: bool,
) -> anyhow::Result<BenchmarkResult> {
    let mut cap = open_video(video_path)?;
    let mut frame_count: u64 = 0;
    let mut call_times: Vec<f64> = Vec::new();
    let mut frames_per_call: Vec<usize> = Vec::new();
    let mut preprocess_times: Vec<f64> = Vec::new();

    let cpu_start = get_cpu_time_secs();
    let wall_start = Instant::now();

    loop {
        let Some((image_t, pre_ms)) = preprocess_frame(&mut cap, device)? else {
            break;
        };

        let infer_start = Instant::now();
        let _predictions = model.forward(&image_t)?.squeeze(0)?;
        let infer_ms = infer_start.elapsed().as_secs_f64() * 1000.0;

        frame_count += 1;
        call_times.push(infer_ms);
        frames_per_call.push(1);
        preprocess_times.push(pre_ms);

        if !quiet {
            println!(
                "Frame {:>5} | pre: {:>6.2} ms | inference: {:>8.2} ms | {:.1} FPS",
                frame_count, pre_ms, infer_ms,
                1000.0 / infer_ms
            );
        }
    }

    let wall_elapsed = wall_start.elapsed().as_secs_f64();
    let cpu_elapsed = get_cpu_time_secs() - cpu_start;

    Ok(BenchmarkResult {
        mode: "sequential".to_string(),
        frame_count,
        call_times_ms: call_times,
        frames_per_call,
        preprocess_times_ms: preprocess_times,
        wall_elapsed_secs: wall_elapsed,
        cpu_user_sys_secs: cpu_elapsed,
    })
}

// ---------------------------------------------------------------------------
// Mode 2: Batched
// ---------------------------------------------------------------------------

fn run_batched(
    model: &ModelInstance,
    video_path: &str,
    device: &candle::Device,
    batch_size: usize,
    quiet: bool,
) -> anyhow::Result<BenchmarkResult> {
    let mut cap = open_video(video_path)?;
    let mut frame_count: u64 = 0;
    let mut call_times: Vec<f64> = Vec::new();
    let mut frames_per_call: Vec<usize> = Vec::new();
    let mut preprocess_times: Vec<f64> = Vec::new();

    let cpu_start = get_cpu_time_secs();
    let wall_start = Instant::now();

    loop {
        let mut batch_tensors: Vec<Tensor> = Vec::with_capacity(batch_size);
        let mut batch_pre_ms: f64 = 0.0;
        for _ in 0..batch_size {
            match preprocess_frame(&mut cap, device)? {
                Some((t, pre_ms)) => {
                    batch_tensors.push(t);
                    batch_pre_ms += pre_ms;
                }
                None => break,
            }
        }
        if batch_tensors.is_empty() {
            break;
        }

        let n = batch_tensors.len();
        let batch = Tensor::cat(&batch_tensors, 0)?;

        let infer_start = Instant::now();
        let _predictions = model.forward(&batch)?;
        let infer_ms = infer_start.elapsed().as_secs_f64() * 1000.0;

        call_times.push(infer_ms);
        frames_per_call.push(n);
        preprocess_times.push(batch_pre_ms);
        frame_count += n as u64;

        if !quiet {
            println!(
                "Batch {:>4} ({} frames) | pre: {:>6.2} ms | inference: {:>8.2} ms | per-frame: {:>8.2} ms",
                call_times.len(),
                n,
                batch_pre_ms,
                infer_ms,
                infer_ms / n as f64
            );
        }
    }

    let wall_elapsed = wall_start.elapsed().as_secs_f64();
    let cpu_elapsed = get_cpu_time_secs() - cpu_start;

    Ok(BenchmarkResult {
        mode: format!("batched-{batch_size}"),
        frame_count,
        call_times_ms: call_times,
        frames_per_call,
        preprocess_times_ms: preprocess_times,
        wall_elapsed_secs: wall_elapsed,
        cpu_user_sys_secs: cpu_elapsed,
    })
}

// ---------------------------------------------------------------------------
// Mode 3: Pipeline (producer/consumer with channel)
// ---------------------------------------------------------------------------

fn run_pipeline(
    model: &ModelInstance,
    video_path: &str,
    device: &candle::Device,
    quiet: bool,
) -> anyhow::Result<BenchmarkResult> {
    let (tx, rx) = mpsc::sync_channel::<(Tensor, f64)>(8);
    let device_clone = device.clone();
    let video_path = video_path.to_string();

    let cpu_start = get_cpu_time_secs();
    let wall_start = Instant::now();

    let producer = std::thread::spawn(move || -> anyhow::Result<()> {
        let mut cap = open_video(&video_path)?;
        loop {
            match preprocess_frame(&mut cap, &device_clone)? {
                Some((t, pre_ms)) => {
                    if tx.send((t, pre_ms)).is_err() {
                        break;
                    }
                }
                None => break,
            }
        }
        Ok(())
    });

    let mut frame_count: u64 = 0;
    let mut call_times: Vec<f64> = Vec::new();
    let mut frames_per_call: Vec<usize> = Vec::new();
    let mut preprocess_times: Vec<f64> = Vec::new();

    for (image_t, pre_ms) in rx {
        let infer_start = Instant::now();
        let _predictions = model.forward(&image_t)?.squeeze(0)?;
        let infer_ms = infer_start.elapsed().as_secs_f64() * 1000.0;

        frame_count += 1;
        call_times.push(infer_ms);
        frames_per_call.push(1);
        preprocess_times.push(pre_ms);

        if !quiet {
            println!(
                "Frame {:>5} | pre: {:>6.2} ms | inference: {:>8.2} ms | {:.1} FPS",
                frame_count, pre_ms, infer_ms,
                1000.0 / infer_ms
            );
        }
    }

    let wall_elapsed = wall_start.elapsed().as_secs_f64();
    let cpu_elapsed = get_cpu_time_secs() - cpu_start;

    producer
        .join()
        .map_err(|e| anyhow::anyhow!("Producer thread panicked: {:?}", e))??;

    Ok(BenchmarkResult {
        mode: "pipeline".to_string(),
        frame_count,
        call_times_ms: call_times,
        frames_per_call,
        preprocess_times_ms: preprocess_times,
        wall_elapsed_secs: wall_elapsed,
        cpu_user_sys_secs: cpu_elapsed,
    })
}

// ---------------------------------------------------------------------------
// Mode 4: Pipeline + Batched
// ---------------------------------------------------------------------------

fn run_pipeline_batched(
    model: &ModelInstance,
    video_path: &str,
    device: &candle::Device,
    batch_size: usize,
    quiet: bool,
) -> anyhow::Result<BenchmarkResult> {
    let (tx, rx) = mpsc::sync_channel::<(Tensor, usize, f64)>(8);
    let device_clone = device.clone();
    let video_path = video_path.to_string();

    let cpu_start = get_cpu_time_secs();
    let wall_start = Instant::now();

    let producer = std::thread::spawn(move || -> anyhow::Result<()> {
        let mut cap = open_video(&video_path)?;
        loop {
            let mut batch_tensors: Vec<Tensor> = Vec::with_capacity(batch_size);
            let mut batch_pre_ms: f64 = 0.0;
            for _ in 0..batch_size {
                match preprocess_frame(&mut cap, &device_clone)? {
                    Some((t, pre_ms)) => {
                        batch_tensors.push(t);
                        batch_pre_ms += pre_ms;
                    }
                    None => break,
                }
            }
            if batch_tensors.is_empty() {
                break;
            }
            let n = batch_tensors.len();
            let batch = Tensor::cat(&batch_tensors, 0)?;
            if tx.send((batch, n, batch_pre_ms)).is_err() {
                break;
            }
        }
        Ok(())
    });

    let mut frame_count: u64 = 0;
    let mut call_times: Vec<f64> = Vec::new();
    let mut frames_per_call: Vec<usize> = Vec::new();
    let mut preprocess_times: Vec<f64> = Vec::new();

    for (batch, n, pre_ms) in rx {
        let infer_start = Instant::now();
        let _predictions = model.forward(&batch)?;
        let infer_ms = infer_start.elapsed().as_secs_f64() * 1000.0;

        call_times.push(infer_ms);
        frames_per_call.push(n);
        preprocess_times.push(pre_ms);
        frame_count += n as u64;

        if !quiet {
            println!(
                "Batch ({} frames) | pre: {:>6.2} ms | inference: {:>8.2} ms | per-frame: {:>8.2} ms",
                n, pre_ms, infer_ms, infer_ms / n as f64
            );
        }
    }

    let wall_elapsed = wall_start.elapsed().as_secs_f64();
    let cpu_elapsed = get_cpu_time_secs() - cpu_start;

    producer
        .join()
        .map_err(|e| anyhow::anyhow!("Producer thread panicked: {:?}", e))??;

    Ok(BenchmarkResult {
        mode: format!("pipeline-batched-{batch_size}"),
        frame_count,
        call_times_ms: call_times,
        frames_per_call,
        preprocess_times_ms: preprocess_times,
        wall_elapsed_secs: wall_elapsed,
        cpu_user_sys_secs: cpu_elapsed,
    })
}

// ---------------------------------------------------------------------------
// Comparison table
// ---------------------------------------------------------------------------

fn print_comparison_table(results: &[AggregatedResult]) {
    let show_stddev = results.iter().any(|a| a.avg_ms_runs.len() > 1);

    println!();
    println!("===== Benchmark Comparison =====");

    if show_stddev {
        println!(
            "{:<25} | {:>6} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>7} | {:>8} | {:>5} | {:>8}",
            "Mode", "Frames", "Avg(ms)", "Med(ms)", "P95(ms)", "Min(ms)", "Max(ms)", "Pre(ms)", "InfFPS", "WallFPS", "CPU%", "StdDev"
        );
        println!(
            "{:-<25}-+-{:-<6}-+-{:-<8}-+-{:-<8}-+-{:-<8}-+-{:-<8}-+-{:-<8}-+-{:-<8}-+-{:-<7}-+-{:-<8}-+-{:-<5}-+-{:-<8}",
            "", "", "", "", "", "", "", "", "", "", "", ""
        );
        for a in results {
            let r = &a.representative;
            println!(
                "{:<25} | {:>6} | {:>8.2} | {:>8.2} | {:>8.2} | {:>8.2} | {:>8.2} | {:>8.2} | {:>7.1} | {:>8.1} | {:>4.0}% | {:>8.2}",
                r.mode, r.frame_count,
                r.avg_ms(), r.median_ms(), r.p95_ms(), r.min_ms(), r.max_ms(),
                r.avg_preprocess_ms(), r.inf_fps(), r.wall_fps(), r.cpu_percent(),
                a.std_dev(),
            );
        }
    } else {
        println!(
            "{:<25} | {:>6} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>7} | {:>8} | {:>5}",
            "Mode", "Frames", "Avg(ms)", "Med(ms)", "P95(ms)", "Min(ms)", "Max(ms)", "Pre(ms)", "InfFPS", "WallFPS", "CPU%"
        );
        println!(
            "{:-<25}-+-{:-<6}-+-{:-<8}-+-{:-<8}-+-{:-<8}-+-{:-<8}-+-{:-<8}-+-{:-<8}-+-{:-<7}-+-{:-<8}-+-{:-<5}",
            "", "", "", "", "", "", "", "", "", "", ""
        );
        for a in results {
            let r = &a.representative;
            println!(
                "{:<25} | {:>6} | {:>8.2} | {:>8.2} | {:>8.2} | {:>8.2} | {:>8.2} | {:>8.2} | {:>7.1} | {:>8.1} | {:>4.0}%",
                r.mode, r.frame_count,
                r.avg_ms(), r.median_ms(), r.p95_ms(), r.min_ms(), r.max_ms(),
                r.avg_preprocess_ms(), r.inf_fps(), r.wall_fps(), r.cpu_percent(),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Print single-mode summary
// ---------------------------------------------------------------------------

fn print_summary(r: &BenchmarkResult) {
    if r.frame_count == 0 {
        println!("No frames processed.");
        return;
    }
    let norm = r.per_frame_normalized();
    let total_infer: f64 = norm.iter().sum();

    println!();
    println!("===== Benchmark Summary =====");
    println!("Frames processed : {}", r.frame_count);
    println!("Wall-clock time  : {:.2} s", r.wall_elapsed_secs);
    println!("Total inference  : {:.2} s", total_infer / 1000.0);
    println!(
        "Avg inference    : {:.2} ms ({:.1} FPS)",
        r.avg_ms(),
        r.inf_fps()
    );
    println!("Median inference : {:.2} ms", r.median_ms());
    println!("P95 inference    : {:.2} ms", r.p95_ms());
    println!("Min inference    : {:.2} ms", r.min_ms());
    println!("Max inference    : {:.2} ms", r.max_ms());
    println!("Avg preprocess   : {:.2} ms", r.avg_preprocess_ms());
    println!("Wall-clock FPS   : {:.1}", r.wall_fps());
    println!("CPU usage        : {:.0}%", r.cpu_percent());
}

// ---------------------------------------------------------------------------
// Main benchmark runner
// ---------------------------------------------------------------------------

fn run_benchmark(bench_args: BenchArgs) -> anyhow::Result<()> {
    let args = &bench_args.inner;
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
    let vb =
        unsafe { candle_nn::VarBuilder::from_mmaped_safetensors(&[model_path], DType::F32, &device)? };

    let use_onnx_naming = match args.naming {
        Some(NamingConvention::Onnx) => true,
        Some(NamingConvention::Pytorch) => false,
        None => family == ModelFamily::YOLOv8,
    };

    let model =
        ModelFactory::create_with_naming_params(family, task, size, num_classes, vb, use_onnx_naming)?;
    println!("Model loaded on {:?}", device);

    let video_path = bench_args
        .video
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--video is required for benchmark"))?;

    // Warmup: 2 dummy inferences
    println!("Warming up model (2 inferences)...");
    {
        let mut cap = open_video(video_path)?;
        for _ in 0..2 {
            if let Some((image_t, _)) = preprocess_frame(&mut cap, &device)? {
                let _ = model.forward(&image_t)?;
            }
        }
    }

    // Determine which modes to run
    let modes_to_run: Vec<String> = if bench_args.all {
        vec![
            "sequential".to_string(),
            "batched".to_string(),
            "pipeline".to_string(),
            "pipeline-batched".to_string(),
        ]
    } else if !bench_args.modes.is_empty() {
        bench_args.modes.clone()
    } else {
        let result = run_sequential(&model, video_path, &device, false)?;
        print_summary(&result);
        return Ok(());
    };

    let mut aggregated_results: Vec<AggregatedResult> = Vec::new();
    let repeat = bench_args.repeat.max(1);

    // Sequential
    if modes_to_run.iter().any(|m| m == "sequential") {
        let mut avg_ms_runs = Vec::new();
        let mut representative = None;
        for run_i in 0..repeat {
            if repeat > 1 {
                println!(">>> Running: sequential (run {}/{})", run_i + 1, repeat);
            } else {
                println!(">>> Running: sequential");
            }
            let r = run_sequential(&model, video_path, &device, true)?;
            println!(
                "    Done: {} frames in {:.1}s",
                r.frame_count, r.wall_elapsed_secs
            );
            avg_ms_runs.push(r.avg_ms());
            if representative.is_none() {
                representative = Some(r);
            }
        }
        aggregated_results.push(AggregatedResult {
            representative: representative.unwrap(),
            avg_ms_runs,
        });
    }

    // Batched with various sizes
    if modes_to_run.iter().any(|m| m == "batched") {
        for &bs in &bench_args.batch_sizes {
            let mode_name = format!("batched-{bs}");
            let mut avg_ms_runs = Vec::new();
            let mut representative = None;
            for run_i in 0..repeat {
                if repeat > 1 {
                    println!(">>> Running: {mode_name} (run {}/{})", run_i + 1, repeat);
                } else {
                    println!(">>> Running: {mode_name}");
                }
                let r = run_batched(&model, video_path, &device, bs, true)?;
                println!(
                    "    Done: {} frames in {:.1}s",
                    r.frame_count, r.wall_elapsed_secs
                );
                avg_ms_runs.push(r.avg_ms());
                if representative.is_none() {
                    representative = Some(r);
                }
            }
            aggregated_results.push(AggregatedResult {
                representative: representative.unwrap(),
                avg_ms_runs,
            });
        }
    }

    // Pipeline
    if modes_to_run.iter().any(|m| m == "pipeline") {
        let mut avg_ms_runs = Vec::new();
        let mut representative = None;
        for run_i in 0..repeat {
            if repeat > 1 {
                println!(">>> Running: pipeline (run {}/{})", run_i + 1, repeat);
            } else {
                println!(">>> Running: pipeline");
            }
            let r = run_pipeline(&model, video_path, &device, true)?;
            println!(
                "    Done: {} frames in {:.1}s",
                r.frame_count, r.wall_elapsed_secs
            );
            avg_ms_runs.push(r.avg_ms());
            if representative.is_none() {
                representative = Some(r);
            }
        }
        aggregated_results.push(AggregatedResult {
            representative: representative.unwrap(),
            avg_ms_runs,
        });
    }

    // Pipeline + batched
    if modes_to_run.iter().any(|m| m == "pipeline-batched") {
        for &bs in &bench_args.batch_sizes {
            let mode_name = format!("pipeline-batched-{bs}");
            let mut avg_ms_runs = Vec::new();
            let mut representative = None;
            for run_i in 0..repeat {
                if repeat > 1 {
                    println!(">>> Running: {mode_name} (run {}/{})", run_i + 1, repeat);
                } else {
                    println!(">>> Running: {mode_name}");
                }
                let r = run_pipeline_batched(&model, video_path, &device, bs, true)?;
                println!(
                    "    Done: {} frames in {:.1}s",
                    r.frame_count, r.wall_elapsed_secs
                );
                avg_ms_runs.push(r.avg_ms());
                if representative.is_none() {
                    representative = Some(r);
                }
            }
            aggregated_results.push(AggregatedResult {
                representative: representative.unwrap(),
                avg_ms_runs,
            });
        }
    }

    print_comparison_table(&aggregated_results);

    Ok(())
}

fn main() -> anyhow::Result<()> {
    let bench_args = BenchArgs::parse();
    run_benchmark(bench_args)
}
