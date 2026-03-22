# rust-ai

An effort to build AI/ML workflows entirely within the Rust ecosystem.

This repository explores what's possible when replacing Python-based AI tooling with native Rust — from model inference to data processing. The [candle](https://github.com/huggingface/candle) framework is the current foundation, providing GPU-accelerated (CUDA & Metal) tensor operations and neural network primitives without a Python dependency.

## Features

- **YOLOv8 / YOLOv11** object detection, pose estimation, and segmentation
- **Multiple backends** — CPU, CUDA (NVIDIA GPU), and Metal (Apple Silicon)
- **Real-time inference** — Live camera and video processing via OpenCV
- **Object tracking** — BotSORT and ByteTrack implementations
- **Model weights** — Safetensors format with automatic download from Hugging Face Hub
- **Validation & metrics** — mAP, confusion matrix, per-class AP evaluation
- **Data augmentation** — Letterbox, HSV, flip, mosaic transforms

## Workspace Structure

| Crate | Description |
|-------|-------------|
| **`rust-ai`** (root) | Main YOLOv8 demo with CLI, inference pipeline, and model definition |
| **`crates/candle-yolo/`** | Modular YOLOv8/v11 implementation with API mode and legacy mode runners |
| **`crates/ultralytics-rs/`** | Full-featured YOLO implementation with object tracking (BotSORT), metrics, validation, and data augmentation |
| **`crates/vision-io/`** | Pure OpenCV wrapper library (capture, convert, draw, display) |
| **`crates/safetensors-converter/`** | Model format inspection and ONNX conversion guidance |

## Supported Models

| Model | Tasks | Sizes |
|-------|-------|-------|
| YOLOv8 | Detect, Pose, Segment | n, s, m, l, x |
| YOLOv11 | Detect, Pose, Segment | n, s, m, l, x |

## Technical Details

- **ML framework:** [candle](https://github.com/huggingface/candle) 0.9.1 (`candle-core`, `candle-nn`, `candle-transformers`)
- **Input size:** 640x640 with aspect-ratio-preserving resize (32-pixel aligned)
- **Detection output:** `[x, y, w, h, class_confidence x 80]` with DFL regression
- **Pose output:** 17 keypoints x 3 (x, y, confidence)
- **Default thresholds:** confidence 0.25, NMS 0.45
- **Model weights:** safetensors format in `model_weight/`; auto-downloads from [`lmz/candle-yolo-v8`](https://huggingface.co/lmz/candle-yolo-v8) on HF Hub
- **OpenCV:** required for `--live` and `--video` modes, accessed exclusively through the `vision-io` crate

## Why Rust?

- Single binary deployment with no runtime dependencies
- Native GPU support (CUDA, Metal) without Python/CUDA toolkit overhead
- Memory safety and performance by default
- WebAssembly target for browser-based inference

## Status

Early stage — actively reorganizing and expanding. More models and tasks coming soon.
