# rust-ai

An effort to build AI/ML workflows entirely within the Rust ecosystem.

This repository explores what's possible when replacing Python-based AI tooling with native Rust — from model inference to data processing. The [candle](https://github.com/huggingface/candle) framework is the current foundation, providing GPU-accelerated (CUDA & Metal) tensor operations and neural network primitives without a Python dependency.

## Current Focus

- **YOLOv8** — Object detection and pose estimation, ported from [Ultralytics](https://github.com/ultralytics/ultralytics)
- **Model conversion** — ONNX to safetensors tooling
- **Real-time inference** — Live camera and video processing via OpenCV

## Why Rust?

- Single binary deployment with no runtime dependencies
- Native GPU support (CUDA, Metal) without Python/CUDA toolkit overhead
- Memory safety and performance by default
- WebAssembly target for browser-based inference

## Status

Early stage — actively reorganizing and expanding. More models and tasks coming soon.
