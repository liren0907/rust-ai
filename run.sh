#!/bin/bash


# # YOLO11 models
# cargo run --release -- --model yolo11n.safetensors --which n --version v11 --task detect assets/bike.jpg
# cargo run --release -- --model yolo11s.safetensors --which s --version v11 --task detect assets/bike.jpg
# cargo run --release -- --model yolo11m.safetensors --which m --version v11 --task detect assets/bike.jpg
# cargo run --release -- --model yolo11l.safetensors --which l --version v11 --task detect assets/bike.jpg
# cargo run --release -- --model yolo11x.safetensors --which x --version v11 --task detect assets/bike.jpg

# cargo run --release -- --model yolo11n-pose.safetensors --which n --version v11 --task pose assets/bike.jpg
# cargo run --release -- --model yolo11s-pose.safetensors --which s --version v11 --task pose assets/bike.jpg
# cargo run --release -- --model yolo11m-pose.safetensors --which m --version v11 --task pose assets/bike.jpg
# cargo run --release -- --model yolo11l-pose.safetensors --which l --version v11 --task pose assets/bike.jpg
# cargo run --release -- --model yolo11x-pose.safetensors --which x --version v11 --task pose assets/bike.jpg

# cargo run --release -- --model yolo11n-seg.safetensors --which n --version v11 --task segment assets/bike.jpg
# cargo run --release -- --model yolo11s-seg.safetensors --which s --version v11 --task segment assets/bike.jpg
# cargo run --release -- --model yolo11m-seg.safetensors --which m --version v11 --task segment assets/bike.jpg
# cargo run --release -- --model yolo11l-seg.safetensors --which l --version v11 --task segment assets/bike.jpg
# cargo run --release -- --model yolo11x-seg.safetensors --which x --version v11 --task segment assets/bike.jpg


# YOLOv8 models
# cargo run --release -- --model yolov8s.safetensors --which s --version v8 --task detect --naming onnx assets/bike.jpg
# cargo run --release -- --model model_outputs/yolov8s_from_onnx.safetensors --which s --version v8 --task detect --naming onnx --confidence-threshold 0.25 assets/bike.jpg


# Model weight from Hugging Face
# cargo run --release -- --model model_weight/huggingface/yolov8s.safetensors --which s --version v8 --task detect assets/bike.jpg

# ultralytics-rs
# cargo run --bin ultralytics-rs

# safetensors-converter
# cargo run --bin safetensors-converter -- inspect model_outputs_new/yolov8s_from_onnx.safetensors --output-file yolov8s_from_onnx_bn_inspect.txt

# Display help
# cargo run -- --help
# Run detection on a sample image
# cargo run -- --model model_weight/yolov8s.safetensors --image assets/bike.jpg
# Run live camera detection (requires OpenCV)
# cargo run -- --model model_weight/yolov8s.safetensors --live
# RUSTFLAGS="-C target-cpu=native" cargo run --release -- --model model_weight/yolov8s_from_huggingface.safetensors --video data/test_short.mp4

# Benchmark (inference-only FPS, no display)
RUSTFLAGS="-C target-cpu=native" cargo run --bin benchmark --release -- --model model_weight/yolov8s_from_huggingface.safetensors --video data/test_short.mp4
