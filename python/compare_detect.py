"""Compare YOLO11s detection: Python ultralytics baseline."""

from pathlib import Path
from ultralytics import YOLO

MODEL = Path(__file__).parent / "yolo11s.pt"
IMAGE = Path(__file__).parent.parent / "references" / "candle_tutorial" / "assets" / "football.jpg"
OUT_IMAGE = Path(__file__).parent / "football_python.jpg"


def main():
    model = YOLO(str(MODEL))
    results = model.predict(
        source=str(IMAGE),
        conf=0.25,
        iou=0.45,
        imgsz=640,
        verbose=False,
    )
    result = results[0]

    # Extract detections sorted by confidence descending
    boxes = result.boxes
    detections = []
    for i in range(len(boxes)):
        cls_id = int(boxes.cls[i])
        conf = float(boxes.conf[i])
        x1, y1, x2, y2 = boxes.xyxy[i].tolist()
        name = result.names[cls_id]
        detections.append((name, conf, x1, y1, x2, y2))

    detections.sort(key=lambda d: d[1], reverse=True)

    print(f"{'class':<15} {'conf':>6}  {'x1':>7} {'y1':>7} {'x2':>7} {'y2':>7}")
    print("-" * 60)
    for name, conf, x1, y1, x2, y2 in detections:
        print(f"{name:<15} {conf:>6.3f}  {x1:>7.1f} {y1:>7.1f} {x2:>7.1f} {y2:>7.1f}")
    print(f"\nTotal detections: {len(detections)}")

    # Save annotated image
    annotated = result.plot()
    from PIL import Image
    Image.fromarray(annotated[..., ::-1]).save(str(OUT_IMAGE))
    print(f"Annotated image saved to {OUT_IMAGE}")


if __name__ == "__main__":
    main()
