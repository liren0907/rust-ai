"""Debug YOLO11s layer-by-layer to compare with Rust."""
import torch
import numpy as np
from pathlib import Path
from ultralytics import YOLO

MODEL = Path(__file__).parent / "yolo11s.pt"
IMAGE = Path(__file__).parent.parent / "references" / "candle_tutorial" / "assets" / "football.jpg"


def main():
    model = YOLO(str(MODEL))
    nn_model = model.model.model  # the actual nn.Module sequential

    # Prepare input exactly like Rust: letterbox to 640x640, normalize
    from PIL import Image
    img = Image.open(str(IMAGE)).convert("RGB")
    orig_w, orig_h = img.size
    print(f"Original image: {orig_w}x{orig_h}")

    # Letterbox resize matching Rust
    scale = min(640 / orig_w, 640 / orig_h)
    new_w = round(orig_w * scale)
    new_h = round(orig_h * scale)
    pad_w = (640 - new_w) // 2
    pad_h = (640 - new_h) // 2
    print(f"Resize to {new_w}x{new_h}, pad ({pad_w}, {pad_h})")

    img_resized = img.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("RGB", (640, 640), (114, 114, 114))
    canvas.paste(img_resized, (pad_w, pad_h))

    # Convert to tensor
    arr = np.array(canvas).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    print(f"Input tensor shape: {tensor.shape}, range: [{tensor.min():.3f}, {tensor.max():.3f}]")

    # Run through backbone layers one by one
    x = tensor
    layer_names = [
        "0: Conv", "1: Conv", "2: C3k2", "3: Conv", "4: C3k2",
        "5: Conv", "6: C3k2", "7: Conv", "8: C3k2",
        "9: SPPF", "10: C2PSA"
    ]

    intermediates = {}
    for i, layer in enumerate(nn_model):
        if i <= 10:
            x = layer(x)
            name = layer_names[i] if i < len(layer_names) else f"{i}: {type(layer).__name__}"
            print(f"Layer {name}: shape={list(x.shape)}, mean={x.mean():.6f}, std={x.std():.6f}, min={x.min():.4f}, max={x.max():.4f}")
            intermediates[i] = x
        elif i <= 22:
            # Neck layers need special handling for concat/upsample
            break

    # Save backbone outputs for comparison
    p3 = intermediates[4]  # 1/8 scale
    p4 = intermediates[6]  # 1/16 scale
    p5 = intermediates[10]  # 1/32 scale (after SPPF+C2PSA)
    print(f"\nBackbone outputs:")
    print(f"P3 (model.4): shape={list(p3.shape)}, mean={p3.mean():.6f}, std={p3.std():.6f}")
    print(f"P4 (model.6): shape={list(p4.shape)}, mean={p4.mean():.6f}, std={p4.std():.6f}")
    print(f"P5 (model.10): shape={list(p5.shape)}, mean={p5.mean():.6f}, std={p5.std():.6f}")

    # Now run the full model forward to get raw head output
    # Use model.predict with save=False to get raw predictions
    with torch.no_grad():
        # Run full model
        preds = model.model(tensor)

    if isinstance(preds, (list, tuple)):
        pred = preds[0]
    else:
        pred = preds

    print(f"\nRaw head output: shape={list(pred.shape)}, mean={pred.mean():.6f}, std={pred.std():.6f}")
    print(f"  Box channels [0:4] mean={pred[0, :4].mean():.4f}, std={pred[0, :4].std():.4f}")
    print(f"  Cls channels [4:] mean={pred[0, 4:].mean():.4f}, std={pred[0, 4:].std():.4f}")
    print(f"  Cls min={pred[0, 4:].min():.4f}, max={pred[0, 4:].max():.4f}")

    # Check how many predictions pass 0.25 threshold after sigmoid
    cls_scores = pred[0, 4:]  # already sigmoid'd by the model
    max_scores = cls_scores.max(dim=0).values
    above_thresh = (max_scores > 0.25).sum().item()
    print(f"\n  Predictions above 0.25 threshold: {above_thresh} / {cls_scores.shape[1]}")
    above_05 = (max_scores > 0.5).sum().item()
    print(f"  Predictions above 0.50 threshold: {above_05} / {cls_scores.shape[1]}")
    above_09 = (max_scores > 0.9).sum().item()
    print(f"  Predictions above 0.90 threshold: {above_09} / {cls_scores.shape[1]}")

    # Print top-10 raw predictions
    top_scores, top_indices = max_scores.topk(10)
    top_classes = cls_scores.max(dim=0).indices
    from ultralytics.utils import ops
    print(f"\n  Top 10 raw predictions (before NMS):")
    for score, idx in zip(top_scores, top_indices):
        cls_id = top_classes[idx].item()
        print(f"    idx={idx.item()}: class={model.model.names[cls_id]} score={score.item():.4f}")


if __name__ == "__main__":
    main()
