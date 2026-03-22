"""Convert YOLOv11 .pt weights to .safetensors format."""

from pathlib import Path

import safetensors.torch as st
from ultralytics import YOLO

MODEL_DIR = Path(__file__).parent.parent / "model_weight"


def convert(model_name: str) -> None:
    """Download and convert a YOLO11 model to safetensors."""
    print(f"Downloading {model_name}...")
    model = YOLO(model_name)

    state_dict = model.model.state_dict()

    # Show summary
    print(f"  {len(state_dict)} tensors")
    total_params = sum(v.numel() for v in state_dict.values())
    print(f"  {total_params:,} parameters")

    out_name = model_name.replace(".pt", ".safetensors")
    out_path = MODEL_DIR / out_name
    st.save_file(state_dict, str(out_path))
    print(f"  Saved to {out_path}")
    print()


if __name__ == "__main__":
    MODEL_DIR.mkdir(exist_ok=True)

    # Convert YOLOv11s (small) for detection
    convert("yolo11s.pt")
