"""Starter template for Smurf mask prediction.

Usage:
    python predict.py --input-dir <images_dir> --output-dir <masks_dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}

# Resolve checkpoint directory relative to this file (works from any working dir).
CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "checkpoint"


def load_model(checkpoint_dir: Path):
    """Load your trained model and move it to the appropriate device."""
    # TODO: Replace with your model loading code.
    # Example (PyTorch):
    #   import torch
    #   device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #   model = ...
    #   model.load_state_dict(torch.load(checkpoint_dir / "best.pt", map_location=device))
    #   model.to(device).eval()
    #   return model
    return None


def predict_mask(model, image: Image.Image) -> np.ndarray:
    """Run inference on a single RGB PIL image and return a 2D integer mask.

    Returns:
        np.ndarray of shape (image.height, image.width) and non-negative integer/bool dtype:
        - 0 for background
        - > 0 for Smurf pixels
    """
    width, height = image.size

    # TODO: Replace with your preprocessing, model inference, and postprocessing.
    # Remember:
    #   1. Wrap PyTorch inference in `with torch.no_grad():` to avoid running out of GPU memory.
    #   2. If you resize the image for inference, resize the mask back to (height, width)
    #      using nearest-neighbor interpolation (Image.NEAREST / cv2.INTER_NEAREST).
    #   3. If no Smurfs are detected, return an all-zero array of shape (height, width).
    mask = np.zeros((height, width), dtype=np.uint8)
    return mask


def to_saveable_mask(mask: np.ndarray, expected_shape: tuple[int, int], name: str) -> np.ndarray:
    if mask.ndim != 2 or mask.shape != expected_shape:
        raise ValueError(f"Mask for {name} has shape {mask.shape}, expected {expected_shape}")
    if mask.dtype == np.bool_:
        return mask.astype(np.uint8) * 255
    if not np.issubdtype(mask.dtype, np.integer):
        raise ValueError(f"Mask for {name} has non-integer dtype {mask.dtype}")
    if mask.min() < 0:
        raise ValueError(f"Mask for {name} contains negative values (min={mask.min()})")
    max_val = int(mask.max())
    if max_val <= 255:
        return mask.astype(np.uint8)
    if max_val <= 65535:
        return mask.astype(np.uint16)
    raise ValueError(f"Mask for {name} has values > 65535 (max={max_val})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Smurf mask prediction.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory with input images.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to save PNG masks.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(
        p for p in args.input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found in {args.input_dir}")

    model = load_model(CHECKPOINT_DIR)

    for img_path in image_paths:
        with Image.open(img_path) as raw_img:
            image = ImageOps.exif_transpose(raw_img).convert("RGB")
        mask = predict_mask(model, image)
        saveable = to_saveable_mask(mask, (image.height, image.width), img_path.name)

        out_path = args.output_dir / f"{img_path.stem}.png"
        Image.fromarray(saveable).save(out_path)


if __name__ == "__main__":
    main()
