"""Self-check script for seminar submissions.

Usage:
    python check_submission.py path/to/group_X
    python check_submission.py path/to/group_X --save-outputs example_masks
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
JUNK_DIRS = {".venv", "venv", "env", "__pycache__", ".git", ".ipynb_checkpoints"}
BAD_REQ_TOKENS = (
    "pywin32",
    "pywinpty",
    "pyobjc",
    "appnope",
    "tensorflow-macos",
    "tensorflow-metal",
    "google-colab",
    "@ file://",
    "conda-meta",
)
WRONG_PYPI_NAMES = {
    "cv2": "opencv-python",
    "pil": "pillow",
    "sklearn": "scikit-learn",
    "yaml": "pyyaml",
}
VALID_MASK_MODES = {"L", "1", "I;16", "I"}

DEFAULT_EXAMPLE_DIR = Path(__file__).resolve().parent / "example_images"


def check_requirements(req_path: Path, warnings: list[str]) -> None:
    text = req_path.read_text(encoding="utf-8", errors="replace")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        warnings.append("code/requirements.txt has no uncommented package entries.")
        return

    has_extra_index = any(ln.startswith(("--extra-index-url", "--index-url", "-i ")) for ln in lines)
    pkg_lines = [ln for ln in lines if not ln.startswith("-")]
    if len(pkg_lines) > 40:
        warnings.append(
            f"code/requirements.txt has {len(pkg_lines)} packages; looks like a raw `pip freeze`—"
            "prefer listing only what predict.py imports."
        )

    for line in pkg_lines:
        lower = line.lower()
        for token in BAD_REQ_TOKENS:
            if token in lower:
                warnings.append(
                    f"code/requirements.txt contains '{line}' which may fail on Linux."
                )
        if not has_extra_index and re.search(r"\+(cu\d+|cpu)\b", lower):
            warnings.append(
                f"code/requirements.txt contains local CUDA/CPU tag '{line}'; "
                "remove the '+cu...'/'+cpu' suffix so pip can install it on Linux."
            )
        pkg_name = re.split(r"[=<>!~;\s\[]", lower, maxsplit=1)[0]
        if pkg_name in WRONG_PYPI_NAMES:
            warnings.append(
                f"code/requirements.txt lists '{pkg_name}'; did you mean '{WRONG_PYPI_NAMES[pkg_name]}'?"
            )


def has_any_file(folder: Path) -> bool:
    for _, _, filenames in os.walk(folder):
        if any(name != ".gitkeep" for name in filenames):
            return True
    return False


def find_junk_dirs(root: Path) -> list[Path]:
    found: list[Path] = []
    for dirpath, dirnames, _ in os.walk(root):
        junk_here = [d for d in dirnames if d in JUNK_DIRS]
        for d in sorted(junk_here):
            found.append((Path(dirpath) / d).relative_to(root))
        # Prune junk dirs and data/ to avoid scanning huge directory trees.
        dirnames[:] = [d for d in dirnames if d not in JUNK_DIRS]
    return found


def check_structure(sub_dir: Path, errors: list[str], warnings: list[str]) -> Path | None:
    if not sub_dir.is_dir():
        errors.append(f"Submission path is not a directory: {sub_dir}")
        return None

    code_dir = sub_dir / "code"
    predict_py = code_dir / "predict.py"
    req_txt = code_dir / "requirements.txt"
    readme = code_dir / "README.md"
    ckpt_dir = sub_dir / "checkpoint"
    data_dir = sub_dir / "data"

    if not predict_py.is_file():
        errors.append("Missing required file: code/predict.py")
    if not req_txt.is_file():
        errors.append("Missing required file: code/requirements.txt")
    else:
        check_requirements(req_txt, warnings)
    if not readme.is_file() or not readme.read_text(encoding="utf-8", errors="replace").strip():
        errors.append("Missing or empty required file: code/README.md")

    for name, folder in [("checkpoint", ckpt_dir), ("data", data_dir)]:
        if not folder.is_dir():
            warnings.append(f"Missing folder: {name}/")
        elif not has_any_file(folder):
            warnings.append(f"Folder '{name}/' has no files yet.")

    found_junk = find_junk_dirs(sub_dir)
    if found_junk:
        warnings.append(
            "Consider removing unneeded folders before uploading: "
            + ", ".join(str(p) for p in found_junk[:5])
        )

    return predict_py if predict_py.is_file() else None


def load_test_specs(images_dir: Path) -> list[tuple[Path, int, int]]:
    image_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    specs: list[tuple[Path, int, int]] = []
    for path in image_paths:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            w, h = img.size
        specs.append((path, w, h))
    return specs


def check_inference(
    predict_py: Path,
    images_dir: Path,
    save_outputs: Path | None,
    errors: list[str],
    warnings: list[str],
) -> None:
    if not images_dir.is_dir():
        errors.append(f"Test images directory does not exist: {images_dir}")
        return

    specs = load_test_specs(images_dir)
    if not specs:
        errors.append(f"No test images found in {images_dir}")
        return

    with tempfile.TemporaryDirectory(prefix="smurf_check_") as tmp:
        tmp_path = Path(tmp)
        out_dir = save_outputs.resolve() if save_outputs else tmp_path / "outputs"
        if save_outputs and out_dir.exists():
            for img_path, _, _ in specs:
                (out_dir / f"{img_path.stem}.png").unlink(missing_ok=True)

        cmd = [
            sys.executable,
            str(predict_py.resolve()),
            "--input-dir",
            str(images_dir.resolve()),
            "--output-dir",
            str(out_dir),
        ]
        print(f"Running: {' '.join(cmd)}")
        t0 = time.perf_counter()
        # Run from tmp_path so hardcoded relative paths fail early.
        proc = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)
        elapsed = time.perf_counter() - t0

        if proc.returncode != 0:
            errors.append(
                f"predict.py exited with code {proc.returncode}.\n"
                f"--- stdout ---\n{proc.stdout.strip()}\n"
                f"--- stderr ---\n{proc.stderr.strip()}"
            )
            return

        print(f"Inference finished on {len(specs)} images in {elapsed:.2f}s.")
        if elapsed > 60:
            warnings.append(
                f"Inference took {elapsed:.1f}s for {len(specs)} images "
                "(if you ran on CPU, GPU evaluation will be faster; otherwise check runtime for ~100 images)."
            )

        all_zero = True
        low_contrast_saved = False
        missing_any = False

        for img_path, w, h in specs:
            expected_name = f"{img_path.stem}.png"
            out_file = out_dir / expected_name
            if not out_file.is_file():
                errors.append(f"Missing expected output mask: {expected_name}")
                missing_any = True
                continue

            try:
                with Image.open(out_file) as img:
                    fmt = img.format
                    mode = img.mode
                    arr = np.array(img)
            except Exception as exc:
                errors.append(f"{expected_name}: could not open image ({exc}).")
                continue

            if fmt != "PNG":
                errors.append(f"{expected_name}: expected PNG format, got {fmt}.")
            if mode not in VALID_MASK_MODES or arr.ndim != 2:
                errors.append(
                    f"{expected_name}: expected single-channel grayscale PNG (mode in {sorted(VALID_MASK_MODES)}), "
                    f"got mode={mode!r}, shape={arr.shape} (do not save RGB/RGBA/palette images or use plt.imsave)."
                )
                continue

            if arr.shape != (h, w):
                errors.append(
                    f"{expected_name}: expected shape {(h, w)} (H, W), got {arr.shape}."
                )
                continue

            if not (np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_):
                errors.append(f"{expected_name}: expected integer or boolean dtype, got {arr.dtype}.")
                continue

            arr_i64 = arr.astype(np.int64)
            uniq = np.unique(arr_i64)
            if uniq.min() < 0:
                errors.append(f"{expected_name}: mask contains negative values (min={uniq.min()}).")
            max_val = int(uniq.max())
            if max_val > 0:
                all_zero = False
                if save_outputs and max_val <= 10:
                    low_contrast_saved = True

            fg_pct = 100.0 * float((arr_i64 > 0).mean())
            preview = uniq[:10].tolist()
            suffix = "..." if len(uniq) > 10 else ""
            print(
                f"  OK  {expected_name}: shape={arr.shape}, dtype={arr.dtype}, "
                f"fg={fg_pct:.1f}%, unique={preview}{suffix}"
            )

        if missing_any and out_dir.is_dir():
            actual = sorted(p.name for p in out_dir.iterdir() if p.is_file())
            errors.append(f"Files actually found in output dir: {actual[:10]}")

        if all_zero:
            warnings.append(
                "All predicted masks were all-zero "
                "(expected only for the unmodified starter template—check your model if you already plugged it in)."
            )
        if save_outputs:
            print(f"\nSaved predicted masks to: {out_dir}")
            if low_contrast_saved:
                print(
                    "Note: Your masks use small pixel values (<= 10), which look almost black in "
                    "standard image viewers even when valid (using 0 and 255 makes visual inspection easier)."
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a Smurf seminar submission folder.")
    parser.add_argument("submission_dir", type=Path, help="Path to your group_X folder.")
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=DEFAULT_EXAMPLE_DIR,
        help="Directory of test images to run inference on (default: example_images/).",
    )
    parser.add_argument(
        "--save-outputs",
        type=Path,
        default=None,
        help="Optional directory to keep the predicted masks for visual inspection.",
    )
    args = parser.parse_args()

    errors: list[str] = []
    warnings: list[str] = []

    predict_py = check_structure(args.submission_dir, errors, warnings)
    if predict_py is not None:
        check_inference(predict_py, args.images_dir, args.save_outputs, errors, warnings)

    print()
    for w in warnings:
        print(f"[WARN]  {w}")
    for e in errors:
        print(f"[ERROR] {e}")

    if errors:
        print("\nFAILED: Please fix the errors above before uploading.")
        sys.exit(1)

    print("\nPASSED: Submission format and inference interface look good!")


if __name__ == "__main__":
    main()
