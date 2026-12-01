# Smurf Seminar — Submission Guide

**Deadline:** December 22, 2026 (23:59)  
**Upload:** Upload your submission using your group's individual tubCloud link (`https://tubcloud.tu-berlin.de/`).

---

## 1. Required Folder Structure

Start from `starter_template/` and organize your submission as follows:

```text
group_X/
├── code/
│   ├── predict.py          # Required: inference entry point
│   ├── requirements.txt    # Required: Python packages needed for inference
│   ├── README.md           # Required: brief summary of method, data, and setup
│   └── ...                 # Training scripts, notebooks, helper modules
├── checkpoint/
│   └── ...                 # Final model weights only (if applicable)
└── data/
    └── ...                 # Your collected images + annotations (any format)
```

### Upload Tips (tubCloud)
* **Format:** Upload either `group_X.zip` or the `group_X/` folder. If `data/` is large (multiple GB), upload `code` + `checkpoint` (e.g. `group_X_model.zip`) separately from `data` to avoid browser upload timeouts.
* **Keep uploads lean:** Exclude `.venv/`, `venv/`, `__pycache__/`, `.git/`, intermediate checkpoints from earlier epochs, and pre-generated augmented copies of your dataset.

---

## 2. Inference Interface (`code/predict.py`)

We will evaluate your model on a hidden test set of ~100 images by running:

```bash
python code/predict.py --input-dir <path_to_images> --output-dir <path_to_masks>
```

*(If you work in Colab/Jupyter notebooks, make sure your inference code runs standalone via `code/predict.py`.)*

### What Your Script Must Handle
* **Input images:** `.png` RGB images of **varying resolutions** (up to ~`4032 × 3024` or larger), in **both portrait and landscape** orientations.
* **Empty & multi-Smurf scenes:** Test images may contain **0, 1, or multiple Smurfs**. If your model finds no Smurfs, save an all-zero mask (do not crash on zero detections).
* **Output masks:** Create `--output-dir` if it does not exist, and save **one single-channel grayscale `.png`** per input image:
  * **Filename:** Same stem as the input image with `.png` extension (e.g. `img_01.png` -> `img_01.png`).
  * **Dimensions:** Exact same `(height, width)` as the original input image (if you resize internally, resize the mask back).
  * **Pixel values:** Non-negative integer mask where `0` = background and any value `> 0` = Smurf *(tip: using `0` and `255` makes masks easy to inspect in image viewers)*.
  * **No RGB/colormaps:** Save raw grayscale masks with `PIL` or `cv2`—**do not** use `plt.imsave()` or save colored overlays.
* **Relative paths:** Load checkpoints relative to `predict.py` (see `starter_template/code/predict.py`), not hardcoded paths like `/Users/...`, `C:\...`, or `/content/drive/...`.

---

## 3. Environment & Hardware

* **Evaluation machine:** Linux with a CUDA GPU.
* **Device selection:** Use CUDA when available with CPU fallback (e.g. `torch.device("cuda" if torch.cuda.is_available() else "cpu")`). Do not hardcode `mps` or Windows paths.
* **`requirements.txt`:** List all packages needed to run `predict.py`—including packages that come pre-installed in Colab (e.g. `torch`, `torchvision`, `opencv-python`). Avoid dumping a raw `pip freeze` from Windows, macOS, or Colab, as OS-specific or `+cu...` entries fail on Linux. Note your Python version in `code/README.md`.
* **External weights:** Pretrained models and external training data are allowed, but any weights downloaded at inference time must be publicly accessible without logins or API keys (or bundled inside `checkpoint/`).
* **Minor bug-fix policy:** If a small environment or path issue occurs when we run your code on our Linux machine, we will reach out for a quick fix to `predict.py` / `requirements.txt` only (model checkpoints remain frozen as of December 22).

---

## 4. Check Your Submission Before Uploading

Run the provided self-check script on your submission folder before uploading (also works in a Colab cell via `!python ...`):

```bash
python check_submission.py path/to/group_X --save-outputs example_masks
```

This runs your `predict.py` from an external working directory on the sample images in `example_images/` (different resolutions, orientations, and a no-Smurf image) and verifies the folder structure and mask format. Please also **visually inspect** the saved masks in `example_masks/` to confirm they align with the Smurfs (this catches RGB/BGR swaps and orientation bugs), and test `requirements.txt` in a fresh virtual environment if possible.
