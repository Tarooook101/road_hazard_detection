# Limitations & What Was Actually Run

> **Update:** as of `notebooks/Road_Damage_Training.ipynb`, a real (if weak)
> trained model now exists at `weights/best.pt` — a 5-epoch CPU-only
> proof-of-concept. See `docs/TRAINING_RUN.md` for exactly how it was trained
> and its real (near-zero) accuracy. The sections below describe the
> original state before that notebook was added; they're kept for history.

This document exists because the project brief explicitly forbids fabricated
metrics, fabricated weights, and fabricated results. Here is a precise
account of what was executed for real, in the sandbox that built this
project, versus what is provided as ready-to-run code for you to execute
on your own machine.

## Executed for real (in this build)

| Step | Status | Evidence |
|---|---|---|
| Dataset ingestion (RDD2022 Czech, uploaded by you) | ✅ Ran | `outputs/dataset_summary.json` |
| Corruption / duplicate / missing-file checks | ✅ Ran | 0 corrupted, 0 duplicates, 0 missing pairs found |
| Class distribution, box statistics | ✅ Ran, real numbers | D00: 988, D10: 399, D40: 197, D20: 161 instances |
| EDA plots (class dist, box area, objects/image, sample grid) | ✅ Ran on real images | `outputs/eda/*.png` |
| VOC→YOLO conversion + train/val split | ✅ Ran | `datasets/yolo_format/`, `outputs/preprocessing_summary.json` |
| Model training (YOLOv8/v11, Faster R-CNN, SSD-MobileNet) | ⚠️ YOLOv11 partially run (see `docs/TRAINING_RUN.md`); others not run | 5 real CPU epochs, weak accuracy |
| Evaluation metrics (mAP, precision, recall, FPS, confusion matrix) | ⚠️ Real for YOLOv11, others pending | `outputs/model_comparison.csv` shows real YOLOv11 numbers, "not yet evaluated" for the rest |
| Trained weights (`weights/*.pt`) | ⚠️ `weights/best.pt` exists (weak, 5-epoch) | see `docs/TRAINING_RUN.md` for honest accuracy numbers |

## Why training wasn't run in this sandbox

1. **No GPU.** The build environment is CPU-only.
2. **Disk space.** Installing `torch`/`ultralytics` from PyPI pulls several GB
   of bundled CUDA libraries even for CPU-only use, and this sandbox had
   only ~2.7 GB free — the `pip install` failed with `ENOSPC`.
3. Even with disk freed, CPU training of 4 architectures to convergence on
   2,405 real training images would take many hours, which isn't practical
   inside a single chat session.

Rather than fake `best.pt` files or invent an mAP score, every script that
depends on training or GPU inference is written to **fail loudly** if
weights don't exist (see `inference/detector.py`), and `evaluation/compare_models.py`
reports `"not yet evaluated"` per model instead of a number.

## What you need to do to get real results

```bash
pip install -r requirements.txt

# Train one or more models on the real, already-preprocessed data:
python training/train_yolo.py --model yolov8n.pt --epochs 100
python training/train_yolo.py --model yolo11n.pt --epochs 100
python training/train_faster_rcnn.py --epochs 30
python training/train_ssd_mobilenet.py --epochs 30

# Evaluate (produces real mAP/precision/recall/FPS on the real val split):
python evaluation/evaluate_yolo.py --weights weights/yolov8n_best.pt
python evaluation/compare_models.py
```

A GPU (even a free Colab T4) is strongly recommended — it will cut YOLO
training from hours to minutes.

## Dataset coverage note

You uploaded only the **Czech** subset of RDD2022 (2,829 train / 709 test
images). The full RDD2022 release also includes Japan, India, Norway, and
the United States. This project only reflects what you actually gave it —
if you want the model to generalize across countries, upload the other
subsets and re-run `preprocessing/03_convert_and_split.py` (it will need a
small extension to merge multiple country folders; not yet written since
it wasn't part of the current input).

The official RDD2022 **test** split (709 images) ships with **no ground-truth
annotations** — this is a property of the dataset itself, not something we
removed. It's usable for qualitative/visual inference demos only, never for
computing accuracy metrics.
