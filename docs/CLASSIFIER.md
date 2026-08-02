# Road Safety Classifier (Stage 1 of the two-stage pipeline)

Same spirit as `LIMITATIONS.md` and `docs/PREDICTION.md`: this says
plainly what was built, what was verified, and what still needs a real
run on your machine before you can trust its numbers.

## What this is

A binary (SAFE / UNSAFE) image classifier meant to run *before* the
existing YOLO damage detector: if it's confident the road is SAFE, YOLO
is skipped entirely; if UNSAFE (or not confident), YOLO runs as before.
Nothing about the existing YOLO pipeline, APIs, or dashboard pages was
touched to add this — it's a new, separate `classifier/` + `training/`
module.

## Where the training labels come from — read this first

**There is no hand-labeled SAFE/UNSAFE dataset anywhere in this project.**
Per your instruction, labels are derived automatically from the existing
YOLO damage annotations:

- image with **0** annotated damage boxes → **SAFE**
- image with **≥1** annotated damage box → **UNSAFE**

This is a reasonable proxy, but it is *not* the same thing as a human
verifying the road is actually safe — an under-annotated or
partially-labeled image looks identical to a genuinely safe one under this
rule. Classifier quality is therefore bounded by how complete your YOLO
annotations are, not just by the classifier architecture or training
recipe. See `classifier/dataset.py` for the exact logic.

## Why PyTorch instead of TensorFlow/Keras

The spec's `.keras`/`.h5` naming implies TensorFlow. Per your instruction,
this was implemented in **PyTorch/torchvision** instead, to match the rest
of the project (YOLO/Ultralytics/OpenCV are already PyTorch-based —
adding TensorFlow as a second, unrelated deep learning framework would
roughly double the project's ML dependency footprint for one module).

`road_safety_classifier.h5` is still produced, but it is a **raw HDF5
container of the PyTorch weight tensors**, not a Keras SavedModel — it
cannot be opened with `keras.models.load_model()`. See the docstring at
the top of `classifier/h5_io.py` for exactly what's in it and how to load
it back. `road_safety_classifier.pt` (standard PyTorch checkpoint) is the
artifact everything in this project actually loads.

## Architectures

All five requested are implemented in `classifier/architectures.py`:
MobileNetV3-Small/Large, EfficientNet-B0/B3, ResNet18/50 — each with
ImageNet-pretrained weights (downloaded by torchvision on first use;
requires internet once) and a replaced 2-class head.

`--arch mobilenet_v3_small` (the default) is recommended for a small
dataset and for eventual live-camera use (lightest/fastest of the five).
`--arch auto` trains **all five** and keeps whichever gets the best
validation accuracy, per the spec — this is significantly slower since it
runs the full training budget five times.

## Training recipe implemented

- **Transfer learning + fine-tuning**: backbone frozen for
  `--freeze-epochs` (default 5), then unfrozen for end-to-end fine-tuning.
- **Augmentation** (train split only): random resized crop, horizontal
  flip, color jitter, small rotation.
- **Class weighting**: inverse-frequency weights on `CrossEntropyLoss`,
  computed from the actual train-split class balance.
- **EarlyStopping**: monitors validation loss, configurable patience,
  restores best-epoch weights before final evaluation/export.
- **ReduceLROnPlateau**: halves the learning rate when validation loss
  plateaus.
- **Automatic train/val/test split**: stratified by class so a small
  dataset doesn't accidentally end up with zero examples of one class in
  validation or test (verified — see below).

## What was actually verified, and what wasn't

This sandbox has **no PyTorch, no torchvision, no h5py, and no internet
access** — and the project's own `datasets/yolo_format/` folder has label
files but zero images. That means the full training script could not be
executed end-to-end here, and I will not fabricate metrics/plots/model
files to make it look otherwise.

What **was** run for real, in this sandbox:
- `classifier/metrics_utils.py` — every function (accuracy/precision/
  recall/F1/ROC-AUC, confusion matrix plot, ROC plot, training curve plot,
  classification report, JSON export) executed against synthetic
  predictions; all outputs generated and inspected.
- `classifier/dataset.py`'s core logic — label derivation from YOLO
  annotation files, stratified train/val/test splitting, and class-weight
  computation — run against a real synthetic file tree (40 fake images,
  15 with annotations/25 without), confirming: correct SAFE/UNSAFE counts,
  both classes present in every split despite small size, and a higher
  weight assigned to the minority class.
- All new files pass `python -m py_compile` (syntax-valid).

What was **not** and **cannot** be run here: anything touching
`torch`/`torchvision`/`h5py` directly (model construction, the actual
training loop, checkpoint save/load) — those need to run on your machine
with those packages installed. Run a short smoke test first (e.g.
`--epochs 2` on a small subset) before a full run, to catch anything
environment-specific this sandbox couldn't surface.

## Outputs

Running `training/train_classifier.py` creates, if missing:
`models/`, `history/`, `metrics/`, `plots/` — and writes:

```
models/road_safety_classifier.pt
models/road_safety_classifier.h5
history/history.json
metrics/metrics.json
metrics/classification_report.txt
plots/confusion_matrix.png
plots/roc_curve.png
plots/training_plot.png
```

`metrics.json` also records which architecture was selected, the number
of train/val/test samples, and the timestamp — the Model Catalog page
(a later phase) will read this file to populate the classifier's card.

## Next phases (not built yet)

Per the original plan, still to come: the inference-time wrapper that
loads this checkpoint and runs it inside the two-stage app pipeline, the
AI Decision Panel + explainable-AI text + merged Road Safety Score, the
Model Catalog page, Model Comparison charts, and the in-app Training page.
