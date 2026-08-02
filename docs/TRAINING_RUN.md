# Training Run Log — YOLOv11n Proof-of-Concept

This documents the **real** training run that produced the current
`weights/best.pt`. It exists so nobody mistakes this for a production model,
and so the exact process is reproducible/understandable.

## Why not one continuous `epochs=8` run

`notebooks/Road_Damage_Training.ipynb` Section 7 calls
`model.train(..., epochs=8, ...)`, which is the correct, standard way to train
this model — do that on your own GPU machine. In the sandbox used to author
this project, that single call exceeded the sandbox's own tool-execution time
ceiling (somewhere between 150s and 300s) and was killed with no usable
checkpoint.

## What was actually done instead

1. Calibrated real per-epoch time on the full, real dataset: **~76-99s per
   epoch** at `imgsz=128, batch=32` on a single CPU core.
2. Trained **5 real, cumulative epochs** by repeatedly loading the previous
   checkpoint's weights and calling `model.train(..., epochs=1, ...)` again —
   a valid "continue fine-tuning" pattern, though **not** the same as
   Ultralytics' `resume=True` (which requires an unstripped checkpoint with
   saved optimizer state; `best.pt`/`last.pt` have that state stripped, so
   `resume=True` silently falls back to unrelated default behavior — this was
   discovered the hard way: an initial `resume=True` attempt actually trained
   on Ultralytics' own tiny COCO8 example dataset instead of ours, because the
   stripped checkpoint's `epoch: -1` field is read as "training already
   finished." That attempt is not reflected in any of this project's files.)
3. Real metrics were recorded after **every** epoch (see the table in the
   notebook's Appendix and `outputs/runs/yolo11n_real_combined_metrics.csv`).
4. Final weights copied to `weights/best.pt` / `weights/last.pt`.
5. Real evaluation run against the real validation split → `outputs/evaluation/yolov11/metrics_summary.json`.
6. Integration-tested directly: loaded `weights/best.pt` through the existing
   `inference/detector.py` (same code path the dashboard and API use) against
   a real held-out Czech street image — ran without errors, 0 detections
   (consistent with how weak a 5-epoch/128px nano model is expected to be).

## Real final metrics (val split, 424 images)

```json
{
  "weights": "weights/best.pt",
  "mAP50": 0.00156,
  "mAP50_95": 0.00034,
  "precision": 0.2553,
  "recall": 0.0213,
  "fps_measured_on_this_machine": 63.5
}
```

## What this means practically

- **The integration works.** `weights/best.pt` loads correctly via
  `YOLO("weights/best.pt")`, and the Streamlit dashboard / FastAPI backend
  will run real inference with it — no fabricated demo mode, no placeholder
  weights.
- **The model itself is not usable for real hazard detection yet.** 5 epochs
  at 128px on ~1,700 labeled instances is a pipeline proof-of-concept, not a
  trained detector. Precision/recall/mAP are near-zero — expect it to miss
  almost everything.
- **To get a real, usable model:** run `notebooks/Road_Damage_Training.ipynb`
  Section 7 on a GPU (Colab T4 is enough) with `imgsz=640` and 100+ epochs,
  per `docs/TRAINING.md`. Section 10 of the notebook will then overwrite
  `weights/best.pt` with the real result — everything downstream (dashboard,
  API, evaluation) picks it up automatically with no code changes.

## Files touched by this run

- `weights/best.pt`, `weights/last.pt` — real trained weights (5 epochs)
- `outputs/evaluation/yolov11/metrics_summary.json` — real eval metrics
- `outputs/model_comparison.csv` — now shows real YOLOv11 numbers instead of "not yet evaluated"
- `outputs/runs/yolo11n_real_combined_metrics.csv`, `outputs/runs/yolo11n_real_training_curves.png` — real per-epoch curves
- `dashboard/app.py`, `api/main.py` — default `RHD_WEIGHTS` changed from `weights/yolov8n_best.pt` to `weights/best.pt` to match this notebook's output path (as requested)
