# Smart Road Hazard Detection & Driver Alert System

An AI-powered ADAS (Advanced Driver Assistance System) prototype that
detects road damage — potholes and cracks — from images, video, or a live
camera, and warns the driver in real time with damage type, confidence,
estimated distance, severity, and a spoken alert.

> **New:** `notebooks/Road_Damage_Training.ipynb` adds the full training
> pipeline notebook (dataset analysis → EDA → cleaning → YOLO conversion →
> augmentation → YOLOv11 training → evaluation → export → prediction). A
> real (weak, 5-epoch CPU proof-of-concept) model now exists at
> `weights/best.pt` — see `docs/TRAINING_RUN.md` for honest accuracy numbers
> and how to train a production-quality model on a GPU instead.

> **Renamed:** this project is now branded **RoadGuardian AI** going
> forward (previously RoadGuard AI) — branding/text updated across the
> dashboard, docs, and README; no code structure, APIs, or existing
> functionality changed.

> **New:** Module 1 hazard-detection upgrade — added Animal and Vehicle
> detection (COCO-pretrained YOLO, `inference/generic_object_detector.py`)
> and a road-subsidence depth heuristic (`perception/subsidence_detector.py`),
> composed with the existing, unmodified RDD2022 model via the new
> `inference/multi_hazard_detector.py`. Speed Bump and Debris/Fallen
> Objects are **not** implemented — no usable dataset exists for either.
> See `docs/HAZARD_TAXONOMY.md` for the full, honest breakdown of what's
> trained, what's heuristic, and what's not done and why.

> **New:** added the first piece of a two-stage AI pipeline — a SAFE/UNSAFE
> Road Safety Classifier (`classifier/`, `training/train_classifier.py`)
> that will run before YOLO. Transfer learning across MobileNetV3/
> EfficientNet-B0/B3/ResNet18/50, auto train/val/test split, augmentation,
> class weighting, fine-tuning, EarlyStopping, ReduceLROnPlateau, and full
> metrics/plots export. Implemented in PyTorch (not TensorFlow/Keras) to
> match the rest of this project — see `docs/CLASSIFIER.md` for exactly
> why, what was verified, and what still needs a real run on your machine.
> Nothing in the existing YOLO pipeline, APIs, or dashboard was touched.

> **New:** added an AI Prediction layer — `perception/depth_estimator.py`
> (MiDaS monocular depth) and `perception/prediction.py` (time-to-reach,
> collision risk, safety score, driving recommendations), wired into
> `utils/severity.build_alert()` and `inference/detector.py` as opt-in,
> backward-compatible additions. See `docs/PREDICTION.md` for exactly what
> each number means and doesn't mean, and `tests/test_prediction.py` for
> the (offline, torch-free) unit tests that verify the logic.

> **New:** the dashboard has been restyled as **RoadGuardian AI** (Team NeurHer
> branding, dark glassmorphism UI, red-accent hazard alerts, voice/tone
> alerts, multi-detection thumbnails). See `docs/UI_UPDATE.md` for exactly
> what changed and what's still an honest gap (e.g. no `background.jpg` was
> provided). All original functionality is preserved.

> **Read `docs/LIMITATIONS.md` first.** It states plainly what was actually
> executed on real data during this build (data understanding, cleaning,
> EDA, preprocessing) versus what is provided as complete, ready-to-run
> code that you need to execute yourself (model training, evaluation) —
> because this sandbox has no GPU and hit a disk-space limit installing
> `torch`/`ultralytics`. No metrics, weights, or results are fabricated
> anywhere in this repo.

## Dataset

**RDD2022 — Czech Republic subset**, uploaded by the user (`RDD2022_Czech.zip`).
Real public dataset from the ATR/CRDDC Road Damage Detection challenge.
See `docs/DATASET.md` for full statistics (2,829 train images, 1,745 real
labeled instances across 4 classes, 0 corrupted/duplicate files).

- GitHub: https://github.com/sekilab/RoadDamageDetector
- Paper: https://arxiv.org/abs/2209.08538

## What's been done so far (real, executed, verifiable)

- ✅ Data understanding & integrity checks → `outputs/dataset_summary.json`
- ✅ EDA on the real images/labels → `outputs/eda/*.png`
- ✅ VOC→YOLO conversion + train/val split (seed=42) → `datasets/yolo_format/`

## What's provided but not yet run (needs GPU/your machine)

- Training scripts for YOLOv8, YOLOv11, Faster R-CNN, SSD-MobileNetV3
- Evaluation scripts (real mAP/precision/recall/FPS, no placeholders)
- Model comparison table (currently honestly shows "not yet evaluated")

## Project structure

```
road_hazard_detection/
├── datasets/               Czech/ (original) + yolo_format/ (converted)
├── preprocessing/           01_data_understanding.py, 02_eda.py, 03_convert_and_split.py
├── training/                train_yolo.py, train_faster_rcnn.py, train_ssd_mobilenet.py
├── evaluation/               evaluate_yolo.py, compare_models.py
├── inference/                detector.py (shared by API + dashboard)
├── utils/                    severity.py, voc_dataset.py
├── api/                      main.py (FastAPI)
├── dashboard/                app.py (Streamlit)
├── outputs/                  dataset_summary.json, eda/, runs/, evaluation/
├── weights/                  trained .pt files go here after training
├── docs/                     LIMITATIONS, DATASET, INSTALLATION, TRAINING, API, DEPLOYMENT
├── requirements.txt, Dockerfile, docker-compose.yml, app.py
```

## Quickstart

```bash
pip install -r requirements.txt

# (already done on the provided data, re-run only if you add more data)
python preprocessing/01_data_understanding.py
python preprocessing/02_eda.py
python preprocessing/03_convert_and_split.py

# train (needs GPU for reasonable speed)
python training/train_yolo.py --model yolov8n.pt --epochs 100

# evaluate with real metrics
python evaluation/evaluate_yolo.py --weights weights/yolov8n_best.pt
python evaluation/compare_models.py

# run it
python app.py api          # FastAPI  → http://localhost:8000/docs
python app.py dashboard    # Streamlit → http://localhost:8501
```

## Severity & distance estimation

Documented explicitly as heuristic (not learned — RDD2022 has no distance/
severity ground truth) in `utils/severity.py`: severity combines damage
type, bounding-box size, and confidence; distance uses a flat-road
monocular pinhole approximation from a dashcam-style vertical FOV. Both
are transparent, auditable formulas rather than opaque model outputs.

## License / citation

Please cite the RDD2022 paper (Arya et al., 2022, arXiv:2209.08538) and
the SeKilab RoadDamageDetector repository if you publish results using
this dataset.
