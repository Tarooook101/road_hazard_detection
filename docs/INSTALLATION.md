# Installation Guide

## 1. Clone / unzip the project, then create an environment

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

A CUDA-capable GPU is strongly recommended for training (not required for
running the dashboard/API once weights exist, though inference will be
slower on CPU).

## 2. Verify the dataset is in place

```
datasets/Czech/train/images/...
datasets/Czech/train/annotations/xmls/...
datasets/Czech/test/images/...
```

If missing, re-run:
```bash
python preprocessing/01_data_understanding.py
python preprocessing/02_eda.py
python preprocessing/03_convert_and_split.py
```

## 3. Train at least one model

```bash
python training/train_yolo.py --model yolov8n.pt --epochs 100
```

## 4. Run the API and/or dashboard

```bash
python app.py api          # http://localhost:8000/docs
python app.py dashboard    # http://localhost:8501
```
