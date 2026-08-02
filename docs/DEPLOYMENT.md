# Deployment Guide

## Local (no Docker)
```bash
pip install -r requirements.txt
python app.py api          # FastAPI on :8000
python app.py dashboard     # Streamlit on :8501
```

## Docker
```bash
docker build -t road-hazard-detection .
docker run -p 8000:8000 -p 8501:8501 -v $(pwd)/weights:/app/weights road-hazard-detection
```

## Docker Compose (API + dashboard as separate services)
```bash
docker-compose up --build
```

## Embedded / edge target
For an actual in-vehicle unit, the SSD-MobileNetV3 model
(`training/train_ssd_mobilenet.py`) is the intended candidate — export to
ONNX/TensorRT for a Jetson-class board once trained:
```bash
python -c "import torch; m = torch.load('weights/ssd_mobilenet_best.pt'); ..."
```
(Full export scripting was left out since it depends on your specific
target runtime — happy to add ONNX/TensorRT export once a model is trained.)

## Environment variable
`RHD_WEIGHTS` — path to the `.pt` weights file the API/dashboard should load
(defaults to `weights/yolov8n_best.pt`).
