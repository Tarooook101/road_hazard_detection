# Training Guide

All training scripts read from `datasets/yolo_format/` (YOLO models) or
directly from `datasets/Czech/.../xmls` (torchvision models), using the
train/val split fixed by `preprocessing/03_convert_and_split.py`
(seed=42, 15% val).

## YOLOv8 / YOLOv11

```bash
python training/train_yolo.py --model yolov8n.pt  --epochs 100 --imgsz 640 --batch 16
python training/train_yolo.py --model yolo11n.pt  --epochs 100 --imgsz 640 --batch 16
```
Key hyperparameters exposed: `--epochs`, `--imgsz`, `--batch`, `--lr0`, `--optimizer`.
Ultralytics handles augmentation (mosaic, flip, HSV jitter) and the LR
scheduler internally; override via `model.train(**kwargs)` in the script
if you need finer control.

## Faster R-CNN (torchvision, ResNet50-FPN)

```bash
python training/train_faster_rcnn.py --epochs 30 --batch 4 --lr 0.005
```
Uses SGD + StepLR (decay x0.1 every 10 epochs). Batch size is small by
default because Faster R-CNN is memory-hungry; raise it if your GPU allows.

## SSD-MobileNetV3 (torchvision, SSDLite320)

```bash
python training/train_ssd_mobilenet.py --epochs 30 --batch 8 --lr 0.001
```
Uses Adam + CosineAnnealingLR. This is the lightest model, best suited to
in-vehicle/embedded deployment (Jetson Nano-class hardware).

## Hyperparameter tuning

Each script accepts CLI overrides for LR, batch size, epochs, weight decay.
For a more systematic sweep, wrap the script in a loop or use a tool like
Optuna/Ray Tune — not bundled here to avoid adding dependencies you may not want.

## Notes

- None of these were run to completion in the build sandbox (no GPU, and
  installing `torch`/`ultralytics` hit a disk-space limit there — see
  `docs/LIMITATIONS.md`). Run them yourself on a GPU machine or Colab.
