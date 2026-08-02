"""
Train YOLOv8 or YOLOv11 on the converted RDD2022 Czech dataset.

Requires: pip install ultralytics  (needs a GPU or CPU with enough RAM/disk;
this could NOT be executed inside the build sandbox used to create this
project -- see docs/LIMITATIONS.md. Run this on your own machine/Colab.)

Usage:
    python training/train_yolo.py --model yolov8n.pt --epochs 100
    python training/train_yolo.py --model yolo11n.pt --epochs 100
"""
import argparse
import os
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolov8n.pt",
                         help="Base weights: yolov8n.pt / yolov8s.pt / yolo11n.pt / yolo11s.pt etc.")
    parser.add_argument("--data", default="datasets/yolo_format/data.yaml")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--optimizer", default="auto")
    parser.add_argument("--project", default="outputs/runs")
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    run_name = args.name or os.path.splitext(os.path.basename(args.model))[0]

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr0,
        optimizer=args.optimizer,
        project=args.project,
        name=run_name,
        patience=20,
        exist_ok=True,
    )

    # copy best weights to the standard weights/ folder for downstream use
    best_pt = os.path.join(args.project, run_name, "weights", "best.pt")
    os.makedirs("weights", exist_ok=True)
    if os.path.exists(best_pt):
        import shutil
        dst = f"weights/{run_name}_best.pt"
        shutil.copyfile(best_pt, dst)
        print(f"Saved best weights to {dst}")
    else:
        print("WARNING: best.pt not found -- check training logs above.")


if __name__ == "__main__":
    main()
