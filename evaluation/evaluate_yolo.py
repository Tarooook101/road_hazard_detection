"""
Evaluate a trained YOLO model on the real held-out validation split
(datasets/yolo_format/images/val) and save genuine metrics + plots.

Requires: pip install ultralytics
Usage:
    python evaluation/evaluate_yolo.py --weights weights/yolov8n_best.pt
"""
import argparse
import json
import os
import time
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", default="datasets/yolo_format/data.yaml")
    parser.add_argument("--out", default="outputs/evaluation")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    model = YOLO(args.weights)

    metrics = model.val(data=args.data, split="val", plots=True, project=args.out, name="val_run", exist_ok=True)

    # Real inference speed benchmark on the actual val images
    val_img_dir = "datasets/yolo_format/images/val"
    imgs = [os.path.join(val_img_dir, f) for f in os.listdir(val_img_dir)][:50]
    t0 = time.time()
    for img in imgs:
        model.predict(img, verbose=False)
    elapsed = time.time() - t0
    fps = len(imgs) / elapsed if elapsed > 0 else 0

    summary = {
        "weights": args.weights,
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "fps_measured_on_this_machine": round(fps, 2),
        "note": "FPS depends heavily on hardware (CPU vs GPU); re-measure on your target device.",
    }
    with open(f"{args.out}/metrics_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
