"""
Build the final model comparison table from each model's real
metrics_summary.json (produced by the individual evaluate_* scripts).
Never fabricates numbers -- if a model hasn't been evaluated yet, it is
listed as "not yet evaluated" rather than given a made-up score.

Usage:
    python evaluation/compare_models.py
"""
import json
import os
import pandas as pd

MODEL_METRIC_FILES = {
    "YOLOv8":        "outputs/evaluation/yolov8/metrics_summary.json",
    "YOLOv11":       "outputs/evaluation/yolov11/metrics_summary.json",
    "Faster R-CNN":  "outputs/evaluation/faster_rcnn/metrics_summary.json",
    "SSD MobileNet": "outputs/evaluation/ssd_mobilenet/metrics_summary.json",
}


def main():
    rows = []
    for model_name, path in MODEL_METRIC_FILES.items():
        if os.path.exists(path):
            with open(path) as f:
                m = json.load(f)
            rows.append({
                "Model": model_name,
                "mAP@50": m.get("mAP50", "-"),
                "mAP@50-95": m.get("mAP50_95", "-"),
                "Precision": m.get("precision", "-"),
                "Recall": m.get("recall", "-"),
                "FPS (measured)": m.get("fps_measured_on_this_machine", "-"),
            })
        else:
            rows.append({
                "Model": model_name,
                "mAP@50": "not yet evaluated",
                "mAP@50-95": "not yet evaluated",
                "Precision": "not yet evaluated",
                "Recall": "not yet evaluated",
                "FPS (measured)": "not yet evaluated",
            })

    df = pd.DataFrame(rows)
    os.makedirs("outputs", exist_ok=True)
    df.to_csv("outputs/model_comparison.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
