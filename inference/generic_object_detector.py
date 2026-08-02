"""
Generic object detector for hazard classes that RDD2022 has no data for at
all: animals and vehicles on/near the road. Uses a standard COCO-pretrained
YOLO checkpoint (via ultralytics) rather than the project's own trained
RDD2022 model -- this file does not touch inference/detector.py or its
weights in any way.

Requires internet on first use to download the COCO checkpoint (e.g.
"yolov8n.pt"), exactly like MiDaS in perception/depth_estimator.py. If
that download fails, construction fails loudly via `.load_error` rather
than silently returning fake detections -- callers must check
`.is_available` and skip this detector if it's False (see
inference/multi_hazard_detector.py).

Important, honest caveat: from a single image or a single video frame,
there is no way to know whether a detected vehicle is actually STOPPED
versus moving -- that requires tracking it across frames (a later phase,
DeepSORT). Every "Vehicle" detection here therefore carries
motion_status="unknown_single_frame" rather than a real stopped/moving
classification the spec asked for. Don't read "Vehicle Ahead" in the
current alert output as "confirmed stopped vehicle" -- it isn't yet.
"""
import numpy as np

# COCO class names (as reported by ultralytics' pretrained checkpoints)
# mapped into this project's two generic hazard categories. Everything
# else COCO can detect (person, traffic light, bench, etc.) is ignored --
# not part of what was asked for here.
COCO_ANIMAL_CLASSES = {"bird", "cat", "dog", "horse", "sheep", "cow",
                        "elephant", "bear", "zebra", "giraffe"}
COCO_VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "bicycle"}


class GenericObjectDetector:
    """Lazy-loading COCO YOLO wrapper, mirroring the pattern used by
    perception/depth_estimator.DepthEstimator (graceful failure, no
    fabricated results if the checkpoint can't be loaded)."""

    def __init__(self, weights: str = "yolov8n.pt", conf_threshold: float = 0.4):
        self.weights = weights
        self.conf_threshold = conf_threshold
        self.model = None
        self.load_error = None
        try:
            from ultralytics import YOLO
            self.model = YOLO(weights)  # downloads the COCO checkpoint on first use
        except Exception as e:  # noqa: BLE001
            self.load_error = str(e)

    @property
    def is_available(self) -> bool:
        return self.model is not None

    def detect(self, bgr_image: np.ndarray):
        """Returns a list of dicts: {cls_id ("ANIMAL"/"VEHICLE"), confidence,
        xmin, ymin, xmax, ymax}, restricted to the two mapped categories
        above -- all other COCO classes in the frame are dropped."""
        if not self.is_available:
            raise RuntimeError(
                f"Generic object detector not loaded (load_error: {self.load_error}). "
                f"Check internet access for the first-run COCO weight download, or "
                f"skip this detector entirely if you don't need Animal/Vehicle detection."
            )
        results = self.model.predict(bgr_image, conf=self.conf_threshold, verbose=False)[0]
        detections = []
        for box in results.boxes:
            cls_idx = int(box.cls[0])
            cls_name = self.model.names.get(cls_idx, "")
            if cls_name in COCO_ANIMAL_CLASSES:
                mapped = "ANIMAL"
            elif cls_name in COCO_VEHICLE_CLASSES:
                mapped = "VEHICLE"
            else:
                continue
            xyxy = box.xyxy[0].tolist()
            detections.append({
                "cls_id": mapped,
                "source_coco_class": cls_name,
                "confidence": float(box.conf[0]),
                "xmin": xyxy[0], "ymin": xyxy[1], "xmax": xyxy[2], "ymax": xyxy[3],
                "motion_status": "unknown_single_frame" if mapped == "VEHICLE" else None,
            })
        return detections
