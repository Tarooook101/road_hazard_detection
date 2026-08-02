"""
Unified inference wrapper around a trained YOLO model.
Used by both the FastAPI backend and the Streamlit dashboard so detection
logic lives in exactly one place.

If no trained weights are available yet (e.g. fresh clone before running
training/train_yolo.py), this raises a clear error rather than silently
returning fake detections.
"""
import os
import sys
import time
import cv2
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.severity import Detection, build_alert
from perception.prediction import DEFAULT_EGO_SPEED_KMH

CLASS_NAMES = ["D00", "D10", "D20", "D40"]

# Fixed alert-red used for every bounding box, per the ADAS UI spec.
# #ff3b30 in RGB -> (48, 59, 255) in OpenCV's BGR order.
# Severity is still computed (see utils/severity.py) and shown as a
# color-coded badge in the UI panels/thumbnails -- only the on-image box
# color itself is a constant red so every hazard reads as "pay attention"
# at a glance, the way a real driver-alert overlay would.
BOX_COLOR_BGR = (48, 59, 255)
BOX_THICKNESS = 4


class RoadHazardDetector:
    def __init__(self, weights_path: str, conf_threshold: float = 0.35,
                 ego_speed_kmh: float = DEFAULT_EGO_SPEED_KMH,
                 use_depth: bool = False, depth_model_type: str = "MiDaS_small"):
        """
        ego_speed_kmh: assumed/actual vehicle speed used for time-to-reach
        and collision risk (see utils/severity.build_alert). Defaults to a
        documented assumption -- see docs/PREDICTION.md.

        use_depth: if True, loads a MiDaS depth model (perception/
        depth_estimator.py) to refine distance estimates. Requires internet
        on first run to download MiDaS weights. If loading fails for any
        reason (no internet, no torch.hub access, etc.), this does NOT
        crash the detector -- it logs the failure to self.depth_warning and
        silently falls back to pinhole-only distance, exactly as if
        use_depth=False, consistent with this project's "fail loudly about
        capability, never fabricate results" rule: you'll see the warning,
        but detection still works.
        """
        if not os.path.exists(weights_path):
            raise FileNotFoundError(
                f"No trained weights found at '{weights_path}'. "
                f"Train a model first, e.g.:\n"
                f"  python training/train_yolo.py --model yolov8n.pt --epochs 100\n"
                f"This system does not ship a pretrained/fake model."
            )
        from ultralytics import YOLO
        self.model = YOLO(weights_path)
        self.conf_threshold = conf_threshold
        self.ego_speed_kmh = ego_speed_kmh

        self.depth_estimator = None
        self.depth_warning = None
        if use_depth:
            from perception.depth_estimator import DepthEstimator
            estimator = DepthEstimator(model_type=depth_model_type)
            if estimator.is_available:
                self.depth_estimator = estimator
            else:
                self.depth_warning = (
                    f"MiDaS depth requested but failed to load "
                    f"({estimator.load_error}). Falling back to pinhole-only "
                    f"distance estimates."
                )

    def detect_image(self, image: np.ndarray) -> dict:
        """image: BGR numpy array (as read by cv2.imread). Returns dict with
        annotated image, every alert (all detections, not just the top one),
        per-detection crops (for UI thumbnails), and inference time in ms."""
        h, w = image.shape[:2]
        t0 = time.time()
        results = self.model.predict(image, conf=self.conf_threshold, verbose=False)[0]
        inference_ms = (time.time() - t0) * 1000.0

        # Depth map is computed once per frame (not once per detection) --
        # MiDaS is a full forward pass, so running it per-box would be both
        # wasteful and wrong (each box would see a different depth scale).
        # Computed whenever depth estimation is enabled, regardless of
        # whether this detector found any D00/D10/D20/D40 boxes -- the
        # road-subsidence heuristic (perception/subsidence_detector.py,
        # used by inference/multi_hazard_detector.py) needs a depth map
        # independent of what this detector alone finds.
        depth_map = None
        if self.depth_estimator is not None:
            try:
                depth_map = self.depth_estimator.estimate(image)
            except Exception as e:  # noqa: BLE001
                # Same "degrade, don't crash or fabricate" rule as at load time.
                self.depth_warning = f"MiDaS inference failed on this frame ({e}); using pinhole-only distance."
                depth_map = None

        alerts = []
        crops = []
        annotated = image.copy()
        for i, box in enumerate(results.boxes):
            xyxy = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_idx = int(box.cls[0])
            cls_name = self.model.names.get(cls_idx, str(cls_idx))

            det = Detection(cls_name, conf, xyxy[0], xyxy[1], xyxy[2], xyxy[3], w, h)
            alert = build_alert(det, ego_speed_kmh=self.ego_speed_kmh, depth_map=depth_map)
            alert["detection_id"] = i
            alert["bbox"] = [round(v, 1) for v in xyxy]
            alerts.append(alert)

            p1, p2 = (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3]))
            cv2.rectangle(annotated, p1, p2, BOX_COLOR_BGR, BOX_THICKNESS)
            label = f"{alert['damage_type']} {conf*100:.0f}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            label_y = max(p1[1], th + 10)
            cv2.rectangle(annotated, (p1[0], label_y - th - 10), (p1[0] + tw + 10, label_y), BOX_COLOR_BGR, -1)
            cv2.putText(annotated, label, (p1[0] + 5, label_y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # crop for "Other Detections" thumbnail strip, with small margin
            pad = 10
            x1, y1 = max(int(xyxy[0]) - pad, 0), max(int(xyxy[1]) - pad, 0)
            x2, y2 = min(int(xyxy[2]) + pad, w), min(int(xyxy[3]) + pad, h)
            crops.append(image[y1:y2, x1:x2].copy())

        return {
            "annotated_image": annotated,
            "alerts": alerts,
            "crops": crops,
            "inference_ms": round(inference_ms, 1),
            "depth_warning": self.depth_warning,
            "depth_map": depth_map,
        }

    def detect_video(self, video_path: str, output_path: str, sample_every_n=1,
                      draw_overlay=True, progress_callback=None):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total_frames_hint = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, src_fps, (w, h))

        frame_idx = 0
        all_alerts = []
        pothole_frames = []
        t_start = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % sample_every_n == 0:
                result = self.detect_image(frame)
                frame = result["annotated_image"]
                has_pothole = any(a["damage_code"] == "D40" for a in result["alerts"])
                if result["alerts"]:
                    all_alerts.append({"frame": frame_idx, "alerts": result["alerts"]})
                if has_pothole:
                    pothole_frames.append(frame_idx)

                if draw_overlay:
                    elapsed = time.time() - t_start
                    processing_fps = (frame_idx + 1) / elapsed if elapsed > 0 else 0
                    current_time_s = frame_idx / src_fps
                    overlay_lines = [
                        f"Frame: {frame_idx}" + (f"/{total_frames_hint}" if total_frames_hint else ""),
                        f"Time: {current_time_s:6.2f}s",
                        f"Processing FPS: {processing_fps:5.1f}",
                        f"Inference: {result['inference_ms']:5.1f} ms",
                        f"Detections: {len(result['alerts'])}",
                    ]
                    y = 25
                    for line in overlay_lines:
                        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
                        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
                        y += 22
                    if has_pothole:
                        banner = "!! HAZARD DETECTED - POTHOLE AHEAD !!"
                        cv2.rectangle(frame, (0, h - 40), (w, h), (0, 0, 255), -1)
                        cv2.putText(frame, banner, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            writer.write(frame)
            if progress_callback and total_frames_hint:
                progress_callback(frame_idx, total_frames_hint)
            frame_idx += 1

        cap.release()
        writer.release()
        return {
            "output_path": output_path,
            "total_frames": frame_idx,
            "detections_by_frame": all_alerts,
            "pothole_frames": pothole_frames,
            "avg_fps": round(frame_idx / max(time.time() - t_start, 0.001), 1),
        }

    def detect_webcam_frame(self, frame: np.ndarray) -> dict:
        """Same as detect_image but named separately for clarity in the
        webcam streaming code path (dashboard/api call this per-frame)."""
        return self.detect_image(frame)
