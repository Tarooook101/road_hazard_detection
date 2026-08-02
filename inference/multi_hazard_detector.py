"""
Module 1 upgrade for RoadGuardian AI: combines three independent detectors
into one unified alert list, without modifying any of them internally:

  1. inference.detector.RoadHazardDetector  -- the existing, unchanged
     trained YOLO model (D00/D10/D20/D40: cracks + potholes).
  2. inference.generic_object_detector.GenericObjectDetector -- a
     COCO-pretrained YOLO checkpoint, mapped to ANIMAL/VEHICLE.
  3. perception.subsidence_detector.detect_subsidence -- a classical
     depth-heuristic for road subsidence (no trained model exists for
     this, see that module's docstring).

Two requested hazard classes are intentionally NOT included here because
there is currently no reliable way to detect them:

  - Speed Bump: no labeled dataset available anywhere in this project.
  - Debris / Fallen Objects: no COCO class maps to "generic road debris",
    and RDD2022 doesn't cover it either.

See docs/HAZARD_TAXONOMY.md for the full, honest breakdown of what's
detected, what's heuristic, and what's not implemented and why. Nothing
below fabricates a detection for a class this system can't actually see.
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.detector import RoadHazardDetector
from inference.generic_object_detector import GenericObjectDetector
from perception.subsidence_detector import detect_subsidence
from perception.prediction import DEFAULT_EGO_SPEED_KMH
from utils.severity import Detection, build_alert


class MultiHazardDetector:
    def __init__(self, rdd_weights_path: str, conf_threshold: float = 0.35,
                 ego_speed_kmh: float = DEFAULT_EGO_SPEED_KMH,
                 use_depth: bool = True, depth_model_type: str = "MiDaS_small",
                 use_generic_objects: bool = True, generic_weights: str = "yolov8n.pt",
                 use_subsidence: bool = True):
        """
        use_depth defaults to True here (unlike RoadHazardDetector, where it
        defaults to False) because the subsidence heuristic requires a depth
        map to do anything at all -- set use_depth=False to disable both
        depth-fused distance AND subsidence detection at once.
        """
        self.rdd_detector = RoadHazardDetector(
            rdd_weights_path, conf_threshold=conf_threshold, ego_speed_kmh=ego_speed_kmh,
            use_depth=use_depth, depth_model_type=depth_model_type,
        )

        self.generic_detector = None
        self.generic_warning = None
        if use_generic_objects:
            gen = GenericObjectDetector(weights=generic_weights, conf_threshold=conf_threshold)
            if gen.is_available:
                self.generic_detector = gen
            else:
                self.generic_warning = (
                    f"Generic object detector (Animal/Vehicle) requested but failed to "
                    f"load ({gen.load_error}). Continuing without it."
                )

        self.use_subsidence = use_subsidence and use_depth
        self.subsidence_warning = (
            None if use_depth or not use_subsidence else
            "Road subsidence detection requires use_depth=True (it needs a MiDaS "
            "depth map); it is disabled because use_depth=False."
        )
        self.ego_speed_kmh = ego_speed_kmh

    def detect_image(self, image):
        """image: BGR array (as read by cv2). Returns a dict with a single
        merged `alerts` list (each entry has the same schema as
        utils.severity.build_alert's output, plus a `detector_source` key),
        plus the RDD detector's own annotated_image/crops/depth_map/
        warnings for anything downstream that still wants those directly."""
        h, w = image.shape[:2]
        rdd_result = self.rdd_detector.detect_image(image)
        depth_map = rdd_result.get("depth_map")

        all_alerts = list(rdd_result["alerts"])
        for alert in all_alerts:
            alert["detector_source"] = "rdd2022_yolo"

        if self.generic_detector is not None:
            for det in self.generic_detector.detect(image):
                detection = Detection(det["cls_id"], det["confidence"],
                                       det["xmin"], det["ymin"], det["xmax"], det["ymax"], w, h)
                alert = build_alert(detection, ego_speed_kmh=self.ego_speed_kmh, depth_map=depth_map)
                alert["detector_source"] = "coco_yolo"
                alert["source_coco_class"] = det.get("source_coco_class")
                alert["motion_status"] = det.get("motion_status")
                all_alerts.append(alert)

        if self.use_subsidence and depth_map is not None:
            for region in detect_subsidence(depth_map):
                detection = Detection("SUBSIDENCE", region["confidence"],
                                       region["xmin"], region["ymin"], region["xmax"], region["ymax"], w, h)
                alert = build_alert(detection, ego_speed_kmh=self.ego_speed_kmh, depth_map=depth_map)
                alert["detector_source"] = "depth_subsidence_heuristic"
                all_alerts.append(alert)

        return {
            "annotated_image": rdd_result["annotated_image"],
            "crops": rdd_result["crops"],
            "alerts": all_alerts,
            "inference_ms": rdd_result["inference_ms"],
            "depth_warning": rdd_result.get("depth_warning"),
            "generic_object_warning": self.generic_warning,
            "subsidence_warning": self.subsidence_warning,
        }
