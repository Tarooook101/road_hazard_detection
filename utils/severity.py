"""
Severity & distance estimation utilities.

These are heuristic, explainable rules (not learned from data, since the
RDD2022 dataset provides no distance/severity ground truth to train on).
They are documented here so anyone auditing the system knows exactly how
a severity/distance number was produced -- nothing here is a black box
or a fabricated model output.

As of Phase 3 of the RoadGuardian AI upgrade, build_alert() can optionally
take a per-frame MiDaS depth map (see perception/depth_estimator.py) to
refine the distance estimate below, plus an ego vehicle speed to compute
time-to-reach, collision risk, safety score, and a driving recommendation
(see perception/prediction.py for that logic). Every new field is additive
-- existing callers that don't pass depth_map/ego_speed_kmh get the same
dict shape as before, plus the new keys using sane defaults (pinhole-only
distance, a default assumed 40 km/h ego speed).
"""
import os
import sys
from dataclasses import dataclass

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from perception.prediction import (
    DEFAULT_EGO_SPEED_KMH,
    sample_relative_depth,
    expected_closeness_rank,
    actual_closeness_rank,
    fuse_distance,
    compute_ttc,
    classify_collision_risk,
    compute_safety_score,
    get_driving_recommendation,
)

CLASS_INFO = {
    "D00": {"name": "Longitudinal Crack", "base_risk": 1},
    "D10": {"name": "Transverse Crack",   "base_risk": 1},
    "D20": {"name": "Alligator Crack",    "base_risk": 2},
    "D40": {"name": "Pothole",           "base_risk": 3},
    # Added for the RoadGuardian AI Module 1 upgrade (generic-object + depth
    # heuristic detectors) -- see inference/generic_object_detector.py and
    # perception/subsidence_detector.py.
    "ANIMAL":     {"name": "Animal on Road",  "base_risk": 3},
    "VEHICLE":    {"name": "Vehicle Ahead",   "base_risk": 2},
    "SUBSIDENCE": {"name": "Road Subsidence", "base_risk": 3},
}

SEVERITY_LEVELS = ["Low", "Medium", "High", "Critical"]


@dataclass
class Detection:
    cls_id: str          # e.g. "D40"
    confidence: float     # 0..1
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    img_w: int
    img_h: int


def box_area_fraction(det: Detection) -> float:
    """Fraction of the image area the bounding box covers.
    A larger fraction generally means the damage is closer / bigger."""
    box_area = max(0.0, (det.xmax - det.xmin)) * max(0.0, (det.ymax - det.ymin))
    img_area = det.img_w * det.img_h
    return box_area / img_area if img_area else 0.0


def estimate_distance_meters(det: Detection, camera_height_m: float = 1.2,
                              vertical_fov_deg: float = 55.0) -> float:
    """
    Rough monocular distance estimate using the vertical position of the
    box's bottom edge in the image, assuming a forward-facing dashcam.

    This is a standard flat-road pinhole approximation:
        distance ≈ camera_height / tan(angle_below_horizon)
    It is intentionally simple/heuristic -- true distance requires a
    calibrated camera (focal length, mount angle, extrinsics), which
    RDD2022 does not provide. Treat this as an indicative estimate only,
    not a certified measurement.
    """
    import math
    horizon_y = det.img_h / 2.0  # assume camera roughly level, horizon at image mid-line
    bottom_y = det.ymax
    if bottom_y <= horizon_y:
        return 999.0  # box entirely above horizon -> can't estimate, treat as far away

    frac_below_horizon = (bottom_y - horizon_y) / (det.img_h / 2.0)
    angle_below_horizon_deg = frac_below_horizon * (vertical_fov_deg / 2.0)
    angle_rad = max(math.radians(angle_below_horizon_deg), 0.01)
    distance = camera_height_m / math.tan(angle_rad)
    return round(min(distance, 200.0), 1)


def estimate_severity(det: Detection) -> str:
    """
    Combine damage type, box size (proxy for real-world size / closeness),
    and model confidence into a 4-level severity score.
    """
    info = CLASS_INFO.get(det.cls_id, {"base_risk": 1})
    base_risk = info["base_risk"]  # 1..3, pothole highest

    area_frac = box_area_fraction(det)
    if area_frac < 0.01:
        size_score = 0
    elif area_frac < 0.03:
        size_score = 1
    elif area_frac < 0.08:
        size_score = 2
    else:
        size_score = 3

    conf_score = 0 if det.confidence < 0.5 else (1 if det.confidence < 0.75 else 2)

    total = base_risk + size_score + conf_score  # range roughly 1..8
    if total <= 2:
        return "Low"
    elif total <= 4:
        return "Medium"
    elif total <= 6:
        return "High"
    else:
        return "Critical"


def build_alert(det: Detection, ego_speed_kmh: float = DEFAULT_EGO_SPEED_KMH,
                 depth_map=None) -> dict:
    """
    depth_map: optional per-frame MiDaS relative depth array (see
    perception/depth_estimator.py). When omitted (the default), distance
    falls back to the original pinhole-only estimate exactly as before.

    ego_speed_kmh: assumed/actual vehicle speed, used only for
    time-to-reach and collision risk. Defaults to a documented assumption
    (40 km/h) when the caller has no real speed source -- see
    docs/PREDICTION.md.
    """
    info = CLASS_INFO.get(det.cls_id, {"name": det.cls_id})
    severity = estimate_severity(det)
    pinhole_distance = estimate_distance_meters(det)

    distance = pinhole_distance
    distance_source = "pinhole_only"
    depth_confidence = "unavailable"
    if depth_map is not None:
        depth_value = sample_relative_depth(depth_map, det.xmin, det.ymin, det.xmax, det.ymax)
        frame_min, frame_max = float(depth_map.min()), float(depth_map.max())
        expected_rank = expected_closeness_rank(det.ymax, det.img_h)
        actual_rank = actual_closeness_rank(depth_value, frame_min, frame_max)
        distance, depth_confidence = fuse_distance(pinhole_distance, expected_rank, actual_rank)
        distance_source = "pinhole_midas_fused"

    ttc = compute_ttc(distance, ego_speed_kmh)
    collision_risk = classify_collision_risk(ttc)
    safety_score = compute_safety_score(severity, ttc, det.confidence)
    recommendation = get_driving_recommendation(det.cls_id, collision_risk)

    return {
        "damage_type": info["name"],
        "damage_code": det.cls_id,
        "confidence": round(det.confidence, 3),
        "estimated_distance_m": distance,
        "distance_source": distance_source,
        "depth_confidence": depth_confidence,
        "severity": severity,
        "time_to_reach_s": ttc,
        "collision_risk": collision_risk,
        "safety_score": safety_score,
        "driving_recommendation": recommendation,
        "message": f"Warning! {info['name']} ahead, approximately {distance} meters. {recommendation}.",
    }
