"""
AI Prediction layer: distance fusion, time-to-reach, collision risk,
safety score, and driving recommendations.

Every function here is a plain, documented, explainable formula -- there
is no learned model in this file, for the same reason utils/severity.py
is heuristic: RDD2022 has no distance/TTC/risk ground truth to train on.
See docs/PREDICTION.md for the full rationale and known limitations of
each formula. Nothing here is fabricated or dressed up to look learned.

All functions take plain numbers or numpy arrays so they can be unit
tested (tests/test_prediction.py) without torch, a camera, or a GPU.
"""
import numpy as np

# ---------------------------------------------------------------------------
# Distance fusion (pinhole heuristic + MiDaS relative depth)
# ---------------------------------------------------------------------------

MAX_DEPTH_CORRECTION = 0.25  # cap how much MiDaS can move the pinhole estimate
DISCREPANCY_LOW_CONFIDENCE_THRESHOLD = 0.35


def sample_relative_depth(depth_map: np.ndarray, xmin: float, ymin: float,
                           xmax: float, ymax: float) -> float:
    """Median MiDaS depth value inside a bounding box. Median (not mean) is
    used so a stray sliver of sky/background caught at the box edge doesn't
    skew the value the way a mean would."""
    h, w = depth_map.shape[:2]
    x1, y1 = max(int(xmin), 0), max(int(ymin), 0)
    x2, y2 = min(int(xmax), w), min(int(ymax), h)
    if x2 <= x1 or y2 <= y1:
        return float(np.median(depth_map))
    patch = depth_map[y1:y2, x1:x2]
    return float(np.median(patch))


def expected_closeness_rank(bottom_y: float, img_h: float) -> float:
    """What MiDaS 'should' say about closeness if the flat-road pinhole
    assumption holds: an object whose box bottom sits lower in the frame
    is on the road closer to the camera. Returns 0 (far) .. 1 (near)."""
    if img_h <= 0:
        return 0.5
    return float(np.clip(bottom_y / img_h, 0.0, 1.0))


def actual_closeness_rank(depth_value: float, frame_min: float, frame_max: float) -> float:
    """Normalizes one detection's MiDaS depth value against the min/max
    depth seen anywhere in the current frame, so it's comparable across
    frames/scenes with different absolute MiDaS output ranges. Returns
    0 (far) .. 1 (near)."""
    spread = frame_max - frame_min
    if spread <= 1e-6:
        return 0.5  # flat/degenerate depth map -- no information either way
    return float(np.clip((depth_value - frame_min) / spread, 0.0, 1.0))


def fuse_distance(pinhole_distance_m: float, expected_rank: float,
                   actual_rank: float, max_correction: float = MAX_DEPTH_CORRECTION):
    """
    Nudges the pinhole distance estimate using MiDaS as a sanity check
    rather than a second, independent metric source (MiDaS alone can't
    give metres -- see depth_estimator.py docstring).

    Logic: if MiDaS says the object is relatively closer than the flat-road
    geometry predicts (actual_rank > expected_rank), that usually means the
    flat-road assumption is breaking down -- e.g. the hazard is raised
    above the road surface, or the road isn't flat here -- so we pull the
    distance estimate in a bit. The correction is capped at
    +/- max_correction (25% by default) so a noisy depth read can't produce
    a wild distance swing, and a `depth_confidence` flag is returned so the
    UI can visibly mark low-confidence reads instead of quietly using them.

    Returns (adjusted_distance_m, depth_confidence: "high"|"low").
    """
    discrepancy = actual_rank - expected_rank  # -1..1
    correction = float(np.clip(discrepancy, -1.0, 1.0)) * max_correction
    adjusted = pinhole_distance_m * (1.0 - correction)
    adjusted = float(np.clip(adjusted, 0.5, 200.0))
    confidence = "low" if abs(discrepancy) > DISCREPANCY_LOW_CONFIDENCE_THRESHOLD else "high"
    return round(adjusted, 1), confidence


# ---------------------------------------------------------------------------
# Time-to-reach / collision risk / safety score / recommendation
# ---------------------------------------------------------------------------

DEFAULT_EGO_SPEED_KMH = 40.0  # used when the caller doesn't know actual vehicle speed


def compute_ttc(distance_m: float, ego_speed_kmh: float):
    """Time-to-reach in seconds, assuming constant ego speed and a hazard
    fixed in place (both are simplifying assumptions -- this is not a
    physics-based collision model, just a constant-speed projection).
    Returns None if the vehicle isn't moving (division is meaningless)."""
    if ego_speed_kmh is None or ego_speed_kmh <= 0:
        return None
    speed_mps = ego_speed_kmh / 3.6
    ttc = distance_m / max(speed_mps, 1e-6)
    return round(ttc, 1)


def classify_collision_risk(ttc_s) -> str:
    """Categorical risk bucket from TTC. Thresholds are a reasonable driving
    heuristic (a few seconds' reaction time), not derived from a crash
    dataset -- documented here, not implied to be more rigorous than it is."""
    if ttc_s is None:
        return "None (stationary)"
    if ttc_s < 2:
        return "Critical"
    if ttc_s < 4:
        return "High"
    if ttc_s < 8:
        return "Medium"
    return "Low"


_SEVERITY_WEIGHTS = {"Low": 0, "Medium": 1, "High": 2, "Critical": 3}
_TTC_PENALTY_HORIZON_S = 8.0
_TTC_PENALTY_SCALE = 5.0
_SEVERITY_PENALTY_SCALE = 15.0


def compute_safety_score(severity: str, ttc_s, confidence: float) -> float:
    """0 (least safe) .. 100 (safest) for a single detection.

    penalty = severity_penalty + ttc_penalty, then scaled by detection
    confidence -- but only halfway (0.5 + 0.5*confidence), not fully. A
    low-confidence detection still lowers the score somewhat: silently
    ignoring uncertain detections would be worse than a slightly noisy
    score, since a missed real hazard is more costly than an over-cautious
    one. This weighting is a design choice, not a learned/calibrated one.
    """
    severity_penalty = _SEVERITY_WEIGHTS.get(severity, 0) * _SEVERITY_PENALTY_SCALE
    if ttc_s is None:
        ttc_penalty = 0.0
    else:
        ttc_penalty = max(0.0, (_TTC_PENALTY_HORIZON_S - ttc_s)) * _TTC_PENALTY_SCALE
    raw_penalty = severity_penalty + ttc_penalty
    confidence = float(np.clip(confidence, 0.0, 1.0))
    effective_penalty = raw_penalty * (0.5 + 0.5 * confidence)
    score = float(np.clip(100.0 - effective_penalty, 0.0, 100.0))
    return round(score, 1)


def aggregate_safety_score(per_detection_scores) -> float:
    """Frame/clip-level score: worst-case (minimum) across detections, since
    one severe hazard shouldn't be averaged away by several minor ones. 100
    if there are no detections at all."""
    if not per_detection_scores:
        return 100.0
    return round(min(per_detection_scores), 1)


_RISK_RECOMMENDATIONS = {
    "Critical": "Brake and reduce speed immediately",
    "High": "Reduce speed now and prepare to steer around the hazard",
    "Medium": "Ease off the accelerator and stay alert",
    "Low": "Proceed with caution",
    "None (stationary)": "No immediate action needed",
}


def get_driving_recommendation(damage_code: str, collision_risk: str) -> str:
    """Table-driven, not a learned policy -- see docs/PREDICTION.md. Adds a
    pothole-specific suffix at higher risk levels since steering around a
    pothole (where safe) is meaningfully different advice than for a crack,
    which a driver typically can't avoid by changing lane position."""
    message = _RISK_RECOMMENDATIONS.get(collision_risk, "Proceed with caution")
    if damage_code == "D40" and collision_risk in ("Critical", "High"):
        message += ", or change lanes if safe to do so"
    if damage_code == "ANIMAL" and collision_risk in ("Critical", "High"):
        message += " -- brake firmly and avoid swerving into another lane"
    return message
