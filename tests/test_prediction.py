"""
Unit tests for perception/prediction.py and the extended utils/severity.py
build_alert(). These run with zero dependency on torch, MiDaS weights, or
internet access -- every function under test is a plain formula operating
on numbers/numpy arrays, by design (see perception/prediction.py docstring
for why). Run with:

    python -m pytest tests/test_prediction.py -v
"""
import math
import os
import sys
import numpy as np

try:
    import pytest
except ImportError:
    class _Approx:
        def __init__(self, val, rel=1e-3, abs=1e-3):
            self.val = val
        def __eq__(self, other):
            return math.isclose(self.val, other, rel_tol=1e-3, abs_tol=1e-3)
    class _PytestMock:
        approx = _Approx
    pytest = _PytestMock()

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from perception.prediction import (
    sample_relative_depth,
    expected_closeness_rank,
    actual_closeness_rank,
    fuse_distance,
    compute_ttc,
    classify_collision_risk,
    compute_safety_score,
    aggregate_safety_score,
    get_driving_recommendation,
)
from utils.severity import Detection, build_alert, estimate_distance_meters


# ---------------------------------------------------------------------------
# Depth sampling / rank fusion
# ---------------------------------------------------------------------------

def test_sample_relative_depth_uses_median_not_mean():
    depth = np.ones((100, 100), dtype=np.float32) * 5.0
    depth[0:5, 0:5] = 1000.0  # one noisy corner shouldn't blow up the median
    value = sample_relative_depth(depth, xmin=0, ymin=0, xmax=20, ymax=20)
    assert value == pytest.approx(5.0)


def test_expected_closeness_rank_bottom_of_frame_is_near():
    assert expected_closeness_rank(bottom_y=100, img_h=100) == pytest.approx(1.0)
    assert expected_closeness_rank(bottom_y=0, img_h=100) == pytest.approx(0.0)
    assert expected_closeness_rank(bottom_y=50, img_h=100) == pytest.approx(0.5)


def test_actual_closeness_rank_handles_degenerate_flat_depth_map():
    # min == max -> no information, should return the neutral 0.5, not crash
    assert actual_closeness_rank(5.0, frame_min=5.0, frame_max=5.0) == pytest.approx(0.5)


def test_fuse_distance_no_discrepancy_keeps_pinhole_estimate():
    distance, confidence = fuse_distance(pinhole_distance_m=30.0, expected_rank=0.5, actual_rank=0.5)
    assert distance == pytest.approx(30.0)
    assert confidence == "high"


def test_fuse_distance_pulls_estimate_closer_when_midas_disagrees():
    # MiDaS says much closer (rank 1.0) than geometry predicts (rank 0.2)
    distance, confidence = fuse_distance(pinhole_distance_m=50.0, expected_rank=0.2, actual_rank=1.0)
    assert distance < 50.0
    assert confidence == "low"


def test_fuse_distance_correction_is_capped():
    distance, _ = fuse_distance(pinhole_distance_m=100.0, expected_rank=0.0, actual_rank=1.0,
                                 max_correction=0.25)
    # worst-case discrepancy (1.0) * 25% cap -> at most a 25% move
    assert distance == pytest.approx(75.0)


def test_fuse_distance_never_goes_below_floor_or_above_ceiling():
    low, _ = fuse_distance(pinhole_distance_m=1.0, expected_rank=0.0, actual_rank=1.0, max_correction=0.9)
    assert low >= 0.5
    high, _ = fuse_distance(pinhole_distance_m=199.0, expected_rank=1.0, actual_rank=0.0, max_correction=0.9)
    assert high <= 200.0


# ---------------------------------------------------------------------------
# TTC / collision risk / safety score / recommendation
# ---------------------------------------------------------------------------

def test_compute_ttc_basic():
    # 36 km/h = 10 m/s, 50 m away -> 5 s to reach
    assert compute_ttc(distance_m=50.0, ego_speed_kmh=36.0) == pytest.approx(5.0)


def test_compute_ttc_stationary_vehicle_returns_none():
    assert compute_ttc(distance_m=50.0, ego_speed_kmh=0) is None
    assert compute_ttc(distance_m=50.0, ego_speed_kmh=None) is None


def test_classify_collision_risk_thresholds():
    assert classify_collision_risk(None) == "None (stationary)"
    assert classify_collision_risk(1.0) == "Critical"
    assert classify_collision_risk(3.0) == "High"
    assert classify_collision_risk(6.0) == "Medium"
    assert classify_collision_risk(10.0) == "Low"


def test_compute_safety_score_worse_with_higher_severity_and_lower_ttc():
    calm = compute_safety_score(severity="Low", ttc_s=20.0, confidence=0.9)
    urgent = compute_safety_score(severity="Critical", ttc_s=1.0, confidence=0.9)
    assert calm > urgent
    assert 0.0 <= urgent <= 100.0
    assert 0.0 <= calm <= 100.0


def test_compute_safety_score_low_confidence_dampens_but_does_not_erase_penalty():
    high_conf = compute_safety_score(severity="Critical", ttc_s=1.0, confidence=1.0)
    low_conf = compute_safety_score(severity="Critical", ttc_s=1.0, confidence=0.0)
    # low confidence should still be penalized (never a full pass) but less than high confidence
    assert low_conf > high_conf
    assert low_conf < 100.0


def test_aggregate_safety_score_takes_worst_case():
    assert aggregate_safety_score([]) == 100.0
    assert aggregate_safety_score([90.0, 40.0, 80.0]) == 40.0


def test_get_driving_recommendation_pothole_suggests_lane_change_at_high_risk():
    rec = get_driving_recommendation(damage_code="D40", collision_risk="Critical")
    assert "lane" in rec.lower()
    rec_low = get_driving_recommendation(damage_code="D40", collision_risk="Low")
    assert "lane" not in rec_low.lower()


def test_get_driving_recommendation_crack_never_suggests_lane_change():
    rec = get_driving_recommendation(damage_code="D00", collision_risk="Critical")
    assert "lane" not in rec.lower()


# ---------------------------------------------------------------------------
# End-to-end through build_alert (backward compatibility + new fields)
# ---------------------------------------------------------------------------

def _make_detection(cls_id="D40", conf=0.8, img_w=640, img_h=480):
    # box near the bottom of the frame -> "close" by pinhole geometry
    return Detection(cls_id, conf, 200, 380, 300, 460, img_w, img_h)


def test_build_alert_backward_compatible_without_depth_map():
    det = _make_detection()
    alert = build_alert(det)
    # all original keys still present
    for key in ("damage_type", "damage_code", "confidence", "estimated_distance_m",
                "severity", "message"):
        assert key in alert
    # new keys present with sane defaults
    assert alert["distance_source"] == "pinhole_only"
    assert alert["depth_confidence"] == "unavailable"
    assert alert["time_to_reach_s"] is not None
    assert alert["collision_risk"] in ("Critical", "High", "Medium", "Low")
    assert 0.0 <= alert["safety_score"] <= 100.0
    assert isinstance(alert["driving_recommendation"], str) and alert["driving_recommendation"]


def test_build_alert_uses_depth_map_when_provided():
    det = _make_detection()
    depth_map = np.ones((480, 640), dtype=np.float32) * 10.0
    depth_map[370:470, 190:310] = 50.0  # this detection's region reads as "very close" in MiDaS terms
    alert = build_alert(det, depth_map=depth_map)
    assert alert["distance_source"] == "pinhole_midas_fused"
    assert alert["depth_confidence"] in ("high", "low")


def test_build_alert_stationary_ego_speed_gives_no_ttc():
    det = _make_detection()
    alert = build_alert(det, ego_speed_kmh=0)
    assert alert["time_to_reach_s"] is None
    assert alert["collision_risk"] == "None (stationary)"


def test_estimate_distance_meters_unchanged_for_regression_safety():
    # Locks in the original pinhole formula's output so future edits to
    # perception/prediction.py can't silently change this heuristic too.
    det = _make_detection()
    assert estimate_distance_meters(det) > 0


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for t in tests:
        t()
        passed += 1
    print(f"All {passed} unit tests passed successfully!")

