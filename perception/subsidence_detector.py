"""
Road subsidence detector -- NOT a trained model. There is no labeled
subsidence dataset anywhere available to this project (RDD2022 doesn't
cover it, and no other source was provided), so this is a classical
image-heuristic built on top of the MiDaS depth map already computed for
distance fusion (see perception/depth_estimator.py, perception/prediction.py).
See docs/HAZARD_TAXONOMY.md for the honest capability summary across all
requested hazard types.

Idea: on a flat road, MiDaS relative depth in the road region should
trend smoothly with row position (rows lower in the frame = closer =
larger MiDaS value). A subsidence/dip is a local patch that reads
meaningfully *farther* than that smooth trend predicts -- the road
surface has dropped away at that spot. This is the same "expected vs.
actual" idea used in perception/prediction.fuse_distance(), applied
spatially across a region instead of per-detection-box.

Known limitations (spelled out, not hidden):
- A pothole is also a local "farther than expected" patch in a depth map,
  so this heuristic and the existing pothole YOLO detector can legitimately
  both fire on the same physical feature. inference/multi_hazard_detector.py
  does not attempt to disambiguate the two -- that requires either a
  labeled dataset to learn the distinction, or an engineering rule (e.g.
  discard a subsidence region that heavily overlaps a pothole detection),
  which has not been implemented here as a placeholder rule.
- Shadows, standing water, and painted road markings can produce the same
  depth signature as a genuine subsidence dip. This is disclosed, not
  fabricated away.
"""
import numpy as np
from scipy import ndimage


def detect_subsidence(depth_map: np.ndarray, road_row_frac: float = 0.4,
                       std_threshold: float = 1.5, min_area_frac: float = 0.005):
    """
    depth_map: full-frame MiDaS relative depth array (larger = closer).
    road_row_frac: only rows below this fraction of image height are
        treated as "road" (matches the flat-road assumption used
        elsewhere in this project -- top of frame is sky/horizon, not road).
    std_threshold: how many standard deviations below the expected
        row-wise trend a patch must be to count as a candidate dip.
    min_area_frac: minimum contiguous area (as a fraction of the road
        region's pixel area) for a candidate to be reported -- filters out
        single-pixel noise.

    Returns a list of dicts: {xmin, ymin, xmax, ymax, confidence} in
    full-image pixel coordinates. `confidence` is a heuristic 0..1 value
    from how far below threshold the region's mean residual is -- NOT a
    learned-model probability, documented as such wherever it's surfaced
    (see utils/severity.build_alert, which treats it like any other
    detection confidence).
    """
    h, w = depth_map.shape[:2]
    road_start_row = int(h * road_row_frac)
    if road_start_row >= h - 1:
        return []
    road = depth_map[road_start_row:h, :]
    road_h, road_w = road.shape

    row_indices = np.arange(road_h)
    row_medians = np.median(road, axis=1)
    # Linear fit: expected depth trend for a flat road (see module docstring).
    coeffs = np.polyfit(row_indices, row_medians, deg=1)
    expected_per_row = np.polyval(coeffs, row_indices)  # shape (road_h,)

    residual = road - expected_per_row[:, None]  # broadcast row-wise
    resid_std = float(np.std(residual))
    if resid_std < 1e-6:
        return []  # degenerate/flat depth map, nothing to detect

    dip_mask = residual < (-std_threshold * resid_std)

    labeled, n_components = ndimage.label(dip_mask)
    if n_components == 0:
        return []

    min_area_px = min_area_frac * (road_h * road_w)
    results = []
    for comp_id in range(1, n_components + 1):
        ys, xs = np.where(labeled == comp_id)
        if len(ys) < min_area_px:
            continue
        mean_residual = float(residual[ys, xs].mean())
        severity_sigma = abs(mean_residual) / resid_std
        confidence = float(np.clip((severity_sigma - std_threshold) / std_threshold, 0.05, 0.99))
        results.append({
            "xmin": float(xs.min()),
            "xmax": float(xs.max() + 1),
            "ymin": float(ys.min() + road_start_row),
            "ymax": float(ys.max() + 1 + road_start_row),
            "confidence": round(confidence, 3),
        })
    return results
