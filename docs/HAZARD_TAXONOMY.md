# Hazard Taxonomy (Module 1 upgrade for RoadGuardian AI)

The spec asked for 8 hazard classes. Here's the honest status of each --
same rule as everywhere else in this project: nothing is claimed as
detected unless it actually is.

| Hazard | Status | How |
|---|---|---|
| Pothole | ✅ Trained model | Existing RDD2022 YOLO, class `D40` — unchanged |
| Road Cracks (longitudinal/transverse/alligator) | ✅ Trained model | Existing RDD2022 YOLO, classes `D00`/`D10`/`D20` — unchanged |
| Animal | ✅ Pretrained model | COCO-pretrained YOLO (`inference/generic_object_detector.py`), mapped from `bird/cat/dog/horse/sheep/cow/elephant/bear/zebra/giraffe` |
| Stopped Vehicle | ⚠️ Partial | Same COCO detector finds `car/truck/bus/motorcycle/bicycle` → labeled `VEHICLE`, but **cannot confirm "stopped" from a single frame** — `motion_status: "unknown_single_frame"` on every alert. Real stopped/moving classification needs multi-frame tracking (DeepSORT, a later phase) |
| Road Subsidence | ⚠️ Heuristic only | `perception/subsidence_detector.py` — a classical depth-map dip detector on top of MiDaS, not a trained model. See that file's docstring for exactly how, and its disclosed failure modes (potholes, shadows, and standing water can trigger the same signature) |
| Speed Bump | ❌ Not implemented | No labeled dataset available anywhere in this project or provided by you. Would need real data collection + annotation before a real detector (trained or heuristic) could be built honestly |
| Debris | ❌ Not implemented | No COCO class maps to generic road debris, and RDD2022 doesn't cover it | 
| Fallen Objects | ❌ Not implemented | Same gap as Debris |

## Why this design

`inference/multi_hazard_detector.py` composes all three working detectors
(RDD2022 YOLO, COCO YOLO, subsidence heuristic) into one merged alert
list, tagged with `detector_source` (`rdd2022_yolo` / `coco_yolo` /
`depth_subsidence_heuristic`) so nothing is ever presented as more certain
than it is. None of the three detectors was modified to build this —
`inference/detector.py`'s `RoadHazardDetector` only gained one small,
additive change: it now computes the MiDaS depth map whenever
`use_depth=True`, even on frames where it finds zero crack/pothole boxes
(previously it skipped depth entirely on empty frames) — needed so the
subsidence heuristic, which is independent of the RDD2022 model, has a
depth map to work with. No existing key in its return dict was removed;
`depth_map` was added.

## A known, disclosed overlap

A pothole is *also* a local "farther than expected" dip in a depth map.
The subsidence heuristic and the pothole YOLO detector can both fire on
the same physical feature — this project does not currently try to
suppress subsidence detections that overlap a pothole box. That
disambiguation would need either labeled data to learn the distinction,
or a hand-written overlap rule, neither of which has been built as a
placeholder here (see `perception/subsidence_detector.py`'s docstring).

## What was verified in this sandbox

No internet/torch/ultralytics/cv2 here, so the COCO detector and the full
composed pipeline could not be run end-to-end. What **was** run for real:

- `perception/subsidence_detector.py` against synthetic MiDaS-like depth
  maps: **zero false positives** on a flat, noisy road surface, and a
  correctly-located detection (right bounding box, sane confidence) when a
  dip was deliberately injected into the same synthetic map.
- `utils/severity.build_alert()` against the 3 new class codes (`ANIMAL`,
  `VEHICLE`, `SUBSIDENCE`) — confirmed each produces sane severity/TTC/
  safety-score/recommendation output, and that the animal-specific
  "avoid swerving" addendum fires at Critical/High risk.
- All new/modified files pass `python -m py_compile`.

Not run here (needs your machine): `inference/generic_object_detector.py`
(COCO weight download + real inference) and the full
`MultiHazardDetector.detect_image()` composition end-to-end.
