# AI Prediction Layer (Phase 3 of the RoadGuardian AI upgrade)

This document exists for the same reason `LIMITATIONS.md` does: to say
plainly what every number in this layer actually is, what it assumes, and
where it can be wrong. Nothing here is a learned model dressed up to look
more rigorous than it is — every formula is auditable in
`perception/prediction.py` and `perception/depth_estimator.py`.

## What was added

| Module | Purpose |
|---|---|
| `perception/depth_estimator.py` | MiDaS monocular depth wrapper |
| `perception/prediction.py` | Distance fusion, TTC, collision risk, safety score, driving recommendation — pure functions, unit-tested |
| `utils/severity.py` (`build_alert`) | Now optionally accepts `depth_map` and `ego_speed_kmh`, wires the above in |
| `inference/detector.py` | New `use_depth`, `depth_model_type`, `ego_speed_kmh` constructor args |
| `tests/test_prediction.py` | Unit tests — run with zero torch/network dependency |

**Nothing about existing behavior changed if you don't opt in.** Every new
parameter defaults to the old behavior: `use_depth=False` and no
`depth_map` means distance is exactly the original pinhole heuristic, and
`ego_speed_kmh` defaults to an assumed 40 km/h so TTC/risk/safety-score
still compute even when you don't know the real vehicle speed.

## Distance: why MiDaS doesn't just replace the pinhole estimate

MiDaS is a **monocular relative depth** model — its output is inverse
depth *up to an unknown scale and shift*, not metres. Two frames from two
different scenes can have completely different numeric ranges even at the
same real-world distance. There is no LiDAR/stereo ground truth in
RDD2022 to learn a metric scale from, so treating raw MiDaS output as
"metres" would be a fabricated precision this project explicitly refuses
to produce (see `LIMITATIONS.md`).

Instead, MiDaS is used as a **sanity check** on the existing pinhole
estimate:

1. The pinhole formula (unchanged, in `utils/severity.estimate_distance_meters`)
   assumes a flat road and a level, fixed-height camera, and derives
   distance from how low in the frame the box sits.
2. MiDaS gives a *relative* closeness ranking. If, for a given detection,
   MiDaS says "closer" than the flat-road geometry predicts, that's a
   signal the flat-road assumption is probably breaking down for this
   detection (e.g. raised debris, a slope, a non-planar patch of road).
3. `perception/prediction.fuse_distance()` nudges the pinhole distance
   toward what MiDaS suggests, capped at ±25% so one noisy depth read
   can't produce a wild swing, and returns a `depth_confidence` flag
   (`"high"` / `"low"`) so the UI can visibly flag low-confidence reads
   instead of quietly using them.

If `use_depth=False` (or MiDaS fails to load — no internet on first run,
no torch.hub access, etc.), everything falls back to the original
pinhole-only estimate. This is a graceful degrade, not a crash — check
`detector.depth_warning` after construction, and `result["depth_warning"]`
after each `detect_image()` call, to know if that happened.

## Time-to-reach (TTC) and collision risk

`TTC = distance / ego_speed`, assuming **constant speed** and a
**stationary hazard** — this is a simple projection, not a physics-based
collision model (no braking, no ego acceleration, no hazard motion). If
`ego_speed_kmh <= 0`, TTC is `None` ("vehicle stationary" — no closing
rate to divide by).

Collision risk buckets from TTC (`< 2s` Critical, `< 4s` High, `< 8s`
Medium, else Low) are a reasonable driving heuristic based on typical
reaction time, **not derived from a crash dataset**.

## Safety score (0–100)

Combines the existing severity level and TTC into a penalty, then scales
that penalty by detection confidence — but only halfway
(`0.5 + 0.5 * confidence`), never all the way to zero. A low-confidence
detection still lowers the score somewhat, deliberately: silently
discounting an uncertain hazard to "fully safe" would be a worse failure
mode than an occasionally over-cautious score. This weighting is a design
choice made explicit here, not a calibrated/learned one.

For video/live streams, the frame-level score is the **minimum** across
all detections in that frame (worst case), not an average — one severe
hazard shouldn't be diluted by several minor ones.

## Driving recommendation

Table-driven from collision risk, with one damage-type-specific addition:
a pothole (`D40`) at Critical/High risk adds "or change lanes if safe to
do so", since steering around a pothole is meaningfully different advice
than for a crack (`D00`/`D10`/`D20`), which a driver typically can't avoid
by changing lane position. This is a lookup table, not a learned driving
policy.

## Known limitations

- Ego speed is currently a manual/assumed input (default 40 km/h) — there
  is no speedometer/GPS/optical-flow speed estimation wired in yet. If you
  have real vehicle speed (OBD-II, GPS), pass it as `ego_speed_kmh` for
  meaningfully accurate TTC; otherwise treat TTC/risk as indicative only.
- MiDaS depth is per-frame and stateless — it does not track a hazard
  across frames, so distance can jitter frame-to-frame even after fusion.
  DeepSORT-based tracking (a later phase) will let distance be smoothed
  across a tracked object's history instead of recomputed from scratch
  each frame.
- All of this still sits on top of a 4-class model (`D00`/`D10`/`D20`/`D40`)
  trained on a weak 5-epoch CPU proof-of-concept (`docs/TRAINING_RUN.md`).
  Better predictions on top of a weak detector are still bounded by that
  detector's real accuracy.
