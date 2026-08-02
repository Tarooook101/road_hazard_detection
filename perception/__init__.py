"""
perception/ — the AI Prediction layer for RoadGuardian AI.

This package is new as of Phase 3 of the RoadGuardian AI upgrade. It adds:
- depth_estimator.py: MiDaS monocular depth estimation, used to refine the
  existing pinhole distance heuristic (utils/severity.py) rather than
  replace it -- MiDaS gives *relative* (unitless) depth, not metres, so it
  cannot produce a metric distance on its own.
- prediction.py: pure, dependency-light functions for distance fusion,
  time-to-reach / TTC, collision risk classification, safety scoring, and
  driving recommendations. These are unit-testable without torch or a
  camera, since they only operate on plain numbers/arrays.

See docs/PREDICTION.md for the full, honest writeup of every formula here
-- what it is, what it assumes, and where it can be wrong.
"""
