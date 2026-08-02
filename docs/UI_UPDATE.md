# UI / Branding Update — RoadGuardian AI (Team NeurHer)

This update layers a redesigned interface on top of the existing project.
**Nothing was rebuilt from scratch** — all original pages, detection logic,
training/evaluation scripts, FastAPI endpoints, and folder structure are
unchanged and still work exactly as before.

## What changed

| File | Change |
|---|---|
| `dashboard/theme.py` | **New.** Shared CSS (dark glassmorphism + red accents), branded header/sidebar/footer, hazard/stat/detail-panel components, browser-side voice alert + tone. |
| `dashboard/app.py` | Restyled in place. Same 8 pages, same nav order, same `RoadHazardDetector` calls — now renders through `theme.py`, shows every detection (not just the top one), adds thumbnails, a detection log, animated stat cards, and a voice-alert toggle. |
| `inference/detector.py` | Boxes are now a fixed alert-red (was severity-colored) to match the driver-alert convention in the reference design; severity is still computed and shown as a colored badge in the panels. Added per-detection crops (for thumbnails) and inference timing (ms) to the returned dict. Video detection now overlays frame number / timestamp / processing FPS / inference time / detection count directly on the output video, and flags pothole frames for the hazard banner + alert tone. |
| `api/main.py` | Additive only — new `inference_ms` / `pothole_frames` / `avg_processing_fps` fields on existing endpoints. No existing field was removed or renamed. |
| `assets/logo.png` | The team's **actual uploaded TAVRA logo** — used as-is (no generation, no substitution) in the sidebar, header, About page, footer, and as the browser favicon. |

## Branding applied

- **Product name:** RoadGuardian AI — "Smart Road. Safe Drive."
- **Team:** Team NeurHer — "Driving Innovation"
- Logo shown at original aspect ratio, with a subtle red glow (`drop-shadow`) matching the dark theme — no cropping/stretching/distortion.

## Honest gaps vs. the requested spec (previous update)

1. **`assets/background.jpg`** was referenced in the brief but never uploaded.
   Rather than generate a stock photo to fill the slot (which this system
   avoids doing for policy and quality reasons), the background is a CSS
   radial-gradient dark theme instead. Drop a real photo at
   `assets/background.jpg` and I can wire it in with blur + dark overlay +
   low opacity exactly as specified — the CSS hook is easy to add once the
   asset exists.
2. **Voice alerts** use the browser's Web Speech API (`speechSynthesis`),
   triggered via a small injected script, rather than server-side `pyttsx3`.
   This is more reliable in a browser-based Streamlit deployment (no server
   audio device needed) and requires no extra system packages.
3. **No trained model exists yet** (see `docs/LIMITATIONS.md` — unchanged
   from before). The UI is fully built and will show real multi-detection
   output, thumbnails, and alerts automatically the moment real weights are
   placed at `weights/yolov8n_best.pt` (or `RHD_WEIGHTS` env var). Until
   then, every page shows an honest "no trained model" banner instead of
   fabricated detections — this was verified by booting the dashboard
   (`streamlit run dashboard/app.py`) and confirming no runtime errors.
4. Live camera continuous streaming (vs. single-capture) still isn't
   demoable in this sandbox (no camera hardware) — same limitation as before,
   noted directly on that page.

## Update 2 — Image Detection results redesign

Scope: **Image Detection page only**, per request ("only improve the
prediction results UI"). Model/backend detection logic untouched.

| File | Change |
|---|---|
| `inference/detector.py` | Box color changed to the exact requested `#ff3b30` red (was a slightly different red), thickness set to 4px, on-image label simplified to `<Class> <Confidence>%` (e.g. "Pothole 95%"). This is drawing/rendering code only — the model, `conf_threshold`, and detection outputs are unchanged. |
| `dashboard/theme.py` | Added `render_safe_result_card()` (large green glowing "Road is Safe" card, shown when there are zero detections — Streamlit-side, no boxes drawn), `render_warning_result_card()` (red pulsing "⚠ WARNING / Road Damage Detected" card with hazard count + highest confidence), `render_detection_summary_card()` (Total Hazards / Hazard Types / Highest Confidence / Processing Time / Overall Status), and `play_success_tone()` for the safe-path chime. |
| `dashboard/app.py` | Upload Image page rewritten: inference now always runs immediately on upload; zero detections → green safe card + original image (no boxes) + "Road is clear." voice line; one or more detections → red warning card + annotated image with red boxes/labels + detection log + thumbnails, and the "Warning. Road damage detected. Please drive carefully." voice line. The summary card renders in both cases. Sidebar, logo, theme, and navigation are unchanged. |

Everything here is still gated on a real trained model — with no weights
present, the page shows the existing "no trained model" banner and never
fabricates a safe/danger result.

