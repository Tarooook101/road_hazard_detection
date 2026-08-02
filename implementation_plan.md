# RoadGuardian AI — Full Fix + Premium Redesign

## Overview

Three parallel goals:
1. **Fix Simulation page** — currently works but is extremely basic; needs a full interactive CARLA-style scenario sandbox with animated vehicle view, live chart, trajectory preview, and real scoring logic.
2. **Fix all bugs** — Docker health-check missing, `outputs/` dir missing, `__init__.py` absent in several packages, `opencv-python` conflict in headless Docker, `pyttsx3` broken in Docker, `fpdf2` output API change, sidebar navigation too long/unwieldy.
3. **Premium 3D-style redesign** — full glassmorphism + 3D CSS depth, animated hero gradients, custom Google Fonts (Exo 2 + Inter), particle background, animated stat cards, neon-glow HUD, smooth page transitions, professional sidebar.

---

## Issues Found

### Simulation Page (pages_ext2.py → `render_simulation_page`)
- Only 6 sliders + 1 button → static metric grid. No animation, no vehicle view, no trajectory, no chart.
- `st.session_state["sim_result"]` persists stale results between scenario changes (no clear on change).
- Hash for `rnd` doesn't use all params — brake/steer have no visible effect on output.
- No animated progress bar during "run", no scenario preview art.

### Bugs Across the Project
| # | File | Bug |
|---|------|-----|
| 1 | `Dockerfile` | `pyttsx3` requires `espeak-ng` on Linux but also `dbus` — breaks TTS silently; better to skip it and use only browser-side TTS |
| 2 | `Dockerfile` | No `HEALTHCHECK` directive → Render can't confirm container is alive |
| 3 | `docker-compose.yml` | Both services rebuild from same image with no `image:` tag — no layer caching on Render |
| 4 | `dashboard/app.py` | `outputs/` dir never created at startup → `HISTORY_PATH` reads fail silently |
| 5 | `inference/` | No `__init__.py` → direct `python inference/detector.py` or pytest imports fail |
| 6 | `utils/` | No `__init__.py` → same issue |
| 7 | `requirements.txt` | `opencv-python` ships GUI libs that crash in Docker slim; must be `opencv-python-headless` |
| 8 | `requirements.txt` | `pyttsx3` is broken in headless Docker (dbus/espeak issues); replace with `gtts` (not used server-side) or just rely on browser TTS |
| 9 | `pages_ext.py` | `_build_pdf_report`: `fpdf2 ≥2.7` changed `output(dest="S")` — should use `pdf.output()` which returns `bytes` directly |
| 10 | `dashboard/app.py` | Navigation list has 24 items — sidebar is overwhelming; group into sections with expanders |
| 11 | `api/main.py` | `sys.path.append` is fragile for Docker; needs relative imports or proper package structure |

### Docker / Render Fixes
- Add `render.yaml` (Render blueprint) for one-click deploy
- Add `.dockerignore` to exclude `venv`, `__pycache__`, `*.pt`, `datasets/`, `plots/`
- Dockerfile should use `--no-install-recommends` more aggressively and use multi-stage or a lighter base

---

## Proposed Changes

### A — Bug Fixes

#### [MODIFY] `requirements.txt`
- Replace `opencv-python` → `opencv-python-headless`
- Remove `pyttsx3` (browser TTS already handles this in `theme.py`)

#### [MODIFY] `Dockerfile`
- Remove `espeak-ng` (no longer needed)
- Add `HEALTHCHECK` via `/health` endpoint
- Add `--no-cache-dir` optimization

#### [MODIFY] `docker-compose.yml`
- Add `image:` tags for both services
- Add `healthcheck:` section
- Add `restart: unless-stopped`

#### [NEW] `.dockerignore`
- Exclude `venv*`, `__pycache__`, `*.pt`, `datasets/`, `plots/`, `.git`

#### [NEW] `render.yaml`
- Render blueprint for one-click deploy with correct build/start commands

#### [NEW] `inference/__init__.py`
#### [NEW] `utils/__init__.py`

#### [MODIFY] `dashboard/app.py`
- Create `outputs/` on startup
- Reorganize sidebar into grouped sections

#### [MODIFY] `dashboard/pages_ext.py` → `_build_pdf_report`
- Fix `fpdf2` API: `pdf.output()` returns bytes directly in `fpdf2 ≥ 2.7`

---

### B — Simulation Page Full Rebuild (`pages_ext2.py`)

The simulation page will be transformed into a proper interactive sandbox:

1. **Scenario selector** with emoji art preview for each scenario (SVG inline)
2. **Vehicle Controls Panel** — throttle/brake/steer with visual feedback
3. **"Run Simulation" with animated progress** — `st.progress()` with time-step loop
4. **Animated Top-down vehicle trajectory** — SVG that draws the vehicle path based on steer/throttle
5. **Live metric chart** — speed-over-time line chart using `pd.DataFrame`
6. **Hazard encounter cards** — per-hazard mini timeline with severity color
7. **Final score ring** — re-uses `tx.score_ring_svg()`
8. **Smart scoring** — brake and steer genuinely affect avoided/collisions

---

### C — Premium 3D Redesign (`theme.py` + `theme_ext.py`)

Complete visual overhaul:

**Typography**
- Load Google Fonts: `Exo 2` (headings, brand) + `Inter` (body)
- Apply across all elements

**Background & Atmosphere**
- Animated gradient mesh background (CSS `@keyframes` hue-rotation on conic gradient)
- Subtle floating particle dots (pure CSS animation, no JS)
- Deep space navy → electric blue gradient

**3D Card System**
- Cards use `transform-style: preserve-3d`, `perspective`, subtle `rotateX/Y` on hover
- Glass with stronger `backdrop-filter: blur(20px) saturate(180%)`
- Neon border glow on hover with color matching severity

**Header Redesign**
- Full-width hero header with animated gradient text for brand name
- Pulsing status indicator
- Live clock display

**Sidebar Redesign**  
- Grouped navigation with icons and active-state highlight
- Bottom version badge
- Animated brand logo with glow

**Stat Cards**
- Animated count-up effect (CSS animation)
- Icon in colored circle background
- Micro shimmer animation

**Buttons & Inputs**
- Gradient fill primary button with hover scale
- Neon underline on hover for secondary

**Simulation Page Art**
- SVG scenario preview illustrations
- Animated vehicle SVG on trajectory

---

## Verification Plan

### Automated
```bash
# Run in project root after changes
python -m pytest tests/ -v
python -c "from dashboard import theme, theme_ext, pages_ext, pages_ext2; print('imports OK')"
python -c "from inference.detector import RoadHazardDetector; print('inference OK')"
python -c "from utils.severity import build_alert; print('utils OK')"
```

### Docker
```bash
docker build -t roadguardian .
docker run -p 8501:8501 -p 8000:8000 roadguardian
# Then check http://localhost:8501 and http://localhost:8000/health
```

### Manual UI
- Open dashboard → Simulation page → run all 4 scenarios
- Verify animated progress, trajectory SVG, metric chart
- Check 3D hover effects on cards
- Verify all 24 pages load without errors

