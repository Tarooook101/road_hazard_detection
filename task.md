# Task Checklist

## A — Bug Fixes
- [/] Fix `requirements.txt` (opencv-headless, remove pyttsx3)
- [/] Fix `Dockerfile` (healthcheck, remove espeak-ng)
- [/] Fix `docker-compose.yml` (image tags, healthcheck, restart)
- [/] Create `.dockerignore`
- [/] Create `render.yaml`
- [/] Create `inference/__init__.py`
- [/] Create `utils/__init__.py`
- [/] Fix `dashboard/app.py` (outputs dir creation, sidebar groups)
- [/] Fix `_build_pdf_report` fpdf2 API

## B — Simulation Page Full Rebuild
- [/] Rebuild `render_simulation_page()` in `pages_ext2.py`

## C — Premium 3D Redesign
- [/] Rebuild `theme.py` (Google Fonts, 3D cards, neon, hero header)
- [/] Rebuild `theme_ext.py` (3D card system, animated backgrounds, premium widgets)
