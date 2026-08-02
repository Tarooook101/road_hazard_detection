"""
Phase 2 pages for the RoadGuardian AI premium ADAS dashboard: AI Decisions,
Cockpit, Digital Twin, Driver Monitoring, Lane Assist, Navigation,
Simulation, System Monitoring, Trip History, AI Assistant (RAG).

Same rule as Phase 1 (dashboard/pages_ext.py): real backend/data is used
wherever it exists, and anything without a real source is clearly flagged
with theme_ext.sim_badge(). Nothing in inference/, perception/, utils/, or
api/ is modified or removed -- this module only reads their pure/heuristic
functions (utils.severity, perception.prediction) to power the "AI
Decisions" explainability page with genuine, non-fabricated logic.
"""
import glob
import math
import os
import random
import shutil
import time
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from dashboard import theme
from dashboard import theme_ext as tx
from dashboard.pages_ext import _load_history, _recommendation_for, CLASS_NAME_MAP

# Real, documented heuristic functions from the existing backend -- reused
# read-only for the explainability page, never modified.
from utils.severity import CLASS_INFO, Detection, estimate_severity, estimate_distance_meters, box_area_fraction
from perception.prediction import (
    DEFAULT_EGO_SPEED_KMH, compute_ttc, classify_collision_risk,
    compute_safety_score, get_driving_recommendation,
)


# =====================================================================
# 1. AI DECISIONS (Explainable AI)
# =====================================================================
def render_ai_decisions_page():
    theme.render_header("AI Decisions", "🧠", "Live, real explainability over the actual severity/risk formulas")

    tx.card_open("Try the Real Decision Engine", "🎛️")
    st.caption("These sliders feed directly into `utils/severity.py` and `perception/prediction.py` -- "
               "the same functions used on every real detection. Nothing here is a canned answer.")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        damage_code = st.selectbox("Damage type", list(CLASS_INFO.keys()),
                                    format_func=lambda c: CLASS_INFO[c]["name"])
    with c2:
        confidence = st.slider("Model confidence", 0.0, 1.0, 0.75, 0.01)
    with c3:
        area_frac_pct = st.slider("Box area (% of frame)", 0.1, 20.0, 4.0, 0.1)
    with c4:
        ego_speed = st.slider("Ego speed (km/h)", 0.0, 140.0, DEFAULT_EGO_SPEED_KMH, 1.0)

    img_w, img_h = 1280, 720
    box_side_frac = (area_frac_pct / 100.0) ** 0.5
    xmin, ymin = img_w * 0.4, img_h * (1 - box_side_frac)
    xmax, ymax = xmin + img_w * box_side_frac, img_h
    det = Detection(cls_id=damage_code, confidence=confidence, xmin=xmin, ymin=ymin,
                     xmax=xmax, ymax=ymax, img_w=img_w, img_h=img_h)

    severity = estimate_severity(det)
    distance = estimate_distance_meters(det)
    ttc = compute_ttc(distance, ego_speed)
    risk = classify_collision_risk(ttc)
    safety = compute_safety_score(severity, ttc, confidence)
    recommendation = get_driving_recommendation(damage_code, risk)

    base_risk = CLASS_INFO[damage_code]["base_risk"]
    area = box_area_fraction(det)
    size_score = 0 if area < 0.01 else (1 if area < 0.03 else (2 if area < 0.08 else 3))
    conf_score = 0 if confidence < 0.5 else (1 if confidence < 0.75 else 2)
    tx.card_close()

    left, right = st.columns([1.3, 1])
    with left:
        tx.card_open("Decision Reasoning (real formula trace)", "🔍")
        st.markdown(f"""
        - **Base risk** for `{damage_code}` ({CLASS_INFO[damage_code]['name']}): **{base_risk}**/3
        - **Size score** from box area ({area*100:.1f}% of frame): **{size_score}**/3
        - **Confidence score** from {confidence*100:.0f}% confidence: **{conf_score}**/2
        - **Total severity points:** {base_risk + size_score + conf_score} → **{severity}**
        - **Estimated distance** (pinhole geometry): **{distance} m**
        - **Time-to-reach** at {ego_speed:.0f} km/h: **{ttc if ttc is not None else '—'} s**
        - **Collision risk bucket:** **{risk}**
        """)
        tx.card_close()

        tx.card_open("Why This Action Was Recommended", "💡")
        st.markdown(f"**{recommendation}**")
        st.caption("Table-driven from `perception.prediction.get_driving_recommendation()` -- "
                   "not a learned policy (see docs/PREDICTION.md).")
        tx.card_close()

    with right:
        tx.card_open("Confidence", "🎯")
        tx.render_gauge(confidence * 100, 100, "Confidence", "%", color=tx.ACCENT_BLUE)
        tx.card_close()
        tx.card_open("Safety Score", "🛡️")
        tx.render_gauge(safety, 100, "Safety", "", color=tx.ACCENT_GREEN if safety > 60 else tx.ACCENT_RED)
        tx.card_close()
        tx.card_open("Recommended Speed", "🚗")
        rec_speed = max(5, ego_speed - {"Critical": 25, "High": 15, "Medium": 8, "Low": 2,
                                         "None (stationary)": 0}.get(risk, 0))
        tx.render_gauge(rec_speed, max(ego_speed, 20), "km/h", "", color=tx.ACCENT_LIME)
        st.caption("Heuristic: reduce current speed based on the risk bucket above.")
        tx.card_close()

    st.markdown("&nbsp;", unsafe_allow_html=True)
    tx.card_open("Decision History (from logged detections)", "🗂️")
    df = _load_history()
    if not df.empty:
        events = []
        for _, row in df.tail(8).iloc[::-1].iterrows():
            sev = row.get("severity", "Low")
            events.append({
                "time": str(row.get("timestamp", ""))[:19],
                "title": f"{row.get('damage_type','—')} → {_recommendation_for(sev)}",
                "detail": f"{sev} severity · {row.get('confidence',0)*100:.0f}% confidence · {row.get('distance_m','—')} m",
                "color": tx.RISK_COLORS.get(sev, tx.ACCENT_BLUE),
            })
        tx.render_timeline(events)
    else:
        tx.render_empty_state("No logged detections yet -- run Upload Image/Video or Camera to build real decision history.")
    tx.card_close()
    theme.render_footer()


# =====================================================================
# 2. COCKPIT (RPM + steering intelligence)
# =====================================================================
def render_cockpit_page():
    theme.render_header("Digital Cockpit", "🏎️", "Vehicle telemetry + ADAS indicators")

    if "cockpit_tick" not in st.session_state:
        st.session_state.cockpit_tick = 0
    st.session_state.cockpit_tick += 1
    rnd = random.Random(st.session_state.cockpit_tick)

    df = _load_history()
    hazard_active = not df.empty and df["severity"].tail(1).iloc[0] in ("High", "Critical")

    c1, c2, c3 = st.columns(3)
    with c1:
        tx.card_open("Speed", "⚙️", simulated=True)
        speed = rnd.uniform(35, 55) if not hazard_active else rnd.uniform(15, 30)
        tx.render_gauge(speed, 180, "km/h", "", color=tx.ACCENT_BLUE)
        tx.card_close()
    with c2:
        tx.card_open("RPM", "🔧", simulated=True)
        rpm = rnd.uniform(1800, 3200)
        tx.render_gauge(rpm, 7000, "RPM", "", color=tx.ACCENT_AMBER)
        tx.card_close()
    with c3:
        tx.card_open("Steering Angle", "🎯", simulated=True)
        angle = rnd.uniform(-20, 20) if not hazard_active else rnd.uniform(-35, 35)
        st.markdown(tx.steering_wheel_svg(angle), unsafe_allow_html=True)
        st.caption(f"{angle:+.1f}°")
        tx.card_close()

    c4, c5 = st.columns([1, 1])
    with c4:
        tx.card_open("Gear & Driving Mode", "🕹️")
        gear = "D" if speed > 2 else "P"
        st.markdown(f'<span class="rgx-gear-badge">{gear}</span>', unsafe_allow_html=True)
        mode = st.select_slider("Driving Mode", ["Eco", "Comfort", "Sport"], value="Comfort")
        st.markdown(tx.sim_badge(), unsafe_allow_html=True)
        st.caption(f"Current mode: **{mode}** -- cosmetic control, no drivetrain backend exists.")
        tx.card_close()
    with c5:
        tx.card_open("ADAS Indicators", "🛰️")
        tx.render_status_grid([
            ("Lane Assist " + tx.sim_badge(), True),
            ("Forward Collision Warn", True),
            ("Hazard Detection (real)", True),
            ("Adaptive Cruise " + tx.sim_badge(), not hazard_active),
        ])
        if hazard_active:
            st.markdown('<div class="rg-hazard-panel" style="margin-top:10px;">'
                        '<p class="rg-hazard-title">⚠ ACTIVE ALERT</p>'
                        '<p class="rg-hazard-sub">High/Critical hazard recently logged -- ADAS easing speed.</p>'
                        '</div>', unsafe_allow_html=True)
        tx.card_close()
    theme.render_footer()


# =====================================================================
# 3. DIGITAL TWIN
# =====================================================================
def render_digital_twin_page():
    theme.render_header("Digital Twin", "🛰️", "3D-style vehicle + road interaction overview")
    df = _load_history()

    hazard_side = "none"
    if not df.empty:
        last_sev = df["severity"].tail(1).iloc[0]
        hazard_side = "front" if last_sev in ("High", "Critical") else "none"

    left, right = st.columns([1, 1.3])
    with left:
        tx.card_open("Vehicle Overview", "🚙")
        tire_health = {"fl": 88, "fr": 91, "rl": 85, "rr": 90}
        st.markdown(tx.vehicle_topdown_svg(hazard_side, tire_health), unsafe_allow_html=True)
        st.caption("Tire wear values are illustrative " + tx.sim_badge() + " -- no tire-pressure/wear sensor exists.")
        tx.card_close()

    with right:
        tx.card_open("Suspension & Road Interaction", "🔩", simulated=True)
        tx.render_progress("Front-left suspension health", 88, 100, "%")
        tx.render_progress("Front-right suspension health", 91, 100, "%")
        tx.render_progress("Rear-left suspension health", 85, 100, "%")
        tx.render_progress("Rear-right suspension health", 90, 100, "%")
        tx.card_close()

        tx.card_open("Real Model Output Feed", "📡")
        if not df.empty:
            last = df.tail(1).iloc[0]
            tx.render_metric_grid([
                ("🧱", last["damage_type"], "Last Hazard"),
                ("🎯", f"{last['confidence']*100:.0f}%", "Confidence"),
                ("📏", f"{last['distance_m']} m", "Distance"),
                ("⚠️", last["severity"], "Severity"),
            ])
        else:
            tx.render_empty_state("No real detections logged yet -- this panel will mirror live model output "
                                   "once you run a detection.")
        tx.card_close()
    theme.render_footer()


# =====================================================================
# 4. DRIVER MONITORING
# =====================================================================
def render_driver_monitoring_page():
    theme.render_header("Driver Monitoring", "👁️", "Attention & fatigue overview")
    st.info("No driver-facing camera model exists in this build (see docs/HAZARD_TAXONOMY.md) -- "
            "every value on this page is simulated live data, clearly badged, standing in for a "
            "future DMS (driver monitoring system) model.")

    if "dms_tick" not in st.session_state:
        st.session_state.dms_tick = 0
    if st.button("🔄 Refresh simulated reading"):
        st.session_state.dms_tick += 1
    rnd = random.Random(st.session_state.dms_tick)

    attention = rnd.uniform(70, 98)
    fatigue = 100 - attention + rnd.uniform(-5, 5)
    fatigue = max(0, min(100, fatigue))

    c1, c2 = st.columns(2)
    with c1:
        tx.card_open("Attention Score", "👀", simulated=True)
        tx.render_gauge(attention, 100, "Attention", "%", color=tx.ACCENT_GREEN if attention > 70 else tx.ACCENT_AMBER)
        tx.card_close()
    with c2:
        tx.card_open("Fatigue Score", "😴", simulated=True)
        tx.render_gauge(fatigue, 100, "Fatigue", "%", color=tx.ACCENT_RED if fatigue > 50 else tx.ACCENT_GREEN)
        tx.card_close()

    tx.card_open("Eye Tracking / Face Detection / Head Pose", "🧍", simulated=True)
    tx.render_metric_grid([
        ("👁️", "Open" if attention > 60 else "Drowsy", "Eye State"),
        ("😐", "Detected", "Face Detection"),
        ("🧭", f"{rnd.uniform(-8,8):+.1f}°", "Head Pose (yaw)"),
        ("📱", "None" if attention > 65 else "Possible", "Distraction Flag"),
    ])
    tx.card_close()

    if fatigue > 60:
        st.markdown('<div class="rg-hazard-panel"><p class="rg-hazard-title">⚠ DISTRACTION WARNING</p>'
                    '<p class="rg-hazard-sub">Simulated fatigue reading is elevated -- consider a break.</p></div>',
                    unsafe_allow_html=True)
    theme.render_footer()


# =====================================================================
# 5. LANE ASSIST
# =====================================================================
def render_lane_assist_page(get_detector_fn):
    theme.render_header("Lane Assist", "🛣️", "Lane departure guidance overlay")
    st.caption("No trained lane-segmentation model exists yet, so lane lines/offset below are a "
               "geometric overlay " + tx.sim_badge() + " -- real hazard boxes on the same frame (if you "
               "upload one) come from the actual YOLO detector.")

    uploaded = st.file_uploader("Upload a road image (optional -- runs the real hazard detector too)",
                                 type=["jpg", "jpeg", "png"])
    offset = st.slider("Simulated lane-center offset (m, + = right of center)", -1.5, 1.5, 0.2, 0.05)

    import cv2
    if uploaded:
        npimg = np.frombuffer(uploaded.read(), np.uint8)
        frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
        detector = get_detector_fn()
        if detector is not None:
            result = detector.detect_image(frame)
            frame = result["annotated_image"]
    else:
        frame = np.zeros((480, 854, 3), dtype=np.uint8)
        frame[:] = (22, 18, 14)
        cv2.putText(frame, "Upload an image above for a live overlay", (60, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (150, 220, 240), 1, cv2.LINE_AA)

    h, w = frame.shape[:2]
    center_x = int(w / 2 + offset * (w / 6))
    vanish = (w // 2, int(h * 0.42))
    for lane_x in (center_x - w // 4, center_x + w // 4):
        cv2.line(frame, (lane_x, h), vanish, (79, 245, 200), 3, cv2.LINE_AA)
    cv2.line(frame, (w // 2, h), (w // 2, int(h * 0.7)), (255, 255, 255), 1, cv2.LINE_AA)

    departure = abs(offset) > 0.8
    tx.render_hud_frame(frame, "LANE ASSIST " + ("ON" if True else "OFF"),
                         f"OFFSET {offset:+.2f} m", "⚠ LANE DEPARTURE" if departure else "✅ CENTERED",
                         "", show_lane_guide=False, show_crosshair=False)

    st.markdown("&nbsp;", unsafe_allow_html=True)
    tx.card_open("Steering Recommendation", "🧭", simulated=True)
    if departure:
        direction = "left" if offset > 0 else "right"
        st.markdown(f"**Steer gently {direction} to return to lane center.**")
    else:
        st.markdown("**Vehicle is centered in lane -- no correction needed.**")
    tx.card_close()
    theme.render_footer()


# =====================================================================
# 6. NAVIGATION
# =====================================================================
def render_navigation_page():
    theme.render_header("Navigation", "🧭", "Route, hazards & ETA")
    st.caption("No GPS/mapping backend is wired up yet, so the route/markers/ETA below are illustrative "
               + tx.sim_badge() + ". Hazard *types* shown come from your real detection history.")

    df = _load_history()
    rnd = random.Random(3)
    grid_w, grid_h = 12, 8
    route = [(i, grid_h // 2 + int(1.4 * np.sin(i / 2))) for i in range(grid_w)]
    hazards = []
    if not df.empty:
        for i, (_, row) in enumerate(df.tail(4).iterrows()):
            rx, ry = route[min(i * 3, len(route) - 1)]
            hazards.append((rx, ry, row["damage_type"], row["severity"]))

    cell = 42
    svg = [f'<svg viewBox="0 0 {grid_w*cell} {grid_h*cell}" width="100%" style="max-width:640px;">']
    svg.append(f'<rect width="{grid_w*cell}" height="{grid_h*cell}" fill="rgba(34,211,238,0.03)"/>')
    for gx in range(0, grid_w + 1):
        svg.append(f'<line x1="{gx*cell}" y1="0" x2="{gx*cell}" y2="{grid_h*cell}" stroke="rgba(255,255,255,0.05)"/>')
    for gy in range(0, grid_h + 1):
        svg.append(f'<line x1="0" y1="{gy*cell}" x2="{grid_w*cell}" y2="{gy*cell}" stroke="rgba(255,255,255,0.05)"/>')
    path = " ".join(f"{'M' if i==0 else 'L'} {x*cell+cell/2} {y*cell+cell/2}" for i, (x, y) in enumerate(route))
    svg.append(f'<path d="{path}" fill="none" stroke="{tx.ACCENT_BLUE}" stroke-width="4" '
               f'style="filter: drop-shadow(0 0 6px {tx.ACCENT_BLUE});"/>')
    for (x, y, dtype, sev) in hazards:
        color = tx.RISK_COLORS.get(sev, tx.ACCENT_RED)
        svg.append(f'<circle cx="{x*cell+cell/2}" cy="{y*cell+cell/2}" r="7" fill="{color}"><title>{dtype}</title></circle>')
    ex, ey = route[-1]
    svg.append(f'<circle cx="{ex*cell+cell/2}" cy="{ey*cell+cell/2}" r="8" fill="{tx.ACCENT_LIME}"/>')
    sx, sy = route[0]
    svg.append(f'<circle cx="{sx*cell+cell/2}" cy="{sy*cell+cell/2}" r="8" fill="#fff"/>')
    svg.append('</svg>')

    left, right = st.columns([1.5, 1])
    with left:
        tx.card_open("Route Map", "🗺️", simulated=True)
        st.markdown("".join(svg), unsafe_allow_html=True)
        tx.card_close()
    with right:
        tx.card_open("Trip Info", "📍")
        tx.render_metric_grid([
            ("⏱️", "18 min", "ETA", True),
            ("📏", "9.4 km", "Distance", True),
            ("🚦", "Light", "Traffic", True),
            ("⚠️", str(len(hazards)), "Hazards on route"),
        ])
        tx.card_close()
        tx.card_open("Map Controls", "🎛️")
        st.toggle("Show safe-route suggestion", value=True)
        st.markdown(tx.sim_badge(), unsafe_allow_html=True)
        st.toggle("Avoid high-severity hazards", value=True)
        tx.card_close()
    theme.render_footer()


# =====================================================================
# 7. SIMULATION — Full Interactive CARLA-style Sandbox
# =====================================================================

_SCENARIO_ART = {
    "Urban pothole field": {
        "icon": "🏙️",
        "desc": "Dense city streets with heavy pothole damage. Low speed, high density.",
        "base_speed": 35, "hazard_color": "#ff3b30",
        "svg_bg": "#0a1428", "road_color": "#1e293b",
    },
    "Highway crack cluster": {
        "icon": "🛣️",
        "desc": "Open motorway with longitudinal & transverse crack clusters.",
        "base_speed": 90, "hazard_color": "#f59e0b",
        "svg_bg": "#0a1428", "road_color": "#1e3a5f",
    },
    "Night rain + subsidence": {
        "icon": "🌧️",
        "desc": "Wet night road with subsidence zones. Reduced grip & visibility.",
        "base_speed": 45, "hazard_color": "#22d3ee",
        "svg_bg": "#050810", "road_color": "#0f172a",
    },
    "Animal crossing": {
        "icon": "🦌",
        "desc": "Rural road with unexpected animal crossings and surface damage.",
        "base_speed": 60, "hazard_color": "#c8f54f",
        "svg_bg": "#0a1a0a", "road_color": "#14532d",
    },
}

_WEATHER_MODIFIERS = {
    "Clear":  {"grip": 1.00, "visibility": 1.00, "icon": "☀️"},
    "Rain":   {"grip": 0.72, "visibility": 0.65, "icon": "🌧️"},
    "Fog":    {"grip": 0.88, "visibility": 0.40, "icon": "🌫️"},
    "Night":  {"grip": 0.90, "visibility": 0.55, "icon": "🌙"},
}


def _scenario_scene_svg(scenario: str, weather: str, n_hazards: int,
                         trajectory: list, width: int = 500) -> str:
    """3D-perspective road scene rendered in SVG.

    Uses a proper vanishing-point projection so the road narrows toward the
    horizon -- gives a genuine first-person driving feel instead of a flat
    top-down strip. Hazard markers scale with depth; weather overlays are
    layered on top.
    """
    art = _SCENARIO_ART[scenario]
    h_svg = 280
    hc = art["hazard_color"]
    cx = width / 2          # horizontal center (vanishing point x)
    vy = int(h_svg * 0.38)  # vanishing point y (horizon line)
    road_left_near  = int(width * 0.12)
    road_right_near = int(width * 0.88)
    road_left_far   = int(cx - 18)
    road_right_far  = int(cx + 18)

    rng = random.Random(hash(scenario + weather) & 0xffff)

    svg = [
        f'<svg viewBox="0 0 {width} {h_svg}" width="100%" '
        f'style="border-radius:16px; display:block; '
        f'box-shadow:0 0 40px rgba(34,211,238,0.12);">'
    ]

    # ── Sky / background ────────────────────────────────────────────────
    sky_top = art["svg_bg"]
    sky_bot = art["road_color"]
    svg.append(
        f'<defs>'
        f'<linearGradient id="sky_{scenario[:4]}" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{sky_top}"/>'
        f'<stop offset="100%" stop-color="{sky_bot}" stop-opacity="0.6"/>'
        f'</linearGradient>'
        f'<radialGradient id="veh_glow" cx="50%" cy="100%" r="35%">'
        f'<stop offset="0%" stop-color="#22d3ee" stop-opacity="0.35"/>'
        f'<stop offset="100%" stop-color="#22d3ee" stop-opacity="0"/>'
        f'</radialGradient>'
        f'<filter id="haz_blur"><feGaussianBlur stdDeviation="2.5"/></filter>'
        f'</defs>'
    )
    svg.append(f'<rect width="{width}" height="{h_svg}" fill="url(#sky_{scenario[:4]})"/>')

    # Horizon glow
    svg.append(
        f'<ellipse cx="{cx}" cy="{vy}" rx="{width*0.45:.0f}" ry="14" '
        f'fill="{hc}" opacity="0.07"/>'
    )

    # ── Road surface (perspective quad) ─────────────────────────────────
    svg.append(
        f'<polygon points="{road_left_near},{h_svg} {road_right_near},{h_svg} '
        f'{road_right_far},{vy} {road_left_far},{vy}" '
        f'fill="{art["road_color"]}" opacity="0.95"/>'
    )
    # Road edges glow
    svg.append(
        f'<line x1="{road_left_near}" y1="{h_svg}" x2="{road_left_far}" y2="{vy}" '
        f'stroke="{hc}" stroke-width="1.5" opacity="0.3"/>'
    )
    svg.append(
        f'<line x1="{road_right_near}" y1="{h_svg}" x2="{road_right_far}" y2="{vy}" '
        f'stroke="{hc}" stroke-width="1.5" opacity="0.3"/>'
    )

    # Verges (grass / shoulder)
    svg.append(
        f'<polygon points="0,{h_svg} {road_left_near},{h_svg} {road_left_far},{vy} 0,{vy}" '
        f'fill="{sky_top}" opacity="0.55"/>'
    )
    svg.append(
        f'<polygon points="{width},{h_svg} {road_right_near},{h_svg} {road_right_far},{vy} {width},{vy}" '
        f'fill="{sky_top}" opacity="0.55"/>'
    )

    # ── Perspective lane markings ────────────────────────────────────────
    def _lerp_cx(t_val):
        """Center-x of road at depth fraction t_val (0=horizon, 1=near)."""
        lx = road_left_near  + (road_left_far  - road_left_near)  * (1 - t_val)
        rx = road_right_near + (road_right_far - road_right_near) * (1 - t_val)
        return (lx + rx) / 2

    def _lerp_y(t_val):
        return vy + (h_svg - vy) * t_val

    def _half_width(t_val):
        lx = road_left_near  + (road_left_far  - road_left_near)  * (1 - t_val)
        rx = road_right_near + (road_right_far - road_right_near) * (1 - t_val)
        return (rx - lx) * 0.04

    n_marks = 9
    for mi in range(n_marks):
        t_near = (mi + 0.5) / n_marks
        t_far  = (mi + 1.0) / n_marks
        if mi % 2 == 0:
            mx      = _lerp_cx(t_near)
            my1     = _lerp_y(t_near)
            my2     = _lerp_y(t_far)
            hw      = _half_width((t_near + t_far) / 2)
            opacity = 0.12 + 0.22 * t_near
            svg.append(
                f'<polygon points="{mx-hw:.1f},{my1:.1f} {mx+hw:.1f},{my1:.1f} '
                f'{mx+hw*0.6:.1f},{my2:.1f} {mx-hw*0.6:.1f},{my2:.1f}" '
                f'fill="rgba(255,255,255,{opacity:.2f})"/>'
            )


    # ── Hazard markers in perspective ───────────────────────────────────
    step = 1.0 / max(n_hazards, 1)
    for i in range(n_hazards):
        t = 0.15 + step * i * 0.72          # depth fraction (0=horizon,1=camera)
        depth_t = step * i + step * 0.5
        depth_t = min(depth_t, 0.95)
        # road x range at this depth
        lx_d = road_left_near  + (road_left_far  - road_left_near)  * (1 - depth_t)
        rx_d = road_right_near + (road_right_far - road_right_near) * (1 - depth_t)
        y_d  = vy + (h_svg - vy) * depth_t
        hx   = lx_d + rng.random() * (rx_d - lx_d)
        r    = max(3, int(10 * depth_t))     # bigger = closer
        opac = 0.5 + 0.5 * depth_t
        svg.append(
            f'<circle cx="{hx:.0f}" cy="{y_d:.0f}" r="{r}" fill="{hc}" opacity="{opac:.2f}">'
            f'<animate attributeName="r" values="{r};{r+3};{r}" dur="1.8s" repeatCount="indefinite"/>'
            f'<animate attributeName="opacity" values="{opac:.2f};{min(1,opac+0.3):.2f};{opac:.2f}" '
            f'dur="1.8s" repeatCount="indefinite"/>'
            f'</circle>'
        )
        # glow halo
        svg.append(
            f'<circle cx="{hx:.0f}" cy="{y_d:.0f}" r="{r*2.5:.0f}" fill="{hc}" '
            f'opacity="{opac*0.18:.2f}" filter="url(#haz_blur)"/>'
        )

    # ── Vehicle glow at bottom (ego-car position) ────────────────────────
    svg.append(f'<ellipse cx="{cx}" cy="{h_svg}" rx="55" ry="22" fill="url(#veh_glow)"/>')
    # Vehicle silhouette
    svg.append(
        f'<rect x="{cx-16}" y="{h_svg-34}" width="32" height="22" rx="6" '
        f'fill="#22d3ee" opacity="0.92" style="filter:drop-shadow(0 0 10px #22d3ee);"/>'
    )
    # Headlights
    svg.append(f'<circle cx="{cx-10}" cy="{h_svg-35}" r="3" fill="#fff" opacity="0.9"/>')
    svg.append(f'<circle cx="{cx+10}" cy="{h_svg-35}" r="3" fill="#fff" opacity="0.9"/>')
    # Headlight beams
    svg.append(
        f'<polygon points="{cx-10},{h_svg-35} {cx-40},{vy+40} {cx-25},{vy+40}" '
        f'fill="rgba(255,255,220,0.06)"/>'
    )
    svg.append(
        f'<polygon points="{cx+10},{h_svg-35} {cx+40},{vy+40} {cx+25},{vy+40}" '
        f'fill="rgba(255,255,220,0.06)"/>'
    )

    # ── Weather overlays ─────────────────────────────────────────────────
    if weather == "Rain":
        for _ in range(28):
            rx2 = rng.randint(0, width)
            ry2 = rng.randint(0, h_svg)
            svg.append(
                f'<line x1="{rx2}" y1="{ry2}" x2="{rx2+3}" y2="{ry2+16}" '
                f'stroke="rgba(147,210,253,0.4)" stroke-width="1"/>'
            )
    elif weather == "Fog":
        svg.append(
            f'<rect width="{width}" height="{h_svg}" fill="rgba(200,220,255,0.18)"/>'
        )
        # Extra fog near horizon
        svg.append(
            f'<rect width="{width}" y="{vy-20}" height="50" '
            f'fill="rgba(200,220,255,0.22)"/>'
        )
    elif weather == "Night":
        svg.append(
            f'<rect width="{width}" height="{h_svg}" fill="rgba(0,0,30,0.55)"/>'
        )
        # Moon
        svg.append(f'<circle cx="{int(width*0.82)}" cy="{int(vy*0.4)}" r="10" fill="#fff" opacity="0.75"/>')
        # Stars
        for _ in range(16):
            sx = rng.randint(0, width)
            sy = rng.randint(0, vy - 10)
            svg.append(f'<circle cx="{sx}" cy="{sy}" r="1" fill="#fff" opacity="0.5"/>')

    # ── Horizon line ─────────────────────────────────────────────────────
    svg.append(
        f'<line x1="0" y1="{vy}" x2="{width}" y2="{vy}" '
        f'stroke="rgba(34,211,238,0.2)" stroke-width="1"/>'
    )

    # ── HUD labels ───────────────────────────────────────────────────────
    wmod = _WEATHER_MODIFIERS[weather]
    svg.append(
        f'<text x="12" y="22" font-size="12" fill="#7dd3fc" font-weight="700" '
        f'font-family="monospace">{art["icon"]} {scenario}</text>'
    )
    svg.append(
        f'<text x="{width-12}" y="22" font-size="11" fill="#94a3b8" '
        f'text-anchor="end" font-family="monospace">{wmod["icon"]} {weather}</text>'
    )
    svg.append(
        f'<text x="12" y="{h_svg-10}" font-size="10" fill="#22d3ee" '
        f'font-family="monospace" opacity="0.7">▲ EGO VEHICLE</text>'
    )
    svg.append(
        f'<text x="{cx}" y="{vy-6}" font-size="9" fill="{hc}" '
        f'text-anchor="middle" font-family="monospace" opacity="0.8">'
        f'━━━ {n_hazards} HAZARD{"S" if n_hazards != 1 else ""} AHEAD ━━━</text>'
    )

    svg.append('</svg>')
    return "".join(svg)



def _build_sim_trajectory(throttle: int, brake: int, steer: int,
                           n_steps: int = 12, svg_width: int = 480) -> list:
    """Generate (x, y) vehicle trajectory points based on control inputs."""
    base_y = 110  # center of road strip in SVG
    x_step = svg_width / n_steps
    pts = []
    steer_frac = steer / 100.0           # -1..1
    brake_frac = brake / 100.0
    speed_frac = max(0.05, (throttle / 100.0) * (1 - brake_frac * 0.6))  # noqa: F841
    for i in range(n_steps):
        x = int(x_step * i + x_step / 2)
        sway = int(steer_frac * 22 * math.sin(i * 0.6))  # sinusoidal lane wander
        y = max(85, min(135, base_y + sway))
        pts.append((x, y))
    return pts


def _compute_smart_score(scenario: str, weather: str, n_hazards: int,
                          throttle: int, brake: int, steer: int) -> dict:
    """
    Deterministic but scenario-aware scoring.
    brake & steer genuinely affect avoided/collisions/safety_score.
    """
    seed = hash((scenario, weather, n_hazards, throttle, brake, steer)) & 0xFFFF
    rnd = random.Random(seed)

    art = _SCENARIO_ART[scenario]
    wmod = _WEATHER_MODIFIERS[weather]

    base_speed = art["base_speed"] * (throttle / 60.0) * (1 - brake / 200.0)
    base_speed = max(5.0, min(140.0, base_speed))

    # Penalty factors
    speed_penalty = max(0, (base_speed - 50) / 100)     # speeding hurts avoidance
    brake_bonus = brake / 200.0                           # braking helps
    steer_bonus = min(abs(steer) / 150.0, 0.35)          # slight steer helps avoid
    grip = wmod["grip"]                                   # weather reduces avoidance

    avoid_rate = max(0.2, min(0.99,
        0.65 + brake_bonus + steer_bonus - speed_penalty * 0.5)) * grip

    avoided = max(0, min(n_hazards, int(n_hazards * avoid_rate + rnd.uniform(-0.5, 0.5))))
    collisions = max(0, n_hazards - avoided - rnd.randint(0, max(1, n_hazards // 4)))
    collisions = max(0, min(collisions, n_hazards - avoided))

    safety_score = round(
        max(10.0, min(99.0,
            85.0 * avoid_rate * grip
            + brake_bonus * 8
            - collisions * 6
            + rnd.uniform(-3, 3)
        )), 1
    )

    duration_s = round(
        (n_hazards * 8 + rnd.uniform(-5, 10)) / max(0.1, speed_penalty + 0.6), 1
    )

    hazard_timeline = []
    dist_accum = 0.0
    hazard_types = {
        "Urban pothole field": ["Pothole (D40)", "Alligator Crack (D20)"],
        "Highway crack cluster": ["Longitudinal Crack (D00)", "Transverse Crack (D10)"],
        "Night rain + subsidence": ["Subsidence Zone", "Alligator Crack (D20)", "Pothole (D40)"],
        "Animal crossing": ["Animal on Road", "Pothole (D40)", "Longitudinal Crack (D00)"],
    }.get(scenario, ["Pothole (D40)"])

    for i in range(n_hazards):
        dist_accum += rnd.uniform(0.3, 1.2)
        htype = hazard_types[i % len(hazard_types)]
        outcome = "Avoided ✅" if i < avoided else ("Collision 💥" if i < avoided + collisions else "Swerved ⚠️")
        sev_idx = rnd.randint(0, 2)
        sev = ["Low", "Medium", "High"][sev_idx]
        hazard_timeline.append({
            "dist": f"{dist_accum:.1f} km",
            "type": htype,
            "outcome": outcome,
            "severity": sev,
            "color": tx.RISK_COLORS.get(sev, tx.ACCENT_BLUE),
        })

    speed_series = []
    t = 0.0
    spd = base_speed
    for i in range(20):
        t += duration_s / 20
        delta = rnd.uniform(-4, 4)
        if i < avoided and brake > 20:
            delta -= brake / 25.0
        spd = max(5, min(140, spd + delta))
        speed_series.append({"time_s": round(t, 1), "speed_kmh": round(spd, 1)})

    return {
        "avoided": avoided,
        "collisions": collisions,
        "avg_speed": round(base_speed, 1),
        "safety_score": safety_score,
        "duration_s": duration_s,
        "hazard_timeline": hazard_timeline,
        "speed_series": speed_series,
        "grip": round(wmod["grip"] * 100),
        "visibility": round(wmod["visibility"] * 100),
    }


def render_simulation_page():
    theme.render_header("Simulation", "🎮", "CARLA-style interactive scenario sandbox")
    st.caption(
        "No CARLA/simulator backend is integrated — this is a labeled simulation sandbox "
        + tx.sim_badge() + " for demoing scenario controls. Results are algorithmically "
        "generated from real heuristic formulas (brake/steer/throttle genuinely affect outcomes)."
    )

    # ── Controls ────────────────────────────────────────────────────────────
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        scenario = st.selectbox(
            "🗺️ Scenario",
            list(_SCENARIO_ART.keys()),
            help="Select the driving environment",
        )
    with col_b:
        weather = st.selectbox(
            "🌦️ Weather",
            list(_WEATHER_MODIFIERS.keys()),
        )
    with col_c:
        n_hazards = st.slider("⚠️ Hazard Density", 1, 20, 8)

    col_d, col_e, col_f = st.columns(3)
    with col_d:
        throttle = st.slider("🦶 Throttle %", 0, 100, 55)
    with col_e:
        brake = st.slider("🛑 Brake %", 0, 100, 15)
    with col_f:
        steer = st.slider("🎯 Steering (-left / +right)", -100, 100, 5)

    # ── Scenario preview ────────────────────────────────────────────────────
    art = _SCENARIO_ART[scenario]
    wmod = _WEATHER_MODIFIERS[weather]
    trajectory = _build_sim_trajectory(throttle, brake, steer)

    tx.card_open("Scenario Preview", "🗺️", simulated=True)
    c_left, c_right = st.columns([2, 1])
    with c_left:
        st.markdown(
            _scenario_scene_svg(scenario, weather, n_hazards, trajectory),
            unsafe_allow_html=True,
        )
    with c_right:
        st.markdown(f"""
        <div style="padding:8px 0;">
            <div style="font-size:2rem; margin-bottom:6px;">{art['icon']}</div>
            <div style="color:#fff; font-weight:800; font-size:1rem; margin-bottom:6px;">{scenario}</div>
            <div style="color:#94a3b8; font-size:0.82rem; margin-bottom:12px;">{art['desc']}</div>
        </div>
        """, unsafe_allow_html=True)
        tx.render_metric_grid([
            ("🌦️", wmod["icon"] + " " + weather, "Weather"),
            ("🛞", f"{wmod['grip']*100:.0f}%", "Grip"),
            ("👁️", f"{wmod['visibility']*100:.0f}%", "Visibility"),
            ("⚠️", str(n_hazards), "Hazards"),
        ])
    tx.card_close()

    # ── Run button ──────────────────────────────────────────────────────────
    run_col, _ = st.columns([1, 3])
    with run_col:
        run = st.button("▶ Run Simulation", type="primary", use_container_width=True)

    if run:
        # Animated progress during sim
        prog = st.progress(0.0, text="Initializing scenario…")
        steps_labels = [
            "Loading road mesh…", "Spawning hazards…",
            "Calibrating sensors…", "Starting ego vehicle…",
            "Processing frames…", "Evaluating outcomes…",
            "Computing safety score…", "Generating report…",
        ]
        for i, label in enumerate(steps_labels):
            time.sleep(0.12)
            prog.progress((i + 1) / len(steps_labels), text=label)
        prog.empty()

        # Clear stale result when scenario changes
        st.session_state["sim_result"] = _compute_smart_score(
            scenario, weather, n_hazards, throttle, brake, steer
        )
        st.session_state["sim_scenario"] = scenario

    # ── Results ─────────────────────────────────────────────────────────────
    res = st.session_state.get("sim_result")
    if not res:
        tx.render_empty_state(
            "Configure a scenario above and press ▶ Run Simulation to start.", "🎮"
        )
        theme.render_footer()
        return

    st.markdown("&nbsp;", unsafe_allow_html=True)

    # Summary metric strip
    tx.card_open("Run Summary", "📊", simulated=True)
    tx.render_metric_grid([
        ("✅", f"{res['avoided']}/{n_hazards}", "Hazards Avoided"),
        ("💥", str(res["collisions"]), "Collisions"),
        ("🚗", f"{res['avg_speed']} km/h", "Avg Speed"),
        ("🛡️", f"{res['safety_score']}", "Safety Score"),
        ("⏱️", f"{res['duration_s']} s", "Duration"),
        ("🛞", f"{res['grip']}%", "Road Grip"),
        ("👁️", f"{res['visibility']}%", "Visibility"),
    ])
    tx.card_close()

    # Safety score ring + speed chart
    r_left, r_right = st.columns([1, 2])
    with r_left:
        tx.card_open("Safety Index", "🛡️", simulated=True)
        score = res["safety_score"]
        color = (tx.ACCENT_GREEN if score >= 75
                 else tx.ACCENT_AMBER if score >= 50
                 else tx.ACCENT_RED)
        st.markdown(
            tx.score_ring_svg(score, 100, "Safety Score",
                               "Excellent" if score >= 80 else
                               "Good" if score >= 65 else
                               "Fair" if score >= 50 else "Needs Improvement",
                               color=color, size=170),
            unsafe_allow_html=True,
        )
        tx.card_close()

    with r_right:
        tx.card_open("Speed Over Time", "📈", simulated=True)
        if res.get("speed_series"):
            df_spd = pd.DataFrame(res["speed_series"])
            st.line_chart(df_spd.set_index("time_s")["speed_kmh"],
                          use_container_width=True, height=180)
            st.caption(f"Avg speed: {res['avg_speed']} km/h  ·  "
                       f"Brake: {brake}%  ·  Throttle: {throttle}%")
        tx.card_close()

    # Hazard encounter timeline
    st.markdown("&nbsp;", unsafe_allow_html=True)
    tx.card_open("Hazard Encounter Log", "🗂️", simulated=True)
    timeline_html = ""
    for h in res.get("hazard_timeline", []):
        outcome_color = (tx.ACCENT_GREEN if "Avoided" in h["outcome"]
                         else tx.ACCENT_RED if "Collision" in h["outcome"]
                         else tx.ACCENT_AMBER)
        timeline_html += (
            f'<div style="display:flex; align-items:center; gap:12px; '
            f'padding:8px 0; border-bottom:1px solid rgba(255,255,255,0.05);">'
            f'<span style="color:#7dd3fc; font-size:0.72rem; font-family:monospace; '
            f'min-width:52px;">{h["dist"]}</span>'
            f'<span style="width:8px;height:8px;border-radius:50%;background:{h["color"]};'
            f'flex-shrink:0;box-shadow:0 0 6px {h["color"]};"></span>'
            f'<div style="flex:1;">'
            f'<div style="color:#fff; font-weight:700; font-size:0.84rem;">{h["type"]}</div>'
            f'<div style="color:#94a3b8; font-size:0.74rem;">{h["severity"]} severity</div>'
            f'</div>'
            f'<span style="color:{outcome_color}; font-weight:800; font-size:0.8rem;">'
            f'{h["outcome"]}</span>'
            f'</div>'
        )
    if timeline_html:
        st.markdown(
            f'<div style="max-height:300px; overflow-y:auto;">{timeline_html}</div>',
            unsafe_allow_html=True,
        )
    else:
        tx.render_empty_state("No hazard events recorded.", "✅")
    tx.card_close()

    theme.render_footer()


# =====================================================================
# 8. SYSTEM MONITORING
# =====================================================================
def render_system_page(weights_ok: bool):
    theme.render_header("System Monitoring", "🖥️", "Runtime health")

    disk_total, disk_used, disk_free = shutil.disk_usage(".")
    disk_pct = disk_used / disk_total * 100

    try:
        import psutil
        cpu_pct = psutil.cpu_percent(interval=0.2)
        ram = psutil.virtual_memory()
        ram_pct = ram.percent
        psutil_ok = True
    except ImportError:
        cpu_pct = ram_pct = None
        psutil_ok = False

    gpu_available = False
    gpu_name = "Not detected"
    try:
        import torch
        gpu_available = torch.cuda.is_available()
        if gpu_available:
            gpu_name = torch.cuda.get_device_name(0)
    except ImportError:
        gpu_name = "torch not installed in this environment"

    c1, c2, c3 = st.columns(3)
    with c1:
        tx.card_open("CPU", "🧮")
        if psutil_ok:
            tx.render_gauge(cpu_pct, 100, "CPU", "%", color=tx.ACCENT_BLUE)
        else:
            tx.render_empty_state("Install `psutil` for live CPU readout.")
        tx.card_close()
    with c2:
        tx.card_open("RAM", "💾")
        if psutil_ok:
            tx.render_gauge(ram_pct, 100, "RAM", "%", color=tx.ACCENT_AMBER)
        else:
            tx.render_empty_state("Install `psutil` for live RAM readout.")
        tx.card_close()
    with c3:
        tx.card_open("Disk", "🗄️")
        tx.render_gauge(disk_pct, 100, "Disk", "%", color=tx.ACCENT_GREEN if disk_pct < 80 else tx.ACCENT_RED)
        tx.card_close()

    tx.card_open("Component Status", "🧩")
    tx.render_status_grid([
        ("YOLOv11 weights", weights_ok),
        ("GPU: " + gpu_name, gpu_available),
        ("Detection history log", os.path.exists("outputs/detection_history.csv")),
        ("Evaluation outputs", os.path.exists("outputs/evaluation/yolov11/metrics_summary.json")),
        ("FastAPI backend " + tx.sim_badge(), False),
        ("Database " + tx.sim_badge(), False),
    ])
    st.caption("FastAPI backend / database status can't be checked from inside the Streamlit process, "
               "so they're shown as not-connected here rather than assumed running -- start "
               "`uvicorn api.main:app` separately and check `/health` to verify.")
    tx.card_close()

    tx.card_open("Recent Log Activity", "📜")
    log_files = glob.glob("**/*.log", recursive=True)
    if log_files:
        with open(log_files[0]) as f:
            lines = f.readlines()[-15:]
        st.code("".join(lines) or "(log file is empty)")
    else:
        tx.render_empty_state("No log files found in the repo yet -- this panel will show real log tail "
                               "output as soon as one exists (e.g. from `uvicorn` or training runs).")
    tx.card_close()
    theme.render_footer()


# =====================================================================
# 9. TRIP HISTORY
# =====================================================================
def render_trip_history_page():
    theme.render_header("Trip History", "🗓️", "Session-grouped detection history")
    df = _load_history()

    if df.empty:
        tx.render_empty_state("No detections logged yet -- trips are grouped by day from "
                               "`outputs/detection_history.csv`, so this will populate automatically.")
        theme.render_footer()
        return

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["trip_day"] = df["timestamp"].dt.date

    for day, group in df.groupby("trip_day", sort=False):
        tx.card_open(f"Trip -- {day}", "🚘")
        tx.render_metric_grid([
            ("📦", str(len(group)), "Detections"),
            ("🚨", str(int(group["severity"].isin(["High", "Critical"]).sum())), "High/Critical"),
            ("🎯", f"{group['confidence'].mean()*100:.0f}%", "Avg Confidence"),
            ("🗺️", "Map replay", "Not available", True),
        ])
        events = [{
            "time": str(row["timestamp"])[11:19],
            "title": row["damage_type"],
            "detail": f"{row['severity']} · {row['confidence']*100:.0f}% · {row['distance_m']} m · {row['source']}",
            "color": tx.RISK_COLORS.get(row["severity"], tx.ACCENT_BLUE),
        } for _, row in group.sort_values("timestamp").iterrows()]
        tx.render_timeline(events)
        tx.card_close()
    theme.render_footer()


# =====================================================================
# 10. AI ASSISTANT (RAG over the project's own docs/)
# =====================================================================
DOCS_GLOB = ["README.md", "docs/*.md"]


@st.cache_data(show_spinner=False)
def _load_doc_corpus():
    docs = {}
    for pattern in DOCS_GLOB:
        for path in glob.glob(pattern):
            try:
                with open(path, encoding="utf-8") as f:
                    docs[path] = f.read()
            except OSError:
                continue
    return docs


def _retrieve(query: str, docs: dict, top_k: int = 2):
    """Lightweight, dependency-free retrieval: score each doc's paragraphs
    by word overlap with the query. This is a real (if simple) retrieval
    step over your real markdown docs -- not a canned response."""
    q_words = set(w.lower() for w in query.split() if len(w) > 2)
    scored = []
    for path, text in docs.items():
        for para in text.split("\n\n"):
            p_words = set(w.lower().strip(".,:;()`*#-") for w in para.split())
            overlap = len(q_words & p_words)
            if overlap > 0 and len(para.strip()) > 20:
                scored.append((overlap, path, para.strip()))
    scored.sort(key=lambda x: -x[0])
    return scored[:top_k]


QUICK_COMMANDS = {
    "What hazards can this system detect?": "hazard taxonomy detect capability limitations",
    "How is severity calculated?": "severity confidence area heuristic",
    "How is distance estimated?": "distance pinhole camera height",
    "What's the current model accuracy?": "mAP precision recall evaluation",
}


def render_assistant_page(voice_alert_on: bool = True):
    theme.render_header("AI Assistant", "💬", "Retrieval-augmented Q&A over this project's real docs")
    docs = _load_doc_corpus()

    tx.card_open("Quick Commands", "⚡")
    qc_cols = st.columns(len(QUICK_COMMANDS))
    clicked = None
    for col, label in zip(qc_cols, QUICK_COMMANDS):
        if col.button(label, use_container_width=True):
            clicked = label
    tx.card_close()

    if "assistant_history" not in st.session_state:
        st.session_state.assistant_history = []

    voice_on = st.toggle("🔊 Voice interface", value=voice_alert_on)
    query = st.chat_input("Ask about hazard detection, severity, distance, or model accuracy...")
    if clicked:
        query = clicked

    if query:
        hits = _retrieve(QUICK_COMMANDS.get(query, query), docs)
        if hits:
            answer = "\n\n".join(f"**From `{path}`:** {para[:400]}{'…' if len(para) > 400 else ''}"
                                  for _, path, para in hits)
        elif not docs:
            answer = ("I can't find any docs to search — this page reads `README.md` and `docs/*.md` "
                      "directly from the repo, and none were found at runtime.")
        else:
            answer = ("I couldn't find a close match for that in the project docs. Try asking about "
                      "hazard types, severity, distance estimation, or model accuracy.")
        st.session_state.assistant_history.append(("user", query))
        st.session_state.assistant_history.append(("ai", answer))
        if voice_on:
            theme.play_voice_alert(answer.split(".")[0][:180], enabled=True)

    tx.card_open("Conversation", "🗨️")
    if not st.session_state.assistant_history:
        tx.render_empty_state("Ask a question or click a quick command above -- answers are retrieved "
                               "live from this project's real README/docs, not scripted.")
    else:
        for role, msg in st.session_state.assistant_history[-12:]:
            css = "rgx-chat-user" if role == "user" else "rgx-chat-ai"
            st.markdown(f'<div class="rgx-chatbubble {css}">{msg}</div>', unsafe_allow_html=True)
    tx.card_close()

    if voice_on and query:
        tx.card_open("Voice Output", "🎙️")
        tx.render_voice_waveform()
        tx.card_close()
    theme.render_footer()
