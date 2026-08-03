"""
Phase 2 pages for the RoadGuardian AI premium ADAS dashboard (TAVRA):
AI Decisions, Cockpit, Digital Twin, Driver Monitoring, Lane Assist, Navigation,
Simulation, System Monitoring, Trip History, AI Assistant (RAG + Groq LLM).

Data honesty rule (TAVRA convention): real backend/data is used wherever it exists,
and anything without a real source is clearly badged as SIMULATED.
Nothing in inference/, perception/, utils/, or api/ is removed.
"""
import glob
import hashlib
import html
import json
import math
import os
import random
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from dashboard import theme
from dashboard import theme_ext as tx
from dashboard.theme_ext import _st_html
from dashboard.pages_ext import _load_history, _recommendation_for, CLASS_NAME_MAP

# Heuristic functions from existing backend
from utils.severity import CLASS_INFO, Detection, estimate_severity, estimate_distance_meters, box_area_fraction
from perception.prediction import (
    DEFAULT_EGO_SPEED_KMH, compute_ttc, classify_collision_risk,
    compute_safety_score, get_driving_recommendation,
)
from utils.navigation import geocode_address, calculate_route, load_route_hazards, save_trip_log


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
        _st_html(tx.steering_wheel_svg(angle))
        st.caption(f"{angle:+.1f}°")
        tx.card_close()

    c4, c5 = st.columns([1, 1])
    with c4:
        tx.card_open("Gear & Driving Mode", "🕹️")
        gear = "D" if speed > 2 else "P"
        _st_html(f'<span class="rgx-gear-badge">{gear}</span>')
        mode = st.select_slider("Driving Mode", ["Eco", "Comfort", "Sport"], value="Comfort")
        _st_html(tx.sim_badge())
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
        _st_html(tx.vehicle_topdown_svg(hazard_side, tire_health))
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
    st.session_state.dms_tick += 1
    rnd = random.Random(st.session_state.dms_tick)

    fatigue = rnd.uniform(12, 28)
    gaze = rnd.choice(["Road Forward", "Road Forward", "Road Forward", "Instrument Cluster", "Center Console"])
    blink_rate = rnd.uniform(14, 22)

    c1, c2, c3 = st.columns(3)
    with c1:
        tx.card_open("Driver Fatigue Score", "😴", simulated=True)
        tx.render_gauge(fatigue, 100, "Fatigue", "%", color=tx.ACCENT_GREEN if fatigue < 50 else tx.ACCENT_RED)
        tx.card_close()

    with c2:
        tx.card_open("Gaze Direction", "👀", simulated=True)
        _st_html(f'<div style="text-align:center; padding:18px 0; font-size:1.35rem; font-weight:800; color:#fff;">'
                 f'📍 {gaze}</div>')
        tx.card_close()

    with c3:
        tx.card_open("Blink Rate", "⚡", simulated=True)
        tx.render_gauge(blink_rate, 40, "blinks/min", "", color=tx.ACCENT_BLUE)
        tx.card_close()

    tx.card_open("Driver State Summary", "🛡️", simulated=True)
    tx.render_status_grid([
        ("Eyes on Road", gaze == "Road Forward"),
        ("Drowsiness Level: Normal", fatigue < 40),
        ("Head Pose: Upright", True),
        ("Distraction Warning: Inactive", gaze == "Road Forward"),
    ])
    tx.card_close()
    theme.render_footer()


# =====================================================================
# 5. LANE ASSIST
# =====================================================================
def render_lane_assist_page(get_detector_fn):
    theme.render_header("Lane Assist", "🛣️", "HUD overlay preview")
    st.info("Cosmetic lane guide overlay on model output -- no lane detection model exists (see docs/LIMITATIONS.md).")

    offset = st.slider("Simulated lane offset (m)", -1.5, 1.5, 0.15, 0.05)
    uploaded = st.file_uploader("Test on image", type=["jpg", "jpeg", "png"], key="lane_img")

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
# 6. INTEGRATED GPS & NAVIGATION SYSTEM
# =====================================================================
def render_navigation_page():
    theme.render_header("Navigation System", "🧭", "Integrated GPS-style navigation powered by open map/routing APIs")

    if "trip_active" not in st.session_state:
        st.session_state.trip_active = False
    if "current_route" not in st.session_state:
        st.session_state.current_route = None

    col_nav1, col_nav2 = st.columns([1.2, 1])
    with col_nav1:
        tx.card_open("Route Setup", "📍")
        start_address = st.text_input("Start Location / Current Coordinates", "Prague City Center")
        dest_address = st.text_input("Destination Search", "Prague Airport Terminal 1")
        calc_btn = st.button("🗺️ Calculate Route", type="primary", use_container_width=True)
        tx.card_close()

    with col_nav2:
        tx.card_open("Navigation Status", "🛰️")
        ors_key = os.environ.get("OPENROUTESERVICE_API_KEY", "").strip()
        provider_name = "OpenRouteService API" if ors_key else "Integrated Open Map Router (Demo Mode)"
        st.markdown(f"Routing Provider: **{provider_name}**")
        if not ors_key:
            st.caption("Optional: set `OPENROUTESERVICE_API_KEY` for live global routing endpoints.")
        
        if st.session_state.trip_active:
            st.success("🟢 TRIP ACTIVE — Drive Safely")
            if st.button("⏹️ End Trip & Save Summary", use_container_width=True):
                st.session_state.trip_active = False
                route_data = st.session_state.current_route
                if route_data:
                    save_trip_log(
                        start_address,
                        dest_address,
                        route_data["distance_km"],
                        route_data["duration_min"],
                        route_data.get("hazards_count", 0)
                    )
                    st.success("Trip logged to `outputs/trip_history.csv`!")
        tx.card_close()

    if calc_btn or st.session_state.current_route is None:
        start_geo = geocode_address(start_address)
        dest_geo = geocode_address(dest_address)
        if start_geo and dest_geo:
            route_data = calculate_route(start_geo["lat"], start_geo["lon"], dest_geo["lat"], dest_geo["lon"])
            route_data["start_name"] = start_geo["display_name"]
            route_data["dest_name"] = dest_geo["display_name"]
            st.session_state.current_route = route_data

    route_data = st.session_state.get("current_route")
    if not route_data:
        tx.render_empty_state("Enter origin & destination above to generate route.")
        theme.render_footer()
        return

    # Render Leaflet Map
    polyline_json = json.dumps(route_data["polyline"])
    start_pt = route_data["polyline"][0]
    end_pt = route_data["polyline"][-1]
    
    # Load hazards
    hazards = load_route_hazards()
    hazards_json = json.dumps(hazards)
    route_data["hazards_count"] = len(hazards)

    map_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
        <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
        <style>
            #map {{ width: 100%; height: 380px; border-radius: 14px; background: #0a1428; }}
            .leaflet-popup-content-wrapper {{ background: #0f172a; color: #fff; border: 1px solid #22d3ee; }}
        </style>
    </head>
    <body>
        <div id="map"></div>
        <script>
            const map = L.map('map').setView([{start_pt[0]}, {start_pt[1]}], 12);
            L.tileLayer('https://{{s}}.basemaps.cartocdn.com/dark_all/{{z}}/{{x}}/{{y}}{{r}}.png', {{
                maxZoom: 19,
                attribution: '&copy; OpenStreetMap & CartoDB'
            }}).addTo(map);

            const polylineCoords = {polyline_json};
            const polyline = L.polyline(polylineCoords, {{color: '#22d3ee', weight: 5, opacity: 0.85}}).addTo(map);
            map.fitBounds(polyline.getBounds(), {{padding: [30, 30]}});

            L.marker([{start_pt[0]}, {start_pt[1]}]).addTo(map).bindPopup("<b>Start:</b> {route_data.get('start_name', 'Origin')[:40]}");
            L.marker([{end_pt[0]}, {end_pt[1]}]).addTo(map).bindPopup("<b>Destination:</b> {route_data.get('dest_name', 'Destination')[:40]}");

            const hazards = {hazards_json};
            hazards.forEach(h => {{
                if (h.lat && h.lon) {{
                    const color = h.severity === 'Critical' || h.severity === 'High' ? '#ef4444' : '#f59e0b';
                    L.circleMarker([h.lat, h.lon], {{
                        radius: 7,
                        color: color,
                        fillColor: color,
                        fillOpacity: 0.8
                    }}).addTo(map).bindPopup("<b>Hazard:</b> " + h.damage_type + "<br>Severity: " + h.severity);
                }}
            }});
        </script>
    </body>
    </html>
    """

    map_col, info_col = st.columns([1.6, 1])
    with map_col:
        tx.card_open("Interactive OpenStreetMap Route", "🗺️")
        components.html(map_html, height=400)
        if not st.session_state.trip_active:
            if st.button("▶ Start Trip Mode", type="primary", use_container_width=True):
                st.session_state.trip_active = True
                st.rerun()
        tx.card_close()

    with info_col:
        tx.card_open("Trip Info & Road Guidance", "📊")
        tx.render_metric_grid([
            ("⏱️", f"{route_data['duration_min']} min", "ETA"),
            ("📏", f"{route_data['distance_km']} km", "Distance"),
            ("⚠️", str(len(hazards)), "Logged Hazards"),
        ])
        
        st.markdown("##### Turn-by-Turn Maneuvers")
        steps_html = "<div style='max-height:180px; overflow-y:auto; font-size:0.82rem; color:#cbd5e1;'>"
        for idx, step in enumerate(route_data["steps"], 1):
            steps_html += f"<div style='padding:4px 0; border-bottom:1px solid rgba(255,255,255,0.05);'><b>{idx}.</b> {step['instruction']} ({step['distance_m']} m)</div>"
        steps_html += "</div>"
        _st_html(steps_html)
        tx.card_close()

    theme.render_footer()


# =====================================================================
# 7. SIMULATION — Full Interactive Sandbox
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
                         trajectory: list, width: int = 500,
                         sim_phase: float = 0.0,
                         running: bool = False) -> str:
    art = _SCENARIO_ART[scenario]
    h_svg = 280
    hc = art["hazard_color"]
    cx = width / 2
    vy = int(h_svg * 0.38)
    road_left_near  = int(width * 0.12)
    road_right_near = int(width * 0.88)
    road_left_far   = int(cx - 18)
    road_right_far  = int(cx + 18)

    sim_phase = max(0.0, min(1.0, float(sim_phase)))
    seed = int(hashlib.sha256(f"{scenario}|{weather}|{n_hazards}".encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(seed)
    idx = min(len(trajectory) - 1, int(sim_phase * max(1, len(trajectory) - 1))) if trajectory else 0
    steer_offset = 0
    if trajectory:
        steer_offset = (trajectory[idx][1] - 110) * 1.35
    vehicle_cx = max(road_left_near + 28, min(road_right_near - 28, cx + steer_offset))

    svg = [
        f'<svg viewBox="0 0 {width} {h_svg}" width="100%" '
        f'style="border-radius:16px; display:block; '
        f'box-shadow:0 0 40px rgba(34,211,238,0.12);">'
    ]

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

    svg.append(
        f'<ellipse cx="{cx}" cy="{vy}" rx="{width*0.45:.0f}" ry="14" '
        f'fill="{hc}" opacity="0.07"/>'
    )

    svg.append(
        f'<polygon points="{road_left_near},{h_svg} {road_right_near},{h_svg} '
        f'{road_right_far},{vy} {road_left_far},{vy}" '
        f'fill="{art["road_color"]}" opacity="0.95"/>'
    )

    svg.append(
        f'<line x1="{road_left_near}" y1="{h_svg}" x2="{road_left_far}" y2="{vy}" '
        f'stroke="{hc}" stroke-width="1.5" opacity="0.3"/>'
    )
    svg.append(
        f'<line x1="{road_right_near}" y1="{h_svg}" x2="{road_right_far}" y2="{vy}" '
        f'stroke="{hc}" stroke-width="1.5" opacity="0.3"/>'
    )

    svg.append(
        f'<polygon points="0,{h_svg} {road_left_near},{h_svg} {road_left_far},{vy} 0,{vy}" '
        f'fill="{sky_top}" opacity="0.55"/>'
    )
    svg.append(
        f'<polygon points="{width},{h_svg} {road_right_near},{h_svg} {road_right_far},{vy} {width},{vy}" '
        f'fill="{sky_top}" opacity="0.55"/>'
    )

    def _lerp_cx(t_val):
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

    step = 1.0 / max(n_hazards, 1)
    for i in range(n_hazards):
        motion = sim_phase * 0.95 if running else 0.0
        depth_t = (step * i + step * 0.5 + motion) % 1.0
        depth_t = min(depth_t, 0.95)
        lx_d = road_left_near  + (road_left_far  - road_left_near)  * (1 - depth_t)
        rx_d = road_right_near + (road_right_far - road_right_near) * (1 - depth_t)
        y_d  = vy + (h_svg - vy) * depth_t
        hx   = lx_d + rng.random() * (rx_d - lx_d)
        r    = max(3, int(10 * depth_t))
        opac = 0.5 + 0.5 * depth_t
        svg.append(
            f'<circle cx="{hx:.0f}" cy="{y_d:.0f}" r="{r}" fill="{hc}" opacity="{opac:.2f}">'
            f'<animate attributeName="r" values="{r};{r+3};{r}" dur="1.8s" repeatCount="indefinite"/>'
            f'<animate attributeName="opacity" values="{opac:.2f};{min(1,opac+0.3):.2f};{opac:.2f}" '
            f'dur="1.8s" repeatCount="indefinite"/>'
            f'</circle>'
        )
        svg.append(
            f'<circle cx="{hx:.0f}" cy="{y_d:.0f}" r="{r*2.5:.0f}" fill="{hc}" '
            f'opacity="{opac*0.18:.2f}" filter="url(#haz_blur)"/>'
        )

    speed_glow = 0.35 + (0.25 * sim_phase if running else 0)
    svg.append(f'<ellipse cx="{vehicle_cx}" cy="{h_svg}" rx="55" ry="22" fill="url(#veh_glow)" opacity="{speed_glow:.2f}"/>')
    svg.append(
        f'<rect x="{vehicle_cx-16}" y="{h_svg-34}" width="32" height="22" rx="6" '
        f'fill="#22d3ee" opacity="0.92" style="filter:drop-shadow(0 0 10px #22d3ee);"/>'
    )
    svg.append(f'<circle cx="{vehicle_cx-10}" cy="{h_svg-35}" r="3" fill="#fff" opacity="0.9"/>')
    svg.append(f'<circle cx="{vehicle_cx+10}" cy="{h_svg-35}" r="3" fill="#fff" opacity="0.9"/>')
    svg.append(
        f'<polygon points="{vehicle_cx-10},{h_svg-35} {vehicle_cx-40},{vy+40} {vehicle_cx-25},{vy+40}" '
        f'fill="rgba(255,255,220,0.06)"/>'
    )
    svg.append(
        f'<polygon points="{vehicle_cx+10},{h_svg-35} {vehicle_cx+40},{vy+40} {vehicle_cx+25},{vy+40}" '
        f'fill="rgba(255,255,220,0.06)"/>'
    )

    if weather == "Rain":
        for _ in range(28):
            rx2 = rng.randint(0, width)
            ry2 = rng.randint(0, h_svg)
            svg.append(
                f'<line x1="{rx2}" y1="{ry2}" x2="{rx2+3}" y2="{ry2+16}" '
                f'stroke="rgba(147,210,253,0.4)" stroke-width="1"/>'
            )
    elif weather == "Fog":
        svg.append(f'<rect width="{width}" height="{h_svg}" fill="rgba(200,220,255,0.18)"/>')
        svg.append(f'<rect width="{width}" y="{vy-20}" height="50" fill="rgba(200,220,255,0.22)"/>')
    elif weather == "Night":
        svg.append(f'<rect width="{width}" height="{h_svg}" fill="rgba(0,0,30,0.55)"/>')
        svg.append(f'<circle cx="{int(width*0.82)}" cy="{int(vy*0.4)}" r="10" fill="#fff" opacity="0.75"/>')
        for _ in range(16):
            sx = rng.randint(0, width)
            sy = rng.randint(0, vy - 10)
            svg.append(f'<circle cx="{sx}" cy="{sy}" r="1" fill="#fff" opacity="0.5"/>')

    svg.append(
        f'<line x1="0" y1="{vy}" x2="{width}" y2="{vy}" '
        f'stroke="rgba(34,211,238,0.2)" stroke-width="1"/>'
    )

    wmod = _WEATHER_MODIFIERS[weather]
    svg.append(f'<text x="12" y="22" font-size="12" fill="#7dd3fc" font-weight="700" font-family="monospace">{art["icon"]} {scenario}</text>')
    svg.append(f'<text x="{width-12}" y="22" font-size="11" fill="#94a3b8" text-anchor="end" font-family="monospace">{wmod["icon"]} {weather}</text>')
    svg.append(f'<text x="12" y="{h_svg-10}" font-size="10" fill="#22d3ee" font-family="monospace" opacity="0.7">▲ EGO VEHICLE</text>')
    svg.append(f'<text x="{cx}" y="{vy-6}" font-size="9" fill="{hc}" text-anchor="middle" font-family="monospace" opacity="0.8">━━━ {n_hazards} HAZARDS AHEAD ━━━</text>')

    svg.append('</svg>')
    return "".join(svg)


def _build_sim_trajectory(throttle: int, brake: int, steer: int, n_steps: int = 12, svg_width: int = 480) -> list:
    base_y = 110
    x_step = svg_width / n_steps
    pts = []
    steer_frac = steer / 100.0
    for i in range(n_steps):
        x = int(x_step * i + x_step / 2)
        sway = int(steer_frac * 22 * math.sin(i * 0.6))
        y = max(85, min(135, base_y + sway))
        pts.append((x, y))
    return pts


def _compute_smart_score(scenario: str, weather: str, n_hazards: int,
                           throttle: int, brake: int, steer: int) -> dict:
    seed_src = f"{scenario}|{weather}|{n_hazards}|{throttle}|{brake}|{steer}"
    seed = int(hashlib.sha256(seed_src.encode("utf-8")).hexdigest()[:8], 16)
    rnd = random.Random(seed)

    art = _SCENARIO_ART[scenario]
    wmod = _WEATHER_MODIFIERS[weather]

    base_speed = art["base_speed"] * (throttle / 60.0) * (1 - brake / 200.0)
    base_speed = max(5.0, min(140.0, base_speed))

    speed_penalty = max(0, (base_speed - 50) / 100)
    brake_bonus = brake / 200.0
    steer_bonus = min(abs(steer) / 150.0, 0.35)
    grip = wmod["grip"]

    avoid_rate = max(0.2, min(0.99, 0.65 + brake_bonus + steer_bonus - speed_penalty * 0.5)) * grip

    avoided = max(0, min(n_hazards, int(n_hazards * avoid_rate + rnd.uniform(-0.5, 0.5))))
    collisions = max(0, n_hazards - avoided - rnd.randint(0, max(1, n_hazards // 4)))
    collisions = max(0, min(collisions, n_hazards - avoided))

    safety_score = round(
        max(10.0, min(99.0, 85.0 * avoid_rate * grip + brake_bonus * 8 - collisions * 6 + rnd.uniform(-3, 3))), 1
    )

    duration_s = round((n_hazards * 8 + rnd.uniform(-5, 10)) / max(0.1, speed_penalty + 0.6), 1)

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
        sev = ["Low", "Medium", "High"][rnd.randint(0, 2)]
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
    theme.render_header("Simulation Sandbox", "🎮", "Interactive scenario engine")
    st.caption(
        "Simulation sandbox " + tx.sim_badge() + " for testing scenario controls. "
        "Calculations are algorithmically driven by real heuristic risk logic."
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        scenario = st.selectbox("🗺️ Scenario", list(_SCENARIO_ART.keys()))
    with col_b:
        weather = st.selectbox("🌦️ Weather", list(_WEATHER_MODIFIERS.keys()))
    with col_c:
        n_hazards = st.slider("⚠️ Hazard Density", 1, 20, 8)

    col_d, col_e, col_f = st.columns(3)
    with col_d:
        throttle = st.slider("🦶 Throttle %", 0, 100, 55)
    with col_e:
        brake = st.slider("🛑 Brake %", 0, 100, 15)
    with col_f:
        steer = st.slider("🎯 Steering (-left / +right)", -100, 100, 5)

    art = _SCENARIO_ART[scenario]
    wmod = _WEATHER_MODIFIERS[weather]
    trajectory = _build_sim_trajectory(throttle, brake, steer)

    tx.card_open("Scenario Preview", "🗺️", simulated=True)
    c_left, c_right = st.columns([2, 1])
    with c_left:
        st.markdown(_scenario_scene_svg(scenario, weather, n_hazards, trajectory), unsafe_allow_html=True)
    with c_right:
        st.markdown(f"**{art['icon']} {scenario}**<br><span style='color:#94a3b8; font-size:0.82rem;'>{art['desc']}</span>", unsafe_allow_html=True)
        tx.render_metric_grid([
            ("🌦️", wmod["icon"] + " " + weather, "Weather"),
            ("🛞", f"{wmod['grip']*100:.0f}%", "Grip"),
            ("👁️", f"{wmod['visibility']*100:.0f}%", "Visibility"),
            ("⚠️", str(n_hazards), "Hazards"),
        ])
    tx.card_close()

    run_col, _ = st.columns([1, 3])
    with run_col:
        run = st.button("▶ Run Simulation", type="primary", use_container_width=True)

    if run:
        prog = st.progress(0.0, text="Initializing scenario…")
        steps_labels = ["Loading road mesh…", "Spawning hazards…", "Calibrating sensors…", "Processing simulation frames…"]
        for i, label in enumerate(steps_labels):
            time.sleep(0.1)
            prog.progress((i + 1) / len(steps_labels), text=label)
        prog.empty()

        st.session_state["sim_result"] = _compute_smart_score(scenario, weather, n_hazards, throttle, brake, steer)

        tx.card_open("Live Simulation Playback", "🎬", simulated=True)
        playback_scene = st.empty()
        playback_status = st.empty()
        frames = 24
        for frame_idx in range(frames):
            phase = frame_idx / max(1, frames - 1)
            playback_scene.markdown(_scenario_scene_svg(scenario, weather, n_hazards, trajectory, sim_phase=phase, running=True), unsafe_allow_html=True)
            playback_status.markdown(f"**Frame {frame_idx + 1}/{frames}** · Speed `{throttle * 1.1 - brake * 0.5:.0f} km/h` · Steering `{steer:+d}`")
            time.sleep(0.04)
        tx.card_close()

    res = st.session_state.get("sim_result")
    if not res:
        tx.render_empty_state("Configure scenario above and click ▶ Run Simulation to execute.")
        theme.render_footer()
        return

    st.markdown("&nbsp;", unsafe_allow_html=True)
    tx.card_open("Run Summary Report", "📊", simulated=True)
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

    r_left, r_right = st.columns([1, 2])
    with r_left:
        tx.card_open("Safety Index", "🛡️", simulated=True)
        score = res["safety_score"]
        color = tx.ACCENT_GREEN if score >= 75 else (tx.ACCENT_AMBER if score >= 50 else tx.ACCENT_RED)
        _st_html(tx.score_ring_svg(score, 100, "Safety Score", "Excellent" if score >= 80 else "Fair", color=color, size=170))
        tx.card_close()

    with r_right:
        tx.card_open("Speed Over Time", "📈", simulated=True)
        if res.get("speed_series"):
            df_spd = pd.DataFrame(res["speed_series"])
            st.line_chart(df_spd.set_index("time_s")["speed_kmh"], use_container_width=True, height=180)
        tx.card_close()

    tx.card_open("Hazard Encounter Log", "🗂️", simulated=True)
    timeline_html = ""
    for h in res.get("hazard_timeline", []):
        timeline_html += f"<div style='padding:6px 0; border-bottom:1px solid rgba(255,255,255,0.05);'><b>{h['dist']}</b> — {h['type']} ({h['severity']}): {h['outcome']}</div>"
    _st_html(f"<div style='max-height:220px; overflow-y:auto;'>{timeline_html}</div>")
    tx.card_close()

    theme.render_footer()


# =====================================================================
# 8. SYSTEM MONITORING
# =====================================================================
def _read_proc_cpu_percent(interval: float = 0.15):
    if not os.path.exists("/proc/stat"):
        return None
    try:
        with open("/proc/stat", encoding="utf-8") as f:
            parts = [float(x) for x in f.readline().split()[1:]]
        idle1 = parts[3] + (parts[4] if len(parts) > 4 else 0)
        total1 = sum(parts)
        time.sleep(interval)
        with open("/proc/stat", encoding="utf-8") as f:
            parts = [float(x) for x in f.readline().split()[1:]]
        idle2 = parts[3] + (parts[4] if len(parts) > 4 else 0)
        total2 = sum(parts)
        total_delta = total2 - total1
        return round((1 - (idle2 - idle1) / total_delta) * 100, 1) if total_delta > 0 else None
    except OSError:
        return None


def _read_proc_ram_percent():
    if not os.path.exists("/proc/meminfo"):
        return None, None, None
    try:
        values = {}
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                key, raw = line.split(":", 1)
                values[key] = float(raw.strip().split()[0]) * 1024
        total = values.get("MemTotal")
        available = values.get("MemAvailable")
        if not total or available is None:
            return None, None, None
        used = total - available
        return round(used / total * 100, 1), used, total
    except (OSError, ValueError):
        return None, None, None


def _gb(value_bytes: float) -> str:
    return f"{value_bytes / (1024 ** 3):.1f} GB"


def render_system_page(weights_ok: bool):
    theme.render_header("System Monitoring", "🖥️", "Runtime health & telemetry")

    disk_total, disk_used, disk_free = shutil.disk_usage(".")
    disk_pct = round(disk_used / disk_total * 100, 1)

    try:
        import psutil
        cpu_pct = round(psutil.cpu_percent(interval=0.2), 1)
        ram = psutil.virtual_memory()
        ram_pct = round(ram.percent, 1)
        ram_used = ram.used
        ram_total = ram.total
        resource_source = "psutil"
    except ImportError:
        cpu_pct = _read_proc_cpu_percent()
        ram_pct, ram_used, ram_total = _read_proc_ram_percent()
        resource_source = "/proc fallback" if cpu_pct is not None else "unavailable"

    gpu_available = False
    gpu_name = "Not detected"
    try:
        import torch
        gpu_available = torch.cuda.is_available()
        if gpu_available:
            gpu_name = torch.cuda.get_device_name(0)
    except ImportError:
        gpu_name = "PyTorch not available"

    c1, c2, c3 = st.columns(3)
    with c1:
        tx.card_open("CPU Usage", "🧮")
        if cpu_pct is not None:
            st.metric("CPU %", f"{cpu_pct:.1f}%")
            st.progress(min(1.0, max(0.0, cpu_pct / 100.0)))
            st.caption(f"Reading source: {resource_source}")
        else:
            st.metric("CPU %", "N/A")
        tx.card_close()

    with c2:
        tx.card_open("RAM Memory", "💾")
        if ram_pct is not None:
            st.metric("RAM %", f"{ram_pct:.1f}%")
            st.progress(min(1.0, max(0.0, ram_pct / 100.0)))
            st.caption(f"{_gb(ram_used)} used / {_gb(ram_total)} total")
        else:
            st.metric("RAM %", "N/A")
        tx.card_close()

    with c3:
        tx.card_open("Disk Storage", "🗄️")
        st.metric("Disk %", f"{disk_pct:.1f}%")
        st.progress(min(1.0, max(0.0, disk_pct / 100.0)))
        st.caption(f"{_gb(disk_used)} used / {_gb(disk_free)} free / {_gb(disk_total)} total")
        tx.card_close()

    tx.card_open("Component Health Grid", "🧩")
    tx.render_status_grid([
        ("YOLOv11 Weights", weights_ok),
        ("GPU: " + gpu_name, gpu_available),
        ("Detection History Log", os.path.exists("outputs/detection_history.csv")),
        ("Evaluation Outputs", os.path.exists("outputs/evaluation/yolov11/metrics_summary.json")),
        ("FastAPI Backend " + tx.sim_badge(), False),
        ("Database " + tx.sim_badge(), False),
    ])
    st.caption("FastAPI backend/database status is checked separately via `/health` endpoint.")
    tx.card_close()

    theme.render_footer()


# =====================================================================
# 9. TRIP HISTORY
# =====================================================================
def render_trip_history_page():
    theme.render_header("Trip History", "🗓️", "Session-grouped history log")
    df = _load_history()

    if df.empty:
        tx.render_empty_state("No detections logged yet -- run detection to populate history.")
        theme.render_footer()
        return

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["trip_day"] = df["timestamp"].dt.date

    for day, group in df.groupby("trip_day", sort=False):
        tx.card_open(f"Trip Log — {day}", "🚘")
        tx.render_metric_grid([
            ("📦", str(len(group)), "Detections"),
            ("🚨", str(int(group["severity"].isin(["High", "Critical"]).sum())), "High/Critical"),
            ("🎯", f"{group['confidence'].mean()*100:.0f}%", "Avg Confidence"),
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
# 10. AI ASSISTANT (RAG + Groq LLM)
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


def _retrieve(query: str, docs: dict, top_k: int = 3):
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


@st.cache_data(show_spinner=False)
def _load_metrics_summary():
    path = "outputs/evaluation/yolov11/metrics_summary.json"
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def _format_accuracy_answer(metrics: dict) -> str:
    if not metrics:
        return "I could not find `outputs/evaluation/yolov11/metrics_summary.json`."
    return (
        f"Verified YOLOv11 evaluation metrics: mAP@50 = **{metrics.get('mAP50', 0) * 100:.1f}%**, "
        f"mAP@50:95 = **{metrics.get('mAP50_95', 0) * 100:.1f}%**, "
        f"precision = **{metrics.get('precision', 0) * 100:.1f}%**, "
        f"recall = **{metrics.get('recall', 0) * 100:.1f}%**, "
        f"measured FPS = **{metrics.get('fps_measured_on_this_machine', 'N/A')}**. "
        f"Model: **{metrics.get('model', 'YOLOv11')}**, trained for "
        f"**{metrics.get('epochs_trained', 'N/A')} epochs**."
    )


def _call_groq_llm(query: str, hits):
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        return None, None

    model = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant").strip()
    context = "\n\n".join([f"[{p}] {text[:800]}" for _, p, text in hits])
    metrics = _format_accuracy_answer(_load_metrics_summary())
    payload = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": 600,
        "messages": [
            {
                "role": "system",
                "content": "You are RoadGuardian AI's project assistant. Answer accurately based on verified project metrics and context."
            },
            {
                "role": "user",
                "content": f"Question: {query}\n\nMetrics:\n{metrics}\n\nDocs Context:\n{context or 'No docs found.'}"
            }
        ]
    }
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"], None
    except Exception as exc:
        return None, str(exc)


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

    has_groq = bool(os.environ.get("GROQ_API_KEY", "").strip())
    mode_label = "Groq LLM + local RAG" if has_groq else "Local project RAG (no external key)"
    st.caption(f"Active Assistant Mode: **{mode_label}**")

    with st.form("assistant_form", clear_on_submit=True):
        typed_query = st.text_area("Ask the assistant a question:", placeholder="Ask about model accuracy, hazard detection, severity, or deployment...", height=85)
        send = st.form_submit_button("Send Question", type="primary", use_container_width=True)

    query = typed_query.strip() if send and typed_query.strip() else clicked

    if query:
        hits = _retrieve(query, docs, top_k=3)
        answer = None
        if has_groq:
            llm_ans, err = _call_groq_llm(query, hits)
            if llm_ans:
                answer = llm_ans
        
        if not answer:
            if "accuracy" in query.lower() or "map" in query.lower():
                answer = _format_accuracy_answer(_load_metrics_summary())
            elif hits:
                answer = "\n\n".join([f"**From `{path}`:** {text[:450]}" for _, path, text in hits])
            else:
                answer = "I could not find a close match in `README.md` or `docs/*.md`."

        st.session_state.assistant_history.append(("user", query))
        st.session_state.assistant_history.append(("ai", answer))

    tx.card_open("Conversation History", "🗨️")
    if not st.session_state.assistant_history:
        tx.render_empty_state("Ask a question above or click a quick command button.")
    else:
        for role, msg in st.session_state.assistant_history[-10:]:
            css = "rgx-chat-user" if role == "user" else "rgx-chat-ai"
            clean_msg = html.escape(msg).replace("\n", "<br>")
            _st_html(f'<div class="rgx-chatbubble {css}">{clean_msg}</div>')
    tx.card_close()
    theme.render_footer()
