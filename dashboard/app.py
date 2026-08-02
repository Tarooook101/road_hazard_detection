"""
Streamlit dashboard for the Smart Road Hazard Detection &amp; Driver Alert
System -- RoadGuardian AI (Team NeurHer).

Restyled with a premium 3D-glassmorphism dark theme (see dashboard/theme.py
and dashboard/theme_ext.py) and extended with multi-detection display,
thumbnails, detection log, voice/tone alerts, live video overlay stats,
and branded header/sidebar/footer. All original pages and detection logic
are preserved -- nothing was removed.

Run:
    streamlit run dashboard/app.py
"""
import os
import sys
import json
import tempfile
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st

# Ensure project root is on path for both local and Docker runs
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dashboard import theme
from dashboard import theme_ext
from dashboard import pages_ext
from dashboard import pages_ext2

# ── Startup: ensure outputs directory exists ────────────────────────────────
os.makedirs("outputs", exist_ok=True)

_favicon = theme.LOGO_PATH if os.path.exists(theme.LOGO_PATH) else "🛰️"
st.set_page_config(
    page_title="RoadGuardian AI — Team NeurHer",
    page_icon=_favicon,
    layout="wide",
    initial_sidebar_state="expanded",
)
theme.inject_theme_css()
theme_ext.inject_ext_css()

WEIGHTS_PATH = os.environ.get("RHD_WEIGHTS", "weights/best.pt")
HISTORY_PATH = "outputs/detection_history.csv"


def get_detector():
    if "detector" in st.session_state:
        return st.session_state["detector"]
    try:
        from inference.detector import RoadHazardDetector
        det = RoadHazardDetector(WEIGHTS_PATH)
        st.session_state["detector"] = det
        return det
    except FileNotFoundError as e:
        st.session_state["detector_error"] = str(e)
        return None


def log_history(source_type, alerts):
    os.makedirs("outputs", exist_ok=True)
    rows = []
    for a in alerts:
        rows.append({
            "timestamp": pd.Timestamp.now(),
            "source": source_type,
            "damage_type": a["damage_type"],
            "confidence": a["confidence"],
            "distance_m": a["estimated_distance_m"],
            "severity": a["severity"],
        })
    if rows:
        df_new = pd.DataFrame(rows)
        if os.path.exists(HISTORY_PATH):
            df_new.to_csv(HISTORY_PATH, mode="a", header=False, index=False)
        else:
            df_new.to_csv(HISTORY_PATH, index=False)


def no_model_banner():
    st.markdown(f"""
    <div class="rg-glass-card" style="border-color:rgba(239,68,68,0.4);">
        ⚠️ <b>No trained model loaded yet.</b><br>
        <span style="color:#9ca3af; font-size:0.9rem;">
        Expected weights at <code>{WEIGHTS_PATH}</code>. Train one first:<br>
        <code>python training/train_yolo.py --model yolov8n.pt --epochs 100</code><br>
        See <code>docs/LIMITATIONS.md</code> for why no model ships pretrained.
        </span>
    </div>
    """, unsafe_allow_html=True)


# ── SIDEBAR ─────────────────────────────────────────────────────────────────
with st.sidebar:
    theme.render_sidebar_brand()

    st.markdown(
        '<p style="color:#7dd3fc; font-size:0.65rem; font-weight:800; '
        'letter-spacing:.1em; margin:10px 0 4px 0;">🛡️ MAIN</p>',
        unsafe_allow_html=True,
    )
    page = st.radio(
        "nav_main",
        ["Dashboard", "Camera", "Analytics", "Road Health", "Reports"],
        label_visibility="collapsed",
    )

    st.markdown(
        '<p style="color:#7dd3fc; font-size:0.65rem; font-weight:800; '
        'letter-spacing:.1em; margin:12px 0 4px 0;">🤖 ADAS AI</p>',
        unsafe_allow_html=True,
    )
    page_adas = st.radio(
        "nav_adas",
        ["Models", "AI Decisions", "AI Assistant"],
        label_visibility="collapsed",
    )

    st.markdown(
        '<p style="color:#7dd3fc; font-size:0.65rem; font-weight:800; '
        'letter-spacing:.1em; margin:12px 0 4px 0;">🚗 VEHICLE</p>',
        unsafe_allow_html=True,
    )
    page_vehicle = st.radio(
        "nav_vehicle",
        ["Cockpit", "Digital Twin", "Driver Monitoring", "Lane Assist",
         "Navigation", "Simulation"],
        label_visibility="collapsed",
    )

    st.markdown(
        '<p style="color:#7dd3fc; font-size:0.65rem; font-weight:800; '
        'letter-spacing:.1em; margin:12px 0 4px 0;">📂 DETECTION</p>',
        unsafe_allow_html=True,
    )
    page_detect = st.radio(
        "nav_detect",
        ["Upload Image", "Upload Video", "Live Camera", "Detection History",
         "Statistics", "Model Comparison"],
        label_visibility="collapsed",
    )

    st.markdown(
        '<p style="color:#7dd3fc; font-size:0.65rem; font-weight:800; '
        'letter-spacing:.1em; margin:12px 0 4px 0;">⚙️ SYSTEM</p>',
        unsafe_allow_html=True,
    )
    page_sys = st.radio(
        "nav_sys",
        ["System Monitoring", "Trip History", "Home", "About Project"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    voice_alert_on = st.toggle("🔊 Voice Alert", value=True)
    st.toggle("🌙 Dark Mode", value=True)
    st.markdown(
        '<div style="text-align:center; color:#374151; font-size:0.62rem; '
        'margin-top:12px;">RoadGuardian AI v2.0</div>',
        unsafe_allow_html=True,
    )

# Consolidate active page from all radio groups
# (Streamlit radio groups are mutually exclusive within a group; we pick
#  whichever group was last interacted with via session_state tracking.)
_active_pages = {
    "nav_main": page,
    "nav_adas": page_adas,
    "nav_vehicle": page_vehicle,
    "nav_detect": page_detect,
    "nav_sys": page_sys,
}

if "active_nav" not in st.session_state:
    st.session_state.active_nav = "nav_main"

for grp, val in _active_pages.items():
    prev_key = f"_prev_{grp}"
    prev_val = st.session_state.get(prev_key)
    if prev_val != val:
        st.session_state.active_nav = grp
        st.session_state[prev_key] = val

page = _active_pages[st.session_state.active_nav]


# ── NEW PREMIUM ADAS PAGES ───────────────────────────────────────────────────
if page == "Dashboard":
    pages_ext.render_dashboard_page(weights_ok=os.path.exists(WEIGHTS_PATH))

elif page == "Camera":
    pages_ext.render_camera_page(get_detector_fn=get_detector, voice_alert_on=voice_alert_on)

elif page == "Analytics":
    pages_ext.render_analytics_page()

elif page == "Road Health":
    pages_ext.render_road_health_page()

elif page == "Models":
    pages_ext.render_models_page()

elif page == "Reports":
    pages_ext.render_reports_page()

# ── PHASE 2: ADVANCED ADAS PAGES ────────────────────────────────────────────
elif page == "AI Decisions":
    pages_ext2.render_ai_decisions_page()

elif page == "Cockpit":
    pages_ext2.render_cockpit_page()

elif page == "Digital Twin":
    pages_ext2.render_digital_twin_page()

elif page == "Driver Monitoring":
    pages_ext2.render_driver_monitoring_page()

elif page == "Lane Assist":
    pages_ext2.render_lane_assist_page(get_detector_fn=get_detector)

elif page == "Navigation":
    pages_ext2.render_navigation_page()

elif page == "Simulation":
    pages_ext2.render_simulation_page()

elif page == "System Monitoring":
    pages_ext2.render_system_page(weights_ok=os.path.exists(WEIGHTS_PATH))

elif page == "Trip History":
    pages_ext2.render_trip_history_page()

elif page == "AI Assistant":
    pages_ext2.render_assistant_page(voice_alert_on=voice_alert_on)

# ── HOME ─────────────────────────────────────────────────────────────────────
elif page == "Home":
    theme.render_header("", "")
    st.markdown(f"""
    ## {theme.BRAND_NAME}
    #### {theme.BRAND_TAGLINE}
    An AI-powered ADAS prototype that detects road damage (potholes and cracks)
    from images, video, or a live camera, and warns the driver in real time.

    **Trained on real data only:** RDD2022 Czech subset (2,829 labeled images,
    4 damage classes). No synthetic images or fabricated labels/metrics.
    """)

    weights_ok = os.path.exists(WEIGHTS_PATH)
    stats = {"Model Status": "Ready ✅" if weights_ok else "Not Trained ⚠️"}
    if os.path.exists("outputs/dataset_summary.json"):
        with open("outputs/dataset_summary.json") as f:
            ds = json.load(f)
        stats["Training Images"] = ds["train_images"]
        stats["Labeled Objects"] = ds["total_labeled_objects"]
        stats["Damage Classes"] = 4
    theme.render_stat_cards(stats)

    if not weights_ok:
        no_model_banner()
    theme.render_footer()

# ── UPLOAD IMAGE ─────────────────────────────────────────────────────────────
elif page == "Upload Image":
    theme.render_header("Image Detection", "📷", "Upload a road image to detect hazards")
    uploaded = st.file_uploader("", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

    if uploaded:
        detector = get_detector()
        if detector is None:
            no_model_banner()
        else:
            npimg = np.frombuffer(uploaded.read(), np.uint8)
            image = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
            result = detector.detect_image(image)
            alerts = result["alerts"]

            if not alerts:
                theme.render_safe_result_card()
                st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)
                theme.play_success_tone()
                theme.play_voice_alert("Road is clear.", enabled=voice_alert_on)
            else:
                highest_conf = max(a["confidence"] for a in alerts)
                theme.render_warning_result_card(len(alerts), highest_conf)
                st.markdown("&nbsp;", unsafe_allow_html=True)

                main_col, side_col = st.columns([2.2, 1])
                with main_col:
                    st.image(cv2.cvtColor(result["annotated_image"], cv2.COLOR_BGR2RGB),
                              caption=f"{len(alerts)} hazard(s) detected — annotated image",
                              use_container_width=True)

                    if result["crops"]:
                        st.markdown("##### Other Detections in Image")
                        thumb_cols = st.columns(min(len(result["crops"]), 5))
                        for i, (crop, alert) in enumerate(zip(result["crops"], alerts)):
                            with thumb_cols[i % len(thumb_cols)]:
                                st.image(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), use_container_width=True)
                                st.caption(f"{alert['damage_type']}  `{alert['confidence']*100:.0f}%`")

                with side_col:
                    theme.render_detail_panel(alerts, inference_ms=result["inference_ms"])
                    st.markdown("##### Detection Log")
                    log_html = '<div class="rg-glass-card">'
                    for a in alerts:
                        color = theme.SEVERITY_COLORS.get(a["severity"], "#ef4444")
                        log_html += (
                            f'<div style="display:flex; justify-content:space-between; padding:5px 0;">'
                            f'<span style="color:#fff;">{a["damage_type"]} {a["confidence"]*100:.0f}%</span>'
                            f'<span class="rg-badge" style="background:{color};">{a["severity"]}</span>'
                            f'</div>'
                        )
                    log_html += '</div>'
                    st.markdown(log_html, unsafe_allow_html=True)

                log_history("image", alerts)
                theme.play_alert_tone()
                theme.play_voice_alert("Warning. Road damage detected. Please drive carefully.",
                                        enabled=voice_alert_on)

            st.markdown("&nbsp;", unsafe_allow_html=True)
            theme.render_detection_summary_card(alerts, result["inference_ms"])
    theme.render_footer()

# ── UPLOAD VIDEO ─────────────────────────────────────────────────────────────
elif page == "Upload Video":
    theme.render_header("Video Detection", "🎬", "Upload a road video — every frame is scanned")
    uploaded = st.file_uploader("", type=["mp4", "avi", "mov"], label_visibility="collapsed")

    if uploaded:
        detector = get_detector()
        if detector is None:
            no_model_banner()
        else:
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
                tmp.write(uploaded.read())
                input_path = tmp.name
            output_path = input_path.replace(".mp4", "_annotated.mp4")

            progress_bar = st.progress(0.0, text="Processing frames...")

            def _progress(frame_idx, total):
                progress_bar.progress(min(frame_idx / total, 1.0), text=f"Frame {frame_idx}/{total}")

            with st.spinner("Running detection on every frame…"):
                result = detector.detect_video(input_path, output_path, progress_callback=_progress)
            progress_bar.empty()

            st.video(output_path)

            total_alerts = sum(len(f["alerts"]) for f in result["detections_by_frame"])
            theme.render_stat_cards({
                "Total Frames": result["total_frames"],
                "Avg Processing FPS": result["avg_fps"],
                "Frames w/ Detections": len(result["detections_by_frame"]),
                "Total Alerts": total_alerts,
                "Pothole Frames": len(result["pothole_frames"]),
            })

            if result["pothole_frames"]:
                st.markdown("""
                <div class="rg-hazard-panel" style="margin-top:14px;">
                    <p class="rg-hazard-title">⚠ HAZARD DETECTED</p>
                    <p class="rg-hazard-sub">Pothole Ahead</p>
                </div>
                """, unsafe_allow_html=True)
                theme.play_alert_tone()
                theme.play_voice_alert("Warning! Road hazard detected ahead.", enabled=voice_alert_on)

            for frame_result in result["detections_by_frame"]:
                log_history("video", frame_result["alerts"])
    theme.render_footer()

# ── LIVE CAMERA ──────────────────────────────────────────────────────────────
elif page == "Live Camera":
    theme.render_header("Live Camera", "📡", "Continuous frame-by-frame hazard detection")
    st.info(
        "This environment may not have camera hardware. Each captured frame is run through "
        "`RoadHazardDetector.detect_webcam_frame()` — identical to the FastAPI `/predict/webcam` path."
    )
    cam_image = st.camera_input("Capture a frame")
    if cam_image:
        detector = get_detector()
        if detector is None:
            no_model_banner()
        else:
            npimg = np.frombuffer(cam_image.getvalue(), np.uint8)
            frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
            result = detector.detect_webcam_frame(frame)

            main_col, side_col = st.columns([2, 1])
            with main_col:
                st.image(cv2.cvtColor(result["annotated_image"], cv2.COLOR_BGR2RGB), use_container_width=True)
            with side_col:
                theme.render_detail_panel(result["alerts"], inference_ms=result["inference_ms"])

            if result["alerts"]:
                log_history("live_camera", result["alerts"])
                if any(a["damage_code"] == "D40" for a in result["alerts"]):
                    theme.play_alert_tone()
                theme.play_voice_alert("Warning! Road hazard detected ahead.", enabled=voice_alert_on)
    theme.render_footer()

# ── DETECTION HISTORY ────────────────────────────────────────────────────────
elif page == "Detection History":
    theme.render_header("Detection History", "🗂️", "Every detection ever logged by this dashboard")
    if os.path.exists(HISTORY_PATH):
        df = pd.read_csv(HISTORY_PATH)
        st.dataframe(df, use_container_width=True)
        csv = df.to_csv(index=False).encode()
        st.download_button("⬇ Export CSV", csv, "detection_history.csv", "text/csv")
    else:
        st.info("No detections logged yet. Run image/video/live detection first.")
    theme.render_footer()

# ── STATISTICS ───────────────────────────────────────────────────────────────
elif page == "Statistics":
    theme.render_header("Statistics", "📊", "Dataset stats (real) + session detection stats")

    if os.path.exists(HISTORY_PATH):
        df = pd.read_csv(HISTORY_PATH)
        theme.render_stat_cards({
            "Total Detections": len(df),
            "Potholes": int((df["damage_type"] == "Pothole").sum()),
            "Cracks": int(df["damage_type"].str.contains("Crack").sum()),
            "High/Critical Severity": int(df["severity"].isin(["High", "Critical"]).sum()),
            "Avg Confidence": f"{df['confidence'].mean()*100:.0f}%",
        })
        st.markdown("&nbsp;", unsafe_allow_html=True)

    if os.path.exists("outputs/dataset_summary.json"):
        with open("outputs/dataset_summary.json") as f:
            ds = json.load(f)
        st.markdown("##### Training Dataset (real RDD2022 Czech data)")
        st.json(ds)

    for img_name, caption in [
        ("class_distribution.png", "Class Distribution"),
        ("bbox_area_distribution.png", "Bounding Box Area Distribution"),
        ("objects_per_image.png", "Objects per Image"),
    ]:
        path = f"outputs/eda/{img_name}"
        if os.path.exists(path):
            st.image(path, caption=caption, use_container_width=True)
    theme.render_footer()

# ── MODEL COMPARISON ─────────────────────────────────────────────────────────
elif page == "Model Comparison":
    theme.render_header("Model Comparison", "⚖️", "YOLOv8 · YOLOv11 · Faster R-CNN · SSD-MobileNet")
    if os.path.exists("outputs/model_comparison.csv"):
        df = pd.read_csv("outputs/model_comparison.csv")
        st.dataframe(df, use_container_width=True)
    else:
        st.info("Run `python evaluation/compare_models.py` after training/evaluating models.")
    theme.render_footer()

# ── ABOUT ─────────────────────────────────────────────────────────────────────
elif page == "About Project":
    theme.render_header("About Project", "ℹ️", "")
    logo_b64 = theme._logo_base64()
    if logo_b64:
        st.markdown(
            f'<div style="text-align:center; margin-bottom:14px;">'
            f'<img src="data:image/png;base64,{logo_b64}" style="max-width:260px; '
            f'filter: drop-shadow(0 0 16px rgba(239,68,68,0.3));"/></div>',
            unsafe_allow_html=True,
        )
    st.markdown(f"""
    <div class="rg-glass-card">

    ### {theme.BRAND_NAME}
    #### {theme.BRAND_TAGLINE}
    Powered by **{theme.TEAM_NAME}** — *{theme.TEAM_TAGLINE}*

    - **Dataset:** RDD2022 Czech subset (real, publicly released; ATR/CRDDC challenge)
    - **Classes:** D00 Longitudinal Crack · D10 Transverse Crack · D20 Alligator Crack · D40 Pothole
    - **Models:** YOLOv8, YOLOv11, Faster R-CNN, SSD-MobileNet (torchvision)
    - **Backend:** FastAPI · **Dashboard:** Streamlit
    - **Data integrity:** No synthetic images, no fabricated labels, no fabricated metrics.

    </div>
    """, unsafe_allow_html=True)
    theme.render_footer()
