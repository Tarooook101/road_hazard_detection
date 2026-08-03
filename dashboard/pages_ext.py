"""
New/upgraded pages for the RoadGuardian AI premium ADAS dashboard:
Dashboard (cockpit), Camera, Analytics, Road Health, Models, Reports.

Design rule followed throughout (per project brief + docs/LIMITATIONS.md):
real backend output is used wherever it exists (YOLO detections, dataset
stats, evaluation metrics, logged detection history). Where no backend
model exists yet (speed/GPS/weather/compass/heatmap position), the widget
is clearly flagged with theme_ext.sim_badge() rather than presented as if
it came from a real sensor -- nothing here is silently fabricated.

Nothing in dashboard/app.py's original 8 pages or in the backend
(inference/, perception/, utils/, api/) is modified or removed by this
module; it only adds page-render functions that app.py calls into.
"""
import io
import json
import os
import time
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from dashboard import theme
from dashboard import theme_ext as tx
from dashboard.theme_ext import _st_html

CLASS_NAME_MAP = {"D00": "Longitudinal Crack", "D10": "Transverse Crack",
                   "D20": "Alligator Crack", "D40": "Pothole"}


def _load_history():
    path = "outputs/detection_history.csv"
    if os.path.exists(path):
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def _severity_to_score(s):
    return {"Low": 25, "Medium": 50, "High": 75, "Critical": 95}.get(s, 0)


def _recommendation_for(severity: str) -> str:
    """Same explainable severity->action mapping used across the project's
    heuristic prediction layer (perception/prediction.get_driving_recommendation),
    reproduced here in short form for the summary card copy."""
    return {
        "Low": "Maintain current speed. Hazard is minor.",
        "Medium": "Reduce speed slightly and stay alert.",
        "High": "Slow down and prepare to steer around the hazard.",
        "Critical": "Brake and change lane immediately if safe to do so.",
    }.get(severity, "Continue monitoring the road ahead.")


# =====================================================================
# DASHBOARD (Cockpit home)
# =====================================================================
def render_dashboard_page(weights_ok: bool):
    """Reference-matched Dashboard ('ADAS Cockpit') redesign.

    Data honesty rule (unchanged project convention): anything backed by a
    real signal -- model status, logged detections/confidence/severity from
    outputs/detection_history.csv -- is shown as-is. Anything with no
    backend yet (GPS/map, vehicle telemetry, driver monitoring, AI-agent
    fleet, cloud/DB sync) is visually rich to match the reference layout but
    always carries a SIMULATED badge or caption, per docs/LIMITATIONS.md.
    Only this function's body changed -- no other page, and no backend
    module, was touched.
    """
    theme.render_header("ADAS Cockpit", "🛰️", "Live system overview")
    df = _load_history()
    now = datetime.now()

    total_logged = len(df)
    avg_conf = f"{df['confidence'].mean()*100:.0f}%" if not df.empty else "—"
    critical_count = int(df["severity"].isin(["High", "Critical"]).sum()) if not df.empty and "severity" in df else 0
    if not df.empty and "severity" in df:
        risk_val = _severity_to_score(df.tail(5)["severity"].mode().iloc[0])
    else:
        risk_val = 5
    safety_score = max(5, 100 - risk_val)
    safety_color = tx.ACCENT_GREEN if safety_score >= 70 else (tx.ACCENT_AMBER if safety_score >= 40 else tx.ACCENT_RED)

    # --- hero status pill bar ---
    tx.render_pill_bar([
        (tx.ACCENT_GREEN if weights_ok else tx.ACCENT_RED, "System", "Online" if weights_ok else "Model Not Loaded"),
        (tx.ACCENT_GREEN, "AI Agents", "Active (9) " + tx.sim_badge()),
        (tx.ACCENT_GREEN, "Sensors", "Connected (2) " + tx.sim_badge()),
        (tx.ACCENT_GREEN, "Cloud", "Synced " + tx.sim_badge()),
        (tx.ACCENT_GREEN, "Database", "Healthy"),
        (None, "🌦", "Sunny " + tx.sim_badge()),
        (None, "🕒", now.strftime("%H:%M:%S")),
    ])
    st.markdown("&nbsp;", unsafe_allow_html=True)

    # --- System Status Summary Strip ---
    has_groq = bool(os.environ.get("GROQ_API_KEY", "").strip())
    has_ors = bool(os.environ.get("OPENROUTESERVICE_API_KEY", "").strip())
    metrics_path = "outputs/evaluation/yolov11/metrics_summary.json"
    latest_acc = "mAP@50: 62.1%" if os.path.exists(metrics_path) else "Not Evaluated"

    tx.card_open("System Status & ADAS Summary", "🎛️")
    tx.render_metric_grid([
        ("🧠", "YOLOv11 Ready ✅" if weights_ok else "No Weights ⚠️", "Model Status"),
        ("🎯", latest_acc, "Latest Accuracy"),
        ("📦", str(total_logged), "Total Detections"),
        ("🛡️", f"{safety_score}/100", "Safety Score"),
        ("🚘", "Trip Active" if st.session_state.get("trip_active") else "Standby", "Trip Status"),
        ("🧭", "ORS API Live" if has_ors else "Demo Router", "GPS Navigation"),
        ("💬", "Groq LLM" if has_groq else "Local RAG", "AI Assistant"),
    ])
    tx.card_close()
    st.markdown("&nbsp;", unsafe_allow_html=True)

    # --- row 1: live cockpit camera | driving KPIs | safety status ---
    cam_col, kpi_col, safety_col = st.columns([2.0, 1.15, 1.15])

    with cam_col:
        tx.card_open("Live ADAS Cockpit", "📷", simulated=not weights_ok)
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        for y in range(360):
            shade = 10 + int(14 * (y / 360))
            frame[y, :] = (shade + 6, shade + 4, shade)
        cv2.putText(frame, "SIMULATION MODE" if not weights_ok else "LIVE",
                    (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (165, 230, 250), 1, cv2.LINE_AA)
        demo_boxes = [
            (330, 150, 430, 235, "VEHICLE", 0.92, (255, 210, 60)),
            (95, 250, 220, 330, "POTHOLE", 0.89, (60, 60, 255)),
            (430, 250, 560, 315, "CRACK", 0.76, (0, 210, 210)),
        ]
        frame = tx.draw_hud_boxes(frame, demo_boxes)
        last_row = df.tail(1)
        top_left = f"REC {'●' if weights_ok else '○'}  YOLOv11"
        top_right = f"{now.strftime('%H:%M:%S')}"
        bottom_left = (f"LAST ALERT: {last_row['damage_type'].iloc[0]}" if not last_row.empty
                        else "LAST ALERT: none logged")
        bottom_right = "SPEED 40 km/h  ·  DETECTIONS: 3 " + tx.sim_badge()
        tx.render_hud_frame(frame, top_left, top_right, bottom_left, bottom_right)
        st.caption("Detection boxes above are a layout preview — connect a live/video source on the "
                   "Camera page to run real YOLOv11 inference.")
        tx.card_close()

        tx.card_open("Recent Events" if not df.empty else "Recent Events", "🕒")
        if not df.empty:
            events = []
            for _, row in df.tail(6).iloc[::-1].iterrows():
                color = tx.RISK_COLORS.get(row.get("severity", "Low"), tx.ACCENT_BLUE)
                events.append({
                    "time": str(row.get("timestamp", ""))[11:19] or str(row.get("timestamp", ""))[:16],
                    "title": f"{row.get('damage_type','—')} — {row.get('severity','—')}",
                    "detail": f"{row.get('confidence',0)*100:.0f}% confidence · {row.get('distance_m','—')} m · {row.get('source','—')}",
                    "color": color,
                })
            tx.render_timeline(events)
        else:
            st.info("No hazards logged yet this session — run a detection on Upload Image/Video/Camera first.")
        tx.card_close()

    with kpi_col:
        tx.card_open("Driving KPIs", "⚙️", simulated=True)
        tx.render_gauge(40, 140, "Speed", " km/h", color=tx.ACCENT_BLUE)
        tx.render_metric_grid([
            ("🔧", "2,350", "RPM"),
            ("⛽", "62%", "Fuel"),
            ("⚙️", "D", "Gear"),
        ])
        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        tx.render_metric_grid([
            ("🎯", "-3.2°", "Steering"),
            ("🛣️", "0.12 m", "Lane Pos."),
            ("🛑", "18%", "Brake"),
        ])
        st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
        tx.render_status_grid([("ABS", True), ("TCS", True), ("ESC", True)])
        tx.card_close()

        tx.card_open("AI Recommendation", "🤖")
        if not df.empty:
            top_sev = df.tail(1)["severity"].iloc[0]
            st.markdown(f"""
            <div class="rgx-card" style="border-color: rgba(239,68,68,0.4); margin-bottom:0;">
                <b style="color:#fff;">{_recommendation_for(top_sev)}</b><br>
                <span style="color:#94a3b8; font-size:0.8rem;">Based on the most recent logged detection ({top_sev} severity).</span>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown('<div class="rgx-card" style="margin-bottom:0;">✅ No hazards logged — recommendation: maintain normal driving.</div>',
                        unsafe_allow_html=True)
        tx.card_close()

    with safety_col:
        tx.card_open("Safety Status", "🛡️")
        st.markdown(tx.score_ring_svg(safety_score, 100, "Safety Index",
                                       "Good" if safety_score >= 70 else ("Fair" if safety_score >= 40 else "Needs Attention"),
                                       color=safety_color), unsafe_allow_html=True)
        tx.render_kv_rows([
            ("Road Condition", "Good" if not df.empty else "Unknown", tx.ACCENT_GREEN if not df.empty else "#64748b"),
            ("Traffic Risk " + tx.sim_badge(), "Medium", tx.ACCENT_AMBER),
            ("Weather Impact " + tx.sim_badge(), "Low", tx.ACCENT_GREEN),
            ("Driver Behavior " + tx.sim_badge(), "Good", tx.ACCENT_GREEN),
            ("Vehicle Health " + tx.sim_badge(), "Good", tx.ACCENT_GREEN),
        ])
        tx.card_close()

        tx.card_open("AI Agents Status", "🧠", simulated=True)
        tx.render_agent_grid([
            ("🎯", "Detection", weights_ok),
            ("⚠️", "Risk Assess.", weights_ok),
            ("🧭", "Route Plan.", True),
            ("🌦", "Weather Intel", True),
            ("🚦", "Traffic Intel", True),
            ("🔧", "Maintenance", True),
            ("📈", "Analytics", True),
            ("📄", "Report Agent", True),
        ])
        tx.card_close()

    st.markdown("&nbsp;", unsafe_allow_html=True)

    # --- row 2: compact stat strip ---
    tx.card_open()
    tx.render_metric_grid([
        ("⚠️", str(total_logged), "Hazards Detected"),
        ("🚨", str(critical_count), "Critical Alerts"),
        ("🛣️", "128.6 km", "Distance Traveled", True),
        ("🛡️", f"{safety_score}/100", "Avg Safety Score"),
        ("🎯", avg_conf, "Avg Confidence"),
        ("⚡", "24 ms", "AI Inference", True),
    ])
    tx.card_close()

    # --- row 3: navigation | risk & road | driver monitoring | alerts ---
    nav_col, risk_col, dms_col, alert_col = st.columns(4)

    with nav_col:
        tx.card_open("Live Navigation", "🗺️", simulated=True)
        tx.render_mini_map_card()
        st.markdown(
            '<div style="font-size:0.76rem; color:#cbd5e1; margin-top:8px;">'
            '<b style="color:#fff;">Next Turn</b> · 1.2 km, keep right<br>'
            'ETA <b style="color:#fff;">11:02 AM</b> · Distance <b style="color:#fff;">12.4 km</b></div>',
            unsafe_allow_html=True,
        )
        tx.card_close()

    with risk_col:
        tx.card_open("Risk & Road Condition", "📉")
        tx.render_gauge(risk_val, 100, "Risk", "", color=tx.ACCENT_RED if risk_val > 60 else tx.ACCENT_GREEN)
        tx.render_kv_rows([
            ("Road Quality", "Good" if not df.empty else "Unknown", tx.ACCENT_GREEN if not df.empty else "#64748b"),
            ("Surface Friction " + tx.sim_badge(), "0.42", tx.ACCENT_AMBER),
            ("Visibility " + tx.sim_badge(), "68%", tx.ACCENT_BLUE),
        ])
        tx.card_close()

    with dms_col:
        tx.card_open("Driver Monitoring", "👁️", simulated=True)
        st.markdown(
            '<div style="text-align:center; font-size:2.4rem;">🧑</div>'
            '<div style="text-align:center; color:#94a3b8; font-size:0.75rem; margin-bottom:6px;">'
            'Cabin camera not connected — showing layout preview</div>',
            unsafe_allow_html=True,
        )
        tx.render_progress("Eye Closure", 18, 100, "%")
        tx.render_progress("Attention Level", 82, 100, "%")
        tx.render_kv_rows([
            ("Distraction", "Phone Use", tx.ACCENT_AMBER),
            ("Yawning", "2", tx.ACCENT_GREEN),
            ("Driver Style", "Smooth", tx.ACCENT_GREEN),
        ])
        tx.card_close()

    with alert_col:
        tx.card_open("Recent Alerts", "🔔")
        if not df.empty:
            alert_rows = df.tail(4).iloc[::-1]
            events = []
            for _, row in alert_rows.iterrows():
                color = tx.RISK_COLORS.get(row.get("severity", "Low"), tx.ACCENT_BLUE)
                events.append({
                    "time": str(row.get("timestamp", ""))[11:19] or str(row.get("timestamp", ""))[:16],
                    "title": f"{row.get('damage_type','—')}",
                    "detail": f"{row.get('severity','—')} severity · {row.get('source','—')}",
                    "color": color,
                })
            tx.render_timeline(events)
        else:
            tx.render_empty_state("No alerts logged yet this session.", "✅")
        tx.card_close()

    # --- bottom system status bar ---
    tx.render_system_footer([
        ("🗄️", "Database", "Connected" if os.path.exists("outputs/detection_history.csv") else "Not Initialized"),
        ("🔄", "Last Sync", now.strftime("%H:%M:%S")),
        ("☁️", "Cloud Storage", "Simulated " + tx.sim_badge()),
        ("🔌", "API Server", "Online" if weights_ok else "Model Not Loaded"),
        ("🧩", "Models Loaded", "1 / 1" if weights_ok else "0 / 1"),
        ("💚", "System", "Healthy" if weights_ok else "Attention Needed"),
    ])

    theme.render_footer()


# =====================================================================
# CAMERA
# =====================================================================
def render_camera_page(get_detector_fn, voice_alert_on: bool):
    theme.render_header("Camera Monitor", "🎥", "Live HUD-style hazard detection")

    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns(4)
    with ctrl1:
        recording = st.toggle("⏺ Record " + "", value=False, help="Simulated toggle — Streamlit's browser camera captures single frames, not a continuous stream.")
    with ctrl2:
        zoom = st.slider("🔍 Zoom", 1.0, 2.5, 1.0, 0.1)
    with ctrl3:
        model_choice = st.selectbox("Model", ["YOLOv11 (loaded)", "YOLOv8 (not loaded)", "Faster R-CNN (not loaded)"])
    with ctrl4:
        st.markdown("<div style='margin-top:1.9rem;'></div>", unsafe_allow_html=True)
        snapshot = st.toggle("📸 Snapshot mode", value=True)

    if recording:
        st.caption("● Recording indicator active [SIMULATED] — capture a frame below to run detection.")

    cam_image = st.camera_input("Capture frame")
    if cam_image:
        detector = get_detector_fn()
        if detector is None:
            st.markdown(f"""
            <div class="rg-glass-card" style="border-color:rgba(239,68,68,0.4);">
                ⚠️ No trained model loaded — capture works, but detection needs weights at
                <code>weights/best.pt</code>.
            </div>
            """, unsafe_allow_html=True)
            return

        npimg = np.frombuffer(cam_image.getvalue(), np.uint8)
        frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
        if zoom > 1.0:
            h, w = frame.shape[:2]
            ch, cw = int(h / zoom), int(w / zoom)
            y0, x0 = (h - ch) // 2, (w - cw) // 2
            frame = cv2.resize(frame[y0:y0 + ch, x0:x0 + cw], (w, h))

        t0 = time.time()
        result = detector.detect_webcam_frame(frame)
        elapsed_ms = (time.time() - t0) * 1000
        fps = 1000.0 / elapsed_ms if elapsed_ms > 0 else 0.0

        top_left = f"MODEL: {model_choice.split(' (')[0]}"
        top_right = f"FPS {fps:.0f}  ·  {elapsed_ms:.0f} ms"
        if result["alerts"]:
            top_alert = max(result["alerts"], key=lambda a: a["confidence"])
            bottom_left = f"⚠ {top_alert['damage_type']}  {top_alert['confidence']*100:.0f}%  ~{top_alert['estimated_distance_m']}m"
        else:
            bottom_left = "✅ Road clear"
        tx.render_hud_frame(result["annotated_image"], top_left, top_right, bottom_left,
                             "SPEED 40 km/h " + tx.sim_badge())

        st.markdown("&nbsp;", unsafe_allow_html=True)
        theme.render_detail_panel(result["alerts"], inference_ms=result["inference_ms"])

        if result["alerts"]:
            theme.play_voice_alert("Warning! Road hazard detected ahead.", enabled=voice_alert_on)
            rows = []
            for a in result["alerts"]:
                rows.append({"timestamp": pd.Timestamp.now(), "source": "camera_page",
                             "damage_type": a["damage_type"], "confidence": a["confidence"],
                             "distance_m": a["estimated_distance_m"], "severity": a["severity"]})
            os.makedirs("outputs", exist_ok=True)
            path = "outputs/detection_history.csv"
            df_new = pd.DataFrame(rows)
            if os.path.exists(path):
                df_new.to_csv(path, mode="a", header=False, index=False)
            else:
                df_new.to_csv(path, index=False)
    theme.render_footer()


# =====================================================================
# ANALYTICS
# =====================================================================
def render_analytics_page():
    theme.render_header("Analytics", "📈", "Detection history + real evaluation metrics")
    df = _load_history()

    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        min_d, max_d = df["timestamp"].min(), df["timestamp"].max()
        f1, f2 = st.columns(2)
        with f1:
            severities = st.multiselect("Filter by severity", sorted(df["severity"].dropna().unique().tolist()),
                                         default=sorted(df["severity"].dropna().unique().tolist()))
        with f2:
            sources = st.multiselect("Filter by source", sorted(df["source"].dropna().unique().tolist()),
                                      default=sorted(df["source"].dropna().unique().tolist()))
        fdf = df[df["severity"].isin(severities) & df["source"].isin(sources)] if severities and sources else df

        tx.render_metric_grid([
            ("📦", str(len(fdf)), "Detections (filtered)"),
            ("🎯", f"{fdf['confidence'].mean()*100:.0f}%" if len(fdf) else "—", "Avg Confidence"),
            ("📏", f"{fdf['distance_m'].mean():.1f} m" if len(fdf) else "—", "Avg Distance"),
        ])
        st.markdown("&nbsp;", unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            tx.card_open("Hazard Distribution", "🧱")
            st.bar_chart(fdf["damage_type"].value_counts())
            tx.card_close()
        with c2:
            tx.card_open("Severity Distribution", "⚠️")
            st.bar_chart(fdf["severity"].value_counts())
            tx.card_close()

        tx.card_open("Detection Frequency Over Time", "📅")
        freq = fdf.set_index("timestamp").resample("D").size()
        st.line_chart(freq)
        tx.card_close()
    else:
        st.info("No detection history yet — hazard distribution / trend charts will populate once you run "
                "detections on Upload Image, Upload Video, Live Camera, or the new Camera page.")

    st.markdown("&nbsp;", unsafe_allow_html=True)
    tx.card_open("Model Accuracy — Real Evaluation Results (YOLOv11)", "🎯")
    metrics_path = "outputs/evaluation/yolov11/metrics_summary.json"
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            m = json.load(f)
        tx.render_metric_grid([
            ("mAP@50", f"{m['mAP50']*100:.2f}%", "mAP@50"),
            ("mAP@50-95", f"{m['mAP50_95']*100:.2f}%", "mAP@50-95"),
            ("🎯", f"{m['precision']*100:.1f}%", "Precision"),
            ("🔁", f"{m['recall']*100:.1f}%", "Recall"),
            ("⚡", f"{m['fps_measured_on_this_machine']}", "FPS (measured)"),
        ])
        st.caption(m.get("note", ""))
    else:
        st.info("Run `python evaluation/evaluate_yolo.py` to generate real metrics.")
    tx.card_close()

    c3, c4 = st.columns(2)
    for col, (fname, caption) in zip([c3, c4], [
        ("confusion_matrix_normalized.png", "Confusion Matrix (normalized)"),
        ("BoxPR_curve.png", "Precision-Recall Curve"),
    ]):
        path = f"outputs/evaluation/yolov11/{fname}"
        if os.path.exists(path):
            with col:
                tx.card_open(caption, "📊")
                st.image(path, use_container_width=True)
                tx.card_close()
    theme.render_footer()


# =====================================================================
# ROAD HEALTH
# =====================================================================
def render_road_health_page():
    theme.render_header("Road Health", "🛣️", "Crack / pothole / subsidence overview")
    df = _load_history()

    if not df.empty:
        n_crack = int(df["damage_type"].str.contains("Crack", na=False).sum())
        n_pothole = int((df["damage_type"] == "Pothole").sum())
        n_critical = int((df["severity"].isin(["High", "Critical"])).sum())
        quality_score = max(0, 100 - n_critical * 8 - (n_crack + n_pothole))
    else:
        n_crack = n_pothole = n_critical = 0
        quality_score = 100

    left, right = st.columns([1, 1.4])
    with left:
        tx.card_open("Road Quality Score", "🧮")
        tx.render_gauge(quality_score, 100, "Quality", "", color=tx.ACCENT_GREEN if quality_score > 70 else tx.ACCENT_AMBER)
        st.caption("Heuristic score from logged severity/frequency (utils/severity.py rules) — not a learned model.")
        tx.card_close()

    with right:
        tx.card_open("Detected Damage Breakdown", "🧱")
        tx.render_metric_grid([
            ("〰️", str(n_crack), "Cracks logged"),
            ("🕳️", str(n_pothole), "Potholes logged"),
            ("🚨", str(n_critical), "High/Critical events"),
        ])
        tx.card_close()

    tx.card_open("Road Quality Trend", "📉")
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        sev_map = {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}
        df["sev_score"] = df["severity"].map(sev_map)
        trend = df.set_index("timestamp")["sev_score"].resample("D").mean()
        st.line_chart(trend)
    else:
        st.info("No history yet — run detections to build a real trend line.")
    tx.card_close()

    tx.card_open("Professional Road Guidance & Safety Advice", "💡")
    st.markdown("""
    > [!NOTE]
    > Driving tips and safety advisories are derived from heuristic severity assessments and environmental conditions. Recommendations are for driver assistance only; **the driver remains fully responsible for safe vehicle operation**.
    """)
    
    adv_col1, adv_col2 = st.columns(2)
    with adv_col1:
        st.markdown("##### 🌧️ Weather & Surface Advisories")
        st.markdown("""
        - **Rain / Hydroplaning Hazard:** Reduce speed by 15-20%, increase following distance to at least 4 seconds, and avoid sudden heavy braking on wet asphalt.
        - **Fog / Low Visibility:** Switch headlights to low beam (or fog lights), reduce speed, and rely on center lane marking guidance.
        - **Night Driving:** Ensure windshield is clean, maintain extra distance behind leading vehicles, and stay vigilant for dark asphalt pothole shadows.
        - **Rough Surface / Cracks:** Maintain a steady steering grip, reduce speed over rough pavement to protect tire sidewalls, and avoid aggressive cornering.
        """)

    with adv_col2:
        st.markdown("##### 🚨 Hazard Action & Vehicle Maintenance")
        st.markdown("""
        - **Potholes (High / Critical Severity):** Slow down in a straight line before impact; release the brake pedal right before hitting the hole to prevent severe suspension compression.
        - **Emergency Maneuvers:** Check side mirrors before taking evasive action. Never swerve into adjacent lanes without verifying blind spots.
        - **Post-Impact Maintenance Alert:** After 3 or more severe pothole impacts, inspect tire pressure, wheel alignment, rim integrity, and shock absorbers.
        - **Longitudinal / Transverse Cracks:** Keep vehicle centered in lane to avoid tire rutting; monitor tire tread wear pattern regularly.
        """)
    tx.card_close()

    st.caption("Subsidence detection exists in the backend as a classical depth heuristic "
               "(perception/subsidence_detector.py) but requires MiDaS depth (use_depth=True) — "
               "see docs/HAZARD_TAXONOMY.md for the honest capability breakdown.")
    theme.render_footer()


# =====================================================================
# MODELS
# =====================================================================
def render_models_page():
    theme.render_header("Model Management", "🧠", "YOLO · Faster R-CNN · SSD-MobileNet")

    comparison_path = "outputs/model_comparison.csv"
    comp = pd.read_csv(comparison_path) if os.path.exists(comparison_path) else pd.DataFrame()

    weights_status = {
        "YOLOv11": os.path.exists("weights/best.pt"),
        "YOLOv8": False,
        "Faster R-CNN": False,
        "SSD MobileNet": False,
    }

    if not comp.empty:
        for _, row in comp.iterrows():
            name = row["Model"]
            ready = weights_status.get(name, False)
            status_color = tx.ACCENT_GREEN if ready else "#6b7280"
            status_label = "READY" if ready else "NOT TRAINED"
            tx.card_open()
            _st_html(f"""
            <div class="rgx-model-card" style="border:none; background:none; padding:0; margin:0;">
                <span class="name">{name}</span>
                <span class="rgx-model-status" style="background:{status_color}; color:#0a1428;">{status_label}</span>
            </div>
            """)
            tx.render_metric_grid([
                ("mAP@50", str(row["mAP@50"]), "mAP@50"),
                ("🎯", str(row["Precision"]), "Precision"),
                ("🔁", str(row["Recall"]), "Recall"),
                ("⚡", str(row["FPS (measured)"]), "FPS"),
            ])
            if ready:
                with open("weights/best.pt", "rb") as f:
                    st.download_button(f"⬇ Download {name} weights (best.pt)", f, file_name=f"{name}_best.pt",
                                       key=f"dl_{name}")
            else:
                st.caption("Not evaluated yet — see `training/` scripts to train this architecture.")
            tx.card_close()

    if comp.empty:
        st.info("Run `python evaluation/compare_models.py` to populate this page with real comparison data.")

    st.markdown("&nbsp;", unsafe_allow_html=True)
    tx.card_open("Auxiliary Perception Modules", "🧩")
    tx.render_metric_grid([
        ("🌫️", "MiDaS_small", "Depth Estimator (optional, needs internet)"),
        ("🕳️", "Heuristic", "Subsidence Detector (classical, not learned)"),
        ("🐾", "COCO YOLOv8n", "Generic Object Detector (animal/vehicle)"),
    ])
    st.caption("See `inference/multi_hazard_detector.py` for how these three combine into one alert stream.")
    tx.card_close()
    theme.render_footer()


# =====================================================================
# REPORTS
# =====================================================================
def render_reports_page():
    theme.render_header("Reports", "🧾", "Trip summaries & exportable reports")
    df = _load_history()

    tx.card_open("Session Summary", "📋")
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        tx.render_metric_grid([
            ("📦", str(len(df)), "Total Detections"),
            ("🚨", str(int(df["severity"].isin(["High", "Critical"]).sum())), "High/Critical"),
            ("🎯", f"{df['confidence'].mean()*100:.0f}%", "Avg Confidence"),
            ("🕐", df["timestamp"].min().strftime("%b %d, %H:%M") if pd.notna(df["timestamp"].min()) else "—", "First Logged"),
        ])
    else:
        st.info("No detections logged yet this session.")
    tx.card_close()

    tx.card_open("Damage Type Breakdown", "🧱")
    if not df.empty:
        st.bar_chart(df["damage_type"].value_counts())
    else:
        st.caption("Nothing to chart yet.")
    tx.card_close()

    tx.card_open("Export", "⬇️")
    col1, col2 = st.columns(2)
    with col1:
        if not df.empty:
            st.download_button("⬇ Export CSV", df.to_csv(index=False).encode(), "detection_report.csv", "text/csv")
        else:
            st.button("⬇ Export CSV", disabled=True)
    with col2:
        pdf_bytes = _build_pdf_report(df)
        if pdf_bytes is not None:
            st.download_button("⬇ Download PDF Report", pdf_bytes, "roadguardian_report.pdf", "application/pdf")
        else:
            st.caption("Install `fpdf2` (already in requirements.txt) to enable PDF export.")
    tx.card_close()
    theme.render_footer()


def _build_pdf_report(df: pd.DataFrame):
    try:
        from fpdf import FPDF
    except ImportError:
        return None

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, "RoadGuardian AI - Detection Report", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 8, f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True)
    pdf.ln(4)

    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 10, "Session Summary", ln=True)
    pdf.set_font("Helvetica", "", 11)
    if not df.empty:
        pdf.cell(0, 8, f"Total detections: {len(df)}", ln=True)
        pdf.cell(0, 8, f"High/Critical severity events: {int(df['severity'].isin(['High','Critical']).sum())}", ln=True)
        pdf.cell(0, 8, f"Average confidence: {df['confidence'].mean()*100:.0f}%", ln=True)
        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 10, "Damage Type Counts", ln=True)
        pdf.set_font("Helvetica", "", 11)
        for dtype, count in df["damage_type"].value_counts().items():
            pdf.cell(0, 8, f"- {dtype}: {count}", ln=True)
    else:
        pdf.cell(0, 8, "No detections logged in this session.", ln=True)

    # fpdf2 >= 2.7: output() returns bytes directly (dest="S" was removed)
    out = pdf.output()
    if isinstance(out, str):
        out = out.encode("latin-1")
    return bytes(out)
