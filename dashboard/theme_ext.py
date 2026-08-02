"""
Extended premium ADAS design system for RoadGuardian AI.

Purely additive on top of dashboard/theme.py -- nothing here removes or
rewrites existing CSS classes, functions, or page logic. This module adds
the deep-navy / blue-neon glassmorphism skin + the extra HUD-style widgets
(gauges, metric grids, camera HUD overlay, timelines, status grids) needed
for the Dashboard, Camera, Analytics, Road Health, Models, and Reports
pages. Import alongside dashboard.theme, call inject_ext_css() once after
theme.inject_theme_css().

Accent colors: deep-navy background + blue neon (#22d3ee / #3b82f6) as the
primary system accent, plus a lime highlight (#c8f54f) sampled directly
from the RoadGuardian AI logo mark for secondary/"simulated data" signals.
"""
import base64
import math

import cv2
import numpy as np
import streamlit as st

ACCENT_BLUE = "#22d3ee"
ACCENT_BLUE_DEEP = "#3b82f6"
ACCENT_LIME = "#c8f54f"
ACCENT_RED = "#ff3b30"
ACCENT_AMBER = "#f59e0b"
ACCENT_GREEN = "#22c55e"

RISK_COLORS = {
    "None (stationary)": ACCENT_GREEN,
    "Low": ACCENT_GREEN,
    "Medium": ACCENT_AMBER,
    "High": "#fb923c",
    "Critical": ACCENT_RED,
}


def inject_ext_css():
    _css = f"""<style>
    :root {{
        --rgx-blue: {ACCENT_BLUE};
        --rgx-blue-deep: {ACCENT_BLUE_DEEP};
        --rgx-lime: {ACCENT_LIME};
    }}
    .stApp {{
        background: radial-gradient(ellipse 120% 90% at 12% -10%, #132546 0%, #0a1428 45%, #05070f 100%) !important;
    }}
    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #0a1120 0%, #050810 100%) !important;
        border-right: 1px solid rgba(34,211,238,0.15) !important;
    }}
    div[data-testid="stRadio"] label {{ color: #cbd5e1 !important; }}

    .rgx-card {{
        position: relative;
        background: rgba(148,197,253,0.045);
        backdrop-filter: blur(14px);
        border-radius: 18px;
        border: 1px solid rgba(34,211,238,0.18);
        padding: 18px 20px;
        margin-bottom: 16px;
        transition: box-shadow .25s ease, border-color .25s ease, transform .2s ease;
    }}
    .rgx-card:hover {{
        border-color: rgba(34,211,238,0.55);
        box-shadow: 0 0 26px rgba(34,211,238,0.18);
        transform: translateY(-2px);
    }}
    .rgx-card-title {{
        font-size: 0.76rem; text-transform: uppercase; letter-spacing: .09em;
        color: #7dd3fc; font-weight: 800; margin: 0 0 12px 0;
        display:flex; align-items:center; gap:8px;
    }}
    .rgx-glow-dot {{
        width:8px; height:8px; border-radius:50%; background: var(--rgx-blue);
        box-shadow: 0 0 8px var(--rgx-blue), 0 0 16px var(--rgx-blue);
        animation: rgx-blink 1.6s ease-in-out infinite; display:inline-block; flex-shrink:0;
    }}
    @keyframes rgx-blink {{ 0%,100%{{opacity:1;}} 50%{{opacity:.3;}} }}

    .rgx-sim-badge {{
        display:inline-block; font-size: 0.6rem; font-weight:800; letter-spacing:.05em;
        color:#0a1428; background: var(--rgx-lime); border-radius:999px;
        padding: 2px 8px; margin-left:6px; vertical-align:middle;
        box-shadow: 0 0 8px rgba(200,245,79,0.5); white-space:nowrap;
    }}

    .rgx-metric-grid {{ display:flex; gap:12px; flex-wrap:wrap; }}
    .rgx-metric {{
        flex:1; min-width:118px;
        background: rgba(34,211,238,0.05);
        border:1px solid rgba(34,211,238,0.16);
        border-radius:14px; padding:14px 14px; text-align:center;
        transition: transform .18s ease, border-color .18s ease;
    }}
    .rgx-metric:hover {{ transform: translateY(-2px); border-color: rgba(34,211,238,.5); }}
    .rgx-metric .v {{ font-size:1.45rem; font-weight:800; color:#fff; line-height:1.2; }}
    .rgx-metric .l {{ font-size:0.7rem; color:#93c5fd; margin-top:3px; }}
    .rgx-metric .icon {{ font-size:1.1rem; margin-bottom:2px; }}

    .rgx-hud-wrap {{ position:relative; border-radius:16px; overflow:hidden;
        border:1px solid rgba(34,211,238,0.32); box-shadow: 0 0 34px rgba(34,211,238,0.12); }}
    .rgx-hud-wrap img {{ width:100%; display:block; }}
    .rgx-hud-top, .rgx-hud-bottom {{
        position:absolute; left:12px; right:12px;
        display:flex; justify-content:space-between; font-size:0.72rem;
        color:#a5f3fc; font-family: 'SFMono-Regular', 'Courier New', monospace; letter-spacing:.04em;
        text-shadow: 0 0 6px rgba(34,211,238,0.9); pointer-events:none;
    }}
    .rgx-hud-top {{ top:10px; }}
    .rgx-hud-bottom {{ bottom:10px; }}
    .rgx-hud-corner {{
        position:absolute; width:22px; height:22px; border-color: rgba(34,211,238,0.8);
        pointer-events:none;
    }}
    .rgx-hud-crosshair {{
        position:absolute; left:50%; top:34%; width:1.5px; height:26%;
        background: linear-gradient(rgba(34,211,238,0), rgba(34,211,238,.6), rgba(34,211,238,0));
        transform: translateX(-50%); pointer-events:none;
    }}
    .rgx-lane {{
        position:absolute; bottom:0; width:5px; height:52%;
        background: linear-gradient(rgba(200,245,79,0), rgba(200,245,79,.7));
        animation: rgx-lane-pulse 1.7s ease-in-out infinite; pointer-events:none;
    }}
    @keyframes rgx-lane-pulse {{ 0%,100%{{opacity:.45;}} 50%{{opacity:1;}} }}

    .rgx-status-grid {{ display:flex; gap:10px; flex-wrap:wrap; }}
    .rgx-status-chip {{
        display:flex; align-items:center; gap:7px;
        background: rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.08);
        border-radius:999px; padding:6px 12px; font-size:0.78rem; color:#e2e8f0;
    }}

    .rgx-timeline-item {{
        display:flex; gap:10px; align-items:flex-start; padding:9px 0;
        border-bottom:1px solid rgba(255,255,255,0.05);
    }}
    .rgx-timeline-item:last-child {{ border-bottom:none; }}
    .rgx-timeline-time {{ color:#7dd3fc; font-size:0.72rem; font-family:monospace; min-width:56px; }}
    .rgx-timeline-dot {{ width:8px; height:8px; border-radius:50%; margin-top:5px; flex-shrink:0; }}
    .rgx-timeline-title {{ color:#fff; font-weight:700; font-size:0.86rem; }}
    .rgx-timeline-sub {{ color:#94a3b8; font-size:0.76rem; }}

    .rgx-progress-track {{ background: rgba(255,255,255,0.07); border-radius:999px; height:8px; overflow:hidden; }}
    .rgx-progress-fill {{ height:100%; border-radius:999px;
        background: linear-gradient(90deg, var(--rgx-blue-deep), var(--rgx-blue)); }}

    .rgx-model-card {{
        background: rgba(34,211,238,0.04); border:1px solid rgba(34,211,238,0.18);
        border-radius:16px; padding:16px 18px; margin-bottom:14px;
    }}
    .rgx-model-card .name {{ font-weight:800; color:#fff; font-size:1.02rem; }}
    .rgx-model-status {{
        display:inline-block; font-size:0.65rem; font-weight:800; padding:2px 9px;
        border-radius:999px; margin-left:8px; vertical-align:middle;
    }}

    .rgx-chatbubble {{
        border-radius:14px; padding:10px 14px; margin-bottom:8px; font-size:0.88rem; max-width:82%;
    }}
    .rgx-chat-user {{ background: rgba(34,211,238,0.14); border:1px solid rgba(34,211,238,0.3);
        color:#e0f2fe; margin-left:auto; }}
    .rgx-chat-ai {{ background: rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.08); color:#e2e8f0; }}

    .rgx-wave-bar {{
        display:inline-block; width:4px; margin:0 2px; border-radius:2px;
        background: linear-gradient(180deg, var(--rgx-blue), var(--rgx-blue-deep));
        animation: rgx-wave 1s ease-in-out infinite;
    }}
    @keyframes rgx-wave {{ 0%,100% {{ transform: scaleY(0.3); }} 50% {{ transform: scaleY(1); }} }}

    .rgx-gear-badge {{
        display: inline-flex; align-items: center; justify-content: center;
        width: 52px; height: 52px; border-radius: 50%;
        background: linear-gradient(135deg, rgba(34,211,238,0.15), rgba(59,130,246,0.2));
        border: 2px solid rgba(34,211,238,0.5);
        font-size: 1.5rem; font-weight: 900; color: #fff;
        font-family: 'Exo 2', sans-serif;
        box-shadow: 0 0 18px rgba(34,211,238,0.3);
        margin: 6px 0 10px 0;
    }}
    </style>"""
    try:
        st.html(_css)
    except AttributeError:
        st.markdown(_css, unsafe_allow_html=True)


def sim_badge() -> str:
    """Inline HTML snippet flagging a widget as simulated/demo data because
    no backend model exists for it yet (per project brief). Embed inside
    other f-strings, e.g. f'Fatigue Score {sim_badge()}'."""
    return '<span class="rgx-sim-badge">SIMULATED</span>'


def section_title(icon: str, text: str, simulated: bool = False):
    badge = sim_badge() if simulated else ""
    st.markdown(
        f'<p class="rgx-card-title"><span class="rgx-glow-dot"></span>{icon} {text}{badge}</p>',
        unsafe_allow_html=True,
    )


def card_open(title: str = None, icon: str = "", simulated: bool = False):
    st.markdown('<div class="rgx-card">', unsafe_allow_html=True)
    if title:
        section_title(icon, title, simulated=simulated)


def card_close():
    st.markdown('</div>', unsafe_allow_html=True)


def gauge_svg(value: float, max_value: float, label: str, unit: str = "",
              color: str = ACCENT_BLUE, size: int = 170) -> str:
    """Semi-circular arc gauge rendered as raw SVG (no matplotlib/plotly
    dependency). value/max_value drive the filled-arc fraction."""
    value = max(0.0, min(float(value), float(max_value) if max_value else 1.0))
    frac = 0.0 if not max_value else value / max_value
    r = size / 2 - 14
    cx, cy = size / 2, size / 2
    circumference = math.pi * r
    dash = circumference * frac
    start_angle = math.pi
    end_x = cx + r * math.cos(start_angle - frac * math.pi)
    end_y = cy - r * math.sin(start_angle - frac * math.pi) - (size * 0.0)
    return f"""
    <svg viewBox="0 0 {size} {size * 0.62:.0f}" width="100%" style="max-width:{size}px;">
        <path d="M {cx - r} {cy} A {r} {r} 0 0 1 {cx + r} {cy}"
              fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="12" stroke-linecap="round"/>
        <path d="M {cx - r} {cy} A {r} {r} 0 0 1 {cx + r} {cy}"
              fill="none" stroke="{color}" stroke-width="12" stroke-linecap="round"
              stroke-dasharray="{dash:.1f} {circumference:.1f}"
              style="filter: drop-shadow(0 0 6px {color});"/>
        <text x="{cx}" y="{cy - 6}" text-anchor="middle" font-size="{size*0.16:.0f}"
              font-weight="800" fill="#fff">{value:g}{unit}</text>
        <text x="{cx}" y="{cy + 18}" text-anchor="middle" font-size="{size*0.075:.0f}"
              fill="#93c5fd" letter-spacing="1">{label.upper()}</text>
    </svg>
    """


def render_gauge(value: float, max_value: float, label: str, unit: str = "",
                  color: str = ACCENT_BLUE, simulated: bool = False):
    st.markdown(gauge_svg(value, max_value, label, unit, color), unsafe_allow_html=True)
    if simulated:
        st.markdown(
            f'<div style="text-align:center; margin-top:-8px;">{sim_badge()}</div>',
            unsafe_allow_html=True,
        )


def render_metric_grid(items):
    """items: list of (icon, value, label) or (icon, value, label, simulated_bool)."""
    html = '<div class="rgx-metric-grid">'
    for item in items:
        icon, value, label = item[0], item[1], item[2]
        simulated = item[3] if len(item) > 3 else False
        badge = sim_badge() if simulated else ""
        html += (f'<div class="rgx-metric"><div class="icon">{icon}</div>'
                 f'<div class="v">{value}</div><div class="l">{label}{badge}</div></div>')
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)


def render_status_grid(items):
    """items: list of (label, ok_bool) -- renders colored status chips."""
    html = '<div class="rgx-status-grid">'
    for label, ok in items:
        color = ACCENT_GREEN if ok else ACCENT_RED
        dot = f'<span style="width:7px;height:7px;border-radius:50%;background:{color};box-shadow:0 0 6px {color};"></span>'
        html += f'<div class="rgx-status-chip">{dot}{label}</div>'
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)


def render_progress(label: str, value: float, max_value: float = 100, suffix: str = ""):
    frac = 0 if not max_value else max(0.0, min(1.0, value / max_value))
    st.markdown(f"""
    <div style="margin-bottom:10px;">
        <div style="display:flex; justify-content:space-between; font-size:0.78rem; color:#cbd5e1; margin-bottom:4px;">
            <span>{label}</span><span style="color:#fff; font-weight:700;">{value}{suffix}</span>
        </div>
        <div class="rgx-progress-track"><div class="rgx-progress-fill" style="width:{frac*100:.0f}%;"></div></div>
    </div>
    """, unsafe_allow_html=True)


def render_timeline(events):
    """events: list of dicts {time, title, detail, color}."""
    html = '<div class="rgx-card">'
    for e in events:
        color = e.get("color", ACCENT_BLUE)
        html += (
            f'<div class="rgx-timeline-item">'
            f'<span class="rgx-timeline-time">{e.get("time","")}</span>'
            f'<span class="rgx-timeline-dot" style="background:{color}; box-shadow:0 0 6px {color};"></span>'
            f'<div><div class="rgx-timeline-title">{e.get("title","")}</div>'
            f'<div class="rgx-timeline-sub">{e.get("detail","")}</div></div>'
            f'</div>'
        )
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)


def frame_to_b64(frame_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode()


def render_hud_frame(frame_bgr: np.ndarray, top_left: str, top_right: str,
                      bottom_left: str = "", bottom_right: str = "",
                      show_lane_guide: bool = True, show_crosshair: bool = True):
    """Wraps a detection-annotated frame in a commercial-ADAS-style HUD:
    corner brackets, telemetry readouts, a decorative lane guide and
    crosshair. The lane guide/crosshair are cosmetic overlays (no lane
    model exists yet) so they're intentionally subtle and labeled as such
    in the surrounding page copy, not passed off as a real lane detector.
    """
    b64 = frame_to_b64(frame_bgr)
    lane_html = ""
    if show_lane_guide:
        lane_html = (
            '<div class="rgx-lane" style="left:30%;"></div>'
            '<div class="rgx-lane" style="left:70%;"></div>'
        )
    crosshair_html = '<div class="rgx-hud-crosshair"></div>' if show_crosshair else ""
    st.markdown(f"""
    <div class="rgx-hud-wrap">
        <img src="data:image/jpeg;base64,{b64}"/>
        <div class="rgx-hud-top"><span>{top_left}</span><span>{top_right}</span></div>
        {lane_html}
        {crosshair_html}
        <div class="rgx-hud-bottom"><span>{bottom_left}</span><span>{bottom_right}</span></div>
    </div>
    """, unsafe_allow_html=True)


def render_pill_bar(pills):
    """Top hero status bar. pills: list of (dot_color_or_None, label, value).
    Renders a horizontal row of small status pills, e.g.
    [(ACCENT_GREEN, 'System', 'Online'), (ACCENT_GREEN, 'AI Agents', 'Active (11)')]
    """
    html = '<div class="rgx-card" style="display:flex; align-items:center; justify-content:space-between; ' \
           'flex-wrap:wrap; gap:14px; padding:14px 20px;">'
    html += '<div style="display:flex; flex-wrap:wrap; gap:22px;">'
    for dot_color, label, value in pills:
        dot = (f'<span style="width:8px;height:8px;border-radius:50%;background:{dot_color};'
               f'box-shadow:0 0 7px {dot_color}; display:inline-block; margin-right:7px;"></span>') if dot_color else ""
        html += (f'<div style="display:flex; align-items:center; font-size:0.82rem;">{dot}'
                 f'<span style="color:#94a3b8; margin-right:6px;">{label}</span>'
                 f'<span style="color:#fff; font-weight:700;">{value}</span></div>')
    html += '</div></div>'
    st.markdown(html, unsafe_allow_html=True)


def score_ring_svg(value: float, max_value: float, center_label: str, center_sub: str,
                    color: str = ACCENT_GREEN, size: int = 150) -> str:
    """Full circular ring gauge (donut), used for the overall Safety Status score."""
    value = max(0.0, min(float(value), float(max_value) if max_value else 1.0))
    frac = 0.0 if not max_value else value / max_value
    r = size / 2 - 12
    cx, cy = size / 2, size / 2
    circumference = 2 * math.pi * r
    dash = circumference * frac
    return f"""
    <svg viewBox="0 0 {size} {size}" width="100%" style="max-width:{size}px; display:block; margin:0 auto;">
        <circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="11"/>
        <circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{color}" stroke-width="11"
                stroke-linecap="round" stroke-dasharray="{dash:.1f} {circumference:.1f}"
                transform="rotate(-90 {cx} {cy})"
                style="filter: drop-shadow(0 0 6px {color});"/>
        <text x="{cx}" y="{cy - 4}" text-anchor="middle" font-size="{size*0.24:.0f}"
              font-weight="800" fill="#fff">{value:g}</text>
        <text x="{cx}" y="{cy + 20}" text-anchor="middle" font-size="{size*0.09:.0f}"
              fill="#93c5fd" letter-spacing="1">{center_label.upper()}</text>
    </svg>
    <div style="text-align:center; color:{color}; font-weight:700; font-size:0.85rem; margin-top:-6px;">{center_sub}</div>
    """


def render_kv_rows(items):
    """items: list of (label, value_text, value_color). Compact label/value rows
    used under the Safety Status ring (Road Condition, Traffic Risk, etc.)."""
    html = '<div style="margin-top:10px;">'
    for label, value, color in items:
        html += (
            '<div style="display:flex; justify-content:space-between; align-items:center; '
            'padding:6px 0; border-bottom:1px solid rgba(255,255,255,0.05); font-size:0.8rem;">'
            f'<span style="color:#94a3b8;">{label}</span>'
            f'<span style="color:{color}; font-weight:700;">{value}</span></div>'
        )
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)


def render_agent_grid(agents):
    """agents: list of (icon, name, active_bool). Compact 3-col grid of AI-agent
    status tiles (Detection Agent, Risk Assessment, Route Planning, ...)."""
    html = '<div style="display:grid; grid-template-columns:repeat(3,1fr); gap:8px;">'
    for icon, name, active in agents:
        color = ACCENT_GREEN if active else "#64748b"
        status = "Active" if active else "Idle"
        html += (
            '<div style="background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.07); '
            'border-radius:10px; padding:8px 9px;">'
            f'<div style="font-size:0.95rem;">{icon}</div>'
            f'<div style="color:#e2e8f0; font-size:0.68rem; font-weight:700; margin-top:2px; line-height:1.15;">{name}</div>'
            f'<div style="color:{color}; font-size:0.64rem; margin-top:3px;">'
            f'<span style="width:5px;height:5px;border-radius:50%;background:{color};display:inline-block;'
            f'margin-right:4px; box-shadow:0 0 5px {color};"></span>{status}</div></div>'
        )
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)


def draw_hud_boxes(frame_bgr: np.ndarray, boxes):
    """Draws labeled bounding boxes directly onto a frame for the cockpit HUD.
    boxes: list of (x1, y1, x2, y2, label, confidence, color_bgr). This is used
    only for the placeholder/demo cockpit frame on the Dashboard page --
    real detections (Camera / Lane Assist pages) already draw boxes via
    inference/detector.py and are untouched by this helper."""
    out = frame_bgr.copy()
    for (x1, y1, x2, y2, label, conf, color) in boxes:
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        text = f"{label}  {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, y1 - th - 10), (x1 + tw + 10, y1), color, -1, cv2.LINE_AA)
        cv2.putText(out, text, (x1 + 5, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (10, 10, 10), 1, cv2.LINE_AA)
    return out


def render_mini_map_card():
    """Decorative SVG route-map card for the Dashboard's Live Navigation tile.
    Clearly labeled SIMULATED -- no real GPS/map backend exists yet (tracked
    for the dedicated Navigation page)."""
    svg = """
    <svg viewBox="0 0 300 170" width="100%" style="display:block; border-radius:12px;">
        <rect width="300" height="170" fill="#0b1424"/>
        <g stroke="rgba(148,163,184,0.12)" stroke-width="1">
            <line x1="0" y1="34" x2="300" y2="34"/><line x1="0" y1="68" x2="300" y2="68"/>
            <line x1="0" y1="102" x2="300" y2="102"/><line x1="0" y1="136" x2="300" y2="136"/>
            <line x1="60" y1="0" x2="60" y2="170"/><line x1="150" y1="0" x2="150" y2="170"/>
            <line x1="230" y1="0" x2="230" y2="170"/>
        </g>
        <path d="M 30 150 C 90 140, 100 90, 150 85 S 230 40, 270 25"
              fill="none" stroke="#22d3ee" stroke-width="4" stroke-linecap="round"
              style="filter: drop-shadow(0 0 5px rgba(34,211,238,0.7));"/>
        <circle cx="30" cy="150" r="6" fill="#22c55e"/>
        <circle cx="150" cy="85" r="4" fill="#f59e0b"/>
        <circle cx="270" cy="25" r="6" fill="#ef4444"/>
        <text x="270" y="15" text-anchor="end" font-size="9" fill="#e2e8f0" font-weight="700">DESTINATION</text>
        <text x="30" y="164" text-anchor="start" font-size="9" fill="#e2e8f0" font-weight="700">START</text>
    </svg>
    """
    st.markdown(f'<div class="rgx-hud-wrap" style="border-color:rgba(34,211,238,0.22);">{svg}</div>',
                unsafe_allow_html=True)


def render_system_footer(items):
    """items: list of (icon, label, value). Bottom-of-page system status strip."""
    html = '<div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:16px; ' \
           'padding:12px 18px; background:rgba(255,255,255,0.02); border-top:1px solid rgba(34,211,238,0.14); ' \
           'border-radius:0 0 16px 16px; margin-top:6px;">'
    for icon, label, value in items:
        html += (f'<div style="font-size:0.76rem; color:#94a3b8;">{icon} {label}: '
                 f'<span style="color:#e2e8f0; font-weight:700;">{value}</span></div>')
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)


def render_empty_state(message: str, icon: str = "ℹ️"):
    """Consistent empty-state card used across Phase 2 pages when a real
    data source (history, logs, weights) isn't available yet."""
    st.markdown(f"""
    <div class="rgx-card" style="text-align:center; padding:34px 20px; color:#94a3b8;">
        <div style="font-size:2rem; margin-bottom:8px;">{icon}</div>
        {message}
    </div>
    """, unsafe_allow_html=True)


def steering_wheel_svg(angle_deg: float, size: int = 150, color: str = ACCENT_BLUE) -> str:
    """Simple steering-wheel glyph rotated by angle_deg (-45..45 typical)."""
    return f"""
    <div style="display:flex; justify-content:center;">
    <svg viewBox="0 0 100 100" width="{size}" height="{size}"
         style="transform: rotate({angle_deg}deg); transition: transform .25s ease;">
        <circle cx="50" cy="50" r="42" fill="none" stroke="{color}" stroke-width="7"
                style="filter: drop-shadow(0 0 6px {color});"/>
        <circle cx="50" cy="50" r="10" fill="none" stroke="{color}" stroke-width="5"/>
        <line x1="50" y1="18" x2="50" y2="40" stroke="{color}" stroke-width="6" stroke-linecap="round"/>
        <line x1="50" y1="50" x2="20" y2="68" stroke="{color}" stroke-width="6" stroke-linecap="round"/>
        <line x1="50" y1="50" x2="80" y2="68" stroke="{color}" stroke-width="6" stroke-linecap="round"/>
    </svg>
    </div>
    """


def vehicle_topdown_svg(hazard_side: str = "none", tire_health: dict = None, width: int = 260) -> str:
    """Stylised top-down vehicle diagram for the Digital Twin page. Tire
    corners are color-coded from tire_health (0..100 each), hazard_side
    highlights a directional marker ('front'/'left'/'right'/'none')."""
    tire_health = tire_health or {"fl": 90, "fr": 88, "rl": 92, "rr": 85}

    def tcolor(v):
        return ACCENT_GREEN if v > 70 else (ACCENT_AMBER if v > 40 else ACCENT_RED)

    hz = ""
    if hazard_side == "front":
        hz = f'<circle cx="130" cy="18" r="9" fill="{ACCENT_RED}" style="filter:drop-shadow(0 0 8px {ACCENT_RED});"><animate attributeName="r" values="7;11;7" dur="1.2s" repeatCount="indefinite"/></circle>'
    elif hazard_side == "left":
        hz = f'<circle cx="20" cy="140" r="9" fill="{ACCENT_RED}" style="filter:drop-shadow(0 0 8px {ACCENT_RED});"/>'
    elif hazard_side == "right":
        hz = f'<circle cx="240" cy="140" r="9" fill="{ACCENT_RED}" style="filter:drop-shadow(0 0 8px {ACCENT_RED});"/>'

    return f"""
    <svg viewBox="0 0 260 320" width="{width}">
        <rect x="70" y="40" width="120" height="240" rx="26" fill="rgba(34,211,238,0.08)"
              stroke="{ACCENT_BLUE}" stroke-width="2"/>
        <rect x="88" y="60" width="84" height="60" rx="8" fill="rgba(34,211,238,0.16)"/>
        <rect x="60" y="60" width="14" height="46" rx="6" fill="{tcolor(tire_health['fl'])}"/>
        <rect x="186" y="60" width="14" height="46" rx="6" fill="{tcolor(tire_health['fr'])}"/>
        <rect x="60" y="214" width="14" height="46" rx="6" fill="{tcolor(tire_health['rl'])}"/>
        <rect x="186" y="214" width="14" height="46" rx="6" fill="{tcolor(tire_health['rr'])}"/>
        {hz}
        <text x="130" y="300" text-anchor="middle" font-size="11" fill="#93c5fd">EGO VEHICLE</text>
    </svg>
    """


def render_voice_waveform(n_bars: int = 24, color: str = ACCENT_BLUE):
    bars = "".join(
        f'<span class="rgx-wave-bar" style="height:{18 + (i*7)%26}px; animation-delay:{i*0.05:.2f}s;"></span>'
        for i in range(n_bars)
    )
    st.markdown(
        f'<div style="display:flex; align-items:center; justify-content:center; height:60px;">{bars}</div>',
        unsafe_allow_html=True,
    )
