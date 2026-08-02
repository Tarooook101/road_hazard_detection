"""
Premium 3D theme for RoadGuardian AI dashboard.
Google Fonts: Exo 2 (headings) + Inter (body).
Dark deep-space background, neon-glow glassmorphism, 3D card hover effects.
"""
import base64
import os
import streamlit as st
import streamlit.components.v1 as components

LOGO_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "logo.png")
BRAND_NAME = "RoadGuardian AI"
BRAND_TAGLINE = "Smart Road. Safe Drive."
TEAM_NAME = "Team NeurHer"
TEAM_TAGLINE = "Driving Innovation"

SEVERITY_COLORS = {
    "Low": "#22c55e",
    "Medium": "#f59e0b",
    "High": "#ef4444",
    "Critical": "#dc2626",
}


@st.cache_data(show_spinner=False)
def _logo_base64() -> str:
    if not os.path.exists(LOGO_PATH):
        return ""
    with open(LOGO_PATH, "rb") as f:
        return base64.b64encode(f.read()).decode()


def _inject_html(html: str) -> None:
    """Inject raw HTML (style/link tags) using st.html() when available
    (Streamlit >= 1.37), otherwise fall back to st.markdown().
    This prevents CSS from being rendered as visible plain text."""
    try:
        st.html(html)
    except AttributeError:
        st.markdown(html, unsafe_allow_html=True)


def inject_theme_css():
    # Google Fonts link injected separately
    _inject_html(
        '<link href="https://fonts.googleapis.com/css2?family=Exo+2:wght@400;600;700;800;900'
        '&family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">'
    )
    _inject_html("""<style>
    :root {
        --rg-red: #ef4444;
        --rg-red-dark: #b91c1c;
        --rg-bg: #050810;
        --rg-navy: #0a1428;
        --rg-glass: rgba(148,197,253,0.04);
        --rg-glass-border: rgba(34,211,238,0.15);
        --rg-blue: #22d3ee;
        --rg-lime: #c8f54f;
        --rg-font-head: 'Exo 2', sans-serif;
        --rg-font-body: 'Inter', sans-serif;
    }

    /* ── Animated Background ── */
    .stApp {
        background: radial-gradient(ellipse 130% 100% at 15% -5%, #0d2044 0%, #080d1e 40%, #020408 100%) !important;
        color: #f1f5f9 !important;
        font-family: var(--rg-font-body) !important;
    }
    .stApp::before {
        content: '';
        position: fixed;
        inset: 0;
        background:
            radial-gradient(ellipse 60% 40% at 80% 20%, rgba(34,211,238,0.04) 0%, transparent 60%),
            radial-gradient(ellipse 50% 35% at 10% 80%, rgba(59,130,246,0.05) 0%, transparent 55%);
        pointer-events: none;
        z-index: 0;
        animation: rg-bg-breathe 12s ease-in-out infinite;
    }
    @keyframes rg-bg-breathe {
        0%,100% { opacity: 1; }
        50% { opacity: 0.6; }
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #07101f 0%, #040810 100%) !important;
        border-right: 1px solid rgba(34,211,238,0.12) !important;
    }
    section[data-testid="stSidebar"] * { font-family: var(--rg-font-body) !important; }
    div[data-testid="stRadio"] label {
        color: #94a3b8 !important;
        font-size: 0.84rem !important;
        transition: color 0.15s ease;
    }
    div[data-testid="stRadio"] label:hover { color: #e2e8f0 !important; }

    /* ── 3D Glass Cards ── */
    .rg-glass-card {
        background: var(--rg-glass);
        backdrop-filter: blur(18px) saturate(160%);
        -webkit-backdrop-filter: blur(18px) saturate(160%);
        border: 1px solid var(--rg-glass-border);
        border-radius: 20px;
        padding: 20px 22px;
        margin-bottom: 16px;
        transition: transform 0.28s cubic-bezier(.25,.46,.45,.94),
                    border-color 0.25s ease,
                    box-shadow 0.28s ease;
        transform-style: preserve-3d;
        perspective: 800px;
    }
    .rg-glass-card:hover {
        transform: translateY(-4px) rotateX(1.5deg);
        border-color: rgba(34,211,238,0.45);
        box-shadow: 0 16px 48px rgba(34,211,238,0.12), 0 0 0 1px rgba(34,211,238,0.1);
    }

    /* ── Hero Header ── */
    .rg-header {
        display: flex; align-items: center; justify-content: space-between;
        padding: 18px 26px; border-radius: 22px;
        background: linear-gradient(135deg, rgba(13,32,68,0.9) 0%, rgba(5,8,16,0.85) 100%);
        border: 1px solid rgba(34,211,238,0.2);
        backdrop-filter: blur(20px);
        margin-bottom: 22px;
        box-shadow: 0 8px 32px rgba(0,0,0,0.4), 0 0 0 1px rgba(34,211,238,0.06);
        position: relative; overflow: hidden;
    }
    .rg-header::before {
        content: '';
        position: absolute; top: 0; left: 0; right: 0; height: 1px;
        background: linear-gradient(90deg, transparent, rgba(34,211,238,0.5), transparent);
    }
    .rg-brand-row { display: flex; align-items: center; gap: 16px; }
    .rg-brand-row img { height: 50px; filter: drop-shadow(0 0 12px rgba(239,68,68,0.4)); }
    .rg-brand-title {
        font-family: var(--rg-font-head) !important;
        font-size: 1.5rem; font-weight: 900; color: #fff; line-height: 1.1; margin: 0;
        letter-spacing: -0.02em;
    }
    .rg-brand-title span {
        background: linear-gradient(135deg, #22d3ee, #3b82f6);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .rg-brand-sub { font-size: 0.78rem; color: #7dd3fc; margin: 3px 0 0 0; letter-spacing: 0.04em; }
    .rg-team-block { text-align: right; }
    .rg-team-name {
        font-family: var(--rg-font-head) !important;
        font-weight: 800; color: #fff; font-size: 0.95rem;
    }
    .rg-team-sub { font-size: 0.72rem; color: #64748b; }

    /* ── Hazard Alert Panel ── */
    .rg-hazard-panel {
        background: linear-gradient(135deg, rgba(220,38,38,0.18), rgba(127,29,29,0.28));
        border: 1px solid rgba(239,68,68,0.45);
        border-radius: 18px; padding: 22px;
        animation: rg-pulse-red 2s ease-in-out infinite;
    }
    @keyframes rg-pulse-red {
        0%,100% { box-shadow: 0 0 0 rgba(239,68,68,0.0); }
        50% { box-shadow: 0 0 32px rgba(239,68,68,0.4), 0 0 0 4px rgba(239,68,68,0.08); }
    }
    .rg-hazard-title { color: #fca5a5; font-weight: 800; font-size: 1rem; margin: 0 0 4px 0; font-family: var(--rg-font-head); }
    .rg-hazard-sub { color: #fff; font-weight: 700; font-size: 1.35rem; margin: 0; font-family: var(--rg-font-head); }

    .rg-safe-panel {
        background: rgba(34,197,94,0.1); border: 1px solid rgba(34,197,94,0.35);
        border-radius: 18px; padding: 18px; color: #86efac; font-weight: 700;
    }

    /* ── Badge ── */
    .rg-badge {
        display: inline-block; padding: 3px 11px; border-radius: 999px;
        font-size: 0.68rem; font-weight: 800; color: #fff; letter-spacing: 0.04em;
        font-family: var(--rg-font-head);
    }

    /* ── Stat Cards ── */
    .rg-stat-card {
        background: linear-gradient(145deg, rgba(148,197,253,0.06), rgba(34,211,238,0.03));
        border: 1px solid rgba(34,211,238,0.14);
        border-radius: 18px; padding: 20px 16px; text-align: center;
        transition: transform 0.25s cubic-bezier(.25,.46,.45,.94),
                    border-color 0.25s ease, box-shadow 0.25s ease;
        transform-style: preserve-3d;
    }
    .rg-stat-card:hover {
        transform: translateY(-5px) scale(1.02);
        border-color: rgba(34,211,238,0.5);
        box-shadow: 0 12px 36px rgba(34,211,238,0.14);
    }
    .rg-stat-value {
        font-family: var(--rg-font-head);
        font-size: 1.9rem; font-weight: 900; color: #fff;
        background: linear-gradient(135deg, #fff, #7dd3fc);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .rg-stat-label { font-size: 0.74rem; color: #64748b; margin-top: 4px; letter-spacing: 0.05em; text-transform: uppercase; }

    /* ── Footer ── */
    .rg-footer {
        margin-top: 36px; padding: 18px 26px; border-radius: 18px;
        background: linear-gradient(135deg, rgba(13,32,68,0.7), rgba(5,8,16,0.8));
        border: 1px solid rgba(34,211,238,0.1);
        display: flex; align-items: center; justify-content: space-between;
        color: #475569; font-size: 0.82rem;
    }
    .rg-footer img { height: 22px; opacity: 0.75; }

    /* ── Buttons ── */
    div.stButton > button {
        font-family: var(--rg-font-head) !important;
        font-weight: 700 !important;
        border-radius: 14px !important;
        border: 1px solid rgba(34,211,238,0.35) !important;
        background: linear-gradient(135deg, rgba(34,211,238,0.08), rgba(59,130,246,0.06)) !important;
        transition: all 0.2s cubic-bezier(.25,.46,.45,.94) !important;
    }
    div.stButton > button:hover {
        border-color: var(--rg-blue) !important;
        box-shadow: 0 0 20px rgba(34,211,238,0.3), 0 4px 16px rgba(0,0,0,0.3) !important;
        transform: translateY(-2px) !important;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0e7490, #1e40af) !important;
        border-color: rgba(34,211,238,0.6) !important;
        color: #fff !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #0891b2, #2563eb) !important;
        box-shadow: 0 0 28px rgba(34,211,238,0.45) !important;
    }

    /* ── Result Cards ── */
    .rg-safe-result {
        background: linear-gradient(135deg, rgba(34,197,94,0.12), rgba(21,128,61,0.18));
        border: 1px solid rgba(34,197,94,0.4); border-radius: 22px; padding: 28px;
        text-align: center; animation: rg-glow-green 2.5s ease-in-out infinite;
    }
    @keyframes rg-glow-green {
        0%,100% { box-shadow: 0 0 0 rgba(34,197,94,0.0); }
        50% { box-shadow: 0 0 36px rgba(34,197,94,0.35); }
    }
    .rg-safe-result .rg-icon { font-size: 2.6rem; }
    .rg-safe-result h2 { color: #4ade80; margin: 8px 0 4px; font-family: var(--rg-font-head); }
    .rg-safe-result p { color: #d1fae5; margin: 2px 0; }
    .rg-safe-result .rg-sub { color: #86efac; font-size: 0.88rem; }

    .rg-warning-result {
        background: linear-gradient(135deg, rgba(255,59,48,0.16), rgba(127,29,29,0.26));
        border: 1px solid rgba(255,59,48,0.55); border-radius: 22px; padding: 24px 28px;
        animation: rg-pulse-red 1.8s ease-in-out infinite;
    }
    .rg-warning-result h2 { color: #ff3b30; margin: 0 0 4px; font-family: var(--rg-font-head); }
    .rg-warning-result h3 { color: #fff; margin: 0 0 12px; font-family: var(--rg-font-head); }
    .rg-warning-result .rg-status-pill {
        display: inline-block; padding: 5px 16px; border-radius: 999px;
        background: linear-gradient(135deg, #ff3b30, #dc2626);
        color: #fff; font-weight: 800; font-size: 0.76rem; letter-spacing: 0.06em;
        box-shadow: 0 0 16px rgba(255,59,48,0.4);
    }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: rgba(255,255,255,0.02); }
    ::-webkit-scrollbar-thumb { background: rgba(34,211,238,0.25); border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(34,211,238,0.45); }

    /* Typography */
    h1,h2,h3,h4,h5,h6 { font-family: var(--rg-font-head) !important; }
    </style>""")


def render_header(page_title: str, page_icon: str, page_subtitle: str = ""):
    logo_b64 = _logo_base64()
    logo_img = f'<img src="data:image/png;base64,{logo_b64}" />' if logo_b64 else "🛰️"
    st.markdown(f"""
    <div class="rg-header">
        <div class="rg-brand-row">
            {logo_img}
            <div>
                <p class="rg-brand-title">{BRAND_NAME.replace("AI", "<span>AI</span>")}</p>
                <p class="rg-brand-sub">{BRAND_TAGLINE}</p>
            </div>
        </div>
        <div class="rg-team-block">
            <div class="rg-team-name">{TEAM_NAME}</div>
            <div class="rg-team-sub">{TEAM_TAGLINE}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    if page_title:
        st.markdown(
            f'<h3 style="font-family:\'Exo 2\',sans-serif; font-weight:800; '
            f'color:#fff; margin-bottom:2px;">{page_icon} {page_title}</h3>',
            unsafe_allow_html=True,
        )
        if page_subtitle:
            st.caption(page_subtitle)


def render_sidebar_brand():
    logo_b64 = _logo_base64()
    if logo_b64:
        st.markdown(
            f'<div style="text-align:center; margin-bottom:8px; padding:8px;">'
            f'<img src="data:image/png;base64,{logo_b64}" style="width:100%; max-width:160px; '
            f'filter: drop-shadow(0 0 14px rgba(34,211,238,0.3)); border-radius:12px;" /></div>',
            unsafe_allow_html=True,
        )
    st.markdown(
        f'<div style="text-align:center; margin-bottom:16px;">'
        f'<div style="font-family:\'Exo 2\',sans-serif; font-weight:900; color:#fff; font-size:1.1rem; '
        f'background:linear-gradient(135deg,#fff,#7dd3fc); -webkit-background-clip:text; '
        f'-webkit-text-fill-color:transparent;">{BRAND_NAME}</div>'
        f'<div style="color:#475569; font-size:0.72rem; margin-top:3px; letter-spacing:0.05em;">{BRAND_TAGLINE}</div>'
        f'<div style="color:#1e3a5f; font-size:0.65rem; margin-top:6px;">Powered by {TEAM_NAME}</div>'
        f'</div><hr style="border-color:rgba(34,211,238,0.1); margin:0 0 10px 0;">',
        unsafe_allow_html=True,
    )


def render_footer():
    logo_b64 = _logo_base64()
    logo_img = f'<img src="data:image/png;base64,{logo_b64}" />' if logo_b64 else ""
    st.markdown(f"""
    <div class="rg-footer">
        <div>{BRAND_NAME} &nbsp;•&nbsp; Smart Detection &nbsp;•&nbsp; Safe Drive</div>
        <div style="display:flex; align-items:center; gap:10px;">{logo_img}<span>{TEAM_NAME}</span></div>
    </div>
    """, unsafe_allow_html=True)


def render_hazard_panel(alert: dict):
    color = SEVERITY_COLORS.get(alert["severity"], "#ef4444")
    st.markdown(f"""
    <div class="rg-hazard-panel">
        <p class="rg-hazard-title">⚠ HAZARD DETECTED</p>
        <p class="rg-hazard-sub">{alert['damage_type']} Detected</p>
        <div style="margin-top:12px; display:flex; gap:20px; flex-wrap:wrap;">
            <div><span style="color:#9ca3af;">Confidence</span><br>
                 <b style="color:#fff;">{alert['confidence']*100:.0f}%</b></div>
            <div><span style="color:#9ca3af;">Severity</span><br>
                 <span class="rg-badge" style="background:{color};">{alert['severity'].upper()}</span></div>
            <div><span style="color:#9ca3af;">Est. Distance</span><br>
                 <b style="color:#fff;">{alert['estimated_distance_m']} m</b></div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_detail_panel(alerts: list, inference_ms: float = None):
    if not alerts:
        st.markdown('<div class="rg-safe-panel">✅ No road damage detected in this input.</div>',
                    unsafe_allow_html=True)
        return
    top = max(alerts, key=lambda a: a["confidence"])
    render_hazard_panel(top)
    rows = [
        ("Damage Type", top["damage_type"]),
        ("Confidence", f"{top['confidence']*100:.0f}%"),
        ("Severity", top["severity"]),
        ("Est. Distance", f"{top['estimated_distance_m']} m"),
        ("Detection Count", str(len(alerts))),
    ]
    if inference_ms is not None:
        rows.append(("Inference Time", f"{inference_ms:.1f} ms"))
    card_html = '<div class="rg-glass-card">'
    for label, value in rows:
        card_html += (
            f'<div style="display:flex; justify-content:space-between; '
            f'padding:7px 0; border-bottom:1px solid rgba(255,255,255,0.05);">'
            f'<span style="color:#64748b;">{label}</span>'
            f'<b style="color:#fff;">{value}</b></div>'
        )
    card_html += '</div>'
    st.markdown(card_html, unsafe_allow_html=True)


def render_stat_cards(stats: dict):
    cols = st.columns(len(stats))
    for col, (label, value) in zip(cols, stats.items()):
        col.markdown(f"""
        <div class="rg-stat-card">
            <div class="rg-stat-value">{value}</div>
            <div class="rg-stat-label">{label}</div>
        </div>
        """, unsafe_allow_html=True)


def play_voice_alert(message: str, enabled: bool = True):
    if not enabled:
        return
    safe_msg = message.replace('"', "'")
    components.html(f"""
        <script>
            const msg = new SpeechSynthesisUtterance("{safe_msg}");
            msg.rate = 1.0;
            window.speechSynthesis.cancel();
            window.speechSynthesis.speak(msg);
        </script>
    """, height=0)


def play_alert_tone():
    components.html("""
        <script>
            const ctx = new (window.AudioContext || window.webkitAudioContext)();
            const o = ctx.createOscillator();
            const g = ctx.createGain();
            o.type = "square"; o.frequency.value = 880;
            g.gain.value = 0.07;
            o.connect(g); g.connect(ctx.destination);
            o.start(); setTimeout(()=>o.stop(), 220);
        </script>
    """, height=0)


def play_success_tone():
    components.html("""
        <script>
            const ctx = new (window.AudioContext || window.webkitAudioContext)();
            [660, 880].forEach((freq, i) => {
                const o = ctx.createOscillator();
                const g = ctx.createGain();
                o.type = "sine"; o.frequency.value = freq;
                g.gain.value = 0.05;
                o.connect(g); g.connect(ctx.destination);
                const start = ctx.currentTime + i * 0.13;
                o.start(start); o.stop(start + 0.14);
            });
        </script>
    """, height=0)


def render_safe_result_card():
    st.markdown("""
    <div class="rg-safe-result">
        <div class="rg-icon">✅</div>
        <h2>ROAD STATUS</h2>
        <p style="font-size:1.15rem; font-weight:700;">Road is Safe</p>
        <p class="rg-sub">No potholes or road damage detected. Safe to drive.</p>
    </div>
    """, unsafe_allow_html=True)


def render_warning_result_card(num_hazards: int, highest_confidence: float):
    st.markdown(f"""
    <div class="rg-warning-result">
        <h2>⚠ WARNING</h2>
        <h3>Road Damage Detected — Drive Carefully!</h3>
        <div style="display:flex; gap:28px; flex-wrap:wrap; align-items:center;">
            <div><span style="color:#fecaca;">Detected Hazards</span><br>
                 <b style="color:#fff; font-size:1.35rem;">{num_hazards}</b></div>
            <div><span style="color:#fecaca;">Highest Confidence</span><br>
                 <b style="color:#fff; font-size:1.35rem;">{highest_confidence*100:.0f}%</b></div>
            <div><span class="rg-status-pill">DANGEROUS ROAD</span></div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_detection_summary_card(alerts: list, inference_ms: float):
    if alerts:
        hazard_types = sorted({a["damage_type"] for a in alerts})
        highest_conf = max(a["confidence"] for a in alerts)
        status, status_color = "Danger", "#ff3b30"
    else:
        hazard_types = []
        highest_conf = 0.0
        status, status_color = "Safe", "#22c55e"

    st.markdown("##### Detection Summary")
    cols = st.columns(5)
    items = [
        ("Total Hazards", str(len(alerts))),
        ("Hazard Types", ", ".join(hazard_types) if hazard_types else "—"),
        ("Highest Confidence", f"{highest_conf*100:.0f}%" if alerts else "—"),
        ("Processing Time", f"{inference_ms:.1f} ms"),
        ("Overall Status", status),
    ]
    for col, (label, value) in zip(cols, items):
        value_color = status_color if label == "Overall Status" else "#fff"
        col.markdown(f"""
        <div class="rg-stat-card">
            <div class="rg-stat-value" style="-webkit-text-fill-color:{value_color}; font-size:1.1rem;">{value}</div>
            <div class="rg-stat-label">{label}</div>
        </div>
        """, unsafe_allow_html=True)
