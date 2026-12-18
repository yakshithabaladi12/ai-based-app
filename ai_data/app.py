"""Interactive AI Energy Intelligence & Optimization Command Center.

Features Light & Dark Mode switching, Household / Campus / Industrial profiles,
Live Spatial 24-Hour Zone Pulse Map, Energy Flow Sankey, 3D Energy Terrain,
value-annotated Plotly charts, 2:00 AM auto-alerts, What-If simulator,
and Smart Bill OCR Analyzer.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.alerts import (
    create_simulated_2am_alert,
    detect_after_hours_alerts,
    dispatch_alert_notification,
    get_night_zones_for_sector,
    load_alert_log,
)
from src.bill_analyzer import (
    analyze_bill_and_predict_next,
    extract_text_from_image,
    extract_text_from_pdf,
    generate_demo_bill_image,
    parse_electricity_bill_text,
)
from src.config import ARTIFACTS_DIR, CO2_KG_PER_KWH, DATA_DIR, PEAK_HOURS, SECTOR_CONFIGS
from src.data_pipeline import (
    clean_meter_data,
    engineer_features,
    generate_sector_meter_data,
    save_sample_dataset,
)
from src.fault_predictor import build_maintenance_fault_alert, predict_equipment_faults
from src.models import forecast_future_hours, load_artifacts, train_and_evaluate_all
from src.optimizer import (
    SimulationParams,
    generate_action_recommendations,
    run_what_if_simulation,
)

st.set_page_config(
    page_title="AI Energy Intelligence & Optimization",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_theme_palette(dark_mode: bool) -> dict[str, str]:
    """Return synchronized CSS & Plotly palette for Light or Dark mode."""
    if dark_mode:
        return {
            "app_bg": "#060b16",
            "card_bg": "rgba(15, 23, 42, 0.88)",
            "card_solid": "#0f172a",
            "border": "#1e293b",
            "text": "#f1f5f9",
            "muted": "#94a3b8",
            "plotly_template": "plotly_dark",
            "paper_bg": "#0f172a",
            "plot_bg": "#0f172a",
            "grid": "#1e293b",
            "hero_grad": "linear-gradient(130deg, #020617 0%, #0c1f3d 48%, #0284c7 100%)",
            "tab_bg": "#0f172a",
            "tab_text": "#cbd5e1",
            "polar_bg": "#0b1222",
            "pill_bg": "#1e293b",
            "pill_text": "#7dd3fc",
            "conf_track": "#1e293b",
            "accent_glow": "0 8px 28px rgba(14, 165, 233, 0.16)",
        }
    return {
        "app_bg": "#eef4fb",
        "card_bg": "rgba(255, 255, 255, 0.92)",
        "card_solid": "#ffffff",
        "border": "#d6e2f0",
        "text": "#0f172a",
        "muted": "#475569",
        "plotly_template": "plotly_white",
        "paper_bg": "#ffffff",
        "plot_bg": "#ffffff",
        "grid": "#edf2f7",
        "hero_grad": "linear-gradient(130deg, #071936 0%, #0d3b66 52%, #0284c7 100%)",
        "tab_bg": "#ffffff",
        "tab_text": "#334155",
        "polar_bg": "#f8fafc",
        "pill_bg": "#e0f2fe",
        "pill_text": "#0369a1",
        "conf_track": "#e2e8f0",
        "accent_glow": "0 8px 24px rgba(15, 23, 42, 0.08)",
    }


def inject_theme_css(p: dict[str, str], dark_mode: bool) -> None:
    """Inject glassmorphism, animations, and Light/Dark CSS across the entire dashboard."""
    input_bg = "#1e293b" if dark_mode else "#ffffff"
    input_txt = "#f8fafc" if dark_mode else "#0f172a"
    radial_bg = (
        "radial-gradient(circle at 12% 10%, rgba(14,165,233,0.12), transparent 38%), "
        "radial-gradient(circle at 88% 18%, rgba(16,185,129,0.10), transparent 35%)"
    )
    st.markdown(
        f"""
        <style>
        @keyframes pulseGlow {{
            0%, 100% {{ box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.45); }}
            50% {{ box-shadow: 0 0 18px 4px rgba(239, 68, 68, 0.28); }}
        }}
        @keyframes floatDot {{
            0%, 100% {{ opacity: 1; transform: scale(1); }}
            50% {{ opacity: 0.55; transform: scale(1.18); }}
        }}
        .stApp {{
            background-color: {p['app_bg']};
            background-image: {radial_bg};
            color: {p['text']};
        }}
        .stApp p, .stApp li, .stApp span, .stApp label, .stApp strong, .stApp b,
        .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
            color: {p['text']};
        }}
        .stCaption, small {{ color: {p['muted']} !important; }}

        /* Top Streamlit Header Toolbar */
        header[data-testid="stHeader"] {{
            background: transparent !important;
        }}

        /* Dark/Light Fix for ALL Streamlit Alert Boxes (st.warning, st.error, st.success, st.info) */
        div[data-testid="stAlert"], div[role="alert"] {{
            background-color: {"#132238" if dark_mode else "#ffffff"} !important;
            border: 1px solid {"#334155" if dark_mode else "#cbd5e1"} !important;
            border-radius: 12px !important;
            box-shadow: {p['accent_glow']} !important;
        }}
        div[data-testid="stAlert"] *, div[role="alert"] * {{
            color: {p['text']} !important;
        }}
        div[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]),
        div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {{
            background-color: {"rgba(245, 158, 11, 0.16)" if dark_mode else "#fffbeb"} !important;
            border-left: 5px solid #f59e0b !important;
        }}
        div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]),
        div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {{
            background-color: {"rgba(239, 68, 68, 0.18)" if dark_mode else "#fef2f2"} !important;
            border-left: 5px solid #ef4444 !important;
        }}
        div[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]),
        div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {{
            background-color: {"rgba(16, 185, 129, 0.16)" if dark_mode else "#ecfdf5"} !important;
            border-left: 5px solid #10b981 !important;
        }}
        div[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]),
        div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {{
            background-color: {"rgba(2, 132, 199, 0.16)" if dark_mode else "#eff6ff"} !important;
            border-left: 5px solid #0284c7 !important;
        }}
        /* Custom Banner Alerts (guaranteed crisp contrast in both modes) */
        .banner-alert {{
            border-radius: 13px;
            padding: 0.9rem 1.15rem;
            margin-bottom: 0.9rem;
            font-size: 0.92rem;
            line-height: 1.45;
            box-shadow: {p['accent_glow']};
        }}
        .banner-alert.warn {{
            background: {"rgba(245, 158, 11, 0.16)" if dark_mode else "#fffbeb"};
            border: 1px solid {"rgba(245, 158, 11, 0.48)" if dark_mode else "#fcd34d"};
            border-left: 5px solid #f59e0b;
            color: {p['text']} !important;
        }}
        .banner-alert.err {{
            background: {"rgba(239, 68, 68, 0.18)" if dark_mode else "#fef2f2"};
            border: 1px solid {"rgba(239, 68, 68, 0.50)" if dark_mode else "#fca5a5"};
            border-left: 5px solid #ef4444;
            color: {p['text']} !important;
        }}
        .banner-alert.ok {{
            background: {"rgba(16, 185, 129, 0.16)" if dark_mode else "#ecfdf5"};
            border: 1px solid {"rgba(16, 185, 129, 0.45)" if dark_mode else "#6ee7b7"};
            border-left: 5px solid #10b981;
            color: {p['text']} !important;
        }}
        .banner-alert * {{ color: {p['text']} !important; }}

        /* Expanders & Secondary Buttons in Main Area */
        details, div[data-testid="stExpander"] {{
            background-color: {p['card_solid']} !important;
            border: 1px solid {p['border']} !important;
            border-radius: 12px !important;
        }}
        details summary, details summary * {{ color: {p['text']} !important; }}
        .stMain button[kind="secondary"] {{
            background-color: {p['card_solid']} !important;
            color: {p['text']} !important;
            border: 1px solid {p['border']} !important;
        }}
        .stMain button[kind="secondary"]:hover {{
            border-color: #0284c7 !important;
        }}
        section[data-testid="stFileUploaderDropzone"] {{
            background-color: {p['card_solid']} !important;
            border: 1px dashed {p['border']} !important;
            color: {p['text']} !important;
        }}
        section[data-testid="stFileUploaderDropzone"] * {{ color: {p['text']} !important; }}
        .styled-table-wrap {{
            max-height: 340px;
            overflow-y: auto;
            border: 1px solid {p['border']};
            border-radius: 12px;
            background: {p['card_solid']};
            box-shadow: {p['accent_glow']};
            margin-bottom: 0.75rem;
        }}
        .styled-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.85rem;
            color: {p['text']};
        }}
        .styled-table th {{
            position: sticky;
            top: 0;
            background: {"#1e293b" if dark_mode else "#f1f5f9"};
            color: {p['text']};
            text-align: left;
            padding: 0.58rem 0.75rem;
            font-weight: 700;
            border-bottom: 1px solid {p['border']};
        }}
        .styled-table td {{
            padding: 0.52rem 0.75rem;
            border-bottom: 1px solid {p['border']};
            color: {p['text']};
        }}
        .styled-table tr:hover td {{
            background: {"rgba(56, 189, 248, 0.08)" if dark_mode else "rgba(2, 132, 199, 0.05)"};
        }}

        /* Command Sidebar */
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #060f21 0%, #0b1c38 55%, #102a52 100%);
            border-right: 1px solid #1e3a5f;
        }}
        section[data-testid="stSidebar"] * {{ color: #e2e8f0; }}
        section[data-testid="stSidebar"] input,
        section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] * {{
            color: #0f172a !important;
        }}
        section[data-testid="stSidebar"] .stMultiSelect span[data-baseweb="tag"] {{
            background-color: #0284c7 !important;
            color: #ffffff !important;
        }}
        section[data-testid="stSidebar"] .stMultiSelect span[data-baseweb="tag"] * {{
            color: #ffffff !important;
        }}
        section[data-testid="stSidebar"] button[kind="secondary"],
        section[data-testid="stSidebar"] [data-testid="stDownloadButton"] button {{
            background: rgba(14, 165, 233, 0.22) !important;
            border: 1px solid rgba(56, 189, 248, 0.45) !important;
            color: #f8fafc !important;
        }}

        div[data-baseweb="input"] input,
        div[data-baseweb="textarea"] textarea,
        div[data-baseweb="select"] > div {{
            background-color: {input_bg} !important;
            color: {input_txt} !important;
            border-color: {p['border']} !important;
        }}

        /* Pill Navigation Tabs */
        button[data-baseweb="tab"] {{
            background: {p['tab_bg']} !important;
            border: 1px solid {p['border']} !important;
            border-radius: 12px !important;
            padding: 0.52rem 0.95rem !important;
            margin-right: 0.45rem !important;
            font-weight: 700 !important;
            color: {p['tab_text']} !important;
            transition: transform 0.15s ease, box-shadow 0.2s ease;
        }}
        button[data-baseweb="tab"]:hover {{
            transform: translateY(-1px);
            border-color: #0284c7 !important;
        }}
        button[data-baseweb="tab"] p {{ color: {p['tab_text']} !important; }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            background: linear-gradient(135deg, #0284c7 0%, #2563eb 100%) !important;
            color: #ffffff !important;
            border-color: transparent !important;
            box-shadow: 0 6px 16px rgba(2, 132, 199, 0.36);
        }}
        button[data-baseweb="tab"][aria-selected="true"] p {{ color: #ffffff !important; }}
        div[data-baseweb="tab-highlight"] {{ display: none !important; }}

        /* Hero Command Banner */
        .hero-banner {{
            background: {p['hero_grad']};
            color: #ffffff !important;
            padding: 1.4rem 1.8rem;
            border-radius: 18px;
            margin-bottom: 0.95rem;
            box-shadow: 0 14px 32px rgba(2, 132, 199, 0.22);
            border: 1px solid rgba(255, 255, 255, 0.16);
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1.2rem;
        }}
        .hero-banner * {{ color: #ffffff !important; }}
        .hero-banner h1 {{ margin: 0; font-size: 1.72rem; font-weight: 800; letter-spacing: -0.02em; }}
        .hero-banner p {{ margin: 0.35rem 0 0 0; opacity: 0.92; font-size: 0.94rem; }}
        .badge-row {{ display: flex; flex-wrap: wrap; gap: 0.45rem; margin-bottom: 0.5rem; }}
        .mode-badge {{
            display: inline-block;
            background: rgba(255, 255, 255, 0.15);
            border: 1px solid rgba(255, 255, 255, 0.30);
            padding: 0.22rem 0.75rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 700;
        }}
        .live-dot {{
            display: inline-flex;
            align-items: center;
            gap: 0.38rem;
            background: rgba(16, 185, 129, 0.24);
            border: 1px solid rgba(52, 211, 153, 0.65);
            padding: 0.22rem 0.75rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 700;
        }}
        .pulse-circle {{
            width: 8px; height: 8px; border-radius: 50%;
            background: #34d399;
            animation: floatDot 1.6s infinite ease-in-out;
        }}

        /* Glass KPI Cards */
        .kpi-card {{
            background: {p['card_bg']};
            backdrop-filter: blur(10px);
            border: 1px solid {p['border']};
            border-top: 4px solid #0284c7;
            border-radius: 15px;
            padding: 1rem 1.15rem;
            box-shadow: {p['accent_glow']};
            height: 100%;
        }}
        .kpi-card.green {{ border-top-color: #10b981; }}
        .kpi-card.red {{ border-top-color: #ef4444; }}
        .kpi-card.amber {{ border-top-color: #f59e0b; }}
        .kpi-label {{ font-size: 0.75rem; color: {p['muted']} !important; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; }}
        .kpi-value {{ font-size: 1.58rem; color: {p['text']} !important; font-weight: 800; margin: 0.25rem 0; line-height: 1.15; }}
        .kpi-sub {{ font-size: 0.8rem; color: {p['muted']} !important; }}

        /* Spatial Live Floor Zone Cards */
        .zone-tile {{
            background: {p['card_bg']};
            border: 1px solid {p['border']};
            border-radius: 14px;
            padding: 0.9rem 1rem;
            box-shadow: {p['accent_glow']};
            transition: transform 0.2s ease;
            height: 100%;
        }}
        .zone-tile:hover {{ transform: translateY(-2px); }}
        .zone-tile.alert {{
            border: 2px solid #ef4444;
            animation: pulseGlow 2.1s infinite;
        }}
        .zone-tile.warn {{ border: 2px solid #f59e0b; }}
        .zone-tile.ok {{ border: 2px solid #10b981; }}
        .zone-status-pill {{
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 800;
            padding: 0.14rem 0.55rem;
            border-radius: 999px;
            margin-bottom: 0.45rem;
        }}
        .zone-status-pill.ok {{ background: rgba(16, 185, 129, 0.18); color: #10b981 !important; }}
        .zone-status-pill.warn {{ background: rgba(245, 158, 11, 0.18); color: #f59e0b !important; }}
        .zone-status-pill.alert {{ background: rgba(239, 68, 68, 0.20); color: #ef4444 !important; }}

        /* AI Action Cards */
        .ai-card {{
            background: {p['card_bg']};
            border: 1px solid {p['border']};
            border-left: 5px solid #0284c7;
            border-radius: 13px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.8rem;
            box-shadow: {p['accent_glow']};
        }}
        .ai-card.high {{ border-left-color: #ef4444; }}
        .ai-card.medium {{ border-left-color: #f59e0b; }}
        .ai-pill {{
            display: inline-block;
            background: {p['pill_bg']};
            color: {p['pill_text']} !important;
            padding: 0.16rem 0.6rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            margin-right: 0.35rem;
        }}
        .ai-pill.high {{ background: rgba(239, 68, 68, 0.16); color: #ef4444 !important; }}
        .ai-pill.conf {{ background: rgba(16, 185, 129, 0.16); color: #10b981 !important; }}
        .conf-track {{
            background: {p['conf_track']};
            border-radius: 999px;
            height: 7px;
            width: 100%;
            margin-top: 0.55rem;
            overflow: hidden;
        }}
        .conf-fill {{
            background: linear-gradient(90deg, #0284c7 0%, #10b981 100%);
            height: 100%;
            border-radius: 999px;
        }}

        /* Pipeline cards */
        .pipe-card {{
            background: {p['card_bg']};
            border: 1px solid {p['border']};
            border-radius: 14px;
            padding: 0.95rem;
            text-align: center;
            box-shadow: {p['accent_glow']};
            height: 100%;
        }}
        .pipe-num {{
            display: inline-block;
            width: 32px; height: 32px; line-height: 32px;
            border-radius: 50%;
            background: linear-gradient(135deg, #0284c7, #10b981);
            color: #ffffff !important;
            font-weight: 800; font-size: 0.85rem;
            margin-bottom: 0.45rem;
        }}
        .sdg-pill {{
            display: inline-block;
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.25);
            color: #f1f5f9 !important;
            padding: 0.22rem 0.6rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            margin: 0.15rem 0.25rem 0.15rem 0;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi(col, label: str, value: str, sub: str = "", tone: str = "blue") -> None:
    tone_cls = "" if tone == "blue" else f" {tone}"
    col.markdown(
        f"""
        <div class="kpi-card{tone_cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_table(df: pd.DataFrame, pal: dict[str, str]) -> None:
    """Render a clean, theme-aware HTML table with crisp text in both Light & Dark mode."""
    if df is None or df.empty:
        return
    html_tbl = df.to_html(index=False, classes="styled-table", border=0, escape=True)
    st.markdown(f'<div class="styled-table-wrap">{html_tbl}</div>', unsafe_allow_html=True)


def _style_fig(fig: go.Figure, p: dict[str, str], height: int = 390, show_legend: bool = True) -> go.Figure:
    """Apply unified Light/Dark Plotly styling with explicit axis, tick, hover & colorbar contrast."""
    first_type = getattr(fig.data[0], "type", "") if len(fig.data) > 0 else ""
    fig.update_layout(
        template=p["plotly_template"],
        paper_bgcolor=p["paper_bg"],
        plot_bgcolor=p["plot_bg"],
        height=height,
        showlegend=show_legend,
        hovermode="x unified" if first_type in ("scatter", "bar") else "closest",
        hoverlabel=dict(bgcolor=p["card_solid"], bordercolor=p["border"], font=dict(color=p["text"], size=12)),
        margin=dict(l=32, r=28, t=58, b=56),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color=p["text"]),
        ),
        font=dict(family="Segoe UI, sans-serif", size=12, color=p["text"]),
        title=dict(font=dict(size=14, color=p["text"]), x=0.02),
        coloraxis_colorbar=dict(
            tickfont=dict(color=p["text"], size=10),
            title=dict(font=dict(color=p["text"], size=11)),
        ),
    )
    if first_type not in ("surface", "sankey"):
        fig.update_xaxes(
            showgrid=True,
            gridcolor=p["grid"],
            zeroline=False,
            tickfont=dict(color=p["text"], size=11),
            title_font=dict(color=p["text"], size=12),
        )
        fig.update_yaxes(
            showgrid=True,
            gridcolor=p["grid"],
            zeroline=False,
            tickfont=dict(color=p["text"], size=11),
            title_font=dict(color=p["text"], size=12),
        )
    return fig


def _annotate_line_key_points(fig: go.Figure, x_series: pd.Series, y_series: pd.Series, fmt: str = ".1f", color: str = "#0284c7") -> None:
    """Add value callouts at peak, trough, and evenly spaced sample points on line charts."""
    if len(y_series) == 0:
        return
    n = len(y_series)
    step = max(1, n // 8)
    pos_idxs = sorted(set(list(range(0, n, step)) + [int(y_series.to_numpy().argmax()), int(y_series.to_numpy().argmin()), n - 1]))
    fig.add_trace(
        go.Scatter(
            x=x_series.iloc[pos_idxs],
            y=y_series.iloc[pos_idxs],
            mode="markers+text",
            text=[f"{float(v):{fmt}}" for v in y_series.iloc[pos_idxs]],
            textposition="top center",
            textfont=dict(size=10, color=color),
            marker=dict(size=7, color=color),
            name="Key Values",
            showlegend=False,
        )
    )


@st.cache_resource(show_spinner="Loading AI forecasting models for selected mode...")
def get_sector_bundle(sector: str) -> tuple[dict, pd.DataFrame, dict]:
    slug = sector.lower().strip()
    csv_path = DATA_DIR / f"{slug}_energy_hourly.csv"
    art_dir = ARTIFACTS_DIR / slug

    if not csv_path.exists():
        raw_df = generate_sector_meter_data(sector=sector, days=120)
        save_sample_dataset(raw_df, sector=sector)
    else:
        raw_df = pd.read_csv(csv_path, parse_dates=["timestamp"])

    clean_df, clean_report = clean_meter_data(raw_df)
    feat_df = engineer_features(clean_df)

    if not (art_dir / "metrics.json").exists():
        train_and_evaluate_all(feat_df, artifacts_dir=art_dir)

    artifacts = load_artifacts(artifacts_dir=art_dir)
    return artifacts, feat_df, clean_report


def main() -> None:
    # ---------------- SIDEBAR ----------------
    with st.sidebar:
        st.header("🎨 Theme & Sector")
        theme_choice = st.radio(
            "Appearance Mode",
            options=["☀️ Light Mode", "🌙 Dark Mode"],
            index=1,
            horizontal=True,
        )
        dark_mode = theme_choice.startswith("🌙")
        pal = get_theme_palette(dark_mode)
        inject_theme_css(pal, dark_mode)

        sector = st.radio(
            "Select Sector Profile",
            options=["Household", "Campus", "Industrial"],
            index=1,
            format_func=lambda s: f"{SECTOR_CONFIGS[s]['icon']} {s}",
        )
        sector_cfg = SECTOR_CONFIGS[sector]
        artifacts, feat_df, clean_report = get_sector_bundle(sector)

        val_fmt = ".2f" if sector == "Household" else ".1f"
        int_fmt = ".1f" if sector == "Household" else ".0f"

        st.divider()
        st.header("⚙️ Control Panel")
        zones = sorted(feat_df["building"].unique().tolist())
        zone_label = (
            "Home Rooms & Appliances"
            if sector == "Household"
            else ("Factory Lines & Utilities" if sector == "Industrial" else "Campus Buildings")
        )
        selected_zones = st.multiselect(zone_label, options=zones, default=zones)
        if not selected_zones:
            selected_zones = zones

        model_choice = st.selectbox(
            "Forecasting Model",
            options=["XGBoost", "LSTM (Keras)", "Baseline (Seasonal Lag)"],
            index=0,
        )

        horizon_label = st.radio(
            "Forecast Horizon",
            options=["Next 24 Hours", "Next 7 Days", "Next 30 Days (Monthly Bill)"],
            index=1,
        )
        horizon_hours = {"Next 24 Hours": 24, "Next 7 Days": 168, "Next 30 Days (Monthly Bill)": 720}[horizon_label]

        base_tariff = st.number_input(
            "Base Tariff (₹ / kWh)",
            min_value=2.5,
            max_value=25.0,
            value=float(sector_cfg["default_tariff_inr"]),
            step=0.25,
            key=f"tariff_{sector}",
        )

        st.divider()
        st.subheader("📤 Optional: Upload Meter CSV")
        uploaded_csv = st.file_uploader("Upload CSV (`timestamp, building, kwh`)", type=["csv"])
        if uploaded_csv is not None:
            try:
                user_raw = pd.read_csv(uploaded_csv)
                user_clean, user_report = clean_meter_data(user_raw)
                feat_df = engineer_features(user_clean)
                clean_report = user_report
                st.success(f"Loaded {user_report['cleaned_rows']} cleaned rows.")
                if st.button("Retrain Models on Uploaded CSV"):
                    with st.spinner("Retraining Baseline, XGBoost & LSTM..."):
                        train_and_evaluate_all(feat_df, artifacts_dir=ARTIFACTS_DIR / sector.lower())
                        st.cache_resource.clear()
                        st.rerun()
            except Exception as exc:
                st.error(f"Could not parse CSV: {exc}")

        st.divider()
        st.caption("Sustainability Alignment")
        st.markdown(
            '<span class="sdg-pill">SDG 7: Clean Energy</span>'
            '<span class="sdg-pill">SDG 11: Sustainable Cities</span>'
            '<span class="sdg-pill">SDG 13: Climate Action</span>',
            unsafe_allow_html=True,
        )

    # ---------------- DATA & FORECAST ----------------
    hist_filtered = feat_df[feat_df["building"].isin(selected_zones)].copy()
    forecast_df = forecast_future_hours(
        hist_filtered,
        xgb_model=artifacts["xgb_model"],
        horizon_hours=horizon_hours,
        model_choice=model_choice,
        lstm_model=artifacts["lstm_model"],
        scalers=artifacts["scalers"],
    )

    test_preds = artifacts["test_predictions"]
    test_filtered = test_preds[test_preds["building"].isin(selected_zones)].copy()
    anomalies_df = test_filtered[test_filtered["is_anomaly"]].sort_values("excess_kwh", ascending=False)
    night_alerts_df = detect_after_hours_alerts(test_filtered, base_tariff_inr=base_tariff, sector=sector)
    fault_report = predict_equipment_faults(hist_filtered, test_filtered, sector=sector, base_tariff_inr=base_tariff)
    fault_assets_df = fault_report["assets_df"]
    fault_trend_df = fault_report["trend_df"]
    fault_sum = fault_report["summary"]

    m_key = "LSTM (Keras)" if "LSTM" in model_choice else model_choice
    model_rmse = float(artifacts["metrics"]["models"].get(m_key, artifacts["metrics"]["models"]["XGBoost"])["RMSE"])
    model_r2 = float(artifacts["metrics"]["models"].get(m_key, artifacts["metrics"]["models"]["XGBoost"])["R2"])

    # ---------------- HERO BANNER WITH ANIMATED SVG GRAPHIC ----------------
    hero_svg = """
    <svg width="132" height="80" viewBox="0 0 132 80" fill="none" xmlns="http://www.w3.org/2000/svg" style="flex-shrink:0;">
      <rect x="2" y="2" width="128" height="76" rx="16" fill="rgba(255,255,255,0.08)" stroke="rgba(255,255,255,0.25)"/>
      <circle cx="28" cy="40" r="18" stroke="#38bdf8" stroke-width="2" stroke-dasharray="4 3"/>
      <path d="M29 27L21 41H28L26 53L36 38H29L29 27Z" fill="#fbbf24"/>
      <polyline points="54,54 68,46 80,26 94,38 108,18 122,26" stroke="#38bdf8" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
      <polyline points="54,60 70,55 84,42 98,48 112,32 122,34" stroke="#34d399" stroke-width="2.2" stroke-dasharray="4 3" stroke-linecap="round" fill="none"/>
      <circle cx="108" cy="18" r="3.5" fill="#34d399"/>
    </svg>
    """
    st.markdown(
        f"""
        <div class="hero-banner">
            <div>
                <div class="badge-row">
                    <span class="mode-badge">{sector_cfg['icon']} ACTIVE MODE: {sector.upper()}</span>
                    <span class="live-dot"><span class="pulse-circle"></span> AI ONLINE • {model_choice} (R² {model_r2:.3f})</span>
                    <span class="mode-badge">{'🌙 DARK UI' if dark_mode else '☀️ LIGHT UI'}</span>
                    <span class="mode-badge">Zones: {len(selected_zones)}/{len(zones)}</span>
                </div>
                <h1>⚡ AI-Based Energy Consumption Forecasting & Optimization</h1>
                <p>{sector_cfg['subtitle']}</p>
            </div>
            {hero_svg}
        </div>
        """,
        unsafe_allow_html=True,
    )

    live_alert = st.session_state.get("live_night_alert")
    if live_alert is not None and live_alert.get("sector") == sector:
        st.markdown(
            f'<div class="banner-alert err">🔔 <b>LIVE ALERT SENT:</b> {live_alert["alert_message"]}</div>',
            unsafe_allow_html=True,
        )
    elif not night_alerts_df.empty:
        latest_night = night_alerts_df.iloc[0]
        st.markdown(
            f'<div class="banner-alert warn">🌙 <b>After-Hours Alert Detected ({len(night_alerts_df)} night event(s)):</b> '
            f'{latest_night["alert_message"]} — Open <b>Heatmaps, Fault Prediction & 2:00 AM Alerts</b> to dispatch or resolve.</div>',
            unsafe_allow_html=True,
        )

    if not fault_assets_df.empty and fault_sum.get("critical_count", 0) > 0:
        top_fault = fault_assets_df.iloc[0]
        st.markdown(
            f'<div class="banner-alert err">🔧 <b>Early Predictive Fault Alert ({fault_sum["critical_count"]} asset(s) at risk):</b> '
            f'<b>{top_fault["asset"]}</b> ({top_fault["zone"]}) shows <b>{top_fault["failure_risk_pct"]:.1f}% failure risk</b> '
            f'(est. <b>~{top_fault["est_days_to_fault"]} days</b> before breakdown) — {top_fault["primary_signal"]}.</div>',
            unsafe_allow_html=True,
        )

    default_sim = run_what_if_simulation(
        forecast_df,
        SimulationParams(
            ac_setpoint_c=24.0,
            idle_shutdown_pct=55.0,
            peak_shift_pct=25.0,
            lighting_dim_pct=30.0,
            base_tariff_inr=base_tariff,
            sector=sector,
        ),
    )
    def_sum = default_sim["summary"]
    def_df = default_sim["df"]

    total_forecast_kwh = float(forecast_df["predicted_kwh"].sum())
    scale_to_month = 720.0 / horizon_hours
    est_monthly_bill = total_forecast_kwh * scale_to_month * base_tariff * 1.06
    est_monthly_co2 = total_forecast_kwh * scale_to_month * CO2_KG_PER_KWH
    peak_share = float(forecast_df[forecast_df["is_peak_hour"]]["predicted_kwh"].sum()) / max(total_forecast_kwh, 1e-6) * 100.0

    # ---------------- TABS ----------------
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "📈 Command Center & Energy Flow",
            "🔥 Heatmaps, Fault Prediction & 2:00 AM Alerts",
            "🎛️ What-If Simulator & AI Actions",
            "🧾 Smart Bill Analyzer (Upload & Camera)",
            "🧠 Model Comparison & Architecture",
        ]
    )

    # -------- TAB 1: COMMAND CENTER, LIVE FLOOR MAP, SANKEY & USED/SAVED/WASTED --------
    with tab1:
        k1, k2, k3, k4 = st.columns(4)
        _render_kpi(k1, f"Forecast ({horizon_label})", f"{total_forecast_kwh:,.1f} kWh", f"Peak share: {peak_share:.1f}%", "blue")
        _render_kpi(k2, "Projected Monthly Bill", f"₹{est_monthly_bill:,.0f}", f"Base tariff ₹{base_tariff:.2f}/kWh", "amber")
        _render_kpi(k3, "Est. Savings Potential", f"{def_sum['estimated_saved_kwh']:,.1f} kWh", f"Saves ₹{def_sum['estimated_saved_inr']:,.0f} (-{def_sum['pct_reduction']:.1f}%)", "green")
        _render_kpi(k4, "Avoidable Waste", f"{def_sum['wasted_kwh']:,.1f} kWh", f"≈ ₹{def_sum['wasted_cost_inr']:,.0f} • {est_monthly_co2:,.0f} kg CO₂/mo", "red")

        st.markdown("")
        if sector == "Household":
            st.markdown(
                f'<div class="banner-alert ok">🏡 <b>Simple Home Summary ({horizon_label}):</b> Out of <b>{def_sum["baseline_kwh"]:,.1f} kWh</b> expected, '
                f'<b>{def_sum["useful_kwh"]:,.1f} kWh</b> is <b>Used usefully</b> (₹{def_sum["useful_cost_inr"]:,.0f}), '
                f'<b>{def_sum["estimated_saved_kwh"]:,.1f} kWh</b> can be <b>Saved</b> (₹{def_sum["estimated_saved_inr"]:,.0f}), and '
                f'<b>{def_sum["wasted_kwh"]:,.1f} kWh</b> is <b>Wasted</b> by standby/overcooling (₹{def_sum["wasted_cost_inr"]:,.0f}).</div>',
                unsafe_allow_html=True,
            )

        # ---- UNIQUE FEATURE 1: LIVE 24-HOUR SPATIAL ZONE PULSE SIMULATOR ----
        st.subheader(f"🛰️ Live 24-Hour {sector} Floor Monitor (Scrub Hour to Inspect Night vs. Peak Load)")
        scrub_hr = st.slider(
            "Select Hour of Day to Inspect Live Zone Status (Try 02:00 AM vs. 14:00 PM!)",
            min_value=0,
            max_value=23,
            value=2,
            format="%02d:00",
            key=f"scrub_{sector}",
        )
        hr_label = "12:00 AM" if scrub_hr == 0 else (f"{scrub_hr:02d}:00 AM" if scrub_hr < 12 else ("12:00 PM" if scrub_hr == 12 else f"{scrub_hr-12:02d}:00 PM"))
        recent_14 = hist_filtered[hist_filtered["timestamp"] >= hist_filtered["timestamp"].max() - pd.Timedelta(days=14)].copy()
        recent_14["hour"] = pd.to_datetime(recent_14["timestamp"]).dt.hour
        hr_snapshot = recent_14[recent_14["hour"] == scrub_hr].groupby("building", as_index=False).agg(
            avg_kwh=("kwh", "mean"),
            max_kwh=("kwh", "max"),
            occ=("occupancy_ratio", "mean"),
        )
        # Check if any anomaly occurred at this hour
        anom_at_hr = set(
            anomalies_df[pd.to_datetime(anomalies_df["timestamp"]).dt.hour == scrub_hr]["building"].unique()
        ) if not anomalies_df.empty else set()

        zone_cols = st.columns(len(hr_snapshot)) if not hr_snapshot.empty else []
        for col, row in zip(zone_cols, hr_snapshot.itertuples(index=False)):
            is_night = scrub_hr in (22, 23, 0, 1, 2, 3, 4, 5)
            has_anom = row.building in anom_at_hr
            if has_anom or (is_night and row.occ <= 0.2 and row.avg_kwh > (0.7 if sector == "Household" else 38.0)):
                tone_cls, badge_txt = "alert", f"🚨 ALERT ON @ {hr_label}"
            elif scrub_hr in PEAK_HOURS and row.occ >= 0.65:
                tone_cls, badge_txt = "warn", f"⚡ PEAK LOAD @ {hr_label}"
            else:
                tone_cls, badge_txt = "ok", f"✅ OPTIMAL @ {hr_label}"

            col.markdown(
                f"""
                <div class="zone-tile {tone_cls}">
                    <span class="zone-status-pill {tone_cls}">{badge_txt}</span>
                    <div style="font-weight:700; font-size:0.92rem; margin-bottom:0.3rem;">{row.building}</div>
                    <div style="font-size:1.3rem; font-weight:800;">{row.avg_kwh:{val_fmt}} kWh</div>
                    <div style="font-size:0.78rem; opacity:0.82;">Peak seen: {row.max_kwh:{val_fmt}} kWh • ₹{row.avg_kwh * base_tariff:,.1f}/hr</div>
                    <div style="font-size:0.76rem; opacity:0.76; margin-top:0.2rem;">Activity: {row.occ*100:.0f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("")
        # ---- UNIQUE FEATURE 2: INTERACTIVE ENERGY FLOW SANKEY DIAGRAM ----
        st.subheader(f"🌊 Interactive Energy Flow Sankey: Grid → {zone_label} → Used / Saved / Wasted")
        zone_usw = def_df.groupby("building", as_index=False)[["predicted_kwh", "useful_kwh", "saved_kwh", "wasted_kwh"]].sum()
        z_names = zone_usw["building"].tolist()
        nodes = ["⚡ Total Supply"] + z_names + ["🔵 Used (Useful)", "🟢 Saved (Smart Plan)", "🔴 Wasted (Idle/Loss)"]
        idx_map = {n: i for i, n in enumerate(nodes)}

        sources, targets, values, link_colors = [], [], [], []
        for r in zone_usw.itertuples(index=False):
            # Supply -> Zone
            sources.append(idx_map["⚡ Total Supply"])
            targets.append(idx_map[r.building])
            values.append(round(float(r.predicted_kwh), 2))
            link_colors.append("rgba(56, 189, 248, 0.35)")
            # Zone -> Used / Saved / Wasted
            for col_val, tgt, clr in [
                (r.useful_kwh, "🔵 Used (Useful)", "rgba(2, 132, 199, 0.45)"),
                (r.saved_kwh, "🟢 Saved (Smart Plan)", "rgba(16, 185, 129, 0.55)"),
                (r.wasted_kwh, "🔴 Wasted (Idle/Loss)", "rgba(239, 68, 68, 0.55)"),
            ]:
                if col_val > 0.01:
                    sources.append(idx_map[r.building])
                    targets.append(idx_map[tgt])
                    values.append(round(float(col_val), 2))
                    link_colors.append(clr)

        node_colors = (
            ["#38bdf8"]
            + ["#6366f1"] * len(z_names)
            + ["#0284c7", "#10b981", "#ef4444"]
        )
        # Include exact kWh in node labels so every node displays its value directly
        node_totals = {n: 0.0 for n in nodes}
        node_totals["⚡ Total Supply"] = float(zone_usw["predicted_kwh"].sum())
        for r in zone_usw.itertuples(index=False):
            node_totals[r.building] = float(r.predicted_kwh)
        node_totals["🔵 Used (Useful)"] = float(zone_usw["useful_kwh"].sum())
        node_totals["🟢 Saved (Smart Plan)"] = float(zone_usw["saved_kwh"].sum())
        node_totals["🔴 Wasted (Idle/Loss)"] = float(zone_usw["wasted_kwh"].sum())

        sankey_labels = [f"{n} ({node_totals[n]:,.1f} kWh)" for n in nodes]
        fig_sankey = go.Figure(
            go.Sankey(
                node=dict(
                    pad=18,
                    thickness=20,
                    line=dict(color=pal["border"], width=0.8),
                    label=sankey_labels,
                    color=node_colors,
                ),
                link=dict(source=sources, target=targets, value=values, color=link_colors),
            )
        )
        fig_sankey.update_layout(title=f"Live Energy Distribution Flow ({horizon_label})")
        st.plotly_chart(_style_fig(fig_sankey, pal, 380, show_legend=False), use_container_width=True, theme=None)

        # ---- USED / SAVED / WASTED TIMELINE + SUNBURST + EFFICIENCY GAUGE ----
        usw_filter = st.multiselect(
            "Filter Energy Categories (click to toggle)",
            options=["Used (Useful)", "Saved (Smart Plan)", "Wasted (Idle/Loss)"],
            default=["Used (Useful)", "Saved (Smart Plan)", "Wasted (Idle/Loss)"],
            key=f"usw_filt_{sector}",
        )
        if not usw_filter:
            usw_filter = ["Used (Useful)", "Saved (Smart Plan)", "Wasted (Idle/Loss)"]

        hh_c1, hh_c2, hh_c3 = st.columns([1.4, 1.05, 0.95])
        with hh_c1:
            daily_usw = def_df.copy()
            daily_usw["period"] = pd.to_datetime(daily_usw["timestamp"]).dt.strftime(
                "%b %d %H:%M" if horizon_hours <= 24 else "%b %d"
            )
            daily_grp = daily_usw.groupby("period", sort=False, as_index=False)[
                ["useful_kwh", "saved_kwh", "wasted_kwh"]
            ].sum()
            melted = daily_grp.melt(
                id_vars="period",
                value_vars=["useful_kwh", "saved_kwh", "wasted_kwh"],
                var_name="Status",
                value_name="kWh",
            )
            melted["Status"] = melted["Status"].map(
                {"useful_kwh": "Used (Useful)", "saved_kwh": "Saved (Smart Plan)", "wasted_kwh": "Wasted (Idle/Loss)"}
            )
            melted = melted[melted["Status"].isin(usw_filter)]
            fig_usw = px.bar(
                melted,
                x="period",
                y="kWh",
                color="Status",
                barmode="stack",
                text_auto=int_fmt,
                title="Used vs. Saved vs. Wasted (Exact kWh Allotted)",
                color_discrete_map={
                    "Used (Useful)": "#0284c7",
                    "Saved (Smart Plan)": "#10b981",
                    "Wasted (Idle/Loss)": "#ef4444",
                },
            )
            fig_usw.update_traces(textposition="inside", insidetextanchor="middle", textfont=dict(size=10, color="#ffffff"))
            fig_usw.update_xaxes(rangeslider_visible=True, rangeslider_thickness=0.07)
            st.plotly_chart(_style_fig(fig_usw, pal, 410), use_container_width=True, theme=None)

        with hh_c2:
            sun_df = zone_usw.melt(id_vars="building", value_vars=["useful_kwh", "saved_kwh", "wasted_kwh"], var_name="Status", value_name="kWh")
            sun_df["Status"] = sun_df["Status"].map(
                {"useful_kwh": "Used (Useful)", "saved_kwh": "Saved (Smart Plan)", "wasted_kwh": "Wasted (Idle/Loss)"}
            )
            sun_df = sun_df[(sun_df["Status"].isin(usw_filter)) & (sun_df["kWh"] > 0.01)].copy()
            fig_sun = px.sunburst(
                sun_df,
                path=["Status", "building"],
                values="kWh",
                color="Status",
                title="Click-to-Drill Sunburst (kWh & % Share)",
                color_discrete_map={
                    "Used (Useful)": "#0284c7",
                    "Saved (Smart Plan)": "#10b981",
                    "Wasted (Idle/Loss)": "#ef4444",
                },
            )
            fig_sun.update_traces(
                texttemplate="%{label}<br>%{value:,.1f} kWh (%{percentParent:.1%})",
                insidetextorientation="radial",
                textfont=dict(color="#ffffff"),
            )
            st.plotly_chart(_style_fig(fig_sun, pal, 410, show_legend=False), use_container_width=True, theme=None)

        with hh_c3:
            eff_score = round(
                ((def_sum["useful_kwh"] + def_sum["estimated_saved_kwh"]) / max(def_sum["baseline_kwh"], 1e-6)) * 100.0, 1
            )
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=eff_score,
                    number={"suffix": "%", "font": {"size": 34, "color": pal["text"]}},
                    delta={"reference": 80, "increasing": {"color": "#10b981"}},
                    title={"text": "Efficiency Score", "font": {"size": 15, "color": pal["text"]}},
                    gauge={
                        "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": pal["muted"]},
                        "bar": {"color": "#0284c7"},
                        "bgcolor": pal["paper_bg"],
                        "steps": [
                            {"range": [0, 60], "color": "rgba(239, 68, 68, 0.28)"},
                            {"range": [60, 82], "color": "rgba(245, 158, 11, 0.28)"},
                            {"range": [82, 100], "color": "rgba(16, 185, 129, 0.28)"},
                        ],
                        "threshold": {"line": {"color": "#10b981", "width": 3}, "thickness": 0.75, "value": 90},
                    },
                )
            )
            fig_gauge.update_layout(
                paper_bgcolor=pal["paper_bg"],
                font=dict(color=pal["text"]),
                height=410,
                margin=dict(l=28, r=32, t=60, b=20),
            )
            st.plotly_chart(fig_gauge, use_container_width=True, theme=None)

        zc1, zc2 = st.columns([1.2, 1.0])
        with zc1:
            zone_melt = zone_usw.melt(id_vars="building", value_vars=["useful_kwh", "saved_kwh", "wasted_kwh"], var_name="Status", value_name="kWh")
            zone_melt["Status"] = zone_melt["Status"].map(
                {"useful_kwh": "Used (Useful)", "saved_kwh": "Saved", "wasted_kwh": "Wasted"}
            )
            fig_zone_usw = px.bar(
                zone_melt,
                y="building",
                x="kWh",
                color="Status",
                orientation="h",
                barmode="stack",
                text_auto=int_fmt,
                title=f"{zone_label}: Used, Saved & Wasted (kWh)",
                color_discrete_map={"Used (Useful)": "#0284c7", "Saved": "#10b981", "Wasted": "#ef4444"},
            )
            fig_zone_usw.update_traces(textposition="inside", textfont=dict(size=10, color="#ffffff"))
            st.plotly_chart(_style_fig(fig_zone_usw, pal, 350), use_container_width=True, theme=None)

        with zc2:
            tree_df = def_df.groupby("building", as_index=False)[["predicted_kwh", "baseline_cost_inr", "saved_inr"]].sum()
            fig_tree = px.treemap(
                tree_df,
                path=["building"],
                values="baseline_cost_inr",
                color="saved_inr",
                color_continuous_scale="Tealgrn",
                title="Cost & Savings Treemap by Zone (₹ Spend & Savings)",
                custom_data=["predicted_kwh", "saved_inr"],
            )
            fig_tree.update_traces(
                texttemplate="<b>%{label}</b><br>₹%{value:,.0f} Spend<br>%{customdata[0]:,.1f} kWh<br>Saves ₹%{customdata[1]:,.0f}"
            )
            st.plotly_chart(_style_fig(fig_tree, pal, 350, show_legend=False), use_container_width=True, theme=None)

        st.divider()
        view_gran = st.radio(
            "Interactive Demand Explorer",
            options=["AI Forecast + Confidence Band", "Daily Stacked by Zone", "Zone Cost & CO₂ Table"],
            horizontal=True,
        )

        if view_gran == "AI Forecast + Confidence Band":
            agg_df = forecast_df.groupby("timestamp", as_index=False).agg(
                predicted_kwh=("predicted_kwh", "sum"),
                is_peak_hour=("is_peak_hour", "max"),
            )
            band_margin = model_rmse * max(1.0, len(selected_zones) ** 0.5)
            agg_df["upper"] = agg_df["predicted_kwh"] + band_margin
            agg_df["lower"] = (agg_df["predicted_kwh"] - band_margin).clip(lower=0.0)
            agg_df["cost_hr"] = agg_df["predicted_kwh"] * base_tariff

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=pd.concat([agg_df["timestamp"], agg_df["timestamp"].iloc[::-1]]),
                    y=pd.concat([agg_df["upper"], agg_df["lower"].iloc[::-1]]),
                    fill="toself",
                    fillcolor="rgba(14, 165, 233, 0.16)",
                    line=dict(color="rgba(255,255,255,0)"),
                    hoverinfo="skip",
                    name="±RMSE Confidence Band",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=agg_df["timestamp"],
                    y=agg_df["predicted_kwh"],
                    mode="lines",
                    name=f"{model_choice} Forecast",
                    line=dict(color="#0ea5e9", width=2.8, shape="spline"),
                    customdata=agg_df["cost_hr"],
                    hovertemplate="<b>%{x}</b><br>Demand: %{y:.2f} kWh<br>Est. Cost: ₹%{customdata:.0f}/hr<extra></extra>",
                )
            )
            _annotate_line_key_points(fig, agg_df["timestamp"], agg_df["predicted_kwh"], fmt=val_fmt, color="#0ea5e9")
            if horizon_hours <= 168:
                peak_only = agg_df[agg_df["is_peak_hour"]]
                fig.add_trace(
                    go.Scatter(
                        x=peak_only["timestamp"],
                        y=peak_only["predicted_kwh"],
                        mode="markers",
                        name="Peak Tariff Window",
                        marker=dict(color="#ef4444", size=6),
                    )
                )
            fig.update_xaxes(
                rangeselector=dict(
                    buttons=[
                        dict(count=12, label="12h", step="hour", stepmode="backward"),
                        dict(count=1, label="1d", step="day", stepmode="backward"),
                        dict(count=3, label="3d", step="day", stepmode="backward"),
                        dict(step="all", label="All"),
                    ]
                ),
                rangeslider_visible=True,
                rangeslider_thickness=0.06,
            )
            fig.update_layout(
                title=f"Interactive {sector} Demand Forecast — {model_choice} ({horizon_label})",
                xaxis_title="Time (Drag slider or click 12h / 1d / 3d to zoom)",
                yaxis_title="Demand (kWh)",
            )
            st.plotly_chart(_style_fig(fig, pal, 430), use_container_width=True, theme=None)

        elif view_gran == "Daily Stacked by Zone":
            daily_df = forecast_df.copy()
            daily_df["date"] = pd.to_datetime(daily_df["timestamp"]).dt.date
            daily_agg = daily_df.groupby(["date", "building"], as_index=False)["predicted_kwh"].sum()
            fig = px.bar(
                daily_agg,
                x="date",
                y="predicted_kwh",
                color="building",
                text_auto=int_fmt,
                title=f"Daily Projected Energy by {zone_label} ({horizon_label})",
                labels={"date": "Date", "predicted_kwh": "Daily kWh"},
                color_discrete_sequence=px.colors.qualitative.Vivid,
            )
            fig.update_traces(textposition="inside", textfont=dict(size=10, color="#ffffff"))
            st.plotly_chart(_style_fig(fig, pal, 410), use_container_width=True, theme=None)
        else:
            bldg_agg = (
                forecast_df.groupby("building", as_index=False)["predicted_kwh"]
                .sum()
                .sort_values("predicted_kwh", ascending=False)
            )
            bldg_agg["est_cost_inr"] = (bldg_agg["predicted_kwh"] * base_tariff * 1.06).round(0)
            bldg_agg["est_co2_kg"] = (bldg_agg["predicted_kwh"] * CO2_KG_PER_KWH).round(1)
            _render_table(bldg_agg, pal)

        with st.expander("Recent 14-Day Chronological Backtest: Actual vs. AI Models"):
            backtest_agg = test_filtered.groupby("timestamp", as_index=False)[
                ["kwh", "baseline_pred", "xgboost_pred", "lstm_pred"]
            ].sum()
            fig_bt = go.Figure()
            fig_bt.add_trace(go.Scatter(x=backtest_agg["timestamp"], y=backtest_agg["kwh"], name="Actual Meter kWh", line=dict(color=pal["text"], width=2.4)))
            fig_bt.add_trace(go.Scatter(x=backtest_agg["timestamp"], y=backtest_agg["xgboost_pred"], name="XGBoost", line=dict(color="#0ea5e9", width=2)))
            fig_bt.add_trace(go.Scatter(x=backtest_agg["timestamp"], y=backtest_agg["lstm_pred"], name="LSTM", line=dict(color="#10b981", dash="dot", width=2)))
            fig_bt.add_trace(go.Scatter(x=backtest_agg["timestamp"], y=backtest_agg["baseline_pred"], name="Baseline", line=dict(color="#94a3b8", dash="dash")))
            _annotate_line_key_points(fig_bt, backtest_agg["timestamp"], backtest_agg["kwh"], fmt=val_fmt, color="#0ea5e9")
            fig_bt.update_xaxes(rangeslider_visible=True, rangeslider_thickness=0.06)
            fig_bt.update_layout(title=f"14-Day Holdout Validation ({sector} Aggregate)", xaxis_title="Timestamp", yaxis_title="kWh")
            st.plotly_chart(_style_fig(fig_bt, pal, 390), use_container_width=True, theme=None)

    # -------- TAB 2: HEATMAPS, 3D TERRAIN, RADAR CLOCK & 2:00 AM ALERTS --------
    with tab2:
        st.subheader(f"🔥 Dual Heatmaps, 3D Energy Terrain & 24-Hour Polar Clock — {sector}")
        recent_hist = hist_filtered[
            hist_filtered["timestamp"] >= hist_filtered["timestamp"].max() - pd.Timedelta(days=14)
        ].copy()
        recent_hist["hour"] = pd.to_datetime(recent_hist["timestamp"]).dt.hour
        recent_hist["day_name"] = pd.to_datetime(recent_hist["timestamp"]).dt.day_name().str[:3]

        hm_ctrl1, hm_ctrl2 = st.columns([1.2, 1.8])
        hm_metric = hm_ctrl1.radio(
            "Heatmap Value Metric",
            options=["Energy (Avg kWh)", "Cost (Avg ₹ / hr)"],
            horizontal=True,
            key=f"hm_metric_{sector}",
        )
        hm_palette = hm_ctrl2.selectbox(
            "Heatmap Color Scale",
            options=["Turbo", "YlOrRd", "Plasma", "Viridis", "Inferno"],
            index=0,
            key=f"hm_pal_{sector}",
        )

        heat_src = recent_hist.copy()
        if hm_metric.startswith("Cost"):
            heat_src["hm_val"] = heat_src["kwh"] * base_tariff
            unit_lbl = "₹/hr"
            cell_fmt = ".0f" if sector != "Household" else ".1f"
        else:
            heat_src["hm_val"] = heat_src["kwh"]
            unit_lbl = "kWh"
            cell_fmt = val_fmt

        heat = heat_src.pivot_table(index="building", columns="hour", values="hm_val", aggfunc="mean").round(2)
        heat = heat.reindex(columns=list(range(24)))

        fig_heat = px.imshow(
            heat,
            text_auto=cell_fmt,
            labels=dict(x="Hour of Day (00:00 – 23:00)", y=zone_label, color=f"Avg {unit_lbl}"),
            aspect="auto",
            color_continuous_scale=hm_palette,
            title=f"Zone × Hour Heatmap (Every Cell Annotated in {unit_lbl}) — Watch 00:00–05:00 Night Window",
        )
        fig_heat.update_traces(textfont=dict(size=10))
        fig_heat.update_xaxes(tickmode="linear", tick0=0, dtick=1)
        fig_heat.add_vrect(x0=-0.5, x1=5.5, line_width=2, line_dash="dash", line_color="#ef4444", annotation_text="Night Alert (00–05h)", annotation_position="top left")
        st.plotly_chart(_style_fig(fig_heat, pal, 410, show_legend=False), use_container_width=True, theme=None)

        # Interactive 3D Energy Terrain + Polar Radar Clock
        h_3d, h_pol = st.columns([1.15, 1.0])
        with h_3d:
            z_matrix = heat.fillna(0.0).to_numpy()
            fig_3d = go.Figure(
                data=[
                    go.Surface(
                        z=z_matrix,
                        x=list(range(24)),
                        y=list(heat.index),
                        colorscale=hm_palette,
                        colorbar=dict(title=dict(text=unit_lbl, font=dict(color=pal["text"])), tickfont=dict(color=pal["text"]), len=0.75),
                        hovertemplate="Hour: %{x}:00<br>Zone: %{y}<br>Load: %{z:.2f} " + unit_lbl + "<extra></extra>",
                    )
                ]
            )
            fig_3d.update_layout(
                title=f"3D Interactive Energy Terrain ({unit_lbl} — Drag to Rotate)",
                scene=dict(
                    xaxis=dict(title="Hour (0–23)", gridcolor=pal["grid"], color=pal["text"]),
                    yaxis=dict(title="Zone", gridcolor=pal["grid"], color=pal["text"]),
                    zaxis=dict(title=unit_lbl, gridcolor=pal["grid"], color=pal["text"]),
                    bgcolor=pal["paper_bg"],
                ),
            )
            st.plotly_chart(_style_fig(fig_3d, pal, 420, show_legend=False), use_container_width=True, theme=None)

        with h_pol:
            diurnal = recent_hist.groupby(["hour", "building"], as_index=False)["kwh"].mean()
            fig_polar = go.Figure()
            polar_palette = px.colors.qualitative.Vivid
            for idx, zname in enumerate(sorted(diurnal["building"].unique())):
                zdf = diurnal[diurnal["building"] == zname].sort_values("hour")
                theta_labels = [f"{h:02d}:00" for h in zdf["hour"]] + ["00:00"]
                r_vals = list(zdf["kwh"]) + [float(zdf["kwh"].iloc[0])]
                fig_polar.add_trace(
                    go.Scatterpolar(
                        r=r_vals,
                        theta=theta_labels,
                        fill="toself",
                        name=zname,
                        opacity=0.62,
                        line=dict(color=polar_palette[idx % len(polar_palette)], width=2),
                        hovertemplate="<b>%{fullData.name}</b><br>Hour: %{theta}<br>Load: %{r:.2f} kWh<extra></extra>",
                    )
                )
            fig_polar.update_layout(
                polar=dict(
                    bgcolor=pal["polar_bg"],
                    angularaxis=dict(direction="clockwise", rotation=90, gridcolor=pal["grid"], tickfont=dict(color=pal["text"])),
                    radialaxis=dict(visible=True, gridcolor=pal["grid"], tickfont=dict(color=pal["text"])),
                ),
                title="24-Hour Load Radar Clock (Check 02:00 AM Spike)",
            )
            st.plotly_chart(_style_fig(fig_polar, pal, 420), use_container_width=True, theme=None)

        day_order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        dow_heat = (
            heat_src.groupby(["day_name", "hour"], as_index=False)["hm_val"]
            .sum()
            .pivot(index="day_name", columns="hour", values="hm_val")
            .reindex(index=day_order, columns=list(range(24)))
            .round(2)
        )
        fig_dow = px.imshow(
            dow_heat,
            text_auto=".0f" if sector != "Household" else ".1f",
            labels=dict(x="Hour of Day (0–23)", y="Day of Week", color=f"Total {unit_lbl}"),
            aspect="auto",
            color_continuous_scale=hm_palette,
            title=f"Day-of-Week × Hour Total Load Heatmap (Every Cell Annotated in {unit_lbl})",
        )
        fig_dow.update_traces(textfont=dict(size=9))
        fig_dow.update_xaxes(tickmode="linear", tick0=0, dtick=1)
        st.plotly_chart(_style_fig(fig_dow, pal, 370, show_legend=False), use_container_width=True, theme=None)

        # ---- PREDICTIVE APPLIANCE & TRANSFORMER FAULT PREDICTION ----
        st.divider()
        st.subheader(f"🔧 Predictive Equipment & Appliance Fault Detection — {sector} Early Alerts")
        st.caption(
            "Monitors thermal efficiency drift (failing AC / chiller), harmonic load ripple (transformer / feeder stress), "
            "and standby creep (stuck geyser / compressor leak) BEFORE breakdown so maintenance gets early alerts."
        )

        fk1, fk2, fk3, fk4 = st.columns(4)
        _render_kpi(fk1, "Monitored Assets", f"{fault_sum.get('total_assets', 0)}", f"{sector} appliances & feeders", "blue")
        _render_kpi(fk2, "Early Fault Alerts", f"{fault_sum.get('critical_count', 0)}", f"+ {fault_sum.get('warning_count', 0)} degrading", "red" if fault_sum.get("critical_count", 0) > 0 else "green")
        _render_kpi(fk3, "Avg Fleet Health", f"{fault_sum.get('avg_health_score', 100.0):.1f}%", "100% = zero degradation", "green" if fault_sum.get("avg_health_score", 100) >= 70 else "amber")
        _render_kpi(fk4, "Earliest Fault Window", f"~{fault_sum.get('earliest_predicted_fault_days', 45)} days", "Estimated lead time before failure", "amber")

        if not fault_assets_df.empty:
            f_ch1, f_ch2 = st.columns([1.1, 1.1])
            with f_ch1:
                fp_sorted = fault_assets_df.sort_values("failure_risk_pct", ascending=True).copy()
                fp_sorted["risk_tier"] = fp_sorted["failure_risk_pct"].apply(
                    lambda v: "Critical (>=62%)" if v >= 62 else ("Warning (36–61%)" if v >= 36 else "Healthy (<36%)")
                )
                fp_sorted["bar_label"] = fp_sorted.apply(
                    lambda r: f"{r['failure_risk_pct']:.1f}% (~{r['est_days_to_fault']}d)", axis=1
                )
                fig_fault = px.bar(
                    fp_sorted,
                    x="failure_risk_pct",
                    y="asset",
                    color="risk_tier",
                    orientation="h",
                    text="bar_label",
                    title="Pre-Failure Risk Score by Appliance / Transformer (%)",
                    labels={"failure_risk_pct": "Failure Risk (%)", "asset": "Equipment"},
                    color_discrete_map={
                        "Critical (>=62%)": "#ef4444",
                        "Warning (36–61%)": "#f59e0b",
                        "Healthy (<36%)": "#10b981",
                    },
                )
                fig_fault.update_traces(textposition="outside", textfont=dict(color=pal["text"], size=11))
                fig_fault.update_xaxes(range=[0, 112])
                fig_fault.add_vline(x=62, line_dash="dash", line_color="#ef4444", annotation_text="Early Alert Threshold (62%)", annotation_position="top right")
                st.plotly_chart(_style_fig(fig_fault, pal, 380), use_container_width=True, theme=None)

            with f_ch2:
                if not fault_trend_df.empty:
                    fig_deg = px.line(
                        fault_trend_df,
                        x="date",
                        y="health_index",
                        color="asset",
                        markers=True,
                        title="14-Day Equipment Health Degradation Trajectory (%)",
                        labels={"date": "Date", "health_index": "Health Index (%)"},
                        color_discrete_sequence=px.colors.qualitative.Vivid,
                    )
                    fig_deg.add_hline(y=50, line_dash="dot", line_color="#ef4444", annotation_text="Maintenance Intervention (<50%)")
                    fig_deg.update_yaxes(range=[10, 102])
                    st.plotly_chart(_style_fig(fig_deg, pal, 380), use_container_width=True, theme=None)

            # Per-asset diagnostic cards with 1-click early maintenance alert dispatch
            for a_idx, a_row in fault_assets_df.iterrows():
                risk_v = float(a_row["failure_risk_pct"])
                card_cls = "high" if risk_v >= 62 else ("medium" if risk_v >= 36 else "")
                pill_cls = "high" if risk_v >= 62 else ""
                c_card, c_btn = st.columns([4.2, 1.1])
                with c_card:
                    st.markdown(
                        f"""
                        <div class="ai-card {card_cls}">
                            <span class="ai-pill {pill_cls}">{a_row['status'].upper()}</span>
                            <span class="ai-pill conf">Health: {a_row['health_score']:.1f}%</span>
                            <span class="ai-pill">⏳ ~{a_row['est_days_to_fault']} Days Before Failure</span>
                            <span class="ai-pill">📍 {a_row['zone']}</span>
                            <div style="margin-top:0.45rem; font-weight:700; font-size:1.0rem;">{a_row['asset']} ({a_row['asset_type']})</div>
                            <div style="margin-top:0.2rem; font-size:0.86rem; opacity:0.88;"><b>Telemetry Pattern:</b> {a_row['primary_signal']} &nbsp;|&nbsp; <b>Likely Failure Mode:</b> {a_row['failure_mode']}</div>
                            <div style="margin-top:0.25rem; color:#10b981; font-weight:700; font-size:0.86rem;">
                                Recommended Preventive Maintenance: {a_row['maintenance_action']} (Avoids ~₹{a_row['est_avoidable_repair_cost_inr']:,.0f} waste/damage)
                            </div>
                            <div class="conf-track"><div class="conf-fill" style="width:{a_row['health_score']}%;"></div></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with c_btn:
                    st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)
                    if st.button("🛠️ Alert Maintenance", key=f"fault_btn_{sector}_{a_idx}", use_container_width=True):
                        f_alert = build_maintenance_fault_alert(a_row.to_dict())
                        f_alert["sector"] = sector
                        st.session_state["live_night_alert"] = f_alert
                        dispatch_alert_notification(
                            f_alert,
                            recipient_label="Maintenance Engineering Team",
                        )
                        st.toast(f"🛠️ Early fault alert sent for {a_row['asset']}!", icon="🔧")
                        st.rerun()

            _render_table(
                fault_assets_df[
                    ["asset", "zone", "health_score", "failure_risk_pct", "est_days_to_fault", "thermal_drift_pct", "baseload_creep_pct", "volatility_growth_pct", "status"]
                ].rename(
                    columns={
                        "asset": "Appliance / Asset",
                        "zone": "Zone",
                        "health_score": "Health (%)",
                        "failure_risk_pct": "Failure Risk (%)",
                        "est_days_to_fault": "Est. Days Left",
                        "thermal_drift_pct": "Thermal Drift (%)",
                        "baseload_creep_pct": "Baseload Creep (%)",
                        "volatility_growth_pct": "Ripple Growth (%)",
                        "status": "Status",
                    }
                ),
                pal,
            )

        st.subheader("🚨 Interactive Anomaly Timeline & Fault Alerts")
        c_a1, c_a2, c_a3 = st.columns(3)
        excess_total = float(anomalies_df["excess_kwh"].sum()) if not anomalies_df.empty else 0.0
        _render_kpi(c_a1, "Anomalous Hours (14d)", f"{len(anomalies_df)}", "Residual > 2.8σ or Isolation spike", "red")
        _render_kpi(c_a2, "Excess Wasted Energy", f"{excess_total:,.1f} kWh", "Above AI expected curve", "amber")
        _render_kpi(c_a3, "Avoidable Waste Cost", f"₹{excess_total * base_tariff:,.0f}", f"At ₹{base_tariff:.2f}/kWh", "blue")

        anom_plot_df = test_filtered.copy()
        anom_plot_df["Status"] = anom_plot_df["is_anomaly"].map({True: "Anomaly Spike", False: "Normal Reading"})
        anom_plot_df["marker_size"] = anom_plot_df.apply(lambda r: 14 if r["is_anomaly"] else 4, axis=1)
        anom_plot_df["anom_label"] = anom_plot_df.apply(lambda r: f"{r['kwh']:.1f}" if r["is_anomaly"] else "", axis=1)
        fig_anom = px.scatter(
            anom_plot_df,
            x="timestamp",
            y="kwh",
            color="Status",
            size="marker_size",
            text="anom_label",
            hover_data=["building", "xgboost_pred", "excess_kwh", "z_score"],
            title="14-Day Anomaly Detection Scatter (Exact kWh Annotated on Every Spike)",
            color_discrete_map={"Normal Reading": "#60a5fa", "Anomaly Spike": "#ef4444"},
        )
        fig_anom.update_traces(textposition="top center", textfont=dict(size=10, color="#ef4444"))
        fig_anom.update_xaxes(rangeslider_visible=True, rangeslider_thickness=0.06)
        st.plotly_chart(_style_fig(fig_anom, pal, 370), use_container_width=True, theme=None)

        if not anomalies_df.empty:
            disp_anom = anomalies_df[
                ["timestamp", "building", "kwh", "xgboost_pred", "excess_kwh", "z_score", "occupancy_ratio"]
            ].head(12).copy()
            disp_anom["likely_cause"] = disp_anom.apply(
                lambda r: "Overnight Idle / Left ON"
                if pd.to_datetime(r["timestamp"]).hour in (0, 1, 2, 3, 4, 5)
                else "Daytime Peak / Equipment Fault",
                axis=1,
            )
            _render_table(
                disp_anom.rename(
                    columns={
                        "timestamp": "Timestamp",
                        "building": "Zone",
                        "kwh": "Actual kWh",
                        "xgboost_pred": "Expected kWh",
                        "excess_kwh": "Excess kWh",
                        "z_score": "Z-Score",
                        "occupancy_ratio": "Activity",
                        "likely_cause": "Diagnosis",
                    }
                ),
                pal,
            )

        st.divider()
        st.subheader(f"🔔 {sector_cfg['night_alert_title']}")
        st.write(
            "Detects when **lights, HVAC, labs, or equipment stay ON** during unoccupied night hours "
            "(22:00–05:30, including **2:00 AM**) and sends an immediate **'Turn OFF' notification & alert**."
        )

        with st.expander("⚙️ Configure Notification Recipients & External Channels (Email / Webhook)", expanded=False):
            nc1, nc2 = st.columns(2)
            recipient_label = nc1.text_input("Assigned Person / Role", value=sector_cfg["default_recipient"], key=f"recip_{sector}")
            webhook_url = nc2.text_input("Optional Webhook URL (Slack / Discord / Teams / HTTP)", value="", placeholder="https://hooks.slack.com/services/...")
            em1, em2, em3, em4 = st.columns(4)
            recipient_email = em1.text_input("Optional Recipient Email", value="", placeholder="alerts@domain.com")
            sender_email = em2.text_input("Sender SMTP Email", value="", placeholder="sender@domain.com")
            sender_password = em3.text_input("SMTP App Password", value="", type="password")
            smtp_host = em4.text_input("SMTP Host (Port 587)", value="smtp.gmail.com")

        night_zones = list(get_night_zones_for_sector(sector).keys())
        default_obs = 3.2 if sector == "Household" else (240.0 if sector == "Industrial" else 86.0)
        default_exp = 0.6 if sector == "Household" else (95.0 if sector == "Industrial" else 30.0)

        sim_col1, sim_col2, sim_col3, sim_col4 = st.columns(4)
        sim_bldg = sim_col1.selectbox("Zone / Room / Lab", options=night_zones, index=0, key=f"sim_bldg_{sector}")
        sim_hour = sim_col2.selectbox(
            "Night Hour Checked",
            options=[2, 1, 3, 4, 23, 0],
            index=0,
            format_func=lambda h: "12:00 AM" if h == 0 else (f"{h}:00 AM" if h < 12 else f"{h-12}:00 PM"),
        )
        sim_kwh = sim_col3.number_input("Measured Night Load (kWh)", min_value=0.2, max_value=500.0, value=float(default_obs), step=0.5 if sector == "Household" else 5.0, key=f"sim_kwh_{sector}")
        sim_expected = sim_col4.number_input("Expected Standby (kWh)", min_value=0.1, max_value=250.0, value=float(default_exp), step=0.2 if sector == "Household" else 2.0, key=f"sim_exp_{sector}")

        btn_c1, btn_c2, btn_c3 = st.columns([1.4, 1.4, 1.2])
        if btn_c1.button("⚡ Trigger 2:00 AM Alert & Send Notification", type="primary"):
            new_alert = create_simulated_2am_alert(
                building=sim_bldg,
                hour=int(sim_hour),
                observed_kwh=float(sim_kwh),
                expected_kwh=float(sim_expected),
                base_tariff_inr=base_tariff,
                sector=sector,
            )
            new_alert["sector"] = sector
            st.session_state["live_night_alert"] = new_alert
            dispatch_res = dispatch_alert_notification(
                new_alert,
                recipient_label=recipient_label,
                webhook_url=webhook_url,
                email_config={
                    "smtp_host": smtp_host,
                    "smtp_port": 587,
                    "sender_email": sender_email,
                    "sender_password": sender_password,
                    "recipient_email": recipient_email,
                },
            )
            st.toast(f"🔔 Alert Sent: {sim_bldg} is ON at {sim_hour:02d}:00 — Turn OFF immediately!", icon="🚨")
            for item in dispatch_res:
                st.success(f"**{item['channel']}**: {item['status']}")

        if not night_alerts_df.empty and btn_c2.button("📤 Send Alert for Latest Detected Night Event"):
            latest_row = night_alerts_df.iloc[0].to_dict()
            dispatch_res = dispatch_alert_notification(
                latest_row,
                recipient_label=recipient_label,
                webhook_url=webhook_url,
                email_config={
                    "smtp_host": smtp_host,
                    "smtp_port": 587,
                    "sender_email": sender_email,
                    "sender_password": sender_password,
                    "recipient_email": recipient_email,
                },
            )
            st.toast(f"📤 Dispatched alert for {latest_row['building']} ({latest_row['time_label']})", icon="🔔")
            for item in dispatch_res:
                st.success(f"**{item['channel']}**: {item['status']}")

        if st.session_state.get("live_night_alert") is not None and btn_c3.button("✅ Mark Turned OFF (Resolve)"):
            resolved_bldg = st.session_state["live_night_alert"]["building"]
            dispatch_alert_notification(
                {"building": resolved_bldg, "alert_message": f"RESOLVED: {resolved_bldg} verified OFF by {recipient_label}."},
                recipient_label=recipient_label,
            )
            st.session_state["live_night_alert"] = None
            st.toast(f"✅ {resolved_bldg} marked OFF & resolved.", icon="✅")
            st.rerun()

        if not night_alerts_df.empty:
            st.markdown("#### Detected After-Hours Incidents (22:00–05:59)")
            _render_table(
                night_alerts_df[
                    ["time_label", "building", "zone_type", "kwh", "xgboost_pred", "excess_kwh", "est_waste_inr", "alert_message"]
                ].head(10).rename(
                    columns={
                        "time_label": "Night Time",
                        "building": "Zone",
                        "zone_type": "Equipment",
                        "kwh": "Measured kWh",
                        "xgboost_pred": "Expected kWh",
                        "excess_kwh": "Excess kWh",
                        "est_waste_inr": "Waste (₹/hr)",
                        "alert_message": "Notification Sent",
                    }
                ),
                pal,
            )

        st.markdown("#### 📜 Sent Notifications & Alert Dispatch Log")
        alert_log_df = load_alert_log()
        if alert_log_df.empty:
            st.info("No alerts dispatched yet. Click **Trigger 2:00 AM Alert & Send Notification** above to test.")
        else:
            _render_table(alert_log_df.head(20), pal)

    # -------- TAB 3: WHAT-IF SIMULATOR & AI NEXT ACTIONS --------
    with tab3:
        st.subheader("🎛️ Interactive What-If Simulator & 1-Click Presets")
        if "sim_ac" not in st.session_state:
            st.session_state["sim_ac"], st.session_state["sim_idle"], st.session_state["sim_peak"], st.session_state["sim_light"] = 24.0, 55, 25, 30

        p1, p2, p3, p4 = st.columns(4)
        if p1.button("⚖️ Balanced Smart Plan", use_container_width=True):
            st.session_state["sim_ac"], st.session_state["sim_idle"], st.session_state["sim_peak"], st.session_state["sim_light"] = 24.0, 55, 25, 30
        if p2.button("🌿 Deep Eco Saver", use_container_width=True):
            st.session_state["sim_ac"], st.session_state["sim_idle"], st.session_state["sim_peak"], st.session_state["sim_light"] = 25.5, 80, 45, 50
        if p3.button("❄️ Peak Comfort (22°C)", use_container_width=True):
            st.session_state["sim_ac"], st.session_state["sim_idle"], st.session_state["sim_peak"], st.session_state["sim_light"] = 22.0, 40, 15, 20
        if p4.button("🔄 Baseline (0% Opt.)", use_container_width=True):
            st.session_state["sim_ac"], st.session_state["sim_idle"], st.session_state["sim_peak"], st.session_state["sim_light"] = 22.0, 0, 0, 0

        sc1, sc2, sc3, sc4 = st.columns(4)
        ac_setpoint = sc1.slider("AC / Chiller Setpoint (°C)", min_value=20.0, max_value=27.0, step=0.5, key="sim_ac")
        idle_cut = sc2.slider("Night Standby Shutdown (%)", min_value=0, max_value=90, step=5, key="sim_idle")
        peak_shift = sc3.slider("Peak-Hour Load Shifting (%)", min_value=0, max_value=60, step=5, key="sim_peak")
        light_dim = sc4.slider("Smart Lighting Reduction (%)", min_value=0, max_value=60, step=5, key="sim_light")

        sim_res = run_what_if_simulation(
            forecast_df,
            SimulationParams(
                ac_setpoint_c=float(ac_setpoint),
                idle_shutdown_pct=float(idle_cut),
                peak_shift_pct=float(peak_shift),
                lighting_dim_pct=float(light_dim),
                base_tariff_inr=base_tariff,
                sector=sector,
            ),
        )
        sim_df = sim_res["df"]
        summary = sim_res["summary"]

        m1, m2, m3, m4 = st.columns(4)
        _render_kpi(m1, "Estimated Energy Saved", f"{summary['estimated_saved_kwh']:,.1f} kWh", f"-{summary['pct_reduction']:.1f}% reduction", "green")
        _render_kpi(m2, "Estimated Cost Saved", f"₹{summary['estimated_saved_inr']:,.0f}", f"From ₹{summary['baseline_cost_inr']:,.0f} baseline", "green")
        _render_kpi(m3, "Estimated CO₂ Avoided", f"{summary['estimated_saved_co2_kg']:,.1f} kg", "CEA grid factor 0.82", "blue")
        _render_kpi(m4, "Optimized Total Load", f"{summary['optimized_kwh']:,.1f} kWh", f"Residual waste: {summary['wasted_kwh']:,.1f} kWh", "amber")

        sim_ch1, sim_ch2 = st.columns([1.45, 1.0])
        with sim_ch1:
            sim_agg = sim_df.groupby("timestamp", as_index=False)[["predicted_kwh", "optimized_kwh"]].sum()
            fig_sim = go.Figure()
            fig_sim.add_trace(go.Scatter(x=sim_agg["timestamp"], y=sim_agg["predicted_kwh"], name="Baseline Forecast (kWh)", line=dict(color="#ef4444", width=2.2, shape="spline")))
            fig_sim.add_trace(go.Scatter(x=sim_agg["timestamp"], y=sim_agg["optimized_kwh"], name="Optimized Load (kWh)", line=dict(color="#10b981", width=2.6, shape="spline"), fill="tonexty", fillcolor="rgba(16, 185, 129, 0.20)"))
            _annotate_line_key_points(fig_sim, sim_agg["timestamp"], sim_agg["optimized_kwh"], fmt=val_fmt, color="#10b981")
            fig_sim.update_xaxes(rangeslider_visible=True, rangeslider_thickness=0.06)
            fig_sim.update_layout(title=f"Before vs. After Optimization ({horizon_label})", xaxis_title="Time", yaxis_title="kWh")
            st.plotly_chart(_style_fig(fig_sim, pal, 400), use_container_width=True, theme=None)

        with sim_ch2:
            fig_wf = go.Figure(
                go.Waterfall(
                    orientation="v",
                    measure=["absolute", "relative", "total"],
                    x=["Baseline Bill (₹)", "What-If Savings (₹)", "Optimized Bill (₹)"],
                    y=[summary["baseline_cost_inr"], -summary["estimated_saved_inr"], summary["optimized_cost_inr"]],
                    text=[
                        f"₹{summary['baseline_cost_inr']:,.0f}",
                        f"-₹{summary['estimated_saved_inr']:,.0f}",
                        f"₹{summary['optimized_cost_inr']:,.0f}",
                    ],
                    textposition="outside",
                    textfont=dict(color=pal["text"], size=11),
                    decreasing={"marker": {"color": "#10b981"}},
                    totals={"marker": {"color": "#0284c7"}},
                    increasing={"marker": {"color": "#ef4444"}},
                )
            )
            fig_wf.update_layout(title="Financial Impact Waterfall (₹)")
            st.plotly_chart(_style_fig(fig_wf, pal, 400, show_legend=False), use_container_width=True, theme=None)

        st.divider()
        st.subheader("🤖 AI-Recommended Next Actions (Interactive Impact & Confidence)")
        recs = generate_action_recommendations(forecast_df, anomalies_df, base_tariff_inr=base_tariff, sector=sector)
        recs_df = pd.DataFrame(recs)

        rec_g1, rec_g2 = st.columns([1.2, 1.0])
        with rec_g1:
            fig_rec = px.bar(
                recs_df.sort_values("est_monthly_inr", ascending=True),
                y="category",
                x="est_monthly_inr",
                color="priority",
                text_auto=",.0f",
                orientation="h",
                title="Estimated Monthly Savings per AI Action (₹ / Month)",
                labels={"est_monthly_inr": "Savings (₹/Month)", "category": "AI Action"},
                color_discrete_map={"High": "#ef4444", "Medium": "#f59e0b"},
            )
            fig_rec.update_traces(texttemplate="₹%{x:,.0f}", textposition="outside", textfont=dict(color=pal["text"], size=11))
            fig_rec.update_xaxes(range=[0, float(recs_df["est_monthly_inr"].max()) * 1.24])
            st.plotly_chart(_style_fig(fig_rec, pal, 360), use_container_width=True, theme=None)

        with rec_g2:
            recs_df["bubble_label"] = recs_df.apply(
                lambda r: f"{r['category']} ({r['est_monthly_kwh']:,.0f} kWh | {r['ai_confidence_pct']}%)", axis=1
            )
            fig_conf = px.scatter(
                recs_df,
                x="est_monthly_kwh",
                y="ai_confidence_pct",
                size="est_monthly_inr",
                color="priority",
                text="bubble_label",
                title="AI Action Priority Matrix (kWh vs. Confidence %)",
                labels={"est_monthly_kwh": "Est. Savings (kWh/mo)", "ai_confidence_pct": "AI Confidence (%)"},
                color_discrete_map={"High": "#ef4444", "Medium": "#0284c7"},
            )
            fig_conf.update_traces(textposition="top center", textfont=dict(color=pal["text"], size=10))
            fig_conf.update_yaxes(range=[78, 102])
            st.plotly_chart(_style_fig(fig_conf, pal, 360), use_container_width=True, theme=None)

        for rec in recs:
            prio_cls = "high" if rec["priority"] == "High" else "medium"
            conf_pct = int(rec["ai_confidence_pct"])
            st.markdown(
                f"""
                <div class="ai-card {prio_cls}">
                    <span class="ai-pill {prio_cls}">{rec['priority'].upper()} PRIORITY</span>
                    <span class="ai-pill conf">🤖 {conf_pct}% AI Confidence</span>
                    <span class="ai-pill">{rec['effort_level']}</span>
                    <span class="ai-pill">📍 {rec['building']}</span>
                    <div style="margin-top:0.5rem; font-weight:700; font-size:1.02rem;">{rec['action']}</div>
                    <div style="margin-top:0.25rem; opacity:0.82; font-size:0.88rem;">{rec['ai_rationale']}</div>
                    <div style="margin-top:0.45rem; color:#10b981; font-weight:700; font-size:0.88rem;">
                        Est. Monthly Impact: {rec['est_monthly_kwh']:,.1f} kWh saved &nbsp;|&nbsp; ₹{rec['est_monthly_inr']:,.0f} saved &nbsp;|&nbsp; {rec['est_monthly_co2_kg']:,.1f} kg CO₂ avoided
                    </div>
                    <div class="conf-track"><div class="conf-fill" style="width:{conf_pct}%;"></div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # -------- TAB 4: SMART BILL ANALYZER (UPLOAD & CAMERA) --------
    with tab4:
        st.subheader(f"🧾 Real-World Electricity Bill Analyzer — {sector} Mode")
        st.write(
            "Upload an electricity bill (PNG, JPG, PDF) or capture one with your **camera**. "
            "The analyzer extracts usage patterns and predicts **next month's unoptimized vs reduced bill & savings**."
        )

        input_mode = st.radio(
            "Choose Bill Input Method",
            options=["Upload Bill (Image / PDF)", "Use Camera Scan", "Load Sample Real-World Bill (Demo)"],
            horizontal=True,
        )

        raw_text = ""
        ocr_status = ""
        preview_image = None

        if input_mode == "Upload Bill (Image / PDF)":
            bill_file = st.file_uploader("Upload electricity bill", type=["png", "jpg", "jpeg", "pdf"], key="bill_upload")
            if bill_file is not None:
                file_bytes = bill_file.read()
                if bill_file.name.lower().endswith(".pdf"):
                    raw_text, ocr_status = extract_text_from_pdf(file_bytes)
                else:
                    preview_image = file_bytes
                    raw_text, ocr_status = extract_text_from_image(file_bytes)
        elif input_mode == "Use Camera Scan":
            cam_photo = st.camera_input("Point camera at your electricity bill and take a photo")
            if cam_photo is not None:
                preview_image = cam_photo.getvalue()
                raw_text, ocr_status = extract_text_from_image(preview_image)
        else:
            preview_image = generate_demo_bill_image(sector=sector)
            raw_text, ocr_status = extract_text_from_image(preview_image)
            st.download_button(
                f"Download Sample {sector} Bill PNG",
                data=preview_image,
                file_name=f"sample_{sector.lower()}_bill.png",
                mime="image/png",
            )

        if preview_image is not None or raw_text:
            col_img, col_txt = st.columns([1, 1])
            with col_img:
                if preview_image is not None:
                    st.image(preview_image, caption="Captured / Uploaded Bill", use_container_width=True)
            with col_txt:
                st.caption(f"Extraction Status: {ocr_status}")
                st.text_area("Extracted Bill Text (OCR / PDF)", value=raw_text, height=220)

        parsed = parse_electricity_bill_text(raw_text) if raw_text else dict(sector_cfg["demo_bill"])

        st.markdown("#### Review / Adjust Extracted Bill Details & Reduction Targets")
        f1, f2, f3, f4 = st.columns(4)
        consumer_name = f1.text_input("Consumer / Meter Name", value=parsed["consumer_name"], key=f"cname_{sector}")
        units_kwh = f2.number_input("Units Consumed (kWh)", min_value=10.0, value=float(parsed["units_kwh"]), step=50.0, key=f"ukwh_{sector}")
        total_bill_inr = f3.number_input("Total Bill Amount (₹)", min_value=50.0, value=float(parsed["total_bill_inr"]), step=100.0, key=f"tbinr_{sector}")
        fixed_charges_inr = f4.number_input("Fixed / Demand Charges (₹)", min_value=0.0, value=float(parsed["fixed_charges_inr"]), step=50.0, key=f"fcinr_{sector}")

        g1, g2, g3, g4 = st.columns(4)
        peak_units_kwh = g1.number_input("Peak-Hour Units (kWh)", min_value=0.0, max_value=float(units_kwh), value=float(min(parsed["peak_units_kwh"], units_kwh)), step=25.0, key=f"pk_{sector}")
        power_factor = g2.number_input("Power Factor (0.70–1.00)", min_value=0.70, max_value=1.00, value=float(parsed["power_factor"]), step=0.01, key=f"pf_{sector}")
        billing_days = g3.number_input("Billing Days", min_value=15, max_value=62, value=int(parsed["billing_days"]), step=1, key=f"bdays_{sector}")
        hist_str = g4.text_input(
            "Past Monthly Units (comma-separated kWh)",
            value=", ".join(str(int(x)) for x in parsed["history_kwh"]) if parsed["history_kwh"] else "",
            key=f"hstr_{sector}",
        )

        extra_hist = [float(t.strip()) for t in hist_str.split(",") if t.strip().replace(".", "", 1).isdigit()]

        t1, t2, t3 = st.columns(3)
        bill_ac_opt = t1.slider("Target AC / Cooling Optimization (%)", 0, 25, 12, key="bill_ac")
        bill_peak_shift = t2.slider("Target Peak Load Shift (%)", 0, 50, 25, key="bill_peak")
        bill_idle_cut = t3.slider("Target Standby/Idle Cut (%)", 0, 60, 35, key="bill_idle")

        analysis = analyze_bill_and_predict_next(
            {
                "consumer_name": consumer_name,
                "units_kwh": units_kwh,
                "total_bill_inr": total_bill_inr,
                "fixed_charges_inr": fixed_charges_inr,
                "peak_units_kwh": peak_units_kwh,
                "power_factor": power_factor,
                "billing_days": billing_days,
                "history_kwh": extra_hist,
            },
            extra_history_kwh=extra_hist,
            ac_optimization_pct=float(bill_ac_opt),
            peak_shift_pct=float(bill_peak_shift),
            idle_cut_pct=float(bill_idle_cut),
        )
        diag = analysis["diagnostics"]
        pred = analysis["prediction"]

        st.divider()
        st.markdown(f"#### Bill Pattern Diagnosis & Next-Month Forecast — **{consumer_name}**")
        b1, b2, b3, b4 = st.columns(4)
        _render_kpi(b1, "Next Month (Unoptimized)", f"₹{pred['next_unoptimized_bill_inr']:,.0f}", f"{pred['next_unoptimized_kwh']:,.1f} kWh projected", "red")
        _render_kpi(b2, "Next Month (Reduced Bill)", f"₹{pred['next_reduced_bill_inr']:,.0f}", f"{pred['next_reduced_kwh']:,.1f} kWh optimized", "green")
        _render_kpi(b3, "Estimated Monthly Savings", f"₹{pred['estimated_saved_inr']:,.0f}", f"-{pred['estimated_saved_pct']:.1f}% ({pred['estimated_saved_kwh']:,.1f} kWh)", "green")
        _render_kpi(b4, "Estimated CO₂ Avoided", f"{pred['estimated_saved_co2_kg']:,.1f} kg", f"Effective rate: ₹{diag['effective_rate_inr']:.2f}/kWh", "blue")

        ch1, ch2, ch3 = st.columns([1.0, 1.0, 1.15])
        with ch1:
            energy_inr = max(0.0, total_bill_inr - fixed_charges_inr)
            split_df = pd.DataFrame(
                {"Component": ["Energy Charges", "Fixed / Demand"], "Amount": [energy_inr, fixed_charges_inr]}
            )
            fig_split = px.pie(
                split_df,
                names="Component",
                values="Amount",
                hole=0.56,
                title="Current Bill Cost Split (₹)",
                color_discrete_sequence=["#0284c7", "#f59e0b"],
            )
            fig_split.update_traces(texttemplate="%{label}<br>₹%{value:,.0f} (%{percent:.1%})", textfont=dict(color="#ffffff"))
            st.plotly_chart(_style_fig(fig_split, pal, 360, show_legend=False), use_container_width=True, theme=None)

        with ch2:
            comp_df = pd.DataFrame(
                {
                    "Scenario": ["Current", "Unoptimized", "Optimized"],
                    "Bill Amount (₹)": [
                        pred["current_bill_inr"],
                        pred["next_unoptimized_bill_inr"],
                        pred["next_reduced_bill_inr"],
                    ],
                }
            )
            fig_bill = px.bar(
                comp_df,
                x="Scenario",
                y="Bill Amount (₹)",
                color="Scenario",
                text_auto=",.0f",
                title="Monthly Bill Comparison (₹)",
                color_discrete_sequence=["#64748b", "#ef4444", "#10b981"],
            )
            fig_bill.update_traces(texttemplate="₹%{y:,.0f}", textposition="outside", textfont=dict(color=pal["text"], size=11))
            fig_bill.update_yaxes(range=[0, max(comp_df["Bill Amount (₹)"]) * 1.18])
            st.plotly_chart(_style_fig(fig_bill, pal, 360, show_legend=False), use_container_width=True, theme=None)

        with ch3:
            hist_vals = pred["history_series_kwh"]
            labels = [f"M-{len(hist_vals) - i}" for i in range(len(hist_vals) - 1)] + ["Current"]
            fig_trend = go.Figure()
            fig_trend.add_trace(
                go.Scatter(
                    x=labels,
                    y=hist_vals,
                    mode="lines+markers+text",
                    text=[f"{v:,.0f}" for v in hist_vals],
                    textposition="top center",
                    textfont=dict(color=pal["text"], size=10),
                    name="History (kWh)",
                    line=dict(color="#0284c7", width=3),
                )
            )
            fig_trend.add_trace(
                go.Scatter(
                    x=[labels[-1], "Next (Unopt.)"],
                    y=[hist_vals[-1], pred["next_unoptimized_kwh"]],
                    mode="lines+markers+text",
                    text=["", f"{pred['next_unoptimized_kwh']:,.0f}"],
                    textposition="top center",
                    textfont=dict(color="#ef4444", size=10),
                    name="Unoptimized",
                    line=dict(color="#ef4444", dash="dash"),
                )
            )
            fig_trend.add_trace(
                go.Scatter(
                    x=[labels[-1], "Next (Reduced)"],
                    y=[hist_vals[-1], pred["next_reduced_kwh"]],
                    mode="lines+markers+text",
                    text=["", f"{pred['next_reduced_kwh']:,.0f}"],
                    textposition="bottom center",
                    textfont=dict(color="#10b981", size=10),
                    name="Reduced",
                    line=dict(color="#10b981", width=3),
                )
            )
            fig_trend.update_layout(title=f"Trajectory ({diag['trend_method']})", yaxis_title="kWh")
            st.plotly_chart(_style_fig(fig_trend, pal, 360), use_container_width=True, theme=None)

        p_col, r_col = st.columns(2)
        with p_col:
            st.markdown("**Detected Bill Patterns**")
            for pat in diag["patterns"]:
                st.write(f"- {pat}")
        with r_col:
            st.markdown("**Action Plan to Achieve Reduced Bill (Estimates)**")
            for rec in pred["recommendations"]:
                st.write(f"- {rec}")

    # -------- TAB 5: MODEL COMPARISON & ARCHITECTURE --------
    with tab5:
        st.subheader(f"🧠 Chronological Model Evaluation — {sector} Sector")
        m_info = artifacts["metrics"]
        st.caption(
            f"Train rows: **{m_info['train_rows']:,}** | Test rows (14-day holdout): **{m_info['test_rows']:,}** | "
            f"LSTM Backend: **{m_info['lstm_backend']}** | Imputed **{clean_report['missing_kwh_imputed']}** missing kWh values."
        )

        metrics_rows = [{"Model": name, **vals} for name, vals in m_info["models"].items()]
        metrics_df = pd.DataFrame(metrics_rows)
        _render_table(metrics_df, pal)

        mc1, mc2, mc3 = st.columns([1.0, 0.9, 1.1])
        with mc1:
            fig_err = px.bar(
                metrics_df.melt(id_vars="Model", value_vars=["MAE", "RMSE"], var_name="Metric", value_name="kWh Error"),
                x="Model",
                y="kWh Error",
                color="Metric",
                barmode="group",
                text_auto=".3f",
                title="Forecast Error (Lower = Better)",
                color_discrete_sequence=["#0284c7", "#f59e0b"],
            )
            fig_err.update_traces(textposition="outside", textfont=dict(color=pal["text"], size=10))
            st.plotly_chart(_style_fig(fig_err, pal, 370), use_container_width=True, theme=None)

        with mc2:
            fig_r2 = px.bar(
                metrics_df,
                x="Model",
                y="R2",
                color="Model",
                text_auto=".4f",
                title="R² Accuracy Score (Higher = Better)",
                color_discrete_sequence=["#94a3b8", "#0284c7", "#10b981"],
            )
            fig_r2.update_traces(textposition="outside", textfont=dict(color=pal["text"], size=10))
            fig_r2.update_yaxes(range=[0.75, 1.05])
            st.plotly_chart(_style_fig(fig_r2, pal, 370, show_legend=False), use_container_width=True, theme=None)

        with mc3:
            feat_imp = artifacts["feature_importance"].head(10).sort_values("importance", ascending=True)
            fig_imp = px.bar(
                feat_imp,
                x="importance",
                y="feature",
                orientation="h",
                text_auto=".3f",
                title="Top 10 XGBoost Feature Importances",
                color="importance",
                color_continuous_scale="Blues",
            )
            fig_imp.update_traces(textposition="outside", textfont=dict(color=pal["text"], size=10))
            fig_imp.update_xaxes(range=[0, float(feat_imp["importance"].max()) * 1.25])
            st.plotly_chart(_style_fig(fig_imp, pal, 370, show_legend=False), use_container_width=True, theme=None)

        st.markdown("#### 🔄 End-to-End AI Pipeline Flow")
        st_cols = st.columns(5)
        stages = [
            ("1", "Data Collection", "Smart meter telemetry across Household, Campus & Industrial zones + Bill OCR/PDF"),
            ("2", "Cleaning & Features", "Imputation, deduplication, cyclical hour/day/month, cooling degree hours & lags"),
            ("3", "AI Model Training", "Chronological split comparing Baseline, XGBoost & Gated LSTM sequence models"),
            ("4", "2:00 AM Alerting", "Residual MAD + anomaly detection triggers instant Turn-OFF Email & Webhook alerts"),
            ("5", "Optimize & Save", "Interactive What-If simulator & AI action plan quantified in kWh, ₹ & kg CO₂"),
        ]
        for col, (num, title, desc) in zip(st_cols, stages):
            col.markdown(
                f"""
                <div class="pipe-card">
                    <div class="pipe-num">{num}</div>
                    <div style="font-weight:700; margin-bottom:0.25rem;">{title}</div>
                    <div style="font-size:0.8rem; opacity:0.82;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()
