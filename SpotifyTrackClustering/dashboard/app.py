"""
app.py — Spotify Music Clustering Dashboard
Main entry point for the Streamlit multi-page application.
"""
import sys
from pathlib import Path

import streamlit as st

# ---------------------------------------------------------------------------
# Path setup — make dashboard/utils importable from any working directory
# ---------------------------------------------------------------------------
_DASHBOARD_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _DASHBOARD_DIR.parent
if str(_DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(_DASHBOARD_DIR))

from utils.navigation import render_sidebar_navigation

# Store project root in session so data_loader can find data/
if "data_root" not in st.session_state:
    st.session_state["data_root"] = str(_PROJECT_ROOT)

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Spotify Clustering Dashboard",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "Spotify Track Clustering Dashboard — Data Mining Project",
    },
)

# ---------------------------------------------------------------------------
# Custom CSS — Spotify-inspired dark theme enhancements
# ---------------------------------------------------------------------------
st.markdown("""
<style>
/* ---- Google Fonts ---- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ---- Global ---- */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
}

/* ---- Main background ---- */
.stApp {
    background-color: #121212;
}

/* ---- Sidebar ---- */
[data-testid="stSidebar"] {
    background-color: #000000;
    border-right: 1px solid #282828;
}

[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    color: #FFFFFF;
}

/* ---- Metric cards ---- */
[data-testid="stMetric"] {
    background: #1E1E1E;
    border: 1px solid #282828;
    border-radius: 12px;
    padding: 16px 20px;
    transition: border-color 0.2s ease;
}

[data-testid="stMetric"]:hover {
    border-color: #1DB954;
}

[data-testid="stMetricLabel"] {
    color: #B3B3B3 !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-size: 28px !important;
    font-weight: 700 !important;
}

/* ---- Tabs ---- */
[data-testid="stTabs"] [role="tab"] {
    color: #B3B3B3;
    font-weight: 600;
    border-bottom: 2px solid transparent;
    transition: all 0.2s;
}

[data-testid="stTabs"] [aria-selected="true"] {
    color: #FFFFFF !important;
    border-bottom-color: #1DB954 !important;
}

/* ---- Buttons ---- */
.stButton > button {
    background: #1DB954;
    color: #000000;
    border: none;
    border-radius: 500px;
    font-weight: 700;
    font-size: 14px;
    padding: 10px 32px;
    transition: all 0.2s ease;
    letter-spacing: 0.05em;
}

.stButton > button:hover {
    background: #1ed760;
    transform: scale(1.02);
    box-shadow: 0 8px 25px rgba(29, 185, 84, 0.3);
}

/* ---- Selectbox / dropdowns ---- */
[data-testid="stSelectbox"] > div > div {
    background: #1E1E1E;
    border: 1px solid #333;
    border-radius: 8px;
    color: #FFFFFF;
}

/* ---- Dataframe ---- */
[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
}

/* ---- Divider ---- */
hr {
    border-color: #282828;
}

/* ---- Section headers ---- */
.section-header {
    font-size: 22px;
    font-weight: 700;
    color: #FFFFFF;
    margin-bottom: 16px;
    letter-spacing: -0.02em;
}

/* ---- Playlist card ---- */
.playlist-card {
    background: #1E1E1E;
    border: 1px solid #282828;
    border-radius: 16px;
    padding: 20px;
    cursor: pointer;
    transition: all 0.25s ease;
    position: relative;
    overflow: hidden;
}

.playlist-card:hover {
    background: #282828;
    border-color: #1DB954;
    transform: translateY(-4px);
    box-shadow: 0 12px 40px rgba(0,0,0,0.5);
}

.playlist-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #1DB954, #17a349);
    opacity: 0;
    transition: opacity 0.25s;
}

.playlist-card:hover::before {
    opacity: 1;
}

.playlist-name {
    font-size: 16px;
    font-weight: 700;
    color: #FFFFFF;
    margin-bottom: 6px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.playlist-algo {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #1DB954;
    margin-bottom: 10px;
}

.playlist-meta {
    font-size: 12px;
    color: #B3B3B3;
    line-height: 1.6;
}

.playlist-stat {
    display: inline-block;
    background: #121212;
    border-radius: 20px;
    padding: 3px 10px;
    font-size: 11px;
    color: #B3B3B3;
    margin: 2px 2px 2px 0;
}

/* ---- Track row ---- */
.track-row {
    display: flex;
    align-items: center;
    padding: 10px 16px;
    border-radius: 8px;
    transition: background 0.15s ease;
}

.track-row:hover {
    background: #282828;
}

/* ---- Algo badge ---- */
.algo-badge {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 500px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.05em;
}

/* ---- Hero stat ---- */
.hero-stat {
    text-align: center;
    padding: 24px 16px;
    background: #1E1E1E;
    border-radius: 16px;
    border: 1px solid #282828;
}

.hero-stat-value {
    font-size: 48px;
    font-weight: 800;
    color: #1DB954;
    line-height: 1;
    margin-bottom: 8px;
}

.hero-stat-label {
    font-size: 13px;
    color: #B3B3B3;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

/* ---- Score badge ---- */
.score-good { color: #1DB954; font-weight: 700; }
.score-mid  { color: #FFD700; font-weight: 700; }
.score-bad  { color: #FF4F4F; font-weight: 700; }

/* ---- Tooltip ---- */
.tooltip-hint {
    font-size: 11px;
    color: #666;
    font-style: italic;
    margin-top: 4px;
}

/* ---- Spinner ---- */
.stSpinner > div {
    border-color: #1DB954;
}

/* ---- Alert / info ---- */
.stAlert {
    border-radius: 12px;
    border-left: 4px solid #1DB954;
    background: #1A2E1A;
}
</style>
""", unsafe_allow_html=True)


render_sidebar_navigation()

# ---------------------------------------------------------------------------
# Landing page (shown when visiting /app.py directly)
# ---------------------------------------------------------------------------
from utils.styles import page_header

page_header(
    "Spotify music analytics",
    "Spotify Music Clusters",
    "Explore 10,000 Spotify tracks through clustering models based on 10 audio features.",
)

col1, col2, col3 = st.columns(3)
metrics = [
    ("10,000", "Tracks analyzed"),
    ("10", "Audio features"),
    ("4", "Clustering algorithms"),
]
for column, (value, label) in zip((col1, col2, col3), metrics):
    with column:
        st.markdown(
            f'<div class="metric-card"><div class="metric-card-value">{value}</div>'
            f'<div class="metric-card-label">{label}</div></div>',
            unsafe_allow_html=True,
        )

st.markdown('<div class="section-title">Clustering algorithms</div>', unsafe_allow_html=True)
algorithms = [
    ("K-Means", "Partition-based"),
    ("Gaussian Mixture Model", "Probabilistic"),
    ("Hierarchical Clustering", "Agglomerative"),
    ("DBSCAN", "Density-based"),
]
algorithm_cards = "".join(
    f'<article class="landing-algorithm-card"><div style="font-size:15px;font-weight:700;color:#F5F5F5;">'
    f'{name}</div><div style="font-size:12px;color:#A7A7A7;margin-top:6px;">'
    f'{approach}</div></article>'
    for name, approach in algorithms
)
st.markdown(
    f'<div class="landing-algorithm-grid">{algorithm_cards}</div>',
    unsafe_allow_html=True,
)

st.markdown('<div class="section-title">Explore the dashboard</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="surface-card" style="color:#A7A7A7;line-height:1.8;">'
    '<strong style="color:#F5F5F5;">Overview</strong> summarizes the dataset and clustering results. '
    '<strong style="color:#F5F5F5;">Playlist Explorer</strong> opens clusters as track collections. '
    '<strong style="color:#F5F5F5;">Cluster Analytics</strong> visualizes cluster structure. '
    '<strong style="color:#F5F5F5;">Model Comparison</strong> compares evaluation metrics. '
    '<strong style="color:#F5F5F5;">Cluster Prediction</strong> assigns a song to a cluster. '
    '<strong style="color:#F5F5F5;">Similar Songs</strong> finds tracks with related audio features.'
    '</div>',
    unsafe_allow_html=True,
)
