"""
pages/1_home.py — Home / Overview page of the Spotify Clustering Dashboard.
"""
import sys
from pathlib import Path

# Path setup
_DASHBOARD = Path(__file__).resolve().parent.parent
if str(_DASHBOARD) not in sys.path:
    sys.path.insert(0, str(_DASHBOARD))

import streamlit as st
from utils.data_loader import (
    ALGO_COLOR, ALGO_DISPLAY, ALGO_ICON, ALGORITHMS,
    get_best_algo_metrics, load_cluster_profile, load_dataset_bersih,
    load_interpretasi,
)
from utils.navigation import render_sidebar_navigation
from utils.visualizations import plot_cluster_sizes

st.set_page_config(
    page_title="Overview — Music Clusters",
    page_icon="📊",
    layout="wide",
)
render_sidebar_navigation()

# Re-inject CSS (pages need their own injection)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }
.stApp { background-color: #121212; }
[data-testid="stSidebar"] { background-color: #000; border-right: 1px solid #282828; }
[data-testid="stMetric"] {
    background: #1E1E1E; border: 1px solid #282828;
    border-radius: 12px; padding: 16px 20px; transition: border-color 0.2s;
}
[data-testid="stMetric"]:hover { border-color: #1DB954; }
[data-testid="stMetricLabel"] { color: #B3B3B3 !important; font-size: 11px !important; 
    font-weight: 600 !important; text-transform: uppercase; letter-spacing: 0.08em; }
[data-testid="stMetricValue"] { color: #FFFFFF !important; font-weight: 700 !important; }
hr { border-color: #282828; }
</style>
""", unsafe_allow_html=True)

# ── Page header ──────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-bottom: 32px;">
    <div style="font-size: 13px; color: #1DB954; font-weight: 600; 
                text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 8px;">
        Data Mining Project
    </div>
    <h1 style="font-size: 42px; font-weight: 800; color: #FFFFFF; 
               letter-spacing: -0.04em; margin: 0 0 12px;">
        Spotify Track Clustering
    </h1>
    <p style="font-size: 16px; color: #B3B3B3; max-width: 700px; line-height: 1.6; margin: 0;">
        Analisis klasterisasi 10.000 lagu Spotify menggunakan 10 fitur audio. 
        Setiap algoritma menghasilkan koleksi playlist unik berdasarkan karakteristik musik.
    </p>
</div>
""", unsafe_allow_html=True)

# ── Load data ─────────────────────────────────────────────────────────────────
with st.spinner("Memuat data..."):
    bersih_df = load_dataset_bersih()
    algo_metrics = get_best_algo_metrics()
    interpretasi_df = load_interpretasi()

n_tracks = 10_000
n_algos = 4
n_features = 10

# ── Hero stats ────────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"""
    <div class="hero-stat" style="background:#1E1E1E;border:1px solid #282828;border-radius:16px;padding:24px 16px;text-align:center;">
        <div style="font-size:48px;font-weight:800;color:#1DB954;line-height:1;margin-bottom:8px;">
            {n_tracks:,}
        </div>
        <div style="font-size:12px;color:#B3B3B3;font-weight:600;text-transform:uppercase;letter-spacing:0.08em;">
            Lagu Dianalisis
        </div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="hero-stat" style="background:#1E1E1E;border:1px solid #282828;border-radius:16px;padding:24px 16px;text-align:center;">
        <div style="font-size:48px;font-weight:800;color:#E8871E;line-height:1;margin-bottom:8px;">
            {n_algos}
        </div>
        <div style="font-size:12px;color:#B3B3B3;font-weight:600;text-transform:uppercase;letter-spacing:0.08em;">
            Algoritma Clustering
        </div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="hero-stat" style="background:#1E1E1E;border:1px solid #282828;border-radius:16px;padding:24px 16px;text-align:center;">
        <div style="font-size:48px;font-weight:800;color:#4A9EFF;line-height:1;margin-bottom:8px;">
            {n_features}
        </div>
        <div style="font-size:12px;color:#B3B3B3;font-weight:600;text-transform:uppercase;letter-spacing:0.08em;">
            Fitur Audio
        </div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    best_algo = "K-Means"
    for a, m in algo_metrics.items():
        if m.get("rank") == 1:
            best_algo = a
            break
    best_color = ALGO_COLOR.get(best_algo, "#1DB954")
    st.markdown(f"""
    <div class="hero-stat" style="background:#1E1E1E;border:1px solid #282828;border-radius:16px;padding:24px 16px;text-align:center;">
        <div style="font-size:28px;font-weight:800;color:{best_color};line-height:1;margin-bottom:8px;">
            {ALGO_ICON.get(best_algo, '🏆')} {best_algo}
        </div>
        <div style="font-size:12px;color:#B3B3B3;font-weight:600;text-transform:uppercase;letter-spacing:0.08em;">
            Algoritma Terbaik
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
st.markdown("<hr>", unsafe_allow_html=True)

# ── Algorithm summary cards ───────────────────────────────────────────────────
st.markdown("""
<div style="font-size:11px;color:#B3B3B3;font-weight:600;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:16px;">
    Ringkasan Algoritma
</div>
""", unsafe_allow_html=True)

cols = st.columns(4)
for i, algo in enumerate(ALGORITHMS):
    m = algo_metrics.get(algo, {})
    color = ALGO_COLOR[algo]
    icon = ALGO_ICON[algo]
    n_clust = m.get("n_clusters", "—")
    sil = m.get("silhouette")
    rank = m.get("rank")
    is_best = rank == 1
    border = f"2px solid {color}" if is_best else "1px solid #282828"

    with cols[i]:
        rank_badge = '<span aria-hidden="true"></span>'
        if rank:
            rank_badge = f'<span style="background:{color};color:#000;padding:2px 10px;border-radius:500px;font-size:10px;font-weight:700;">#{rank}</span>'

        sil_str = f"{sil:.4f}" if sil is not None else "—"
        noise_str = ""
        if algo == "DBSCAN":
            n_noise = m.get("n_noise", 0)
            noise_pct = round(100 * n_noise / 10000, 1)
            noise_str = f'<div style="font-size:11px;color:#FF4F4F;margin-top:4px;">Noise: {n_noise} lagu ({noise_pct}%)</div>'

        dbscan_note = ""
        if algo == "DBSCAN":
            dbscan_note = '<div style="font-size:10px;color:#666;margin-top:6px;">Dilaporkan terpisah</div>'

        st.markdown(f"""
        <div style="background:#1E1E1E;border:{border};border-radius:16px;padding:20px;
                    min-height:160px;transition:all 0.2s;">
            <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:12px;">
                <span style="font-size:22px;">{icon}</span>
                {rank_badge}
            </div>
            <div style="font-size:16px;font-weight:700;color:#FFFFFF;margin-bottom:4px;">{algo}</div>
            <div style="font-size:11px;color:{color};font-weight:600;text-transform:uppercase;
                        letter-spacing:0.08em;margin-bottom:12px;">{ALGO_DISPLAY[algo]}</div>
            <div style="font-size:13px;color:#B3B3B3;">
                <span style="color:#FFFFFF;font-weight:600;">{n_clust}</span> klaster
            </div>
            <div style="font-size:13px;color:#B3B3B3;">
                Silhouette: <span style="color:#FFFFFF;font-weight:600;">{sil_str}</span>
            </div>
            {noise_str}
            {dbscan_note}
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
st.markdown("<hr>", unsafe_allow_html=True)

# ── 10 Audio Features ────────────────────────────────────────────────────────
st.markdown("""
<div style="font-size:11px;color:#B3B3B3;font-weight:600;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:16px;">
    10 Fitur Audio yang Digunakan
</div>
""", unsafe_allow_html=True)

features_info = [
    ("🕺", "Danceability", "Seberapa cocok lagu untuk berdansa"),
    ("⚡", "Energy", "Intensitas dan kekuatan musik"),
    ("🔊", "Loudness", "Volume rata-rata dalam desibel"),
    ("🗣️", "Speechiness", "Kehadiran kata-kata yang diucapkan"),
    ("🎸", "Acousticness", "Tingkat akustik vs elektronik"),
    ("🎹", "Instrumentalness", "Kurangnya vokal"),
    ("🎤", "Liveness", "Kehadiran penonton/rekaman live"),
    ("😊", "Valence", "Kepositifan/keceriaan musik"),
    ("🥁", "Tempo", "Tempo dalam beats per minute (BPM)"),
    ("⏱️", "Duration", "Durasi lagu dalam milidetik"),
]

f_cols = st.columns(5)
for i, (emoji, name, desc) in enumerate(features_info):
    with f_cols[i % 5]:
        st.markdown(f"""
        <div style="background:#1A1A1A;border:1px solid #282828;border-radius:12px;
                    padding:14px;margin-bottom:12px;text-align:center;">
            <div style="font-size:24px;margin-bottom:6px;">{emoji}</div>
            <div style="font-size:13px;font-weight:700;color:#FFFFFF;margin-bottom:4px;">{name}</div>
            <div style="font-size:11px;color:#B3B3B3;line-height:1.4;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
st.markdown("<hr>", unsafe_allow_html=True)

# ── K-Means Playlist Preview (Best Algorithm) ─────────────────────────────────
st.markdown("""
<div style="font-size:11px;color:#B3B3B3;font-weight:600;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:4px;">
    Koleksi Playlist Terbaik
</div>
<div style="font-size:28px;font-weight:800;color:#FFFFFF;letter-spacing:-0.03em;margin-bottom:4px;">
    K-Means Playlists
</div>
<div style="font-size:14px;color:#B3B3B3;margin-bottom:20px;">
    Klaster dari algoritma terbaik · Diinterpretasi dari rata-rata fitur audio
</div>
""", unsafe_allow_html=True)

KMEANS_PLAYLISTS = [
    {"id": 0, "emoji": "🎤", "name": "Rap & Dance Floor", "desc": "Banyak ucapan/rap · Mudah diajak berdansa",
     "tracks": 1463, "bpm": 117, "energy": 0.65, "valence": 0.60, "dance": 0.71, "color": "#1DB954"},
    {"id": 1, "emoji": "⚡", "name": "Energik & Elektronik", "desc": "Keras · Energi tinggi · Elektronik",
     "tracks": 1871, "bpm": 142, "energy": 0.88, "valence": 0.39, "dance": 0.44, "color": "#E8871E"},
    {"id": 2, "emoji": "🌙", "name": "Tenang Instrumental", "desc": "Pelan · Akustik · Minim vokal",
     "tracks": 919, "bpm": 103, "energy": 0.22, "valence": 0.19, "dance": 0.36, "color": "#4A9EFF"},
    {"id": 3, "emoji": "🌿", "name": "Akustik Santai", "desc": "Tenang · Akustik · Sedikit ucapan",
     "tracks": 2039, "bpm": 115, "energy": 0.40, "valence": 0.41, "dance": 0.52, "color": "#B467FF"},
    {"id": 4, "emoji": "😊", "name": "Pop Ceria", "desc": "Ceria · Dance · Sedikit ucapan",
     "tracks": 2494, "bpm": 120, "energy": 0.74, "valence": 0.69, "dance": 0.66, "color": "#FFD700"},
    {"id": 5, "emoji": "🎹", "name": "Instrumental Panjang", "desc": "Instrumental · Durasi panjang · Elektronik",
     "tracks": 1214, "bpm": 127, "energy": 0.75, "valence": 0.36, "dance": 0.61, "color": "#00E5FF"},
]

pl_cols = st.columns(3)
for i, pl in enumerate(KMEANS_PLAYLISTS):
    with pl_cols[i % 3]:
        st.markdown(f"""
        <div style="background:#1E1E1E;border:1px solid #282828;border-radius:16px;
                    padding:20px;margin-bottom:16px;transition:all 0.2s;
                    border-top: 3px solid {pl['color']};">
            <div style="font-size:32px;margin-bottom:10px;">{pl['emoji']}</div>
            <div style="font-size:16px;font-weight:700;color:#FFFFFF;margin-bottom:4px;">
                {pl['name']}
            </div>
            <div style="font-size:11px;font-weight:600;color:#1DB954;text-transform:uppercase;
                        letter-spacing:0.08em;margin-bottom:12px;">K-Means · Klaster {pl['id']}</div>
            <div style="font-size:12px;color:#B3B3B3;margin-bottom:12px;">{pl['desc']}</div>
            <div style="display:flex;gap:8px;flex-wrap:wrap;">
                <span style="background:#121212;border-radius:20px;padding:4px 10px;
                             font-size:11px;color:#B3B3B3;">🥁 {pl['bpm']} BPM</span>
                <span style="background:#121212;border-radius:20px;padding:4px 10px;
                             font-size:11px;color:#B3B3B3;">⚡ {pl['energy']:.0%}</span>
                <span style="background:#121212;border-radius:20px;padding:4px 10px;
                             font-size:11px;color:#B3B3B3;">🎵 {pl['tracks']:,} lagu</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("""
<div style="text-align:center;margin-top:8px;">
    <div style="font-size:13px;color:#555;">
        👉 Buka <strong style="color:#1DB954;">Playlist Explorer</strong> di sidebar untuk menjelajahi lagu-lagu dalam setiap playlist
    </div>
</div>
""", unsafe_allow_html=True)
