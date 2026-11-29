"""
pages/3_cluster_analytics.py — Cluster Analytics with PCA scatter, radar charts, heatmaps.
"""
import sys
from pathlib import Path

_DASHBOARD = Path(__file__).resolve().parent.parent
if str(_DASHBOARD) not in sys.path:
    sys.path.insert(0, str(_DASHBOARD))

import numpy as np
import pandas as pd
import streamlit as st
from utils.data_loader import (
    ALGO_COLOR, ALGO_DISPLAY, ALGO_ICON, ALGORITHMS, FEATURES,
    get_pca_coords, get_tracks_with_labels, load_cluster_profile,
    load_labels,
)
from utils.navigation import render_sidebar_navigation
from utils.visualizations import (
    plot_cluster_sizes, plot_feature_bars, plot_heatmap, plot_pca_scatter,
    plot_radar,
)

st.set_page_config(
    page_title="Cluster Analytics — Music Clusters",
    page_icon="📈",
    layout="wide",
)
render_sidebar_navigation()

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }
.stApp { background-color: #121212; }
[data-testid="stSidebar"] { background-color: #000; border-right: 1px solid #282828; }
hr { border-color: #282828; }
</style>
""", unsafe_allow_html=True)

# ── Page Header ───────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-bottom: 32px;">
    <div style="font-size: 13px; color: #1DB954; font-weight: 600; 
                text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 8px;">
        Visualisasi
    </div>
    <h1 style="font-size: 42px; font-weight: 800; color: #FFFFFF; 
               letter-spacing: -0.04em; margin: 0 0 12px;">
        Cluster Analytics
    </h1>
    <p style="font-size: 16px; color: #B3B3B3; max-width: 700px; line-height: 1.6; margin: 0;">
        Eksplorasi distribusi klaster dalam ruang fitur audio menggunakan PCA 2D,
        profil radar, dan heatmap fitur.
    </p>
</div>
""", unsafe_allow_html=True)

# ── Algorithm Selector ────────────────────────────────────────────────────────
sel_col, _, _ = st.columns([2, 2, 2])
with sel_col:
    algo_options = {f"{ALGO_ICON[a]} {a}": a for a in ALGORITHMS}
    selected_name = st.selectbox(
        "Pilih Algoritma",
        options=list(algo_options.keys()),
        key="analytics_algo",
        label_visibility="visible",
    )
    algo = algo_options[selected_name]

color = ALGO_COLOR[algo]

# ── Load data ─────────────────────────────────────────────────────────────────
with st.spinner("Memuat data dan menghitung PCA..."):
    labels_df = load_labels(algo)
    profile_df = load_cluster_profile(algo)
    pca_result = get_pca_coords()

if labels_df is None:
    st.error(f"⚠️ Data label untuk {algo} tidak tersedia.")
    st.stop()

labels = labels_df["label"].to_numpy()
unique_labels = sorted(set(labels))
n_clusters = len([c for c in unique_labels if c != -1])
n_noise = int((labels == -1).sum()) if -1 in labels else 0

# Cluster stats header
c1, c2, c3 = st.columns(3)
with c1:
    st.metric("Algoritma", f"{ALGO_ICON[algo]} {algo}")
with c2:
    st.metric("Jumlah Klaster", n_clusters)
with c3:
    if algo == "DBSCAN":
        st.metric("Noise Points", f"{n_noise:,} ({100*n_noise/len(labels):.1f}%)")
    else:
        sil_map = {
            "K-Means": 0.1430, "GMM": 0.0085,
            "Hierarchical": 0.1748, "DBSCAN": 0.1205,
        }
        st.metric("Silhouette Score", f"{sil_map.get(algo, '—'):.4f}")

st.markdown("<br>", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📍 PCA Scatter", "🕸️ Radar Chart", "🗺️ Heatmap", "🥧 Distribusi"])

# ---- Tab 1: PCA Scatter ----
with tab1:
    st.markdown(f"""
    <div style="margin-bottom:16px;">
        <div style="font-size:11px;color:#B3B3B3;text-transform:uppercase;letter-spacing:0.1em;
                    font-weight:600;margin-bottom:4px;">PCA 2D Projection</div>
        <div style="font-size:14px;color:#666;">
            Proyeksi 10 dimensi fitur audio ke 2 dimensi menggunakan Principal Component Analysis.
            Setiap titik adalah satu lagu, warna menunjukkan klaster.
        </div>
    </div>
    """, unsafe_allow_html=True)

    if pca_result is None:
        st.warning("Data PCA tidak tersedia.")
    else:
        Z, explained_var = pca_result

        # Sample size slider
        sample_size = st.slider(
            "Jumlah sampel titik",
            min_value=1000,
            max_value=min(10000, len(labels)),
            value=5000,
            step=500,
            key="pca_sample",
            help="Kurangi jika rendering lambat",
        )

        fig_pca = plot_pca_scatter(Z, labels, algo, explained_var, sample_size=sample_size)
        st.plotly_chart(fig_pca, use_container_width=True)

        # PCA explained variance
        st.markdown(f"""
        <div style="background:#1A1A1A;border:1px solid #282828;border-radius:12px;
                    padding:16px;margin-top:8px;">
            <div style="font-size:12px;color:#B3B3B3;font-weight:600;text-transform:uppercase;
                        letter-spacing:0.08em;margin-bottom:8px;">Variansi yang Dijelaskan</div>
            <div style="display:flex;gap:24px;">
                <div>
                    <div style="font-size:24px;font-weight:800;color:#1DB954;">{explained_var[0]:.1f}%</div>
                    <div style="font-size:12px;color:#B3B3B3;">PC1</div>
                </div>
                <div>
                    <div style="font-size:24px;font-weight:800;color:#E8871E;">{explained_var[1]:.1f}%</div>
                    <div style="font-size:12px;color:#B3B3B3;">PC2</div>
                </div>
                <div>
                    <div style="font-size:24px;font-weight:800;color:#4A9EFF;">{explained_var[0]+explained_var[1]:.1f}%</div>
                    <div style="font-size:12px;color:#B3B3B3;">Total</div>
                </div>
            </div>
            <div style="font-size:11px;color:#555;margin-top:8px;">
                * PCA dihitung untuk visualisasi saja. Model clustering menggunakan semua 10 dimensi.
            </div>
        </div>
        """, unsafe_allow_html=True)

# ---- Tab 2: Radar Chart ----
with tab2:
    st.markdown(f"""
    <div style="margin-bottom:16px;">
        <div style="font-size:11px;color:#B3B3B3;text-transform:uppercase;letter-spacing:0.1em;
                    font-weight:600;margin-bottom:4px;">Profil Audio Radar</div>
        <div style="font-size:14px;color:#666;">
            Rata-rata fitur audio per klaster ditampilkan sebagai radar chart.
            Nilai dinormalisasi ke skala [0, 1] untuk perbandingan visual.
        </div>
    </div>
    """, unsafe_allow_html=True)

    if profile_df is None or profile_df.empty:
        st.warning("Profil klaster tidak tersedia.")
    else:
        # Cluster filter
        valid_clusters = [c for c in unique_labels if c != -1]
        if len(valid_clusters) > 1:
            selected_clusters = st.multiselect(
                "Filter klaster yang ditampilkan",
                options=valid_clusters,
                default=valid_clusters[:min(6, len(valid_clusters))],
                key="radar_filter",
            )
        else:
            selected_clusters = valid_clusters

        if not selected_clusters:
            st.info("Pilih minimal satu klaster.")
        else:
            fig_radar = plot_radar(profile_df, algo, selected_clusters)
            st.plotly_chart(fig_radar, use_container_width=True)

            st.markdown("""
            <div style="font-size:11px;color:#555;margin-top:4px;text-align:center;">
                Fitur: Danceability, Energy, Loudness, Speechiness, Acousticness, Instrumental, Liveness, Valence
            </div>
            """, unsafe_allow_html=True)

# ---- Tab 3: Heatmap ----
with tab3:
    st.markdown(f"""
    <div style="margin-bottom:16px;">
        <div style="font-size:11px;color:#B3B3B3;text-transform:uppercase;letter-spacing:0.1em;
                    font-weight:600;margin-bottom:4px;">Heatmap Profil Klaster</div>
        <div style="font-size:14px;color:#666;">
            Rata-rata fitur tiap klaster dalam skala z-score. Merah = di atas rata-rata, 
            Biru = di bawah rata-rata semua lagu.
        </div>
    </div>
    """, unsafe_allow_html=True)

    if profile_df is None or profile_df.empty:
        st.warning("Profil klaster tidak tersedia.")
    else:
        # Feature selector
        feat_options = [f for f in FEATURES if f in profile_df.columns]
        selected_feats = st.multiselect(
            "Fitur yang ditampilkan",
            options=feat_options,
            default=feat_options,
            key="heatmap_feats",
        )

        if not selected_feats:
            st.info("Pilih minimal satu fitur.")
        else:
            fig_hm = plot_heatmap(profile_df, algo, selected_feats)
            st.plotly_chart(fig_hm, use_container_width=True)

            # Feature bar chart
            st.markdown("<hr>", unsafe_allow_html=True)
            st.markdown("""
            <div style="font-size:14px;font-weight:600;color:#FFFFFF;margin-bottom:12px;">
                Perbandingan Fitur Tunggal
            </div>
            """, unsafe_allow_html=True)

            feat_col, _ = st.columns([2, 4])
            with feat_col:
                single_feat = st.selectbox(
                    "Pilih fitur",
                    options=feat_options,
                    index=1,  # default: energy
                    key="single_feat_select",
                )

            fig_bar = plot_feature_bars(profile_df, algo, single_feat)
            st.plotly_chart(fig_bar, use_container_width=True)

# ---- Tab 4: Distribution ----
with tab4:
    st.markdown(f"""
    <div style="margin-bottom:16px;">
        <div style="font-size:11px;color:#B3B3B3;text-transform:uppercase;letter-spacing:0.1em;
                    font-weight:600;margin-bottom:4px;">Distribusi Ukuran Klaster</div>
        <div style="font-size:14px;color:#666;">
            Jumlah lagu per klaster dari algoritma {algo}.
        </div>
    </div>
    """, unsafe_allow_html=True)

    if profile_df is None or profile_df.empty:
        st.warning("Profil klaster tidak tersedia.")
    else:
        d1, d2 = st.columns([1, 1])
        with d1:
            fig_donut = plot_cluster_sizes(profile_df, algo)
            st.plotly_chart(fig_donut, use_container_width=True)

        with d2:
            # Table
            if "klaster" in profile_df.columns:
                table_data = profile_df[["klaster", "jumlah_lagu"]].copy()
                table_data["persentase"] = (table_data["jumlah_lagu"] / table_data["jumlah_lagu"].sum() * 100).round(1)
                table_data.columns = ["Klaster", "Jumlah Lagu", "Persentase (%)"]
            else:
                table_data = profile_df[["jumlah_lagu"]].copy()
                table_data.index.name = "Klaster"
                table_data = table_data.reset_index()

            st.markdown("""
            <div style="font-size:14px;font-weight:600;color:#FFFFFF;margin-bottom:12px;margin-top:40px;">
                Tabel Ukuran Klaster
            </div>
            """, unsafe_allow_html=True)
            st.dataframe(
                table_data,
                use_container_width=True,
                hide_index=True,
            )

        # Note for DBSCAN
        if algo == "DBSCAN":
            st.info(f"""
            **Catatan DBSCAN:** {n_noise:,} lagu ({100*n_noise/len(labels):.1f}%) dikategorikan sebagai 
            **noise** (label -1) karena tidak memenuhi kriteria kepadatan minimum 
            (eps=1.4, min_samples=20). Noise tidak termasuk dalam klaster manapun.
            """)
