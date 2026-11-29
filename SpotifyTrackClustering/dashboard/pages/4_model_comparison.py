"""
pages/4_model_comparison.py — Compare all 4 clustering algorithms.
"""
import sys
from pathlib import Path

_DASHBOARD = Path(__file__).resolve().parent.parent
if str(_DASHBOARD) not in sys.path:
    sys.path.insert(0, str(_DASHBOARD))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from utils.data_loader import (
    ALGO_COLOR, ALGO_DISPLAY, ALGO_ICON, ALGORITHMS,
    get_best_algo_metrics, load_comparison_per_k, load_comparison_ranking,
    load_dbscan_summary, load_evaluation,
)
from utils.navigation import render_sidebar_navigation
from utils.visualizations import (
    _apply_dark_theme, CLUSTER_COLORS,
    plot_metrics_line, plot_ranking_bar,
)

st.set_page_config(
    page_title="Model Comparison — Music Clusters",
    page_icon="⚡",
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
[data-testid="stMetric"] {
    background: #1E1E1E; border: 1px solid #282828;
    border-radius: 12px; padding: 16px 20px;
}
[data-testid="stMetricLabel"] { color: #B3B3B3 !important; font-size: 11px !important;
    font-weight: 600 !important; text-transform: uppercase; letter-spacing: 0.08em; }
[data-testid="stMetricValue"] { color: #FFFFFF !important; font-weight: 700 !important; }
</style>
""", unsafe_allow_html=True)

# ── Page Header ───────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-bottom: 32px;">
    <div style="font-size: 13px; color: #1DB954; font-weight: 600; 
                text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 8px;">
        Evaluasi & Perbandingan
    </div>
    <h1 style="font-size: 42px; font-weight: 800; color: #FFFFFF; 
               letter-spacing: -0.04em; margin: 0 0 12px;">
        Model Comparison
    </h1>
    <p style="font-size: 16px; color: #B3B3B3; max-width: 700px; line-height: 1.6; margin: 0;">
        Perbandingan performa keempat algoritma clustering berdasarkan tiga metrik evaluasi.
        DBSCAN dilaporkan secara terpisah karena metodologi evaluasinya berbeda.
    </p>
</div>
""", unsafe_allow_html=True)

# ── Load data ─────────────────────────────────────────────────────────────────
with st.spinner("Memuat hasil perbandingan..."):
    algo_metrics = get_best_algo_metrics()
    ranking_df = load_comparison_ranking()
    per_k_df = load_comparison_per_k()
    dbscan_df = load_dbscan_summary()

# ── Winner Banner ─────────────────────────────────────────────────────────────
best_algo = "K-Means"
if ranking_df is not None and "algoritma" in ranking_df.columns:
    best_algo = ranking_df.sort_values("rata_peringkat_total").iloc[0]["algoritma"]

best_color = ALGO_COLOR.get(best_algo, "#1DB954")
best_icon = ALGO_ICON.get(best_algo, "🏆")
best_m = algo_metrics.get(best_algo, {})

st.markdown(f"""
<div style="background: linear-gradient(135deg, #0A2F14 0%, #1A1A1A 100%);
            border: 1px solid {best_color}44; border-left: 4px solid {best_color};
            border-radius: 16px; padding: 24px 28px; margin-bottom: 32px;
            display: flex; align-items: center; gap: 20px;">
    <div style="font-size: 48px;">{best_icon}</div>
    <div>
        <div style="font-size: 11px; color: {best_color}; font-weight: 700; 
                    text-transform: uppercase; letter-spacing: 0.15em; margin-bottom: 6px;">
            🏆 Algoritma Terbaik
        </div>
        <div style="font-size: 32px; font-weight: 800; color: #FFFFFF; 
                    letter-spacing: -0.03em; margin-bottom: 6px;">
            {best_algo}
        </div>
        <div style="font-size: 14px; color: #B3B3B3;">
            {ALGO_DISPLAY.get(best_algo, '')} · {best_m.get('n_clusters', '—')} klaster · 
            Silhouette: <strong style="color: {best_color};">{best_m.get('silhouette', '—')}</strong>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Metric Summary Table ──────────────────────────────────────────────────────
st.markdown("""
<div style="font-size:11px;color:#B3B3B3;font-weight:600;text-transform:uppercase;
            letter-spacing:0.1em;margin-bottom:16px;">
    Ringkasan Metrik (K Terbaik Masing-masing Algoritma)
</div>
""", unsafe_allow_html=True)

COMPARED_ALGOS = ["K-Means", "GMM", "Hierarchical"]

# Build comparison table (3 comparable algos)
table_rows = []
for algo in COMPARED_ALGOS:
    m = algo_metrics.get(algo, {})
    if not m.get("available"):
        continue
    rank = m.get("rank", "—")
    table_rows.append({
        "Algoritma": f"{ALGO_ICON[algo]} {algo}",
        "K Terbaik": m.get("n_clusters", "—"),
        "Silhouette ↑": m.get("silhouette", np.nan),
        "Davies-Bouldin ↓": m.get("davies_bouldin", np.nan),
        "Calinski-Harabasz ↑": m.get("calinski_harabasz", np.nan),
        "Peringkat": f"#{rank}" if isinstance(rank, int) else "—",
    })

if table_rows:
    comp_df = pd.DataFrame(table_rows)
    st.dataframe(
        comp_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Silhouette ↑": st.column_config.NumberColumn(format="%.4f"),
            "Davies-Bouldin ↓": st.column_config.NumberColumn(format="%.4f"),
            "Calinski-Harabasz ↑": st.column_config.NumberColumn(format="%.1f"),
        },
    )

# ── DBSCAN Separate Panel ──────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
dbscan_m = algo_metrics.get("DBSCAN", {})

st.markdown("""
<div style="background: #1A1515; border: 1px solid #FF4F4F44; border-left: 4px solid #FF4F4F;
            border-radius: 16px; padding: 20px 24px; margin-bottom: 24px;">
    <div style="font-size: 11px; color: #FF4F4F; font-weight: 700; text-transform: uppercase; 
                letter-spacing: 0.1em; margin-bottom: 8px;">🔍 DBSCAN — Dilaporkan Terpisah</div>
    <div style="font-size: 13px; color: #B3B3B3; line-height: 1.6;">
        DBSCAN tidak dapat dibandingkan secara langsung karena:
        <ul style="margin: 8px 0; padding-left: 20px; color: #B3B3B3;">
            <li>Jumlah klaster ditentukan otomatis oleh parameter (eps, min_samples), bukan dipilih</li>
            <li>Menghasilkan titik <strong>noise (-1)</strong> yang tidak termasuk klaster manapun</li>
            <li>Metrik evaluasi menyertakan noise sebagai klaster terpisah</li>
        </ul>
    </div>
""", unsafe_allow_html=True)

d1, d2, d3, d4, d5 = st.columns(5)
with d1:
    st.metric("Algoritma", "🔍 DBSCAN")
with d2:
    st.metric("eps", "1.4")
with d3:
    st.metric("min_samples", "20")
with d4:
    st.metric("Klaster", f"{dbscan_m.get('n_clusters', '—')}")
with d5:
    n_noise = dbscan_m.get("n_noise", 0)
    st.metric("Noise", f"{n_noise:,} ({100*n_noise/10000:.1f}%)")

d6, d7, d8 = st.columns(3)
with d6:
    st.metric("Silhouette", f"{dbscan_m.get('silhouette', '—')}")
with d7:
    st.metric("Davies-Bouldin", f"{dbscan_m.get('davies_bouldin', '—')}")
with d8:
    st.metric("Calinski-Harabasz", f"{dbscan_m.get('calinski_harabasz', '—'):.1f}" if isinstance(dbscan_m.get('calinski_harabasz'), float) else "—")

st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)

# ── Charts Section ────────────────────────────────────────────────────────────
st.markdown("""
<div style="font-size:11px;color:#B3B3B3;font-weight:600;text-transform:uppercase;
            letter-spacing:0.1em;margin-bottom:16px;">
    Visualisasi Perbandingan
</div>
""", unsafe_allow_html=True)

chart_tab1, chart_tab2, chart_tab3 = st.tabs(["🏆 Peringkat Akhir", "📈 Metrik per K", "📊 Perbandingan Bar"])

# ── Tab 1: Final Rankings ──
with chart_tab1:
    if ranking_df is not None:
        fig_rank = plot_ranking_bar(ranking_df)
        st.plotly_chart(fig_rank, use_container_width=True)

        # Ranking explanation
        st.markdown("""
        <div style="background:#1E1E1E;border:1px solid #282828;border-radius:12px;padding:16px;margin-top:8px;">
            <div style="font-size:13px;font-weight:700;color:#FFFFFF;margin-bottom:8px;">
                📐 Metodologi Peringkat
            </div>
            <div style="font-size:13px;color:#B3B3B3;line-height:1.7;">
                Peringkat dihitung dengan membandingkan K-Means, GMM (full covariance), 
                dan Hierarchical (ward linkage) pada K yang sama (K=2, K=6, K=10 — K terbaik masing-masing algoritma):
                <br><br>
                1. Untuk setiap K, ketiga algoritma diperingkat per metrik (Silhouette ↑, Davies-Bouldin ↓, Calinski-Harabasz ↑)<br>
                2. Rata-rata peringkat per metrik dihitung untuk setiap K<br>
                3. Rata-rata lintas K menjadi peringkat akhir (nilai terkecil = terbaik)<br>
                <br>
                DBSCAN tidak diikutsertakan dalam peringkat karena tidak mendukung pemilihan K yang sama.
            </div>
        </div>
        """, unsafe_allow_html=True)

        if ranking_df is not None:
            st.markdown("""
            <div style="font-size:14px;font-weight:600;color:#FFFFFF;margin:20px 0 12px;">
                Tabel Peringkat Detail
            </div>
            """, unsafe_allow_html=True)

            display_rank = ranking_df.copy()
            if "algoritma" in display_rank.columns:
                display_rank["algoritma"] = display_rank["algoritma"].apply(
                    lambda x: f"{ALGO_ICON.get(x, '📊')} {x}"
                )
            st.dataframe(display_rank, use_container_width=True, hide_index=True)
    else:
        st.warning("Data perbandingan peringkat tidak tersedia.")

# ── Tab 2: Metrics per K (line charts per algorithm) ──
with chart_tab2:
    st.markdown("""
    <div style="font-size:14px;color:#666;margin-bottom:20px;">
        Kurva evaluasi metrik terhadap jumlah klaster K, untuk setiap algoritma 
        (GMM: full covariance; Hierarchical: ward linkage).
    </div>
    """, unsafe_allow_html=True)

    algo_for_line = st.selectbox(
        "Pilih algoritma",
        options=ALGORITHMS,
        format_func=lambda a: f"{ALGO_ICON[a]} {a}",
        key="line_algo_sel",
    )

    eval_df = load_evaluation(algo_for_line)
    if eval_df is not None:
        fig_line = plot_metrics_line(eval_df, algo_for_line)
        st.plotly_chart(fig_line, use_container_width=True)

        # Mark the best K
        m = algo_metrics.get(algo_for_line, {})
        best_k = m.get("n_clusters")
        if best_k:
            st.info(f"**K terpilih untuk {algo_for_line}: K={best_k}** "
                    f"({'Titik siku Elbow' if algo_for_line == 'K-Means' else 'BIC terkecil' if algo_for_line == 'GMM' else 'Lonjakan terbesar dendrogram' if algo_for_line == 'Hierarchical' else 'Silhouette tertinggi'})")
    else:
        st.warning(f"Data evaluasi {algo_for_line} tidak tersedia.")

# ── Tab 3: Bar Comparison at Best K ──
with chart_tab3:
    if per_k_df is not None and not per_k_df.empty:
        st.markdown("""
        <div style="font-size:14px;color:#666;margin-bottom:20px;">
            Perbandingan metrik antara K-Means, GMM, dan Hierarchical pada nilai K yang sama.
        </div>
        """, unsafe_allow_html=True)

        k_options = sorted(per_k_df["K"].unique().tolist())
        selected_k = st.select_slider(
            "Pilih nilai K untuk perbandingan",
            options=k_options,
            key="compare_k_slider",
        )

        sub_df = per_k_df[per_k_df["K"] == selected_k].copy()

        # 3 metric bars side by side
        bc1, bc2, bc3 = st.columns(3)
        metrics_config = [
            ("silhouette", "Silhouette (↑ lebih baik)", True, bc1),
            ("davies_bouldin", "Davies-Bouldin (↓ lebih baik)", False, bc2),
            ("calinski_harabasz", "Calinski-Harabasz (↑ lebih baik)", True, bc3),
        ]

        for metric, label, higher_better, col in metrics_config:
            with col:
                if metric not in sub_df.columns:
                    continue
                sorted_df = sub_df.sort_values(metric, ascending=not higher_better)
                fig = go.Figure(go.Bar(
                    x=sorted_df["algoritma"],
                    y=sorted_df[metric].round(4),
                    marker_color=[ALGO_COLOR.get(a, "#555") for a in sorted_df["algoritma"]],
                    text=[f"{v:.4f}" for v in sorted_df[metric]],
                    textposition="outside",
                    hovertemplate="<b>%{x}</b><br>" + f"{metric}: %{{y:.4f}}<extra></extra>",
                ))
                fig.update_layout(
                    title=dict(text=label, font=dict(size=13, color="#1DB954")),
                    height=320,
                    margin=dict(l=20, r=20, t=50, b=40),
                    showlegend=False,
                    yaxis=dict(range=[0, sorted_df[metric].max() * 1.3] if higher_better
                               else [0, sorted_df[metric].max() * 1.3]),
                )
                _apply_dark_theme(fig)
                st.plotly_chart(fig, use_container_width=True)

        # Ranking at this K
        rank_cols = [c for c in sub_df.columns if c.startswith("peringkat_") and c != "rata_peringkat_K"]
        if "rata_peringkat_K" in sub_df.columns:
            st.markdown(f"""
            <div style="font-size:14px;font-weight:600;color:#FFFFFF;margin-top:12px;margin-bottom:8px;">
                Peringkat pada K={selected_k}
            </div>
            """, unsafe_allow_html=True)
            rank_display = sub_df[["algoritma", "silhouette", "davies_bouldin",
                                    "calinski_harabasz", "rata_peringkat_K"]].copy()
            rank_display = rank_display.round(4).sort_values("rata_peringkat_K")
            rank_display.columns = ["Algoritma", "Silhouette", "Davies-Bouldin",
                                     "Calinski-Harabasz", "Rata Peringkat"]
            st.dataframe(rank_display, use_container_width=True, hide_index=True)
    else:
        st.warning("Data perbandingan per-K tidak tersedia.")

st.markdown("<br>", unsafe_allow_html=True)
st.markdown("<hr>", unsafe_allow_html=True)

# ── Methodology Notes ─────────────────────────────────────────────────────────
with st.expander("📋 Catatan Metodologi & Metrik"):
    st.markdown("""
    ### Metrik Evaluasi

    | Metrik | Arah | Deskripsi |
    |--------|------|-----------|
    | **Silhouette Score** | ↑ lebih baik | Mengukur seberapa mirip satu objek dengan klasternya sendiri dibanding klaster lain. Rentang: [-1, 1] |
    | **Davies-Bouldin Index** | ↓ lebih baik | Rata-rata rasio antara dispersi intra-klaster dan jarak antar-klaster. Rentang: [0, ∞) |
    | **Calinski-Harabasz Index** | ↑ lebih baik | Rasio dispersi antar-klaster terhadap dispersi intra-klaster. Rentang: [0, ∞) |

    ### Pemilihan K Terbaik

    - **K-Means**: Metode Elbow — titik siku pada kurva Inertia (K=6)
    - **GMM**: BIC (Bayesian Information Criterion) terkecil (K=10, full covariance)
    - **Hierarchical**: Lonjakan jarak terbesar pada dendrogram (ward linkage, K=2)
    - **DBSCAN**: Parameter ditentukan melalui grid search (eps=1.4, min_samples=20)

    ### Preprocessing

    Semua fitur melalui pipeline:
    1. **Yeo-Johnson transform** untuk 5 fitur dengan skewness |>| 1 (loudness, speechiness, instrumentalness, liveness, duration_ms)
    2. **StandardScaler** (z-score normalization) untuk semua 10 fitur

    ### Catatan DBSCAN
    Metrik DBSCAN menyertakan noise (-1) sebagai klaster tersendiri dalam perhitungan,
    sehingga tidak langsung sebanding dengan algoritma lain yang tidak memiliki noise.
    """)
