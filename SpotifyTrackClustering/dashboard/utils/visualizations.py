"""
visualizations.py — Plotly chart helpers for the Spotify Clustering Dashboard.
All functions return Plotly figures ready for st.plotly_chart().
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# Color palettes
# ---------------------------------------------------------------------------
CLUSTER_COLORS = [
    "#1DB954", "#E8871E", "#4A9EFF", "#FF4F4F", "#B467FF",
    "#FFD700", "#00E5FF", "#FF69B4", "#7CFC00", "#FF8C00",
    "#9400D3", "#00CED1", "#FF1493", "#32CD32", "#DC143C",
]
NOISE_COLOR = "#555555"

PLOTLY_TEMPLATE = {
    "layout": {
        "paper_bgcolor": "#121212",
        "plot_bgcolor": "#1A1A1A",
        "font": {"color": "#FFFFFF", "family": "Inter, sans-serif"},
        "xaxis": {"gridcolor": "#2A2A2A", "linecolor": "#333"},
        "yaxis": {"gridcolor": "#2A2A2A", "linecolor": "#333"},
        "legend": {"bgcolor": "#1E1E1E", "bordercolor": "#333"},
        "colorway": CLUSTER_COLORS,
    }
}


def _apply_dark_theme(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="#121212",
        plot_bgcolor="#1A1A1A",
        font=dict(color="#FFFFFF", family="Inter, sans-serif", size=13),
        legend=dict(bgcolor="#1E1E1E", bordercolor="#333333", borderwidth=1),
    )
    fig.update_xaxes(gridcolor="#2A2A2A", linecolor="#444", showgrid=True)
    fig.update_yaxes(gridcolor="#2A2A2A", linecolor="#444", showgrid=True)
    return fig


def _cluster_color(cluster_id: int, is_noise: bool = False) -> str:
    if is_noise:
        return NOISE_COLOR
    return CLUSTER_COLORS[cluster_id % len(CLUSTER_COLORS)]


# ---------------------------------------------------------------------------
# PCA Scatter Plot
# ---------------------------------------------------------------------------
def plot_pca_scatter(
    Z: np.ndarray,
    labels: np.ndarray,
    algo_name: str,
    explained_variance: Optional[tuple] = None,
    sample_size: int = 5000,
) -> go.Figure:
    """Interactive PCA 2D scatter plot colored by cluster."""
    n = len(labels)
    if n > sample_size:
        idx = np.random.default_rng(42).choice(n, size=sample_size, replace=False)
        Z = Z[idx]
        labels = labels[idx]

    unique_labels = sorted(set(labels))
    fig = go.Figure()

    for label in unique_labels:
        mask = labels == label
        is_noise = label == -1
        color = _cluster_color(label, is_noise)
        name = "Noise (-1)" if is_noise else f"Klaster {label}"
        opacity = 0.4 if is_noise else 0.65

        fig.add_trace(go.Scatter(
            x=Z[mask, 0],
            y=Z[mask, 1],
            mode="markers",
            marker=dict(size=4, color=color, opacity=opacity),
            name=name,
            hovertemplate=f"<b>{name}</b><br>PC1: %{{x:.3f}}<br>PC2: %{{y:.3f}}<extra></extra>",
        ))

    xlab = f"PC1 ({explained_variance[0]:.1f}% variansi)" if explained_variance else "PC1"
    ylab = f"PC2 ({explained_variance[1]:.1f}% variansi)" if explained_variance else "PC2"

    fig.update_layout(
        title=dict(text=f"Proyeksi PCA 2D — {algo_name}", font=dict(size=18, color="#1DB954")),
        xaxis_title=xlab,
        yaxis_title=ylab,
        legend_title="Klaster",
        height=520,
        margin=dict(l=50, r=30, t=60, b=50),
    )
    return _apply_dark_theme(fig)


# ---------------------------------------------------------------------------
# Radar Chart (Audio Feature Profile)
# ---------------------------------------------------------------------------
RADAR_FEATURES = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence",
]
RADAR_LABELS = [
    "Danceability", "Energy", "Loudness", "Speechiness",
    "Acousticness", "Instrumental", "Liveness", "Valence",
]


def _normalize_for_radar(profile_df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Normalize scaled values to [0, 1] range for radar display."""
    sub = profile_df[features].copy()
    # Values are z-scores; shift to [0,1] using global min-max
    sub_min = sub.min().min()
    sub_max = sub.max().max()
    rng = sub_max - sub_min if sub_max > sub_min else 1
    return (sub - sub_min) / rng


def plot_radar(
    profile_df: pd.DataFrame,
    algo_name: str,
    selected_clusters: Optional[list[int]] = None,
) -> go.Figure:
    """Radar chart showing audio feature profile for each cluster."""
    if profile_df is None or profile_df.empty:
        return go.Figure()

    available_features = [f for f in RADAR_FEATURES if f in profile_df.columns]
    if not available_features:
        return go.Figure()

    normed = _normalize_for_radar(profile_df, available_features)
    labels = [RADAR_LABELS[RADAR_FEATURES.index(f)] for f in available_features]
    theta = labels + [labels[0]]  # close the polygon

    fig = go.Figure()

    if "klaster" in profile_df.columns:
        clusters = profile_df["klaster"].tolist()
    else:
        clusters = list(range(len(profile_df)))

    for i, cluster_id in enumerate(clusters):
        if selected_clusters is not None and cluster_id not in selected_clusters:
            continue
        if cluster_id == -1:
            continue  # skip noise cluster in radar

        values = normed.iloc[i][available_features].tolist()
        values = values + [values[0]]

        color = CLUSTER_COLORS[cluster_id % len(CLUSTER_COLORS)]
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=theta,
            fill="toself",
            name=f"Klaster {cluster_id}",
            line=dict(color=color, width=2),
            fillcolor=color.replace("#", "rgba(") + ",0.15)" if color.startswith("#") else color,
            opacity=0.85,
        ))

    fig.update_layout(
        polar=dict(
            bgcolor="#1A1A1A",
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                gridcolor="#2A2A2A",
                linecolor="#444",
                tickfont=dict(color="#999", size=10),
                showticklabels=True,
            ),
            angularaxis=dict(gridcolor="#333", linecolor="#444"),
        ),
        title=dict(text=f"Profil Audio — {algo_name}", font=dict(size=18, color="#1DB954")),
        showlegend=True,
        height=480,
        margin=dict(l=60, r=60, t=70, b=50),
    )
    fig.update_layout(paper_bgcolor="#121212", font=dict(color="#FFFFFF", family="Inter, sans-serif"))
    return fig


# ---------------------------------------------------------------------------
# Bar Chart: Cluster Feature Comparison
# ---------------------------------------------------------------------------
def plot_feature_bars(
    profile_df: pd.DataFrame,
    algo_name: str,
    feature: str = "energy",
) -> go.Figure:
    """Horizontal bar chart of a single feature across all clusters."""
    if profile_df is None or profile_df.empty or feature not in profile_df.columns:
        return go.Figure()

    if "klaster" in profile_df.columns:
        df_sorted = profile_df.sort_values(feature)
        x = df_sorted[feature].tolist()
        y = [f"Klaster {k}" for k in df_sorted["klaster"].tolist()]
        colors = [CLUSTER_COLORS[k % len(CLUSTER_COLORS)] if k != -1 else NOISE_COLOR
                  for k in df_sorted["klaster"].tolist()]
    else:
        df_sorted = profile_df.reset_index(drop=True)
        x = df_sorted[feature].tolist()
        y = [f"Klaster {i}" for i in range(len(df_sorted))]
        colors = [CLUSTER_COLORS[i % len(CLUSTER_COLORS)] for i in range(len(df_sorted))]

    fig = go.Figure(go.Bar(
        x=x, y=y,
        orientation="h",
        marker_color=colors,
        hovertemplate="<b>%{y}</b><br>" + f"{feature}: %{{x:.4f}}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=f"{feature.title()} per Klaster — {algo_name}", font=dict(size=16, color="#1DB954")),
        xaxis_title=feature,
        height=max(300, 60 * len(y)),
        margin=dict(l=100, r=30, t=50, b=40),
    )
    return _apply_dark_theme(fig)


# ---------------------------------------------------------------------------
# Metric comparison charts
# ---------------------------------------------------------------------------
def plot_metrics_line(eval_df: pd.DataFrame, algo_name: str) -> go.Figure:
    """Line chart of Silhouette / Davies-Bouldin / CH vs K for a single algorithm."""
    if eval_df is None or eval_df.empty:
        return go.Figure()

    metrics = [
        ("silhouette", "Silhouette (↑)", "#1DB954"),
        ("davies_bouldin", "Davies-Bouldin (↓)", "#E8871E"),
        ("calinski_harabasz", "Calinski-Harabasz (↑)", "#4A9EFF"),
    ]

    fig = make_subplots(rows=1, cols=3, subplot_titles=[m[1] for m in metrics])

    for col_idx, (metric, label, color) in enumerate(metrics, 1):
        if metric not in eval_df.columns:
            continue
        valid = eval_df.dropna(subset=[metric])
        fig.add_trace(
            go.Scatter(
                x=valid["jumlah_klaster"],
                y=valid[metric],
                mode="lines+markers",
                marker=dict(size=6, color=color),
                line=dict(color=color, width=2),
                name=label,
                showlegend=False,
                hovertemplate="K=%{x}<br>" + f"{metric}: %{{y:.4f}}<extra></extra>",
            ),
            row=1, col=col_idx,
        )

    fig.update_layout(
        title=dict(text=f"Metrik Evaluasi — {algo_name}", font=dict(size=18, color="#1DB954")),
        height=350,
        margin=dict(l=40, r=40, t=70, b=40),
    )
    return _apply_dark_theme(fig)


def plot_comparison_bars(comparison_df: pd.DataFrame, metric: str) -> go.Figure:
    """Grouped bar chart comparing algorithms on a given metric at their best K."""
    if comparison_df is None or comparison_df.empty:
        return go.Figure()

    algo_col = "algoritma"
    if algo_col not in comparison_df.columns or metric not in comparison_df.columns:
        return go.Figure()

    df = comparison_df[[algo_col, metric]].dropna()
    colors = ["#1DB954", "#E8871E", "#4A9EFF", "#FF4F4F"]

    fig = go.Figure(go.Bar(
        x=df[algo_col],
        y=df[metric],
        marker_color=colors[:len(df)],
        text=[f"{v:.4f}" for v in df[metric]],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>" + f"{metric}: %{{y:.4f}}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=metric.replace("_", " ").title(), font=dict(size=16, color="#1DB954")),
        yaxis_title=metric,
        height=360,
        margin=dict(l=40, r=30, t=60, b=40),
        showlegend=False,
    )
    return _apply_dark_theme(fig)


def plot_ranking_bar(ranking_df: pd.DataFrame) -> go.Figure:
    """Bar chart of average ranking scores (lower = better)."""
    if ranking_df is None or ranking_df.empty:
        return go.Figure()

    df = ranking_df.sort_values("rata_peringkat_total")
    colors = ["#1DB954" if i == 0 else "#555" for i in range(len(df))]

    fig = go.Figure(go.Bar(
        x=df["algoritma"],
        y=df["rata_peringkat_total"],
        marker_color=colors,
        text=[f"#{int(r)}" for r in df.get("peringkat_akhir", range(1, len(df)+1))],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Avg Rank: %{y:.3f}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text="Rata-rata Peringkat Algoritma (lebih kecil = lebih baik)", font=dict(size=16, color="#1DB954")),
        yaxis_title="Rata-rata Peringkat",
        yaxis_range=[0, max(df["rata_peringkat_total"]) * 1.3],
        height=380,
        margin=dict(l=40, r=30, t=60, b=40),
        showlegend=False,
    )
    return _apply_dark_theme(fig)


def plot_cluster_sizes(profile_df: pd.DataFrame, algo_name: str) -> go.Figure:
    """Donut chart of cluster sizes."""
    if profile_df is None or profile_df.empty or "jumlah_lagu" not in profile_df.columns:
        return go.Figure()

    if "klaster" in profile_df.columns:
        labels = [f"Klaster {k}" if k != -1 else "Noise" for k in profile_df["klaster"]]
        colors = [CLUSTER_COLORS[k % len(CLUSTER_COLORS)] if k != -1 else NOISE_COLOR
                  for k in profile_df["klaster"]]
    else:
        labels = [f"Klaster {i}" for i in range(len(profile_df))]
        colors = [CLUSTER_COLORS[i % len(CLUSTER_COLORS)] for i in range(len(profile_df))]

    fig = go.Figure(go.Pie(
        labels=labels,
        values=profile_df["jumlah_lagu"].tolist(),
        hole=0.5,
        marker=dict(colors=colors, line=dict(color="#121212", width=2)),
        hovertemplate="<b>%{label}</b><br>%{value} lagu (%{percent})<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=f"Distribusi Klaster — {algo_name}", font=dict(size=16, color="#1DB954")),
        height=380,
        paper_bgcolor="#121212",
        font=dict(color="#FFFFFF", family="Inter, sans-serif"),
        legend=dict(bgcolor="#1E1E1E", bordercolor="#333", borderwidth=1),
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def plot_heatmap(profile_df: pd.DataFrame, algo_name: str, features: list[str]) -> go.Figure:
    """Heatmap of cluster feature profiles (z-scores)."""
    if profile_df is None or profile_df.empty:
        return go.Figure()

    available = [f for f in features if f in profile_df.columns]
    if not available:
        return go.Figure()

    if "klaster" in profile_df.columns:
        y_labels = [f"Klaster {k}" if k != -1 else "Noise" for k in profile_df["klaster"]]
    else:
        y_labels = [f"Klaster {i}" for i in range(len(profile_df))]

    z = profile_df[available].values

    fig = go.Figure(go.Heatmap(
        z=z,
        x=available,
        y=y_labels,
        colorscale="RdBu_r",
        zmid=0,
        hovertemplate="<b>%{y} — %{x}</b><br>Nilai: %{z:.4f}<extra></extra>",
        colorbar=dict(
            title="Z-score",
            tickfont=dict(color="#FFFFFF"),
            titlefont=dict(color="#FFFFFF"),
        ),
    ))
    fig.update_layout(
        title=dict(text=f"Heatmap Profil Klaster — {algo_name}", font=dict(size=16, color="#1DB954")),
        height=max(350, 70 * len(y_labels) + 100),
        margin=dict(l=120, r=40, t=70, b=100),
    )
    fig.update_xaxes(tickangle=30, gridcolor="#2A2A2A", linecolor="#444")
    fig.update_yaxes(gridcolor="#2A2A2A", linecolor="#444")
    fig.update_layout(paper_bgcolor="#121212", plot_bgcolor="#1A1A1A",
                      font=dict(color="#FFFFFF", family="Inter, sans-serif"))
    return fig
