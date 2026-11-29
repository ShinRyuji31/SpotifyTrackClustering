"""
data_loader.py — Cached data loading functions for the Spotify Clustering Dashboard.

All paths are relative to the project root (one level above the dashboard/ folder).
Call `set_data_root(path)` once at app start if needed; default = auto-detected.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Project root resolution
# ---------------------------------------------------------------------------
_THIS_FILE = Path(__file__).resolve()          # dashboard/utils/data_loader.py
_DEFAULT_ROOT = _THIS_FILE.parent.parent.parent  # SpotifyTrackClustering/

def _root() -> Path:
    """Return the data root directory (data/ subfolder of project root)."""
    root = Path(st.session_state.get("data_root", _DEFAULT_ROOT))
    return root / "data"

# ---------------------------------------------------------------------------
# Feature & metadata columns
# ---------------------------------------------------------------------------
FEATURES = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "duration_ms",
]
META_COLS = ["track_id", "artists", "album_name", "track_name", "track_genre", "popularity"]

ALGORITHMS = ["K-Means", "GMM", "Hierarchical", "DBSCAN"]
ALGO_DISPLAY = {
    "K-Means": "K-Means",
    "GMM": "Gaussian Mixture Model",
    "Hierarchical": "Hierarchical (Ward)",
    "DBSCAN": "DBSCAN",
}
ALGO_COLOR = {
    "K-Means": "#1DB954",
    "GMM": "#E8871E",
    "Hierarchical": "#4A9EFF",
    "DBSCAN": "#FF4F4F",
}
ALGO_ICON = {
    "K-Means": "🎯",
    "GMM": "🌊",
    "Hierarchical": "🌿",
    "DBSCAN": "🔍",
}

# ---------------------------------------------------------------------------
# Cluster interpretation / playlist names
# Loaded from interpretasi_klaster.csv when available; fallback to auto-names.
# ---------------------------------------------------------------------------
PLAYLIST_EMOJI = ["🔥", "🌙", "⚡", "🌿", "💃", "🎸", "🎹", "🌊", "🎺", "🎻"]

# ---------------------------------------------------------------------------
# Core loaders (all cached)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_dataset_bersih() -> pd.DataFrame:
    """Load track metadata.

    Priority:
    1. data/dataset_bersih_20.csv  — full 89k-row file (local only, not on GitHub)
    2. data/dataset_meta_10ribu.csv — 10k-row subset committed to GitHub
    """
    full_path = _root() / "dataset_bersih_20.csv"
    slim_path = _root() / "dataset_meta_10ribu.csv"
    path = full_path if full_path.exists() else slim_path
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["duration_min"] = (df["duration_ms"] / 60_000).round(2)
    return df


@st.cache_data(show_spinner=False)
def load_dataset_scaled() -> pd.DataFrame:
    """Load dataset_final_10ribu.csv (track_id + 10 scaled features, 10,000 rows)."""
    path = _root() / "dataset_final_10ribu.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_labels(algo: str) -> Optional[pd.DataFrame]:
    """Load *_label.csv for a given algorithm. Returns DataFrame[track_id, label] or None."""
    prefix_map = {
        "K-Means": "kmeans",
        "GMM": "gmm",
        "Hierarchical": "hierarchical",
        "DBSCAN": "dbscan",
    }
    prefix = prefix_map.get(algo)
    if prefix is None:
        return None
    path = _root() / f"{prefix}_label.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_cluster_profile(algo: str) -> Optional[pd.DataFrame]:
    """Load *_profil_klaster.csv. Returns DataFrame[klaster, jumlah_lagu, feat...]."""
    prefix_map = {
        "K-Means": "kmeans",
        "GMM": "gmm",
        "Hierarchical": "hierarchical",
        "DBSCAN": "dbscan",
    }
    prefix = prefix_map.get(algo)
    if prefix is None:
        return None
    path = _root() / f"{prefix}_profil_klaster.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_evaluation(algo: str) -> Optional[pd.DataFrame]:
    """Load *_evaluasi.csv for an algorithm."""
    prefix_map = {
        "K-Means": "kmeans",
        "GMM": "gmm",
        "Hierarchical": "hierarchical",
        "DBSCAN": "dbscan",
    }
    prefix = prefix_map.get(algo)
    if prefix is None:
        return None
    path = _root() / f"{prefix}_evaluasi.csv"
    if not path.exists():
        return None
    ev = pd.read_csv(path)
    # For GMM: filter to full covariance type (the best model line used for comparison)
    if algo == "GMM" and "parameter" in ev.columns:
        ev_full = ev[ev["parameter"].str.contains("kovarians=full")]
        if len(ev_full) > 0:
            return ev_full.sort_values("jumlah_klaster").reset_index(drop=True)
    # For Hierarchical: filter to ward linkage
    if algo == "Hierarchical" and "parameter" in ev.columns:
        ev_ward = ev[ev["parameter"].str.contains("linkage=ward")]
        if len(ev_ward) > 0:
            return ev_ward.sort_values("jumlah_klaster").reset_index(drop=True)
    return ev.sort_values("jumlah_klaster").reset_index(drop=True) if "jumlah_klaster" in ev.columns else ev


@st.cache_data(show_spinner=False)
def load_comparison_ranking() -> Optional[pd.DataFrame]:
    """Load perbandingan_peringkat.csv from data/. Returns ranking table or None."""
    path = _root() / "perbandingan_peringkat.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_comparison_per_k() -> Optional[pd.DataFrame]:
    """Load perbandingan_per_k.csv (metrics at each comparable K)."""
    path = _root() / "perbandingan_per_k.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_dbscan_summary() -> Optional[pd.DataFrame]:
    """Load perbandingan_dbscan.csv (DBSCAN standalone metrics)."""
    path = _root() / "perbandingan_dbscan.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_interpretasi() -> Optional[pd.DataFrame]:
    """Load interpretasi_klaster.csv (playlist names for best algorithm)."""
    path = _root() / "interpretasi_klaster.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Combined / derived data
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def get_tracks_with_labels(algo: str) -> Optional[pd.DataFrame]:
    """
    Merge scaled dataset + bersih metadata + cluster labels for a given algorithm.
    Returns DataFrame with columns:
      track_id, label, artists, album_name, track_name, track_genre, popularity,
      duration_ms, duration_min, + raw audio features (from dataset_bersih_20)
    """
    labels_df = load_labels(algo)
    bersih_df = load_dataset_bersih()
    if labels_df is None or bersih_df is None or bersih_df.empty:
        return None

    merged = labels_df.merge(bersih_df, on="track_id", how="left")
    return merged


@st.cache_data(show_spinner=False)
def get_pca_coords() -> Optional[tuple[np.ndarray, np.ndarray]]:
    """
    Compute PCA 2D projection of dataset_final_10ribu.csv (scaled features).
    Returns (Z, explained_variance_ratio) where Z.shape = (10000, 2).
    """
    from sklearn.decomposition import PCA
    df = load_dataset_scaled()
    if df is None or df.empty:
        return None
    X = df[FEATURES].to_numpy()
    pca = PCA(n_components=2, random_state=42)
    Z = pca.fit_transform(X)
    return Z, pca.explained_variance_ratio_ * 100


@st.cache_data(show_spinner=False)
def get_best_algo_metrics() -> dict:
    """
    Returns metrics for the best K of each algorithm (from their eval CSVs),
    plus cluster count and ranking info if available.
    """
    result = {}
    for algo in ALGORITHMS:
        labels_df = load_labels(algo)
        eval_df = load_evaluation(algo)
        if labels_df is None:
            result[algo] = {"available": False}
            continue

        labels = labels_df["label"].to_numpy()
        n_noise = int((labels == -1).sum()) if algo == "DBSCAN" else 0
        n_clusters = int(len(set(labels)) - (1 if -1 in labels else 0))

        metrics = {"available": True, "n_clusters": n_clusters, "n_noise": n_noise}

        if eval_df is not None:
            # Find the row for the actual K used
            row = eval_df[eval_df["jumlah_klaster"] == n_clusters]
            if len(row) > 0:
                r = row.iloc[0]
                metrics["silhouette"] = round(float(r.get("silhouette", np.nan)), 4)
                metrics["davies_bouldin"] = round(float(r.get("davies_bouldin", np.nan)), 4)
                metrics["calinski_harabasz"] = round(float(r.get("calinski_harabasz", np.nan)), 1)

        result[algo] = metrics

    # Add ranking if available
    ranking_df = load_comparison_ranking()
    if ranking_df is not None and "algoritma" in ranking_df.columns:
        for _, row in ranking_df.iterrows():
            a = row["algoritma"]
            if a in result:
                result[a]["rank"] = int(row.get("peringkat_akhir", 99))
                result[a]["avg_rank_score"] = round(float(row.get("rata_peringkat_total", 99)), 3)

    return result


def get_playlist_name(algo: str, cluster_id: int, profile_df: Optional[pd.DataFrame] = None) -> str:
    """Generate a descriptive playlist name based on cluster audio features."""
    if profile_df is None:
        return f"Playlist {cluster_id}"

    if "klaster" in profile_df.columns:
        row = profile_df[profile_df["klaster"] == cluster_id]
    else:
        row = profile_df.iloc[[cluster_id]] if cluster_id < len(profile_df) else None

    if row is None or len(row) == 0:
        return f"Playlist {cluster_id}"

    r = row.iloc[0]
    # Build name from dominant features (z-score based on scaled values)
    tags = []
    feat_vals = {f: float(r.get(f, 0)) for f in FEATURES if f in r.index}

    # Heuristic descriptors based on scaled feature values
    energy = feat_vals.get("energy", 0)
    dance = feat_vals.get("danceability", 0)
    valence = feat_vals.get("valence", 0)
    acoustic = feat_vals.get("acousticness", 0)
    instrumental = feat_vals.get("instrumentalness", 0)
    speech = feat_vals.get("speechiness", 0)
    tempo = feat_vals.get("tempo", 0)

    if energy > 0.5:
        tags.append("Energik")
    elif energy < -0.5:
        tags.append("Santai")

    if dance > 0.5:
        tags.append("Dance")
    elif acoustic > 0.5:
        tags.append("Akustik")

    if valence > 0.5:
        tags.append("Ceria")
    elif valence < -0.5:
        tags.append("Mellow")

    if instrumental > 0.8:
        tags.append("Instrumental")
    elif speech > 0.8:
        tags.append("Rap/Spoken")

    if tempo > 0.8:
        tags.append("BPM Tinggi")

    name = " · ".join(tags[:3]) if tags else f"Klaster {cluster_id}"
    return name


def format_duration(ms: float) -> str:
    """Format duration_ms to M:SS string."""
    try:
        total_seconds = int(ms / 1000)
        minutes = total_seconds // 60
        seconds = total_seconds % 60
        return f"{minutes}:{seconds:02d}"
    except (ValueError, TypeError):
        return "—"
