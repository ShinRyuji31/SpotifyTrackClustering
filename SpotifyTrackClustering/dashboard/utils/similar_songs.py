"""Content-based song similarity using the fitted K-Means preprocessing pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from .cluster_prediction import (
    FEATURES,
    load_kmeans_predictor,
    transform_raw_features,
)
from .data_loader import get_tracks_with_labels


@st.cache_resource(show_spinner="Preparing audio similarity index...")
def load_similarity_index() -> tuple[pd.DataFrame, np.ndarray, int]:
    """Load valid labeled tracks and transform their raw features once per app process."""
    tracks = get_tracks_with_labels("K-Means")
    if tracks is None or tracks.empty:
        raise FileNotFoundError("K-Means track metadata and saved labels are required.")

    required_columns = {"track_id", "label", *FEATURES}
    missing_columns = sorted(required_columns.difference(tracks.columns))
    if missing_columns:
        raise ValueError(f"K-Means track data is missing columns: {', '.join(missing_columns)}")

    track_ids = tracks["track_id"].astype("string")
    valid_ids = track_ids.notna() & track_ids.str.strip().ne("")
    raw_features = tracks.loc[:, list(FEATURES)].apply(pd.to_numeric, errors="coerce")
    raw_values = raw_features.to_numpy(dtype=np.float64, na_value=np.nan)
    valid_rows = valid_ids.to_numpy(dtype=bool) & np.isfinite(raw_values).all(axis=1)
    valid_positions = np.flatnonzero(valid_rows)
    excluded_rows = len(tracks) - len(valid_positions)
    if valid_positions.size == 0:
        raise ValueError("No tracks have a valid ID and all ten finite audio features.")

    valid_tracks = tracks.iloc[valid_positions].copy().reset_index(drop=True)
    valid_track_ids = track_ids.iloc[valid_positions].astype(str).to_numpy()
    if pd.Index(valid_track_ids).has_duplicates:
        raise ValueError("K-Means track data contains duplicate track_id values.")
    valid_tracks["track_id"] = valid_track_ids
    valid_tracks.loc[:, list(FEATURES)] = raw_values[valid_positions]

    model, pipeline = load_kmeans_predictor()
    transformed = transform_raw_features(valid_tracks.loc[:, list(FEATURES)], model, pipeline)
    matrix = transformed.to_numpy(dtype=np.float64, copy=True)
    finite_rows = np.isfinite(matrix).all(axis=1)
    excluded_rows += int((~finite_rows).sum())
    if not finite_rows.all():
        valid_tracks = valid_tracks.iloc[np.flatnonzero(finite_rows)].reset_index(drop=True)
        matrix = matrix[finite_rows]
    if valid_tracks.empty:
        raise ValueError("The fitted pipeline produced no finite feature vectors.")

    matrix.setflags(write=False)
    return valid_tracks, matrix, excluded_rows


def find_similar_songs(
    selected_track_id: str,
    tracks: pd.DataFrame,
    transformed_features: np.ndarray,
    top_n: int = 10,
) -> pd.DataFrame:
    """Return nearest tracks by Euclidean distance without restricting cluster labels."""
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")
    if "track_id" not in tracks.columns:
        raise ValueError("Track data must contain a 'track_id' column.")

    track_ids = tracks["track_id"].astype(str).to_numpy()
    if pd.Index(track_ids).has_duplicates:
        raise ValueError("Track data contains duplicate track_id values.")
    matrix = np.asarray(transformed_features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != len(tracks):
        raise ValueError("Transformed feature rows must match the track data.")
    if not np.isfinite(matrix).all():
        raise ValueError("Transformed features must contain only finite values.")

    selected_positions = np.flatnonzero(track_ids == str(selected_track_id))
    if selected_positions.size != 1:
        raise KeyError(f"Expected exactly one track with ID {selected_track_id!r}.")

    candidate_positions = np.flatnonzero(track_ids != str(selected_track_id))
    if candidate_positions.size == 0:
        return tracks.iloc[[]].copy().assign(rank=pd.Series(dtype="int64"),
                                             euclidean_distance=pd.Series(dtype="float64"))

    distances = np.linalg.norm(
        matrix[candidate_positions] - matrix[selected_positions[0]],
        axis=1,
    )
    if not np.isfinite(distances).all():
        raise ValueError("Euclidean distances contain non-finite values.")
    nearest_order = np.argsort(distances, kind="stable")[:top_n]
    nearest_positions = candidate_positions[nearest_order]
    recommendations = tracks.iloc[nearest_positions].copy().reset_index(drop=True)
    recommendations.insert(0, "rank", np.arange(1, len(recommendations) + 1))
    recommendations["euclidean_distance"] = distances[nearest_order]
    return recommendations


def format_song_option(track: pd.Series) -> str:
    """Format a searchable song option with metadata and its unique track ID."""
    title_text = display_track_value(track.get("track_name"), "Untitled track")
    artist_text = display_track_value(track.get("artists"), "Unknown artist")
    return f"{title_text} — {artist_text} [{track['track_id']}]"


def display_track_value(value: object, fallback: str) -> str:
    """Render optional scalar track metadata without failing on pandas missing values."""
    if pd.isna(value):
        return fallback
    text = str(value).strip()
    return text if text else fallback
