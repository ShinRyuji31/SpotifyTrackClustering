"""Helpers for exporting existing playlist assignments as CSV."""
from __future__ import annotations

import pandas as pd

from .data_loader import FEATURES

_METADATA_COLUMNS = (
    "track_id",
    "track_name",
    "artists",
    "album_name",
    "track_genre",
    "popularity",
    "explicit",
    "key",
    "mode",
    "time_signature",
)

_ALGORITHM_FILENAMES = {
    "K-Means": "kmeans",
    "GMM": "gmm",
    "Hierarchical": "hierarchical",
    "DBSCAN": "dbscan",
}


def prepare_playlist_export(
    tracks: pd.DataFrame,
    cluster_id: int | None = None,
) -> pd.DataFrame:
    """Return original metadata/features and existing labels, without an index."""
    if "label" not in tracks.columns:
        raise ValueError("Playlist data must contain the existing 'label' column.")

    missing_features = [feature for feature in FEATURES if feature not in tracks.columns]
    if missing_features:
        raise ValueError(
            "Raw audio features are missing from playlist data: "
            + ", ".join(missing_features)
        )

    selected = tracks if cluster_id is None else tracks.loc[tracks["label"] == cluster_id]
    metadata_columns = [column for column in _METADATA_COLUMNS if column in selected.columns]
    export_columns = [*metadata_columns, "label", *FEATURES]
    return (
        selected.loc[:, export_columns]
        .rename(columns={"label": "cluster_id"})
        .reset_index(drop=True)
    )


def playlist_export_csv_bytes(
    tracks: pd.DataFrame,
    cluster_id: int | None = None,
) -> bytes:
    """Serialize a playlist selection as comma-delimited UTF-8-with-BOM CSV."""
    export_frame = prepare_playlist_export(tracks, cluster_id)
    return export_frame.to_csv(
        index=False,
        sep=",",
        lineterminator="\n",
    ).encode("utf-8-sig")


def playlist_export_filename(algo: str, cluster_id: int | None = None) -> str:
    """Return a descriptive, filesystem-safe CSV filename."""
    try:
        prefix = _ALGORITHM_FILENAMES[algo]
    except KeyError as error:
        raise ValueError(f"Unsupported clustering algorithm: {algo}") from error

    if cluster_id is None:
        return f"{prefix}_all_playlists.csv"
    if algo == "DBSCAN" and cluster_id == -1:
        return "dbscan_noise.csv"
    return f"{prefix}_cluster_{int(cluster_id)}.csv"
