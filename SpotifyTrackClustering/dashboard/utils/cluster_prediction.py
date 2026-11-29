"""K-Means prediction helpers for raw Spotify audio feature values."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline

FEATURES = (
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "duration_ms",
)

FEATURE_LABELS = {
    "danceability": "Danceability",
    "energy": "Energy",
    "loudness": "Loudness (dB)",
    "speechiness": "Speechiness",
    "acousticness": "Acousticness",
    "instrumentalness": "Instrumentalness",
    "liveness": "Liveness",
    "valence": "Valence",
    "tempo": "Tempo (BPM)",
    "duration_ms": "Duration (ms)",
}

FEATURE_RANGES = {
    "danceability": (0.0, 1.0),
    "energy": (0.0, 1.0),
    "loudness": (-50.0, 5.0),
    "speechiness": (0.0, 1.0),
    "acousticness": (0.0, 1.0),
    "instrumentalness": (0.0, 1.0),
    "liveness": (0.0, 1.0),
    "valence": (0.0, 1.0),
    "tempo": (0.1, 300.0),
    "duration_ms": (1.0, 5_237_295.0),
}

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR = _PROJECT_ROOT / "data"


@st.cache_resource
def load_kmeans_predictor() -> tuple[KMeans, Pipeline]:
    """Load verified fitted K-Means and preprocessing artifacts from data/."""
    model_path = _DATA_DIR / "kmeans_model_terbaik.joblib"
    pipeline_path = _DATA_DIR / "pipeline_transformasi_scaling.joblib"
    for path in (model_path, pipeline_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required prediction artifact not found: {path}")

    model = joblib.load(model_path)
    pipeline = joblib.load(pipeline_path)
    if not isinstance(model, KMeans):
        raise TypeError(f"Expected a fitted sklearn KMeans model at {model_path}")
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"Expected a fitted sklearn Pipeline at {pipeline_path}")
    if model.n_clusters != 6:
        raise ValueError(f"Expected the verified K=6 model, found K={model.n_clusters}")
    if list(model.feature_names_in_) != list(FEATURES):
        raise ValueError("K-Means model feature order does not match the dashboard feature order")
    pipeline_features = list(getattr(pipeline, "feature_names_in_", ()))
    if pipeline_features != list(FEATURES):
        raise ValueError("Preprocessing pipeline feature order does not match K-Means")

    label_map = getattr(model, "cluster_label_map_", None)
    if label_map is None:
        label_map = {label: label for label in range(model.n_clusters)}
    if not isinstance(label_map, dict) or set(label_map) != set(range(model.n_clusters)):
        raise ValueError("K-Means cluster-label mapping must contain every model label")
    if set(label_map.values()) != set(range(model.n_clusters)):
        raise ValueError("K-Means cluster-label mapping is not a one-to-one mapping for clusters 0-5")

    return model, pipeline


@st.cache_data(show_spinner=False)
def load_cluster_context() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Load saved K-Means interpretations, standardized profiles, and raw means."""
    interpretation_path = _DATA_DIR / "interpretasi_klaster.csv"
    profile_path = _DATA_DIR / "kmeans_profil_klaster.csv"
    raw_means_path = _DATA_DIR / "interpretasi_nilai_asli.csv"

    for path in (interpretation_path, profile_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required K-Means cluster data not found: {path}")

    interpretation = pd.read_csv(interpretation_path)
    profile = pd.read_csv(profile_path)
    raw_means = pd.read_csv(raw_means_path) if raw_means_path.is_file() else None
    if raw_means is not None and "klaster" not in raw_means.columns:
        raw_means = raw_means.rename(columns={raw_means.columns[0]: "klaster"})

    if "klaster" not in interpretation.columns or "klaster" not in profile.columns:
        raise ValueError("K-Means interpretation/profile files must contain a 'klaster' column")
    return interpretation, profile, raw_means


def validate_prediction_input(
    title: str,
    artist: str,
    features: dict[str, float],
) -> list[str]:
    """Return user-facing validation errors for metadata and raw feature values."""
    errors = []
    if not title.strip():
        errors.append("Song Title is required.")
    if not artist.strip():
        errors.append("Artist is required.")

    missing_features = [name for name in FEATURES if name not in features]
    if missing_features:
        errors.append(f"Missing audio features: {', '.join(missing_features)}.")
        return errors

    for name in FEATURES:
        value = features[name]
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            errors.append(f"{FEATURE_LABELS[name]} must be a number.")
            continue
        if not np.isfinite(numeric_value):
            errors.append(f"{FEATURE_LABELS[name]} must be finite.")
            continue
        minimum, maximum = FEATURE_RANGES[name]
        if not minimum <= numeric_value <= maximum:
            errors.append(
                f"{FEATURE_LABELS[name]} must be between {minimum:g} and {maximum:g}."
            )
    return errors


def transform_raw_features(
    raw_frame: pd.DataFrame,
    model: KMeans,
    pipeline: Pipeline,
) -> pd.DataFrame:
    """Transform raw feature rows once and restore the fitted model's feature order."""
    if not raw_frame.columns.is_unique:
        raise ValueError("Raw feature columns must be unique")
    missing_features = [name for name in FEATURES if name not in raw_frame.columns]
    if missing_features:
        raise ValueError(f"Missing raw audio features: {', '.join(missing_features)}")

    model_features = list(model.feature_names_in_)
    if model_features != list(FEATURES):
        raise ValueError("K-Means model feature order does not match the prediction features")
    pipeline_features = list(getattr(pipeline, "feature_names_in_", ()))
    if pipeline_features != list(FEATURES):
        raise ValueError("Preprocessing pipeline feature order does not match K-Means")

    raw_ordered = raw_frame.loc[:, model_features]
    transformed = pipeline.transform(raw_ordered)
    if isinstance(transformed, pd.DataFrame):
        output_features = list(transformed.columns)
    else:
        output_features = list(pipeline.get_feature_names_out())
        transformed = pd.DataFrame(
            transformed,
            index=raw_ordered.index,
            columns=output_features,
        )
    if len(output_features) != len(FEATURES) or set(output_features) != set(FEATURES):
        raise ValueError("Preprocessing output features do not match K-Means training")
    return transformed.loc[:, model_features]


def predict_cluster(
    features: dict[str, float],
    model: KMeans,
    pipeline: Pipeline,
) -> tuple[int, pd.DataFrame, int, list[dict[str, int | float]]]:
    """Transform raw inputs once and return the predicted cluster and centroid distances."""
    raw_frame = pd.DataFrame(
        [{name: features[name] for name in FEATURES}],
        columns=FEATURES,
    )
    transformed = transform_raw_features(raw_frame, model, pipeline)

    model_label = int(model.predict(transformed)[0])
    label_map = getattr(model, "cluster_label_map_", None)
    if label_map is None:
        label_map = {label: label for label in range(model.n_clusters)}
    cluster_label = int(label_map[model_label])
    centroid_distances = model.transform(transformed)[0]
    distance_ranking = sorted(
        (
            {
                "cluster": int(label_map[label]),
                "distance": float(distance),
            }
            for label, distance in enumerate(centroid_distances)
        ),
        key=lambda item: item["distance"],
    )
    return cluster_label, transformed, model_label, distance_ranking


def cluster_signature(song: dict[str, Any]) -> tuple[Any, ...]:
    """Build a stable signature used to prevent duplicate collection entries."""
    metadata = tuple(
        str(song.get(field, "")).strip().casefold()
        for field in ("title", "artist", "album", "genre")
    )
    values = tuple(float(song["features"][name]) for name in FEATURES)
    return metadata + values
