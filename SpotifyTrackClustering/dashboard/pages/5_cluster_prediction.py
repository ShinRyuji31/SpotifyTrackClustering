"""Predict a Spotify track's K-Means cluster from raw audio features."""
from __future__ import annotations

import html
import sys
from pathlib import Path
from uuid import uuid4

import pandas as pd
import streamlit as st

_DASHBOARD = Path(__file__).resolve().parent.parent
if str(_DASHBOARD) not in sys.path:
    sys.path.insert(0, str(_DASHBOARD))

from utils.cluster_prediction import (
    FEATURES,
    FEATURE_LABELS,
    FEATURE_RANGES,
    cluster_signature,
    load_cluster_context,
    load_kmeans_predictor,
    predict_cluster,
    validate_prediction_input,
)
from utils.navigation import render_sidebar_navigation

st.set_page_config(
    page_title="Cluster Prediction — Music Clusters",
    page_icon=None,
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
.prediction-card {
    background: linear-gradient(135deg, #17351f 0%, #1E1E1E 72%);
    border: 1px solid #1DB95466;
    border-left: 5px solid #1DB954;
    border-radius: 16px;
    padding: 24px;
    margin: 12px 0 20px;
}
</style>
""", unsafe_allow_html=True)

if "prediction_result" not in st.session_state:
    st.session_state["prediction_result"] = None
if "predicted_songs" not in st.session_state:
    st.session_state["predicted_songs"] = []

st.markdown("""
<div style="margin-bottom:28px;">
  <div style="font-size:13px;color:#1DB954;font-weight:600;text-transform:uppercase;
              letter-spacing:.1em;margin-bottom:8px;">K-Means · K=6</div>
  <h1 style="font-size:42px;font-weight:800;color:#FFFFFF;letter-spacing:-.04em;margin:0 0 12px;">
    Cluster Prediction
  </h1>
  <p style="font-size:16px;color:#B3B3B3;max-width:760px;line-height:1.6;margin:0;">
    Enter a song's original audio features to find its closest existing K-Means cluster.
    Values are transformed with the fitted training pipeline; no model is retrained.
  </p>
</div>
""", unsafe_allow_html=True)

model, pipeline = load_kmeans_predictor()
interpretations, profiles, raw_means = load_cluster_context()

with st.form("cluster_prediction_form"):
    st.markdown("### A. Song Information")
    title_col, artist_col = st.columns(2)
    with title_col:
        title = st.text_input("Song Title *", key="prediction_title", max_chars=200)
    with artist_col:
        artist = st.text_input("Artist *", key="prediction_artist", max_chars=200)
    album_col, genre_col = st.columns(2)
    with album_col:
        album = st.text_input("Album Name (optional)", key="prediction_album", max_chars=200)
    with genre_col:
        genre = st.text_input("Genre (optional)", key="prediction_genre", max_chars=100)

    st.markdown("### B. Audio Features")
    st.caption("Enter original values—not standardized values. Fields marked with * are required.")

    feature_values: dict[str, float] = {}
    feature_cols = st.columns(2)
    input_specs = [
        ("danceability", "Danceability", 0.58, "How suitable the track is for dancing (0–1)."),
        ("energy", "Energy", 0.67, "Perceived intensity and activity (0–1)."),
        ("loudness", "Loudness (dB)", -7.2, "Track loudness in decibels; the source dataset spans about -49.5 to 4.5 dB."),
        ("speechiness", "Speechiness", 0.05, "Presence of spoken words (0–1)."),
        ("acousticness", "Acousticness", 0.19, "Confidence the track is acoustic (0–1)."),
        ("instrumentalness", "Instrumentalness", 0.0, "Likelihood the track contains no vocals (0–1)."),
        ("liveness", "Liveness", 0.13, "Likelihood the track was performed live (0–1)."),
        ("valence", "Valence", 0.47, "Musical positivity or mood (0–1)."),
        ("tempo", "Tempo (BPM)", 122.0, "Estimated beats per minute (must be positive)."),
        ("duration_ms", "Duration (milliseconds)", 213_000.0, "Track length in milliseconds (positive; source dataset maximum is 5,237,295 ms)."),
    ]

    for index, (name, label, default, help_text) in enumerate(input_specs):
        minimum, maximum = FEATURE_RANGES[name]
        with feature_cols[index % 2]:
            if name in {"loudness", "tempo", "duration_ms"}:
                value = st.number_input(
                    label,
                    min_value=minimum,
                    max_value=maximum,
                    value=default,
                    step=0.1 if name == "loudness" else (1.0 if name == "tempo" else 1000.0),
                    format="%.1f" if name == "loudness" else "%.0f",
                    key=f"feature_{name}",
                    help=help_text,
                )
            else:
                value = st.slider(
                    label,
                    min_value=0.0,
                    max_value=1.0,
                    value=default,
                    step=0.01,
                    key=f"feature_{name}",
                    help=help_text,
                )
        feature_values[name] = value

    st.markdown("### C. Predict Cluster")
    submitted = st.form_submit_button("Predict Cluster", type="primary", key="predict_cluster")

if submitted:
    st.session_state["prediction_result"] = None
    errors = validate_prediction_input(title, artist, feature_values)
    if errors:
        for error in errors:
            st.error(error)
    else:
        cluster_id, transformed, model_label, centroid_distances = predict_cluster(
            feature_values, model, pipeline
        )
        st.session_state["prediction_result"] = {
            "title": title.strip(),
            "artist": artist.strip(),
            "album": album.strip(),
            "genre": genre.strip(),
            "features": {name: float(feature_values[name]) for name in FEATURES},
            "cluster": cluster_id,
            "centroid_distances": centroid_distances,
            "closest_features": sorted(
                FEATURES,
                key=lambda name: abs(
                    float(transformed.iloc[0][name]) - model.cluster_centers_[model_label][FEATURES.index(name)]
                ),
            )[:3],
        }

result = st.session_state["prediction_result"]
if result is not None:
    cluster_id = result["cluster"]
    interpretation_rows = interpretations.loc[interpretations["klaster"] == cluster_id]
    profile_rows = profiles.loc[profiles["klaster"] == cluster_id]
    interpretation = interpretation_rows.iloc[0] if not interpretation_rows.empty else None
    profile = profile_rows.iloc[0] if not profile_rows.empty else None

    playlist_name = (
        str(interpretation["nama_playlist"])
        if interpretation is not None and "nama_playlist" in interpretation.index
        else f"Cluster {cluster_id}"
    )
    result["playlist_name"] = playlist_name
    traits = (
        str(interpretation["ciri_menonjol"])
        if interpretation is not None and "ciri_menonjol" in interpretation.index
        else ""
    )
    if not traits and profile is not None:
        profile_features = [
            (name, float(profile[name]))
            for name in FEATURES
            if name in profile.index
        ]
        top_features = sorted(profile_features, key=lambda item: abs(item[1]), reverse=True)[:3]
        traits = "; ".join(
            f"{FEATURE_LABELS[name]} {'above' if value > 0 else 'below'} dataset average (z={value:+.2f})"
            for name, value in top_features
        )
    count = (
        int(interpretation["jumlah_lagu"])
        if interpretation is not None and "jumlah_lagu" in interpretation.index
        else None
    )
    percentage = (
        float(interpretation["persen_lagu"])
        if interpretation is not None and "persen_lagu" in interpretation.index
        else None
    )
    if count is not None and percentage is not None:
        cluster_summary = f"{count:,} training tracks ({percentage:.2f}%) in this cluster"
    elif count is not None:
        cluster_summary = f"{count:,} training tracks in this cluster"
    else:
        cluster_summary = "Existing K-Means cluster"
    cluster_names = {}
    if {"klaster", "nama_playlist"}.issubset(interpretations.columns):
        cluster_names = {
            int(row["klaster"]): str(row["nama_playlist"])
            for _, row in interpretations.iterrows()
        }

    safe_title = html.escape(result["title"])
    safe_artist = html.escape(result["artist"])
    safe_album = html.escape(result["album"] or "Album not provided")
    safe_genre = html.escape(result["genre"] or "Genre not provided")
    safe_playlist = html.escape(playlist_name)
    st.markdown(f"""
    <div class="prediction-card">
      <div style="font-size:12px;color:#1DB954;font-weight:700;text-transform:uppercase;
                  letter-spacing:.12em;margin-bottom:8px;">Prediction result</div>
      <div style="font-size:27px;font-weight:800;color:#FFFFFF;">{safe_title}</div>
      <div style="font-size:15px;color:#B3B3B3;margin:4px 0 16px;">
        {safe_artist} · {safe_album} · {safe_genre}
      </div>
      <div style="font-size:30px;font-weight:800;color:#1DB954;">
        Cluster {cluster_id}: {safe_playlist}
      </div>
      <div style="font-size:13px;color:#B3B3B3;margin-top:8px;">
        {cluster_summary}
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.success(f"Prediction complete: **{result['title']}** by **{result['artist']}** → **Cluster {cluster_id}**.")

    if traits:
        st.markdown("#### Existing cluster interpretation")
        st.write(traits)
    if result["closest_features"]:
        nearest = ", ".join(FEATURE_LABELS[name] for name in result["closest_features"])
        st.caption(f"Among the 10 inputs, the closest feature values to this cluster centroid are: {nearest}.")

    st.markdown("#### Euclidean distance to all cluster centroids")
    st.caption("Lower distance means a nearer centroid; distances are not confidence scores.")
    nearest_centroid = result["centroid_distances"][0]
    nearest_centroid_name = cluster_names.get(
        nearest_centroid["cluster"], f"Cluster {nearest_centroid['cluster']}"
    )
    st.metric(
        "Nearest centroid",
        f"Cluster {nearest_centroid['cluster']}: {nearest_centroid_name}",
        f"distance {nearest_centroid['distance']:.3f}",
    )
    distance_rows = []
    for rank, item in enumerate(result["centroid_distances"], start=1):
        distance_cluster = item["cluster"]
        distance_rows.append({
            "Rank": rank,
            "Cluster": (
                f"Cluster {distance_cluster}: "
                f"{cluster_names.get(distance_cluster, f'Cluster {distance_cluster}')}"
            ),
            "Euclidean distance": item["distance"],
        })
    distance_table = pd.DataFrame(distance_rows)
    st.dataframe(distance_table, use_container_width=True, hide_index=True)

    result_rows = []
    raw_cluster = None
    if raw_means is not None and "klaster" in raw_means.columns:
        raw_rows = raw_means.loc[raw_means["klaster"] == cluster_id]
        if not raw_rows.empty:
            raw_cluster = raw_rows.iloc[0]
    for name in FEATURES:
        result_rows.append({
            "Audio feature": FEATURE_LABELS[name],
            "Your input": result["features"][name],
            "Cluster average": (
                float(raw_cluster[name])
                if raw_cluster is not None and name in raw_cluster.index
                else None
            ),
        })
    st.markdown("#### Audio features and cluster characteristics")
    st.dataframe(pd.DataFrame(result_rows), use_container_width=True, hide_index=True)

    if profile is not None:
        st.caption("Cluster profile values are means in the standardized training feature space.")

    signature = cluster_signature(result)
    duplicate = any(
        song.get("signature") == signature
        for song in st.session_state["predicted_songs"]
    )
    already_added = bool(result.get("added_to_collection"))
    if duplicate and not already_added:
        st.info("This song and feature set are already in your temporary collection.")
    if st.button(
        "Add to My Predicted Songs",
        key="add_predicted_song",
        disabled=already_added or duplicate,
    ):
        saved_song = dict(result)
        saved_song["id"] = uuid4().hex
        saved_song["signature"] = signature
        st.session_state["predicted_songs"].append(saved_song)
        result["added_to_collection"] = True
        st.success("Added to your temporary collection.")

st.markdown("---")
st.markdown("### My Predicted Songs")
st.caption("This collection exists only for this Streamlit session and does not change the dataset.")

if not st.session_state["predicted_songs"]:
    st.info("No predictions added yet.")
else:
    collection_cols = st.columns(2)
    for index, song in enumerate(st.session_state["predicted_songs"]):
        with collection_cols[index % 2]:
            st.markdown(
                f"**{song['title']}** — {song['artist']}  \n"
                f"Cluster {song['cluster']}: {song['playlist_name']}"
            )
            if st.button("Remove", key=f"remove_song_{song['id']}"):
                st.session_state["predicted_songs"] = [
                    saved for saved in st.session_state["predicted_songs"]
                    if saved["id"] != song["id"]
                ]
                st.rerun()
