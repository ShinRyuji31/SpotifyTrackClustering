"""Recommend tracks with similar audio characteristics from the existing dataset."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

_DASHBOARD = Path(__file__).resolve().parent.parent
if str(_DASHBOARD) not in sys.path:
    sys.path.insert(0, str(_DASHBOARD))

from utils.cluster_prediction import FEATURES
from utils.data_loader import load_interpretasi
from utils.similar_songs import (
    find_similar_songs,
    format_song_option,
    display_track_value,
    load_similarity_index,
)
from utils.navigation import render_sidebar_navigation

st.set_page_config(
    page_title="Similar Songs — Music Clusters",
    page_icon=None,
    layout="wide",
)
render_sidebar_navigation()

st.markdown("""
<style>
.stApp { background-color: #121212; }
[data-testid="stSidebar"] { background-color: #000; border-right: 1px solid #282828; }
hr { border-color: #282828; }
</style>
""", unsafe_allow_html=True)

st.title("Similar Songs")
st.markdown(
    "Choose a track from the existing dataset to find songs with the closest "
    "10-feature audio profile. Recommendations use Euclidean distance after the "
    "saved training preprocessing pipeline; they do not measure genre or lyric similarity."
)

tracks, transformed_features, excluded_rows = load_similarity_index()
if excluded_rows:
    st.warning(
        f"{excluded_rows} dataset row(s) were omitted because their track ID or "
        "audio features were missing or invalid."
    )

track_positions = {
    track_id: position
    for position, track_id in enumerate(tracks["track_id"].astype(str))
}
track_ids = sorted(
    track_positions,
    key=lambda track_id: (
        str(tracks.iloc[track_positions[track_id]].get("track_name", "")).casefold(),
        str(tracks.iloc[track_positions[track_id]].get("artists", "")).casefold(),
        track_id,
    ),
)
cluster_names: dict[int, str] = {}
interpretations = load_interpretasi()
if (
    interpretations is not None
    and {"klaster", "nama_playlist"}.issubset(interpretations.columns)
):
    for _, interpretation in interpretations.iterrows():
        if pd.notna(interpretation["klaster"]) and pd.notna(interpretation["nama_playlist"]):
            cluster_names[int(interpretation["klaster"])] = str(interpretation["nama_playlist"])

st.caption("Type a title, artist, or track ID in the selector to search the dataset.")
selected_track_id = st.selectbox(
    "Select a song",
    options=track_ids,
    format_func=lambda track_id: format_song_option(
        tracks.iloc[track_positions[track_id]]
    ),
    key="similar_songs_track_id",
)
selected_position = track_positions[selected_track_id]
selected_track = tracks.iloc[selected_position]

selected_cluster = selected_track.get("label")
if pd.notna(selected_cluster):
    selected_cluster_id = int(selected_cluster)
    selected_cluster_name = cluster_names.get(selected_cluster_id)
    selected_cluster_text = f"Cluster {selected_cluster_id}"
    if selected_cluster_name:
        selected_cluster_text += f" · {selected_cluster_name}"
else:
    selected_cluster_text = "Cluster not available"

with st.container(border=True):
    title_col, artist_col, cluster_col = st.columns([2.2, 2, 3])
    with title_col:
        st.markdown("**Title**")
        st.write(display_track_value(selected_track.get("track_name"), "Untitled track"))
    with artist_col:
        st.markdown("**Artist**")
        st.write(display_track_value(selected_track.get("artists"), "Unknown artist"))
    with cluster_col:
        st.markdown("**Existing K-Means playlist**")
        st.write(selected_cluster_text)
    st.caption(f"Track ID: {selected_track_id}")

with st.expander("View the selected track's original audio features"):
    feature_table = pd.DataFrame(
        {
            "Audio feature": FEATURES,
            "Original value": [selected_track[feature] for feature in FEATURES],
        }
    )
    st.dataframe(feature_table, hide_index=True, use_container_width=True)

recommendations = find_similar_songs(
    selected_track_id,
    tracks,
    transformed_features,
    top_n=10,
)
st.subheader(f"Top {len(recommendations)} most similar songs")
if recommendations.empty:
    st.info("There are no other valid tracks to recommend.")
else:
    for _, recommendation in recommendations.iterrows():
        recommendation_cluster = recommendation.get("label")
        if pd.notna(recommendation_cluster):
            recommendation_cluster_id = int(recommendation_cluster)
            recommendation_cluster_text = f"Cluster {recommendation_cluster_id}"
            recommendation_cluster_name = cluster_names.get(recommendation_cluster_id)
            if recommendation_cluster_name:
                recommendation_cluster_text += f" · {recommendation_cluster_name}"
        else:
            recommendation_cluster_text = "Cluster not available"

        with st.container(border=True):
            rank_col, song_col, cluster_col, distance_col = st.columns(
                [0.55, 3.2, 2.4, 1.35]
            )
            with rank_col:
                st.markdown(f"### {int(recommendation['rank'])}")
            with song_col:
                title = display_track_value(recommendation.get("track_name"), "Untitled track")
                artist = display_track_value(recommendation.get("artists"), "Unknown artist")
                st.markdown(f"**{title}**")
                st.caption(
                    f"{artist} · "
                    f"Track ID: {recommendation['track_id']}"
                )
            with cluster_col:
                st.caption("Existing K-Means playlist")
                st.write(recommendation_cluster_text)
            with distance_col:
                st.metric(
                    "Euclidean distance",
                    f"{float(recommendation['euclidean_distance']):.6f}",
                )
