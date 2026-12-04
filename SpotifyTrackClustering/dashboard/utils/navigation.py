"""Shared Spotify-inspired sidebar branding and text-based page navigation."""
from __future__ import annotations

import streamlit as st
from pathlib import Path

from utils.styles import inject_styles


def render_sidebar_navigation() -> None:
    """Render the same page links and sidebar branding on every dashboard page."""
    inject_styles()
    with st.sidebar:
        logo = Path(__file__).resolve().parent.parent / "assets" / "spotify_logo.webp"
        brand_col, title_col = st.columns([1, 4])
        with brand_col:
            st.image(str(logo), width=36)
        with title_col:
            st.markdown(
                '<div class="nav-brand-title">Spotify Music Clusters</div>'
                '<div class="nav-brand-subtitle">Data Mining Project</div>',
                unsafe_allow_html=True,
            )

        st.page_link("app.py", label="Home", icon=None)
        st.page_link("pages/1_home.py", label="Overview", icon=None)
        st.page_link("pages/2_playlist_explorer.py", label="Playlist Explorer", icon=None)
        st.page_link("pages/3_cluster_analytics.py", label="Cluster Analytics", icon=None)
        st.page_link("pages/4_model_comparison.py", label="Model Comparison", icon=None)
        st.page_link("pages/5_cluster_prediction.py", label="Cluster Prediction", icon=None)
        st.page_link("pages/6_similar_songs.py", label="Similar Songs", icon=None)
