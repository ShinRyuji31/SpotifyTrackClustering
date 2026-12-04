"""Shared Spotify-inspired sidebar branding and text-based page navigation."""
from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

from utils.styles import inject_styles


def render_sidebar_navigation() -> None:
    """Render the same page links and sidebar branding on every dashboard page."""
    inject_styles()
    with st.sidebar:
        logo = Path(__file__).resolve().parent.parent / "assets" / "spotify_logo.webp"
        logo_data = base64.b64encode(logo.read_bytes()).decode("ascii")
        st.markdown(
            f"""
            <div class="nav-brand">
              <img src="data:image/webp;base64,{logo_data}" alt="Spotify">
              <div>
                <div class="nav-brand-title">Spotify Music Clusters</div>
                <div class="nav-brand-subtitle">Data Mining Project</div>
              </div>
            </div>
            <div style="height:24px"></div>
            <div class="sidebar-navigation-label">Navigation</div>
            """,
            unsafe_allow_html=True,
        )

        st.page_link("app.py", label="Home", icon=None)
        st.page_link("pages/1_home.py", label="Overview", icon=None)
        st.page_link("pages/2_playlist_explorer.py", label="Playlist Explorer", icon=None)
        st.page_link("pages/3_cluster_analytics.py", label="Cluster Analytics", icon=None)
        st.page_link("pages/4_model_comparison.py", label="Model Comparison", icon=None)
        st.page_link("pages/5_cluster_prediction.py", label="Cluster Prediction", icon=None)
        st.page_link("pages/6_similar_songs.py", label="Similar Songs", icon=None)
