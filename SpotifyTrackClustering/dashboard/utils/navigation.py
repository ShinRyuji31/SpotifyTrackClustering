"""Shared Spotify-inspired sidebar branding and emoji page navigation."""
from __future__ import annotations

import streamlit as st


def render_sidebar_navigation() -> None:
    """Render the same page links and sidebar branding on every dashboard page."""
    with st.sidebar:
        st.markdown("""
        <div style="padding: 8px 0 24px 0; text-align: center;">
            <div style="font-size: 36px; margin-bottom: 8px;">🎵</div>
            <div style="font-size: 20px; font-weight: 800; color: #FFFFFF; letter-spacing: -0.03em;">
                Music Clusters
            </div>
            <div style="font-size: 11px; color: #1DB954; font-weight: 600;
                        text-transform: uppercase; letter-spacing: 0.15em; margin-top: 4px;">
                Data Mining Project
            </div>
        </div>
        <hr style="border-color: #282828; margin: 0 0 20px 0;">
        """, unsafe_allow_html=True)

        st.markdown("""
        <div style="font-size: 11px; color: #B3B3B3; text-transform: uppercase;
                    letter-spacing: 0.1em; font-weight: 600; margin-bottom: 8px;">
            Navigation
        </div>
        """, unsafe_allow_html=True)

        st.page_link("app.py", label="🏠  Home", icon=None)
        st.page_link("pages/1_home.py", label="📊  Overview", icon=None)
        st.page_link("pages/2_playlist_explorer.py", label="🎧  Playlist Explorer", icon=None)
        st.page_link("pages/3_cluster_analytics.py", label="📈  Cluster Analytics", icon=None)
        st.page_link("pages/4_model_comparison.py", label="⚡  Model Comparison", icon=None)
        st.page_link("pages/5_cluster_prediction.py", label="🎯  Cluster Prediction", icon=None)
        st.page_link("pages/6_similar_songs.py", label="🎵  Similar Songs", icon=None)

        st.markdown("""<hr style="border-color: #282828; margin: 20px 0;">""", unsafe_allow_html=True)

        st.markdown("""
        <div style="font-size: 11px; color: #555; text-align: center; line-height: 1.6;">
            4 clustering algorithms<br>
            10,000 Spotify tracks<br>
            10 audio features<br>
            <br>
            <span style="color: #1DB954;">●</span> K-Means &nbsp;
            <span style="color: #E8871E;">●</span> GMM<br>
            <span style="color: #4A9EFF;">●</span> Hierarchical &nbsp;
            <span style="color: #FF4F4F;">●</span> DBSCAN
        </div>
        """, unsafe_allow_html=True)
