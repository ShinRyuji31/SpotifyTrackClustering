"""Shared Spotify-inspired sidebar branding and text-based page navigation."""
from __future__ import annotations

import base64
from pathlib import Path
from urllib.parse import urlsplit

import streamlit as st

from utils.styles import inject_styles


def render_sidebar_navigation() -> None:
    """Render the same page links and sidebar branding on every dashboard page."""
    project_root = Path(__file__).resolve().parents[2]
    pages = (
        ("app.py", "Home", "", "home.webp"),
        ("pages/1_home.py", "Overview", "home", "overview.webp"),
        ("pages/2_playlist_explorer.py", "Playlist Explorer", "playlist_explorer", "Headphone.webp"),
        ("pages/3_cluster_analytics.py", "Cluster Analytics", "cluster_analytics", "trajectorychart.webp"),
        ("pages/4_model_comparison.py", "Model Comparison", "model_comparison", "scale.webp"),
        ("pages/5_cluster_prediction.py", "Cluster Prediction", "cluster_prediction", "bulleyes.webp"),
        ("pages/6_similar_songs.py", "Similar Songs", "similar_songs", "magnifier.webp"),
    )
    current_route = urlsplit(st.context.url).path.strip("/").rsplit("/", 1)[-1]
    icon_css = []
    for _, _, href, icon_name in pages:
        icon_path = project_root / "icon" / icon_name
        icon_data = base64.b64encode(icon_path.read_bytes()).decode("ascii")
        selector = (
            '[data-testid="stSidebar"] [data-testid="stPageLink"] '
            f'a[href="{href}"]'
        )
        icon_css.append(
            f"""
            {selector}::before {{
              content: "";
              display: block;
              flex: 0 0 17px;
              width: 17px;
              height: 17px;
              margin-right: 11px;
              background-color: var(--muted);
              -webkit-mask: url("data:image/webp;base64,{icon_data}") center / contain no-repeat;
              mask: url("data:image/webp;base64,{icon_data}") center / contain no-repeat;
            }}
            {selector}:hover::before {{ background-color: var(--secondary); }}
            """
        )
        if href == current_route:
            icon_css.append(
                f"""
                {selector} {{
                  background: #203C28 !important;
                  color: var(--text) !important;
                  border-left: 3px solid var(--green) !important;
                }}
                {selector}::before {{ background-color: var(--green); }}
                """
            )

    inject_styles("\n".join(icon_css))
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
            <div class="sidebar-brand-nav-spacer"></div>
            <div class="sidebar-navigation-label">Navigation</div>
            """,
            unsafe_allow_html=True,
        )

        for page, label, _, _ in pages:
            st.page_link(page, label=label, icon=None)
