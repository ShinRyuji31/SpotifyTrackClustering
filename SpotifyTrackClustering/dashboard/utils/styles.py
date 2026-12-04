"""Shared visual design system for the Streamlit dashboard."""
from pathlib import Path

import streamlit as st


PALETTE = {
    "background": "#121212",
    "surface": "#181818",
    "elevated": "#242424",
    "text": "#F5F5F5",
    "secondary": "#A7A7A7",
    "muted": "#737373",
    "green": "#1DB954",
    "green_hover": "#1ED760",
    "border": "#282828",
}


def inject_styles(extra_css: str = "") -> None:
    css_path = Path(__file__).resolve().parent.parent / "assets" / "styles.css"
    css = css_path.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}\n{extra_css}</style>", unsafe_allow_html=True)


def page_header(kicker: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <header class="page-header">
          <div class="page-kicker">{kicker}</div>
          <h1>{title}</h1>
          <p>{description}</p>
        </header>
        """,
        unsafe_allow_html=True,
    )
