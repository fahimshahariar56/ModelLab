from pathlib import Path

import streamlit as st

from config.theme import logo_path


def render_sidebar() -> None:
    with st.sidebar:
        asset_dir = Path(__file__).resolve().parents[1] / "assets"
        st.logo(
            logo_path(),
            size="large",
            icon_image=str(asset_dir / "logo-mark.svg"),
            icon_size="small",
        )
