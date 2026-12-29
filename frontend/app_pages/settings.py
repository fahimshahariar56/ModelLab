import streamlit as st

from components.common import page_heading
from config.theme import is_dark, toggle_theme
from services.ml_service import remove_all_experiments


def render_settings() -> None:
    page_heading(
        "Settings",
        "Configure appearance and manage session data.",
        ":material/settings:",
    )

    left, right = st.columns([1, 1], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Appearance", icon=":material/contrast:")
            st.caption(f'Current theme: {"Dark" if is_dark() else "Light"}')
            st.button(
                "Switch to dark mode" if not is_dark() else "Switch to light mode",
                icon=":material/dark_mode:" if not is_dark() else ":material/light_mode:",
                on_click=toggle_theme,
                key="settings_theme_toggle",
            )
    with right:
        with st.container(border=True):
            st.subheader("Session data", icon=":material/database:")
            st.caption("Remove the uploaded dataset held in this browser session.")
            if st.button("Clear uploaded dataset", icon=":material/delete:", key="clear_uploaded_dataset"):
                st.session_state.uploaded_dataset = None
                st.session_state.uploaded_dataset_name = ""
                st.success("Uploaded dataset cleared.")

    st.space("medium")
    with st.container(border=True):
        st.subheader("Experiment history", icon=":material/history:")
        st.caption("Clear experiment records stored by the ML tracking service.")
        if st.button("Clear experiment history", icon=":material/delete_sweep:", key="clear_experiment_history"):
            remove_all_experiments()
            st.success("Experiment history cleared.")
