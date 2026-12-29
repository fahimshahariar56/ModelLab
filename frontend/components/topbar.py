import streamlit as st

from config.theme import is_dark, toggle_theme


def render_topbar(page: st.Page) -> None:
    with st.container(
        key="topbar",
        horizontal=True,
        wrap=False,
        horizontal_alignment="distribute",
        vertical_alignment="center",
        gap="small",
    ):
        st.caption(f"ModelLab  /  {page.title}")
        with st.container(
            horizontal=True,
            wrap=False,
            horizontal_alignment="right",
            vertical_alignment="center",
            gap="small",
            width="content",
        ):
            st.page_link(
                st.session_state.page_settings,
                label="Settings",
                icon=":material/settings:",
                width="content",
            )
            st.button(
                "Dark" if not is_dark() else "Light",
                icon=":material/dark_mode:" if not is_dark() else ":material/light_mode:",
                on_click=toggle_theme,
                key="topbar_theme_toggle",
                help="Switch interface theme",
                type="tertiary",
                width="content",
            )
