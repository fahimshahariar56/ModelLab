import streamlit as st


def page_heading(title: str, subtitle: str, icon: str) -> None:
    with st.container(key="page-heading"):
        st.title(title, icon=icon)
        st.caption(subtitle)


def empty_state(title: str, message: str, action_label: str | None = None, page=None) -> None:
    st.markdown(
        f'<div class="ml-empty"><h3>{title}</h3><p>{message}</p></div>',
        unsafe_allow_html=True,
    )
    if action_label and page is not None:
        st.page_link(page, label=action_label, icon=":material/arrow_forward:")


def page_link(page_key: str, label: str, icon: str) -> None:
    page = st.session_state.get(f"page_{page_key}")
    if page is not None:
        st.page_link(page, label=label, icon=icon)
