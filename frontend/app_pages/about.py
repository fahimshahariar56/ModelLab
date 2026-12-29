import streamlit as st

from components.common import page_heading


def render_about() -> None:
    page_heading(
        "About",
        "ModelLab provides a focused interface for dataset analysis and ML experimentation.",
        ":material/info:",
    )

    first, second, third = st.columns(3, gap="large")
    cards = [
        (first, ":material/upload_file:", "Upload", "Load and validate a CSV dataset for the current session."),
        (second, ":material/analytics:", "Analyze", "Inspect data quality and column-level characteristics."),
        (third, ":material/model_training:", "Train", "Run classification or regression pipelines and record experiments."),
    ]
    for column, icon, title, body in cards:
        with column:
            with st.container(border=True):
                st.subheader(title, icon=icon)
                st.write(body)

    st.space("medium")
    with st.container(border=True):
        st.subheader("Workflow", icon=":material/route:")
        st.markdown("1. Upload a CSV dataset.")
        st.markdown("2. Review analysis and data-quality reports.")
        st.markdown("3. Select a target and train a model.")
        st.markdown("4. Evaluate and compare recorded experiments.")
