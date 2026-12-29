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
        (first, ":material/upload_file:", "Upload", "Register and reuse CSV datasets stored in the local project."),
        (second, ":material/analytics:", "Analyze", "Inspect real dataset quality, distributions, and column-level characteristics."),
        (third, ":material/model_training:", "Train", "Run classification or regression, tune parameters, and evaluate held-out data."),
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
        st.markdown("4. Evaluate and compare experiments linked to the same dataset.")
        st.markdown("5. Reuse a saved model for single-row or batch CSV predictions.")

    st.space("medium")
    with st.container(border=True):
        st.subheader("Local project storage", icon=":material/storage:")
        st.write(
            "Dataset records, experiment metadata, saved model paths, evaluation metrics, "
            "and prediction history are stored locally in the project database and artifact folders. "
            "No sample results are loaded automatically."
        )
