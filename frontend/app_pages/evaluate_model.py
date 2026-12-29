import pandas as pd
import streamlit as st

from components.common import page_heading, page_link
from services.ml_service import fetch_experiments


def render_evaluate_model() -> None:
    page_heading(
        "Evaluate Model",
        "Review real metrics from completed experiments.",
        ":material/query_stats:",
    )

    experiments = fetch_experiments()
    if not experiments:
        st.info("No completed experiments are available to evaluate.")
        page_link("train", "Train a model", ":material/model_training:")
        return

    options = {
        f'{item.get("model_name", "Unknown")} · {item.get("experiment_id", "")[:8]}': item
        for item in reversed(experiments)
    }
    selected_label = st.selectbox("Experiment", list(options), key="evaluation_experiment")
    experiment = options[selected_label]
    metrics = experiment.get("metrics") or {}

    if not metrics:
        st.warning("This experiment does not contain recorded metrics.")
        return

    with st.grid("auto", min_column_width=180, gap="small"):
        for name, value in metrics.items():
            if isinstance(value, (int, float)):
                st.metric(name.replace("_", " ").title(), f"{value:.4f}", border=True)

    st.space("medium")
    left, right = st.columns([1, 1], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Experiment details", icon=":material/info:")
            st.dataframe(
                pd.DataFrame([{
                    "Model": experiment.get("model_name"),
                    "Task": experiment.get("model_type"),
                    "Dataset": experiment.get("dataset_name"),
                    "Created": experiment.get("created_at"),
                    "Model path": experiment.get("model_path"),
                }]),
                hide_index=True,
                alt="Metadata for the selected experiment",
            )
    with right:
        with st.container(border=True):
            st.subheader("Metrics", icon=":material/bar_chart:")
            st.dataframe(
                pd.DataFrame([metrics]),
                hide_index=True,
                alt="Metrics recorded by the selected experiment",
            )
