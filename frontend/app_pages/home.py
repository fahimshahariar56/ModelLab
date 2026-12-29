import streamlit as st
import pandas as pd

from components.common import page_heading, page_link


def render_home() -> None:
    page_heading(
        "Home",
        "Monitor datasets, experiments, and saved model activity.",
        ":material/home:",
    )

    from services.ml_service import fetch_experiments

    dataset = st.session_state.get("uploaded_dataset")
    experiments = fetch_experiments()
    dataset_count = 1 if isinstance(dataset, pd.DataFrame) else 0
    model_names = {
        experiment.get("model_name")
        for experiment in experiments
        if experiment.get("model_name")
    }

    best_value = None
    best_label = None
    for experiment in experiments:
        metrics = experiment.get("metrics") or {}
        candidates = (
            ("Accuracy", metrics.get("accuracy")),
            ("R2 score", metrics.get("r2_score")),
        )
        for label, value in candidates:
            if isinstance(value, (int, float)) and (best_value is None or value > best_value):
                best_value = float(value)
                best_label = label

    with st.grid("auto", min_column_width=180, gap="small"):
        st.metric("Datasets", str(dataset_count), border=True)
        st.metric("Experiments", str(len(experiments)), border=True)
        st.metric("Models trained", str(len(model_names)), border=True)
        st.metric(
            "Best recorded score",
            f"{best_value:.3f}" if best_value is not None else "No results",
            help=best_label or "Complete an experiment to record a metric.",
            border=True,
        )

    st.space("medium")
    workspace, actions = st.columns([1.5, 1], gap="large")
    with workspace:
        with st.container(border=True):
            st.subheader("Recent experiments", icon=":material/history:")
            if not experiments:
                st.info("No experiments have been recorded yet.")
            else:
                recent = sorted(
                    experiments,
                    key=lambda item: item.get("created_at", ""),
                    reverse=True,
                )[:8]
                rows = [
                    {
                        "Experiment": item.get("experiment_id", "")[:8],
                        "Model": item.get("model_name", ""),
                        "Task": item.get("model_type", ""),
                        "Dataset": item.get("dataset_name", ""),
                        "Created": item.get("created_at", ""),
                    }
                    for item in recent
                ]
                st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Recent real ML experiments")

    with actions:
        with st.container(border=True):
            st.subheader("Next actions", icon=":material/route:")
            page_link("upload", "Upload a dataset", ":material/upload_file:")
            page_link("analysis", "Analyze the dataset", ":material/analytics:")
            page_link("train", "Configure training", ":material/model_training:")
            page_link("compare", "Compare experiments", ":material/compare_arrows:")
