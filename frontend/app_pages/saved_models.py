import json

import streamlit as st

from components.common import page_heading, page_link
from services.ml_service import fetch_experiments, remove_experiment


def render_saved_models() -> None:
    page_heading(
        "Saved Models",
        "Browse models that are associated with recorded experiments.",
        ":material/inventory_2:",
    )

    experiments = [
        item for item in fetch_experiments()
        if item.get("model_path")
    ]
    if not experiments:
        st.info("No saved model files are recorded yet.")
        page_link("train", "Train a model", ":material/model_training:")
        return

    for experiment in reversed(experiments):
        with st.container(border=True):
            name = experiment.get("model_name", "Unnamed model")
            st.subheader(name)
            st.caption(experiment.get("model_path", "Model path unavailable"))
            left, right = st.columns([1, 1], gap="large")
            with left:
                st.caption(f'Task: {experiment.get("model_type", "Unknown")}')
                st.caption(f'Dataset: {experiment.get("dataset_name", "Unknown")}')
            with right:
                st.download_button(
                    "Export experiment metadata",
                    data=json.dumps(experiment, indent=2),
                    file_name=f'{name.lower().replace(" ", "_")}_experiment.json',
                    mime="application/json",
                    icon=":material/download:",
                    key=f'metadata_{experiment["experiment_id"]}',
                )
                if st.button(
                    "Remove experiment",
                    icon=":material/delete:",
                    key=f'remove_{experiment["experiment_id"]}',
                ):
                    remove_experiment(experiment["experiment_id"])
                    st.rerun()
