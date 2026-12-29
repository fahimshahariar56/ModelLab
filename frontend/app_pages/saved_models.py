import json
from pathlib import Path

import streamlit as st

from components.common import page_heading, page_link
from services.ml_service import fetch_saved_model_inventory, remove_experiment


def _format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024**2:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024**2):.2f} MB"


def render_saved_models() -> None:
    page_heading(
        "Saved Models",
        "Browse and download model files that actually exist in local artifact storage.",
        ":material/inventory_2:",
    )

    try:
        models, missing = fetch_saved_model_inventory()
    except (OSError, TypeError, ValueError) as error:
        st.error(f"Saved model inventory could not be loaded: {error}")
        return

    if missing:
        st.warning(
            f'{len(missing)} experiment record(s) refer to model files that are missing '
            "or outside the model artifact directory."
        )
        st.dataframe(
            [
                {
                    "Experiment": str(item.get("experiment_id") or "")[:8],
                    "Model": item.get("model_name"),
                    "Recorded path": item.get("model_path"),
                }
                for item in missing
            ],
            hide_index=True,
            alt="Experiment records whose model artifact is unavailable",
        )

    if not models:
        st.info("No model artifact files are currently available.")
        page_link("train", "Train a model", ":material/model_training:")
        return

    for model in models:
        artifact_path = Path(model["artifact_path"])
        metadata = {
            key: value
            for key, value in model.items()
            if key != "artifact_path"
        }
        name = model.get("model_name") or artifact_path.stem
        with st.container(border=True):
            st.subheader(name, icon=":material/model_training:")
            st.caption(str(artifact_path))
            st.caption(
                f'{_format_size(model["artifact_size_bytes"])} · '
                f'{"Experiment-linked" if model["is_tracked"] else "Artifact file without an experiment record"}'
            )
            left, right = st.columns([1, 1], gap="large")
            with left:
                if model.get("model_type"):
                    st.caption(f'Task: {model["model_type"]}')
                if model.get("dataset_name"):
                    st.caption(f'Dataset: {model["dataset_name"]}')
                if model.get("created_at"):
                    st.caption(f'Experiment created: {model["created_at"]}')
            with right:
                try:
                    with artifact_path.open("rb") as artifact_file:
                        st.download_button(
                            "Download model artifact",
                            data=artifact_file,
                            file_name=artifact_path.name,
                            mime="application/octet-stream",
                            icon=":material/download:",
                            key=f'download_model_{artifact_path.name}',
                        )
                except OSError as error:
                    st.error(f"Model artifact could not be read: {error}")
                st.download_button(
                    "Export experiment metadata",
                    data=json.dumps(metadata, indent=2, default=str),
                    file_name=f'{artifact_path.stem}_metadata.json',
                    mime="application/json",
                    icon=":material/description:",
                    key=f'metadata_{artifact_path.name}',
                )
                if model.get("experiment_id") and st.button(
                    "Remove experiment record",
                    icon=":material/delete:",
                    key=f'remove_{model["experiment_id"]}',
                    help="This removes the experiment record only; it does not delete the model file.",
                ):
                    try:
                        removed = remove_experiment(model["experiment_id"])
                    except (OSError, TypeError, ValueError) as error:
                        st.error(f"Experiment record could not be removed: {error}")
                    else:
                        if removed:
                            st.rerun()
                        else:
                            st.error("The experiment record was not found.")
