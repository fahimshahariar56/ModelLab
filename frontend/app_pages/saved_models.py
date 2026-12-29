import json
from pathlib import Path
import sqlite3

import pandas as pd
import streamlit as st

from components.common import page_heading, page_link
from services.ml_service import (
    delete_saved_model,
    fetch_prediction_history,
    fetch_saved_model_inventory,
    get_prediction_example,
    predict_saved_model,
)


def _format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024**2:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024**2):.2f} MB"


def _render_prediction_history(model_id: int) -> None:
    st.subheader("Prediction history", icon=":material/history:")
    try:
        history = fetch_prediction_history(model_id)
    except sqlite3.Error as error:
        st.error(f"Prediction history could not be loaded: {error}")
        return
    if not history:
        st.info("No predictions have been saved for this model.")
        return

    rows = []
    for record in history:
        try:
            inputs = json.loads(record["input_data"])
            result = json.loads(record["prediction_result"] or "{}")
        except (TypeError, json.JSONDecodeError):
            st.warning(f'Prediction record {record["id"]} contains invalid stored JSON.')
            continue
        rows.append(
            {
                "Prediction ID": record["id"],
                "Created": record["created_at"],
                "Input rows": len(inputs) if isinstance(inputs, list) else 1,
                "Output preview": str(result.get("predictions", []))[:160],
            }
        )
    if rows:
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            alt="Prediction requests saved for this model",
        )


def render_saved_models() -> None:
    page_heading(
        "Saved Models",
        "Load persisted artifacts, make predictions, and review model metadata.",
        ":material/inventory_2:",
    )

    try:
        models, missing = fetch_saved_model_inventory()
    except (OSError, RuntimeError, sqlite3.Error, TypeError, ValueError) as error:
        st.error(f"Saved model inventory could not be loaded: {error}")
        return

    if missing:
        st.warning(
            f'{len(missing)} database model record(s) refer to missing or unsafe artifacts.'
        )
        st.dataframe(
            [
                {
                    "Model": item.get("model_name"),
                    "Experiment": str(item.get("experiment_id") or "")[:8],
                    "Recorded path": item.get("model_path"),
                }
                for item in missing
            ],
            hide_index=True,
            alt="Saved model records whose artifact files are unavailable",
        )

    if not models:
        st.info("No available saved model artifacts are registered yet.")
        page_link("train", "Train a model", ":material/model_training:")
        return

    model_options = {
        (
            f'{model["model_name"]} · {model.get("model_type") or "Task unknown"} · '
            f'{str(model.get("created_at") or "")[:19]} · id {model["id"]}'
        ): model["id"]
        for model in models
    }
    labels = list(model_options)
    selected_label = st.selectbox(
        "Saved model",
        labels,
        key="saved_model_selection",
    )
    model_id = model_options[selected_label]
    model = next(item for item in models if item["id"] == model_id)
    artifact_path = Path(model["artifact_path"])

    detail_column, action_column = st.columns([1.3, 0.7], gap="large")
    with detail_column:
        with st.container(border=True):
            st.subheader(model["model_name"], icon=":material/model_training:")
            st.caption(
                f'{model.get("algorithm") or model["model_name"]} · '
                f'{model.get("model_type") or "Task not recorded"}'
            )
            st.caption(
                f'{model.get("dataset_name") or "Dataset record unavailable"} · '
                f'{_format_size(model["artifact_size_bytes"])}'
            )
            st.caption(f'Created: {model.get("created_at") or "Unknown"}')
            st.caption(f'Artifact: {artifact_path.name}')
            if model.get("artifact_is_legacy"):
                st.caption("Legacy project artifact; deleting its record will keep this file.")
            metrics = model.get("metrics") or {}
            scalar_metrics = {
                name: float(value)
                for name, value in metrics.items()
                if isinstance(value, (int, float))
                and not isinstance(value, bool)
            }
            if scalar_metrics:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {"Metric": name.replace("_", " ").title(), "Value": value}
                            for name, value in scalar_metrics.items()
                        ]
                    ),
                    hide_index=True,
                    alt="Recorded evaluation metrics for this saved model",
                )
    with action_column:
        with st.container(border=True):
            st.subheader("Artifact", icon=":material/inventory_2:")
            try:
                st.download_button(
                    "Download model artifact",
                    data=artifact_path.read_bytes(),
                    file_name=artifact_path.name,
                    mime="application/octet-stream",
                    icon=":material/download:",
                    key=f"download_model_{model_id}",
                )
            except OSError as error:
                st.error(f"Model artifact could not be read: {error}")
            st.checkbox(
                (
                    "Confirm deletion of this model record"
                    if model.get("artifact_is_legacy")
                    else "Confirm deletion of this model and its artifact"
                ),
                key=f"confirm_model_delete_{model_id}",
            )
            if st.button(
                (
                    "Delete model record"
                    if model.get("artifact_is_legacy")
                    else "Delete model and artifact"
                ),
                icon=":material/delete:",
                key=f"delete_model_{model_id}",
                disabled=not st.session_state.get(
                    f"confirm_model_delete_{model_id}",
                    False,
                ),
            ):
                try:
                    delete_saved_model(model_id)
                except (OSError, RuntimeError, sqlite3.Error, TypeError, ValueError) as error:
                    st.error(f"Model could not be deleted: {error}")
                else:
                    st.success(
                        "Model record deleted; the legacy project artifact was kept."
                        if model.get("artifact_is_legacy")
                        else "Model metadata and artifact were deleted."
                    )
                    st.rerun()

    st.space("medium")
    st.subheader("Make a prediction", icon=":material/online_prediction:")
    mode = st.segmented_control(
        "Prediction input",
        ["Single row", "CSV batch"],
        default="Single row",
        key=f"prediction_mode_{model_id}",
    )
    if mode == "Single row":
        try:
            example = get_prediction_example(model_id)
        except (FileNotFoundError, OSError, TypeError, ValueError) as error:
            st.error(f"Model input fields could not be prepared: {error}")
        else:
            edited = st.data_editor(
                example,
                key=f"prediction_editor_{model_id}",
                num_rows="fixed",
                hide_index=True,
                alt="Editable feature values for a single model prediction",
            )
            if st.button(
                "Run prediction",
                icon=":material/play_arrow:",
                type="primary",
                key=f"run_prediction_{model_id}",
            ):
                try:
                    predictions, prediction_id = predict_saved_model(
                        model_id,
                        edited,
                    )
                except (FileNotFoundError, OSError, sqlite3.Error, TypeError, ValueError) as error:
                    st.error(f"Prediction failed: {error}")
                else:
                    st.success(f"Prediction saved to history as #{prediction_id}.")
                    st.dataframe(
                        predictions,
                        hide_index=True,
                        alt="Predicted output and class probabilities for the submitted feature row",
                    )
    else:
        uploaded_csv = st.file_uploader(
            "Choose a feature-only CSV file",
            type=["csv"],
            max_upload_size=50,
            key=f"batch_prediction_upload_{model_id}",
            help="The file must contain exactly the feature columns expected by this model.",
        )
        if uploaded_csv is not None and st.button(
            "Run batch prediction",
            icon=":material/play_arrow:",
            type="primary",
            key=f"run_batch_prediction_{model_id}",
        ):
            try:
                batch = pd.read_csv(uploaded_csv)
                if len(batch) > 10000:
                    raise ValueError("Batch prediction is limited to 10,000 rows per request.")
                predictions, prediction_id = predict_saved_model(model_id, batch)
            except (OSError, pd.errors.ParserError, sqlite3.Error, TypeError, ValueError) as error:
                st.error(f"Batch prediction failed: {error}")
            else:
                st.success(
                    f"{len(predictions):,} predictions saved to history as #{prediction_id}."
                )
                st.dataframe(
                    predictions,
                    hide_index=True,
                    alt="Predicted outputs for the uploaded feature-only CSV",
                )
                st.download_button(
                    "Download prediction results",
                    data=predictions.to_csv(index=False).encode("utf-8"),
                    file_name=f"{artifact_path.stem}_predictions.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    key=f"download_predictions_{model_id}",
                )

    st.space("medium")
    _render_prediction_history(model_id)
