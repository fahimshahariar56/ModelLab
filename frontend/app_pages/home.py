import math
import sqlite3

import pandas as pd
import streamlit as st

from components.common import page_heading, page_link
from services.ml_service import (
    fetch_experiments,
    fetch_saved_datasets,
    fetch_saved_model_inventory,
)


def render_home() -> None:
    page_heading(
        "Home",
        "A live overview of your datasets, experiments, and model artifacts.",
        ":material/home:",
    )

    try:
        experiments = fetch_experiments()
        datasets = fetch_saved_datasets()
        models, missing_models = fetch_saved_model_inventory()
    except (OSError, sqlite3.Error, TypeError, ValueError) as error:
        st.error(f"Project data could not be loaded: {error}")
        return
    available_datasets = [
        dataset for dataset in datasets if dataset.get("is_available")
    ]

    classification_accuracies = [
        float((experiment.get("metrics") or {}).get("accuracy"))
        for experiment in experiments
        if str(experiment.get("model_type") or "").lower() == "classification"
        and isinstance((experiment.get("metrics") or {}).get("accuracy"), (int, float))
        and not isinstance((experiment.get("metrics") or {}).get("accuracy"), bool)
        and math.isfinite(float((experiment.get("metrics") or {}).get("accuracy")))
    ]
    best_accuracy = max(classification_accuracies) if classification_accuracies else None

    with st.grid("auto", min_column_width=180, gap="small"):
        st.metric("Available datasets", f"{len(available_datasets):,}", border=True)
        st.metric("Experiments", f"{len(experiments):,}", border=True)
        st.metric("Model artifacts", f"{len(models):,}", border=True)
        st.metric(
            "Best classification accuracy",
            f"{best_accuracy:.2%}" if best_accuracy is not None else "No results",
            help="Best accuracy recorded by a classification experiment.",
            border=True,
        )

    if missing_models:
        st.warning(
            f'{len(missing_models)} experiment record(s) point to unavailable model artifacts. '
            "Review the Saved Models page for details."
        )
        page_link("saved_models", "Review saved models", ":material/inventory_2:")
    missing_datasets = len(datasets) - len(available_datasets)
    if missing_datasets:
        st.warning(
            f"{missing_datasets} registered dataset file(s) are unavailable. "
            "Review the Upload Dataset page before using them."
        )

    st.space("medium")
    activity, current = st.columns([1.35, 1], gap="large")
    with activity:
        with st.container(border=True):
            st.subheader("Recent experiments", icon=":material/history:")
            if not experiments:
                st.info("No experiments have been recorded yet.")
                page_link("train", "Configure a training run", ":material/model_training:")
            else:
                recent = sorted(
                    experiments,
                    key=lambda item: item.get("created_at", ""),
                    reverse=True,
                )[:8]
                rows = [
                    {
                        "Experiment": str(item.get("experiment_id") or "")[:8],
                        "Model": item.get("model_name") or "Unknown",
                        "Task": item.get("model_type") or "Unknown",
                        "Dataset": item.get("dataset_name") or "Unknown",
                        "Created": item.get("created_at") or "",
                    }
                    for item in recent
                ]
                st.dataframe(
                    pd.DataFrame(rows),
                    hide_index=True,
                    alt="Recent experiment records loaded from persistent project metadata",
                )

    with current:
        with st.container(border=True):
            st.subheader("Current dataset", icon=":material/database:")
            dataset = st.session_state.get("uploaded_dataset")
            if isinstance(dataset, pd.DataFrame):
                dataset_name = st.session_state.get("uploaded_dataset_name", "Uploaded dataset")
                st.write(dataset_name)
                st.caption(f"{len(dataset):,} rows · {len(dataset.columns):,} columns")
                st.dataframe(
                    dataset.head(5),
                    hide_index=True,
                    alt="Preview of the current session dataset",
                )
                page_link("analysis", "Analyze dataset", ":material/analytics:")
            else:
                st.info("No dataset is active in this session.")
                page_link("upload", "Upload a dataset", ":material/upload_file:")

    st.space("medium")
    with st.container(border=True):
        st.subheader("Workflow", icon=":material/route:")
        action_columns = st.columns(4, gap="medium")
        actions = [
            ("Upload dataset", "upload", ":material/upload_file:"),
            ("Analyze data", "analysis", ":material/analytics:"),
            ("Train a model", "train", ":material/model_training:"),
            ("Compare models", "compare", ":material/compare_arrows:"),
        ]
        for column, (label, page_key, icon) in zip(action_columns, actions):
            with column:
                page_link(page_key, label, icon)
