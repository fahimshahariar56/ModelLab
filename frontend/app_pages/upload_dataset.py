import sqlite3

import pandas as pd
import streamlit as st

from components.common import page_heading

from services.ml_service import (
    fetch_registered_datasets,
    load_saved_dataset,
    save_uploaded_dataset,
)

def render_upload_dataset() -> None:
    page_heading(
        "Upload Dataset",
        "Load a CSV and prepare it for analysis and model training.",
        ":material/upload_file:",
    )

    # Previously uploaded datasets
    with st.container(border=True):
        st.subheader(
            "Previously Uploaded Datasets",
            icon=":material/database:",
        )

        try:
            saved_datasets = fetch_registered_datasets()

            if saved_datasets:
                dataset_options = {
                    f"{item['name']} · {item['rows_count']:,} rows · "
                    f"{item['columns_count']:,} columns · id {item['id']}": item["id"]
                    for item in saved_datasets
                }

                selected_dataset = st.selectbox(
                    "Select a saved dataset",
                    options=list(dataset_options.keys()),
                    key="saved_dataset_selector",
                )

                if st.button(
                    "Load Selected Dataset",
                    icon=":material/folder_open:",
                    key="load_saved_dataset",
                ):
                    dataset_id = dataset_options[selected_dataset]

                    dataset, record = load_saved_dataset(dataset_id)

                    st.session_state.uploaded_dataset = dataset
                    st.session_state.uploaded_dataset_name = record["name"]
                    st.session_state.uploaded_dataset_path = record["file_path"]
                    st.session_state.uploaded_dataset_id = record["id"]

                    st.success(
                        f"{record['name']} loaded successfully."
                    )
            else:
                st.info("No previously uploaded datasets found.")

        except (OSError, sqlite3.Error, TypeError, ValueError) as error:
            st.error(f"Could not load saved datasets: {error}")

    left, right = st.columns([1.4, 0.6], gap="large")

    with left:
        with st.container(border=True):
            uploaded_file = st.file_uploader(
                "Choose a CSV file",
                type=["csv"],
                max_upload_size=50,
                key="dataset_upload",
            )

            if uploaded_file is not None:
                try:
                    dataset, dataset_record = save_uploaded_dataset(uploaded_file)

                    # Store dataset in Streamlit session
                    st.session_state.uploaded_dataset = dataset
                    st.session_state.uploaded_dataset_name = (
                        uploaded_file.name
                    )
                    st.session_state.uploaded_dataset_path = (
                        dataset_record["file_path"]
                    )
                    st.session_state.uploaded_dataset_id = dataset_record["id"]

                    st.success(
                        f"{uploaded_file.name} is ready for analysis."
                    )

                    st.caption(
                        f"{len(dataset):,} rows · "
                        f"{len(dataset.columns):,} columns"
                    )

                except (OSError, sqlite3.Error, TypeError, ValueError) as error:
                    st.error(
                        f"Dataset upload failed: {error}"
                    )

    with right:
        with st.container(border=True):
            st.subheader(
                "Upload requirements",
                icon=":material/checklist:",
            )

            st.markdown("- CSV format")
            st.markdown("- Unique column names")
            st.markdown("- A target column for training")
            st.markdown("- Maximum file size: 50 MB")

    # Current dataset preview
    dataset = st.session_state.get("uploaded_dataset")

    st.space("medium")

    if not isinstance(dataset, pd.DataFrame):
        st.info(
            "No dataset has been uploaded for this session."
        )
        return

    st.subheader("Current dataset")

    st.caption(
        st.session_state.get(
            "uploaded_dataset_name",
            "Uploaded dataset",
        )
    )

    st.dataframe(
        dataset.head(25),
        hide_index=True,
        alt="Preview of the uploaded dataset",
    )
