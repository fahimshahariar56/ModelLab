import streamlit as st
import pandas as pd

from components.common import page_heading
from services.ml_service import load_uploaded_dataset


def render_upload_dataset() -> None:
    page_heading(
        "Upload Dataset",
        "Load a CSV and prepare it for analysis and model training.",
        ":material/upload_file:",
    )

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
                    dataset = load_uploaded_dataset(uploaded_file)
                except Exception as error:
                    st.error(f"Dataset upload failed: {error}")
                else:
                    st.session_state.uploaded_dataset = dataset
                    st.session_state.uploaded_dataset_name = uploaded_file.name
                    st.success(f"{uploaded_file.name} is ready for analysis.")
                    st.caption(f"{len(dataset):,} rows · {len(dataset.columns):,} columns")

    with right:
        with st.container(border=True):
            st.subheader("Upload requirements", icon=":material/checklist:")
            st.markdown("- CSV format")
            st.markdown("- Unique column names")
            st.markdown("- A target column for training")
            st.markdown("- Maximum file size: 50 MB")

    dataset = st.session_state.get("uploaded_dataset")
    st.space("medium")
    if not isinstance(dataset, pd.DataFrame):
        st.info("No dataset has been uploaded for this session.")
        return

    st.subheader("Current dataset")
    st.caption(st.session_state.get("uploaded_dataset_name", "Uploaded dataset"))
    st.dataframe(dataset.head(25), hide_index=True, alt="Preview of the uploaded dataset")
