import pandas as pd
import streamlit as st

from components.common import page_heading, page_link
from services.ml_service import train_selected_model
from ml_engine.training.model_selector import get_available_models


def render_train_model() -> None:
    page_heading(
        "Train Model",
        "Configure and run a real experiment from the uploaded dataset.",
        ":material/model_training:",
    )

    dataset = st.session_state.get("uploaded_dataset")
    if not isinstance(dataset, pd.DataFrame):
        st.info("Upload a dataset before configuring training.")
        page_link("upload", "Upload a dataset", ":material/upload_file:")
        return

    target = st.selectbox(
        "Target column",
        dataset.columns.tolist(),
        key="training_target",
    )
    target_series = dataset[target]
    if pd.api.types.is_numeric_dtype(target_series):
        task_type = "regression"
    else:
        task_type = "classification"

    st.caption(f"Detected task: {task_type}")
    model_name = st.selectbox(
        "Model",
        get_available_models(task_type),
        key="training_model",
    )
    test_size = st.slider(
        "Test size",
        min_value=10,
        max_value=40,
        value=20,
        step=5,
        format="%d%%",
        key="training_test_size",
    )

    if st.button("Train model", icon=":material/play_arrow:", type="primary", key="train_model_button"):
        try:
            with st.status("Training model...", expanded=True) as status:
                result = train_selected_model(
                    df=dataset,
                    target_column=target,
                    task_type=task_type,
                    model_name=model_name,
                    test_size=test_size / 100,
                )
                status.update(label="Training completed", state="complete")
            st.success("Experiment recorded successfully.")
            st.subheader("Real experiment metrics")
            st.dataframe(
                pd.DataFrame([result["metrics"]]),
                hide_index=True,
                alt="Metrics returned by the real training experiment",
            )
            if result.get("model_path"):
                st.caption(f'Saved model: {result["model_path"]}')
        except Exception as error:
            st.error(f"Training failed: {error}")
