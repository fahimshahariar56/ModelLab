import math

import pandas as pd
import streamlit as st

from components.common import page_heading, page_link
from services.ml_service import (
    get_available_models,
    get_model_parameters,
    train_selected_model,
)


def _render_hyperparameters(
    model_name: str,
    task_type: str,
    train_rows: int,
) -> dict:
    defaults = get_model_parameters(model_name, task_type)
    parameters = {}
    widget_prefix = f"training_{task_type}_{model_name.lower().replace(' ', '_')}"

    with st.expander("Hyperparameters", expanded=True):
        if "n_estimators" in defaults:
            default = min(max(int(defaults["n_estimators"]), 10), 500)
            parameters["n_estimators"] = st.slider(
                "Number of estimators",
                min_value=10,
                max_value=500,
                value=default,
                step=10,
                key=f"{widget_prefix}_n_estimators",
            )
        if "max_features" in defaults:
            feature_options = [None, "sqrt", "log2", 1.0]
            default_features = defaults["max_features"]
            if default_features not in feature_options:
                feature_options.append(default_features)
            parameters["max_features"] = st.selectbox(
                "Maximum features per split",
                feature_options,
                index=feature_options.index(default_features),
                format_func=lambda value: "All features" if value is None else str(value),
                key=f"{widget_prefix}_max_features",
            )
        if "max_depth" in defaults:
            depth_options = [None, 3, 5, 10, 20, 50]
            default_depth = defaults["max_depth"]
            if default_depth not in depth_options:
                depth_options.append(default_depth)
            parameters["max_depth"] = st.selectbox(
                "Maximum tree depth",
                depth_options,
                index=depth_options.index(default_depth),
                format_func=lambda value: "No limit" if value is None else str(value),
                key=f"{widget_prefix}_max_depth",
            )
        if "learning_rate" in defaults:
            default = min(max(float(defaults["learning_rate"]), 0.001), 1.0)
            parameters["learning_rate"] = st.number_input(
                "Learning rate",
                min_value=0.001,
                max_value=1.0,
                value=default,
                step=0.01,
                format="%.3f",
                key=f"{widget_prefix}_learning_rate",
            )
        if "C" in defaults:
            default = min(max(float(defaults["C"]), 0.001), 100.0)
            parameters["C"] = st.number_input(
                "Regularization strength (C)",
                min_value=0.001,
                max_value=100.0,
                value=default,
                step=0.1,
                key=f"{widget_prefix}_C",
            )
        if "alpha" in defaults:
            default = min(max(float(defaults["alpha"]), 0.000001), 100.0)
            parameters["alpha"] = st.number_input(
                "Regularization strength (alpha)",
                min_value=0.000001,
                max_value=100.0,
                value=default,
                step=0.1,
                format="%.6f",
                key=f"{widget_prefix}_alpha",
            )
        if "var_smoothing" in defaults:
            parameters["var_smoothing"] = st.number_input(
                "Variance smoothing",
                min_value=0.0,
                max_value=1.0,
                value=float(defaults["var_smoothing"]),
                step=0.000000001,
                format="%.2e",
                key=f"{widget_prefix}_var_smoothing",
            )
        if "kernel" in defaults:
            kernels = ["linear", "poly", "rbf", "sigmoid"]
            default_kernel = defaults["kernel"]
            if default_kernel not in kernels:
                kernels.append(default_kernel)
            parameters["kernel"] = st.selectbox(
                "Kernel",
                kernels,
                index=kernels.index(default_kernel),
                key=f"{widget_prefix}_kernel",
            )
        if "gamma" in defaults and defaults["gamma"] in ("scale", "auto"):
            parameters["gamma"] = st.selectbox(
                "Kernel coefficient",
                ["scale", "auto"],
                index=["scale", "auto"].index(defaults["gamma"]),
                key=f"{widget_prefix}_gamma",
            )
        if "n_neighbors" in defaults:
            maximum = max(1, min(50, train_rows))
            default = min(max(int(defaults["n_neighbors"]), 1), maximum)
            parameters["n_neighbors"] = st.slider(
                "Number of neighbors",
                min_value=1,
                max_value=maximum,
                value=default,
                key=f"{widget_prefix}_n_neighbors",
            )
        if "weights" in defaults and defaults["weights"] in ("uniform", "distance"):
            weights = ["uniform", "distance"]
            parameters["weights"] = st.selectbox(
                "Neighbor weights",
                weights,
                index=weights.index(defaults["weights"]),
                key=f"{widget_prefix}_weights",
            )
        if "p" in defaults:
            parameters["p"] = st.selectbox(
                "Minkowski distance power",
                [1, 2],
                index=0 if defaults["p"] == 1 else 1,
                key=f"{widget_prefix}_p",
            )
        if "min_samples_split" in defaults:
            default = min(max(int(defaults["min_samples_split"]), 2), 20)
            parameters["min_samples_split"] = st.slider(
                "Minimum samples to split",
                min_value=2,
                max_value=20,
                value=default,
                key=f"{widget_prefix}_min_samples_split",
            )
        if "min_samples_leaf" in defaults:
            default = min(max(int(defaults["min_samples_leaf"]), 1), 10)
            parameters["min_samples_leaf"] = st.slider(
                "Minimum samples per leaf",
                min_value=1,
                max_value=10,
                value=default,
                key=f"{widget_prefix}_min_samples_leaf",
            )
        if "max_iter" in defaults:
            raw_default = defaults["max_iter"]
            default = 1000 if raw_default is None else int(raw_default)
            default = min(max(default, 1), 10000)
            parameters["max_iter"] = st.number_input(
                "Maximum iterations",
                min_value=1,
                max_value=10000,
                value=default,
                step=100,
                key=f"{widget_prefix}_max_iter",
            )
        if "fit_intercept" in defaults:
            parameters["fit_intercept"] = st.checkbox(
                "Fit intercept",
                value=bool(defaults["fit_intercept"]),
                key=f"{widget_prefix}_fit_intercept",
            )
        if "bootstrap" in defaults:
            parameters["bootstrap"] = st.checkbox(
                "Bootstrap samples",
                value=bool(defaults["bootstrap"]),
                key=f"{widget_prefix}_bootstrap",
            )
        if not parameters:
            st.caption("This model uses its estimator defaults.")

    return parameters


def render_train_model() -> None:
    page_heading(
        "Train Model",
        "Choose a task, configure a model, and record a real experiment.",
        ":material/model_training:",
    )

    dataset = st.session_state.get("uploaded_dataset")
    if not isinstance(dataset, pd.DataFrame):
        st.info("Upload a dataset before configuring training.")
        page_link("upload", "Upload a dataset", ":material/upload_file:")
        return
    if dataset.empty or len(dataset.columns) < 2:
        st.error("Training requires at least one feature column and one target column.")
        return

    target = st.selectbox(
        "Target column",
        dataset.columns.tolist(),
        key="training_target",
    )
    target_series = dataset[target]
    distinct_targets = target_series.nunique(dropna=True)
    numeric_target = pd.api.types.is_numeric_dtype(target_series)
    default_task = "Regression" if numeric_target and distinct_targets > 2 else "Classification"
    task_type_label = st.segmented_control(
        "Problem type",
        ["Classification", "Regression"],
        default=default_task,
        required=True,
        key=f"training_task_type_{target}",
        help="Choose explicitly; numeric targets with two classes default to classification.",
    )
    task_type = task_type_label.lower()

    target_valid = True
    if target_series.isna().any():
        st.error("The selected target contains missing values. Resolve them before training.")
        target_valid = False
    if task_type == "classification" and distinct_targets < 2:
        st.error("Classification requires at least two distinct target classes.")
        target_valid = False
    if task_type == "regression" and not numeric_target:
        st.error("Regression requires a numeric target. Choose a numeric column or select classification.")
        target_valid = False

    model_options = get_available_models(task_type)
    model_name = st.selectbox(
        "Model",
        model_options,
        key=f"training_model_{task_type}",
    )
    test_size = st.slider(
        "Test set size",
        min_value=10,
        max_value=40,
        value=20,
        step=5,
        format="%d%%",
        key="training_test_size",
    )
    random_state = st.number_input(
        "Random state",
        min_value=0,
        max_value=2147483647,
        value=42,
        step=1,
        key="training_random_state",
        help="Use the same value to reproduce the train/test split.",
    )
    effective_rows = len(dataset.drop_duplicates())
    train_rows = max(1, effective_rows - math.ceil(effective_rows * test_size / 100))
    model_params = _render_hyperparameters(model_name, task_type, train_rows)

    if st.button(
        "Train model",
        icon=":material/play_arrow:",
        type="primary",
        key="train_model_button",
        disabled=not target_valid,
    ):
        try:
            with st.status("Training model...", expanded=True) as status:
                try:
                    result = train_selected_model(
                        df=dataset,
                        target_column=target,
                        task_type=task_type,
                        model_name=model_name,
                        test_size=test_size / 100,
                        random_state=int(random_state),
                        model_params=model_params,
                        dataset_name=st.session_state.get("uploaded_dataset_name"),
                    )
                except (KeyError, OSError, RuntimeError, TypeError, ValueError):
                    status.update(label="Training failed", state="error")
                    raise
                status.update(label="Training completed", state="complete")
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
            st.error(f"Training failed: {error}")
            return

        experiment = result.get("experiment") or {}
        experiment_id = experiment.get("experiment_id")
        if experiment_id:
            st.session_state["selected_experiment_id"] = experiment_id
            st.session_state["evaluation_experiment"] = (
                f'{experiment.get("model_name", model_name)} · {str(experiment_id)[:8]}'
            )
            if task_type == "regression":
                st.session_state["latest_evaluation_data"] = {
                    "experiment_id": experiment_id,
                    "task_type": task_type,
                    "data": pd.DataFrame(
                        {
                            "Actual": pd.Series(result["y_test"]).reset_index(drop=True),
                            "Predicted": pd.Series(result["predictions"]).reset_index(drop=True),
                        }
                    ),
                }
        st.success("Experiment recorded and the model artifact was saved.")
        scalar_metrics = {
            name: float(value)
            for name, value in (result.get("metrics") or {}).items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        }
        if scalar_metrics:
            st.subheader("Recorded experiment metrics")
            with st.grid("auto", min_column_width=180, gap="small"):
                for name, value in scalar_metrics.items():
                    st.metric(name.replace("_", " ").title(), f"{value:.4f}", border=True)
        else:
            st.info("The experiment was recorded, but it returned no scalar metrics to display.")
        if result.get("model_path"):
            st.caption(f'Saved model artifact: {result["model_path"]}')
