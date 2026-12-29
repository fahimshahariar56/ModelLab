import math
import sqlite3

import pandas as pd
import streamlit as st

from components.common import page_heading, page_link
from services.ml_service import (
    get_available_models,
    get_model_parameters,
    train_all_models,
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


def _build_tuning_grid(
    model_name: str,
    task_type: str,
    parameters: dict,
    train_rows: int,
    cv_folds: int,
) -> dict:
    available = get_model_parameters(model_name, task_type)
    grid = {}
    if "n_estimators" in available:
        current = int(parameters.get("n_estimators", available["n_estimators"]))
        grid["n_estimators"] = sorted(
            {
                max(10, current - 50),
                min(500, current),
                min(500, current + 50),
            }
        )
    if "max_depth" in available:
        grid["max_depth"] = [None, 5, 10, 20]
    if "learning_rate" in available:
        grid["learning_rate"] = [0.01, 0.1, 0.2]
    if "C" in available:
        grid["C"] = [0.1, 1.0, 10.0]
    if "alpha" in available:
        grid["alpha"] = [0.01, 0.1, 1.0]
    if "max_features" in available:
        grid["max_features"] = [None, "sqrt", "log2"]
    if "n_neighbors" in available:
        max_neighbors = max(1, math.floor(train_rows * (cv_folds - 1) / cv_folds))
        grid["n_neighbors"] = [
            value for value in (1, 3, 5) if value <= max_neighbors
        ]
    if "kernel" in available:
        grid["kernel"] = ["linear", "rbf"]
    if "fit_intercept" in available:
        grid["fit_intercept"] = [True, False]
    return {
        parameter: values
        for parameter, values in grid.items()
        if values
    }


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

    training_mode = st.segmented_control(
        "Training mode",
        ["Choose model", "Train all algorithms"],
        default="Choose model",
        key="training_mode",
    )
    model_name = None
    model_params = {}
    if training_mode == "Choose model":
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
    effective_dataset = dataset.drop_duplicates()
    effective_rows = len(effective_dataset)
    train_rows = max(1, effective_rows - math.ceil(effective_rows * test_size / 100))
    if training_mode == "Choose model":
        model_params = _render_hyperparameters(model_name, task_type, train_rows)

    max_folds = min(10, train_rows)
    if task_type == "classification":
        class_counts = effective_dataset[target].value_counts()
        max_folds = min(
            max_folds,
            max(0, int(class_counts.min()) - 1) if not class_counts.empty else 0,
        )
    else:
        max_folds = min(max_folds, train_rows // 2)
    cross_validation_folds = None
    tuning_grid = None
    tuning_cv = 5
    if training_mode == "Choose model":
        if max_folds >= 2:
            run_cross_validation = st.checkbox(
                "Run cross-validation on the training split",
                value=False,
                key="training_cross_validation",
            )
            if run_cross_validation:
                cross_validation_folds = st.slider(
                    "Cross-validation folds",
                    min_value=2,
                    max_value=max_folds,
                    value=min(5, max_folds),
                    key="training_cv_folds",
                )
        else:
            st.caption("Cross-validation is unavailable with the current class counts or dataset size.")

        if max_folds >= 2:
            tune_hyperparameters = st.checkbox(
                "Search a small hyperparameter grid",
                value=False,
                key="training_tune_hyperparameters",
            )
        else:
            tune_hyperparameters = False
            st.caption("Hyperparameter search is unavailable with the current dataset size.")
        if tune_hyperparameters:
            tuning_max_folds = min(5, max_folds)
            if tuning_max_folds >= 2:
                tuning_cv = st.slider(
                    "Tuning folds",
                    min_value=2,
                    max_value=tuning_max_folds,
                    value=min(3, tuning_max_folds),
                    key="training_tuning_folds",
                )
                tuning_grid = _build_tuning_grid(
                    model_name,
                    task_type,
                    model_params,
                    train_rows,
                    tuning_cv,
                )
                if tuning_grid:
                    st.caption(
                        "Grid search uses only the training split; the held-out test split "
                        "remains reserved for final evaluation."
                    )
                else:
                    st.info("No supported hyperparameters are available to search for this model.")
                    tune_hyperparameters = False
    else:
        st.caption("All registered algorithms use their default parameters. Tuning and cross-validation apply to a single selected model.")

    if st.button(
        "Train model" if training_mode == "Choose model" else "Train all algorithms",
        icon=":material/play_arrow:",
        type="primary",
        key="train_model_button",
        disabled=not target_valid,
    ):
        try:
            with st.status("Training model...", expanded=True) as status:
                try:
                    dataset_args = {
                        "df": dataset,
                        "target_column": target,
                        "task_type": task_type,
                        "test_size": test_size / 100,
                        "random_state": int(random_state),
                        "dataset_name": st.session_state.get("uploaded_dataset_name"),
                        "dataset_id": st.session_state.get("uploaded_dataset_id"),
                        "dataset_path": st.session_state.get("uploaded_dataset_path"),
                    }
                    if training_mode == "Choose model":
                        result = train_selected_model(
                            **dataset_args,
                            model_name=model_name,
                            model_params=model_params,
                            cross_validation_folds=cross_validation_folds,
                            tuning_grid=tuning_grid,
                            tuning_cv=tuning_cv,
                        )
                    else:
                        result = train_all_models(**dataset_args)
                except (KeyError, OSError, RuntimeError, sqlite3.Error, TypeError, ValueError):
                    status.update(label="Training failed", state="error")
                    raise
                status.update(label="Training completed", state="complete")
        except (KeyError, OSError, RuntimeError, sqlite3.Error, TypeError, ValueError) as error:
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
        if result.get("database_persistence_error"):
            st.error(
                "Training and JSON experiment tracking completed, but SQLite "
                f"synchronization failed: {result['database_persistence_error']}"
            )
        if result.get("database_persistence_errors"):
            st.error(
                "Some trained models could not be fully synchronized: "
                + "; ".join(result["database_persistence_errors"])
            )

        if training_mode == "Choose model":
            st.success("Experiment recorded with its held-out evaluation.")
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
            if result.get("cross_validation"):
                st.subheader("Cross-validation results")
                cv_rows = [
                    {
                        "Metric": name.replace("_", " ").title(),
                        "Mean": values["mean"],
                        "Standard deviation": values["std"],
                    }
                    for name, values in result["cross_validation"].items()
                ]
                st.dataframe(
                    pd.DataFrame(cv_rows),
                    hide_index=True,
                    alt="Cross-validation means and standard deviations computed on training data",
                )
            if result.get("model_path"):
                st.caption(f'Saved model artifact: {result["model_path"]}')
        else:
            rows = []
            for name, details in result.get("results", {}).items():
                row = {
                    "Model": name,
                    "Status": details.get("status", "unknown"),
                }
                row.update(
                    {
                        metric: value
                        for metric, value in (details.get("metrics") or {}).items()
                        if isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(float(value))
                    }
                )
                if details.get("error"):
                    row["Error"] = details["error"]
                rows.append(row)
            st.subheader("Algorithm results")
            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                alt="Held-out evaluation metrics for every algorithm that was trained",
            )
            if experiment:
                st.success(
                    f'Best model by {("accuracy" if task_type == "classification" else "R squared")}: '
                    f'{result["best_model_name"]} ({result["best_score"]:.4f}).'
                )
