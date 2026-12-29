import math
import sqlite3

import pandas as pd
import streamlit as st

from components.common import page_heading, page_link
from config.theme import theme_palette
from services.ml_service import (
    fetch_experiments,
    get_confusion_matrix,
    get_heldout_predictions,
    get_saved_model_feature_importance,
)


def _render_metric_chart(metrics: dict, model_name: str) -> None:
    classification_metric_names = {"accuracy", "precision", "recall", "f1_score"}
    numeric_metrics = {
        name: float(value)
        for name, value in metrics.items()
        if name in classification_metric_names
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    }
    if not numeric_metrics:
        st.info("No scalar metric values were recorded for this experiment.")
        return

    chart_data = pd.DataFrame(
        [
            {"Metric": name.replace("_", " ").title(), "Value": value}
            for name, value in numeric_metrics.items()
        ]
    )
    colors = theme_palette()
    st.echarts_chart(
        {
            "dataset": {"source": chart_data},
            "backgroundColor": colors["surface"],
            "color": [colors["accent"]],
            "textStyle": {"color": colors["text"]},
            "tooltip": {
                "trigger": "axis",
                "backgroundColor": colors["surface"],
                "borderColor": colors["border"],
                "textStyle": {"color": colors["text"]},
            },
            "grid": {"left": 12, "right": 20, "top": 20, "bottom": 60, "containLabel": True},
            "xAxis": {
                "type": "category",
                "axisLabel": {"color": colors["muted"], "rotate": 20},
                "axisLine": {"lineStyle": {"color": colors["border"]}},
            },
            "yAxis": {
                "type": "value",
                "axisLabel": {"color": colors["muted"]},
                "axisLine": {"lineStyle": {"color": colors["border"]}},
                "splitLine": {"lineStyle": {"color": colors["border"]}},
            },
            "series": [
                {
                    "type": "bar",
                    "encode": {"x": "Metric", "y": "Value"},
                }
            ],
        },
        key="experiment_metrics_chart",
        alt=f"Recorded numeric evaluation metrics for {model_name}",
    )


def _render_regression_predictions(experiment: dict) -> None:
    st.subheader("Held-out predictions", icon=":material/scatter_plot:")
    latest = st.session_state.get("latest_evaluation_data")
    if (
        not isinstance(latest, dict)
        or latest.get("experiment_id") != experiment.get("experiment_id")
        or latest.get("task_type") != "regression"
        or not isinstance(latest.get("data"), pd.DataFrame)
    ):
        try:
            predictions = get_heldout_predictions(experiment["experiment_id"])
        except (
            FileNotFoundError,
            KeyError,
            OSError,
            sqlite3.Error,
            TypeError,
            ValueError,
        ) as error:
            st.info(f"Actual-versus-predicted values are unavailable: {error}")
            page_link("train", "Train a regression model", ":material/model_training:")
            return
    else:
        predictions = latest["data"]
    displayed = predictions
    step = max(1, math.ceil(len(predictions) / 10000))
    if step > 1:
        displayed = predictions.iloc[::step]
        st.caption(
            f"Showing every {step}th held-out observation for chart responsiveness; "
            "the recorded metrics use the full test split."
        )

    colors = theme_palette()
    st.echarts_chart(
        {
            "dataset": {"source": displayed},
            "backgroundColor": colors["surface"],
            "textStyle": {"color": colors["text"]},
            "tooltip": {
                "trigger": "item",
                "backgroundColor": colors["surface"],
                "borderColor": colors["border"],
                "textStyle": {"color": colors["text"]},
            },
            "xAxis": {
                "type": "value",
                "name": "Actual",
                "axisLabel": {"color": colors["muted"]},
                "axisLine": {"lineStyle": {"color": colors["border"]}},
                "splitLine": {"lineStyle": {"color": colors["border"]}},
            },
            "yAxis": {
                "type": "value",
                "name": "Predicted",
                "axisLabel": {"color": colors["muted"]},
                "axisLine": {"lineStyle": {"color": colors["border"]}},
                "splitLine": {"lineStyle": {"color": colors["border"]}},
            },
            "series": [
                {
                    "type": "scatter",
                    "encode": {"x": "Actual", "y": "Predicted"},
                    "symbolSize": 8,
                }
            ],
        },
        key="regression_actual_vs_predicted",
        alt=f"Held-out actual and predicted values for {experiment.get('model_name', 'the selected model')}",
    )


def _render_confusion_matrix(matrix: list, labels: list | None = None) -> None:
    st.subheader("Confusion matrix", icon=":material/grid_on:")
    class_labels = (
        [str(label) for label in labels]
        if isinstance(labels, list) and len(labels) == len(matrix)
        else [f"Class {index}" for index in range(len(matrix))]
    )
    matrix_data = pd.DataFrame(
        matrix,
        index=[f"Actual {label}" for label in class_labels],
        columns=[f"Predicted {label}" for label in class_labels],
    )
    st.dataframe(
        matrix_data.reset_index(names="Actual class"),
        hide_index=True,
        alt="Persisted confusion-matrix counts for the selected experiment",
    )

    colors = theme_palette()
    heatmap = pd.DataFrame(
        [
            {
                "Predicted": class_labels[column],
                "Actual": class_labels[row],
                "Count": matrix[row][column],
            }
            for row in range(len(matrix))
            for column in range(len(matrix))
        ]
    )
    st.echarts_chart(
        {
            "dataset": {"source": heatmap},
            "backgroundColor": colors["surface"],
            "textStyle": {"color": colors["text"]},
            "tooltip": {"position": "top"},
            "xAxis": {
                "type": "category",
                "name": "Predicted",
                "data": class_labels,
                "axisLabel": {"color": colors["muted"]},
                "axisLine": {"lineStyle": {"color": colors["border"]}},
            },
            "yAxis": {
                "type": "category",
                "name": "Actual",
                "data": class_labels,
                "axisLabel": {"color": colors["muted"]},
                "axisLine": {"lineStyle": {"color": colors["border"]}},
            },
            "visualMap": {
                "min": 0,
                "max": max(1, max(max(row) for row in matrix)),
                "calculable": False,
                "orient": "horizontal",
                "left": "center",
                "bottom": 0,
                "textStyle": {"color": colors["muted"]},
                "inRange": {"color": [colors["surface"], colors["accent"]]},
            },
            "series": [
                {
                    "type": "heatmap",
                    "encode": {"x": "Predicted", "y": "Actual", "value": "Count"},
                    "label": {"show": True, "color": colors["text"]},
                }
            ],
        },
        key="experiment_confusion_matrix_chart",
        alt="Heatmap of actual recorded confusion-matrix counts",
    )


def render_evaluate_model() -> None:
    page_heading(
        "Evaluate Model",
        "Review recorded metrics and evaluation details from completed experiments.",
        ":material/query_stats:",
    )

    try:
        experiments = fetch_experiments()
    except (OSError, sqlite3.Error, TypeError, ValueError) as error:
        st.error(f"Experiment records could not be loaded: {error}")
        return
    if not experiments:
        st.info("No completed experiments are available to evaluate.")
        page_link("train", "Train a model", ":material/model_training:")
        return

    ordered_experiments = sorted(
        experiments,
        key=lambda item: item.get("created_at", ""),
        reverse=True,
    )
    options = {
        f'{item.get("model_name", "Unknown")} · {item.get("experiment_id", "")[:8]}': item
        for item in ordered_experiments
    }
    option_labels = list(options)
    preferred_id = st.session_state.get("selected_experiment_id")
    default_index = next(
        (
            index
            for index, label in enumerate(option_labels)
            if options[label].get("experiment_id") == preferred_id
        ),
        0,
    )
    selected_label = st.selectbox(
        "Experiment",
        option_labels,
        index=default_index,
        key="evaluation_experiment",
    )
    experiment = options[selected_label]
    metrics = experiment.get("metrics") or {}

    if not metrics:
        st.warning("This experiment does not contain recorded metrics.")
        return

    scalar_metrics = {
        name: float(value)
        for name, value in metrics.items()
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    }
    if scalar_metrics:
        with st.grid("auto", min_column_width=180, gap="small"):
            for name, value in scalar_metrics.items():
                st.metric(name.replace("_", " ").title(), f"{value:.4f}", border=True)

    st.space("medium")
    details_column, parameters_column = st.columns([1, 1], gap="large")
    with details_column:
        with st.container(border=True):
            st.subheader("Experiment details", icon=":material/info:")
            detail_rows = {
                "Model": experiment.get("model_name"),
                "Task": experiment.get("model_type"),
                "Dataset": experiment.get("dataset_name"),
                "Created": experiment.get("created_at"),
                "Model path": experiment.get("model_path"),
            }
            st.dataframe(
                pd.DataFrame([detail_rows]),
                hide_index=True,
                alt="Metadata for the selected experiment",
            )
    with parameters_column:
        with st.container(border=True):
            st.subheader("Training parameters", icon=":material/tune:")
            parameters = experiment.get("parameters") or {}
            if parameters:
                st.dataframe(
                    pd.DataFrame(
                        [{"Parameter": name, "Value": value} for name, value in parameters.items()]
                    ),
                    hide_index=True,
                    alt="Parameters recorded for the selected experiment",
                )
            else:
                st.info("No training parameters were recorded.")

    st.space("medium")
    task_type = str(experiment.get("model_type") or "").lower()
    if task_type == "regression":
        _render_regression_predictions(experiment)
    else:
        st.subheader("Metric visualization", icon=":material/bar_chart:")
        _render_metric_chart(metrics, experiment.get("model_name", "selected model"))

    confusion_matrix = get_confusion_matrix(experiment)
    if confusion_matrix is not None:
        st.space("medium")
        _render_confusion_matrix(
            confusion_matrix,
            (metrics or {}).get("class_labels"),
        )
    elif "confusion_matrix" in metrics:
        st.caption(
            "The stored confusion matrix could not be reconstructed from this experiment record; "
            "the original recorded value remains available in the metrics."
        )

    classification_report = metrics.get("classification_report")
    if isinstance(classification_report, dict):
        st.space("medium")
        st.subheader("Classification report", icon=":material/assignment:")
        report_rows = [
            {"Class / average": name, **values}
            for name, values in classification_report.items()
            if isinstance(values, dict)
        ]
        if report_rows:
            report_frame = pd.DataFrame(report_rows)
            st.dataframe(
                report_frame,
                hide_index=True,
                alt="Precision, recall, F1-score, and support for each real target class",
            )

    cross_validation = metrics.get("cross_validation")
    if isinstance(cross_validation, dict):
        st.space("medium")
        st.subheader("Cross-validation", icon=":material/monitoring:")
        cv_frame = pd.DataFrame(
            [
                {
                    "Metric": name.replace("_", " ").title(),
                    "Mean": values["mean"],
                    "Standard deviation": values["std"],
                }
                for name, values in cross_validation.items()
                if isinstance(values, dict)
                and "mean" in values
                and "std" in values
            ]
        )
        if not cv_frame.empty:
            st.dataframe(
                cv_frame,
                hide_index=True,
                alt="Cross-validation means and standard deviations for the selected experiment",
            )

    model_id = experiment.get("database_model_id")
    if model_id is not None:
        try:
            importance = get_saved_model_feature_importance(model_id)
        except (
            FileNotFoundError,
            KeyError,
            OSError,
            sqlite3.Error,
            TypeError,
            ValueError,
        ) as error:
            importance = None
            st.info(f"Feature importance is unavailable for this model: {error}")
        if importance is not None and not importance.empty:
            st.space("medium")
            st.subheader("Feature importance", icon=":material/insights:")
            importance = importance.head(20).sort_values("importance")
            st.echarts_chart(
                {
                    "dataset": {"source": importance},
                    "xAxis": {"type": "value"},
                    "yAxis": {
                        "type": "category",
                        "axisLabel": {"width": 180, "overflow": "truncate"},
                    },
                    "series": [
                        {
                            "type": "bar",
                            "encode": {"x": "importance", "y": "feature"},
                        }
                    ],
                    "tooltip": {"trigger": "axis"},
                },
                alt="Relative feature importance calculated from the selected saved model",
            )
            st.dataframe(
                importance.sort_values("importance", ascending=False),
                hide_index=True,
                alt="Feature importance values extracted from the selected trained model",
            )
