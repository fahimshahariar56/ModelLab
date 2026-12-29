import math
import sqlite3

import pandas as pd
import streamlit as st

from components.common import page_heading, page_link
from config.theme import theme_palette
from services.ml_service import fetch_experiments


def render_compare_models() -> None:
    page_heading(
        "Compare Models",
        "Compare compatible metrics across real recorded experiments.",
        ":material/compare_arrows:",
    )

    try:
        experiments = fetch_experiments()
    except (OSError, sqlite3.Error, TypeError, ValueError) as error:
        st.error(f"Experiment records could not be loaded: {error}")
        return
    if not experiments:
        st.info("No experiments are available for comparison.")
        page_link("train", "Run a training experiment", ":material/model_training:")
        return

    tasks = sorted(
        {
            str(experiment.get("model_type") or "Unknown")
            for experiment in experiments
        }
    )
    default_task = "classification" if "classification" in tasks else tasks[0]
    selected_task = st.selectbox(
        "Task type",
        tasks,
        index=tasks.index(default_task),
        key="comparison_task_type",
        help="Classification and regression metrics are kept separate to avoid incompatible comparisons.",
    )
    selected_experiments = [
        experiment
        for experiment in experiments
        if str(experiment.get("model_type") or "Unknown") == selected_task
    ]
    datasets = {}
    for experiment in selected_experiments:
        dataset_id = experiment.get("database_dataset_id")
        dataset_name = str(experiment.get("dataset_name") or "Unknown")
        key = dataset_id if dataset_id is not None else f"name:{dataset_name}"
        datasets.setdefault(key, {"name": dataset_name, "count": 0})
        datasets[key]["count"] += 1
    dataset_options = {
        (
            f'{details["name"]} · {details["count"]} experiment(s)'
            if not isinstance(dataset_id, int)
            else f'{details["name"]} · dataset #{dataset_id} · {details["count"]} experiment(s)'
        ): dataset_id
        for dataset_id, details in datasets.items()
    }
    dataset_labels = list(dataset_options)
    default_key = max(datasets, key=lambda key: datasets[key]["count"])
    default_dataset = next(
        label
        for label, key in dataset_options.items()
        if key == default_key
    )
    selected_dataset = st.selectbox(
        "Dataset",
        dataset_labels,
        index=dataset_labels.index(default_dataset),
        key="comparison_dataset",
        help="Experiments are compared only when they are linked to the same registered dataset.",
    )
    selected_dataset_id = dataset_options[selected_dataset]
    selected_experiments = [
        experiment
        for experiment in selected_experiments
        if (
            experiment.get("database_dataset_id") == selected_dataset_id
            if isinstance(selected_dataset_id, int)
            else experiment.get("database_dataset_id") is None
            and f'name:{experiment.get("dataset_name") or "Unknown"}'
            == selected_dataset_id
        )
    ]

    rows = []
    for experiment in selected_experiments:
        experiment_id = str(experiment.get("experiment_id") or "")
        model_name = str(experiment.get("model_name") or "Unknown")
        row = {
            "Experiment": experiment_id[:8],
            "Run": f"{model_name} · {experiment_id[:8]}",
            "Model": model_name,
            "Task": selected_task,
            "Dataset": experiment.get("dataset_name") or "",
            "Created": experiment.get("created_at") or "",
        }
        for name, value in (experiment.get("metrics") or {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                numeric_value = float(value)
                if math.isfinite(numeric_value):
                    row[name] = numeric_value
        rows.append(row)

    comparison = pd.DataFrame(rows)
    if comparison.empty:
        st.info(f"No {selected_task} experiments are available for comparison.")
        return

    st.dataframe(
        comparison.drop(columns=["Run"], errors="ignore"),
        hide_index=True,
        alt=f"Real {selected_task} experiment results and recorded scalar metrics",
    )

    excluded_columns = {"Experiment", "Run", "Model", "Task", "Dataset", "Created"}
    comparable_metrics = [
        column
        for column in comparison.select_dtypes(include="number").columns
        if column not in excluded_columns and comparison[column].notna().sum() >= 2
    ]
    if not comparable_metrics:
        st.info("At least two experiments with the same recorded numeric metric are needed for a chart.")
        return

    preferred_metrics = (
        ("accuracy", True)
        if selected_task == "classification"
        else ("r2_score", True)
    )
    ranking_metric, maximize = preferred_metrics
    if ranking_metric not in comparable_metrics and selected_task == "regression":
        for fallback in ("rmse", "mae", "mse"):
            if fallback in comparable_metrics:
                ranking_metric = fallback
                maximize = False
                break
    if ranking_metric in comparable_metrics:
        ranking = comparison[["Run", "Model", ranking_metric]].dropna()
        if not ranking.empty:
            best_index = ranking[ranking_metric].idxmax() if maximize else ranking[ranking_metric].idxmin()
            best = ranking.loc[best_index]
            st.info(
                f'Best recorded model by {ranking_metric.replace("_", " ")}: '
                f'{best["Model"]} ({best[ranking_metric]:.4f}).'
            )

    metric_name = st.selectbox(
        "Metric",
        comparable_metrics,
        key="comparison_metric",
    )
    chart_data = comparison[["Run", metric_name]].dropna()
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
            "grid": {"left": 12, "right": 20, "top": 20, "bottom": 75, "containLabel": True},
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
                    "encode": {"x": "Run", "y": metric_name},
                }
            ],
        },
        key="experiment_comparison_chart",
        alt=f"Comparison of actual {selected_task} experiment values for {metric_name}",
    )
