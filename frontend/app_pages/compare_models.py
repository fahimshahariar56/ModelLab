import pandas as pd
import streamlit as st

from components.common import page_heading, page_link
from config.theme import theme_palette
from services.ml_service import fetch_experiments


def render_compare_models() -> None:
    page_heading(
        "Compare Models",
        "Compare metrics from recorded experiments.",
        ":material/compare_arrows:",
    )

    experiments = fetch_experiments()
    if not experiments:
        st.info("No experiments are available for comparison.")
        page_link("train", "Run a training experiment", ":material/model_training:")
        return

    rows = []
    for experiment in experiments:
        row = {
            "Experiment": experiment.get("experiment_id", "")[:8],
            "Model": experiment.get("model_name", ""),
            "Task": experiment.get("model_type", ""),
            "Dataset": experiment.get("dataset_name", ""),
            "Created": experiment.get("created_at", ""),
        }
        row.update(experiment.get("metrics") or {})
        rows.append(row)

    comparison = pd.DataFrame(rows)
    st.dataframe(
        comparison,
        hide_index=True,
        alt="Comparison table of real recorded experiment results",
    )

    numeric_metrics = comparison.select_dtypes(include="number").columns.tolist()
    if numeric_metrics:
        st.space("medium")
        metric_name = st.selectbox(
            "Metric",
            numeric_metrics,
            key="comparison_metric",
        )
        chart_data = comparison[["Model", metric_name]].dropna()
        if not chart_data.empty:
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
                    "xAxis": {
                        "type": "category",
                        "axisLabel": {"color": colors["muted"]},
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
                            "encode": {"x": "Model", "y": metric_name},
                            "itemStyle": {"borderRadius": [6, 6, 0, 0]},
                        }
                    ],
                },
                key="experiment_comparison_chart",
                alt=f"Comparison of recorded {metric_name} values by model",
            )
