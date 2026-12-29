import pandas as pd
import streamlit as st

from components.common import page_heading, page_link
from config.theme import theme_palette
from services.ml_service import (
    analyze_uploaded_dataset,
    get_dataset_profile,
    validate_uploaded_dataset,
)


def _render_missing_values(missing_values: dict) -> None:
    missing_rows = [
        {
            "Column": column,
            "Missing values": details["count"],
            "Missing (%)": details["percentage"],
        }
        for column, details in missing_values.items()
        if details["count"] > 0
    ]
    if not missing_rows:
        st.info("No missing values were found in this dataset.")
        return

    missing = pd.DataFrame(missing_rows).sort_values(
        "Missing (%)",
        ascending=False,
    )
    colors = theme_palette()
    st.echarts_chart(
        {
            "backgroundColor": colors["surface"],
            "textStyle": {"color": colors["text"]},
            "dataset": {"source": missing[["Column", "Missing (%)"]]},
            "tooltip": {"trigger": "axis"},
            "grid": {"left": 12, "right": 20, "top": 20, "bottom": 60, "containLabel": True},
            "xAxis": {
                "type": "category",
                "data": missing["Column"].tolist(),
                "axisLabel": {"color": colors["muted"], "rotate": 25},
                "axisLine": {"lineStyle": {"color": colors["border"]}},
            },
            "yAxis": {
                "type": "value",
                "name": "Missing (%)",
                "axisLabel": {"color": colors["muted"]},
                "axisLine": {"lineStyle": {"color": colors["border"]}},
                "splitLine": {"lineStyle": {"color": colors["border"]}},
            },
            "series": [
                {
                    "type": "bar",
                    "encode": {"x": "Column", "y": "Missing (%)"},
                    "itemStyle": {"color": colors["accent"]},
                }
            ],
        },
        key="dataset_missing_values_chart",
        alt="Missing value percentages for columns in the uploaded dataset",
    )
    st.dataframe(
        missing,
        hide_index=True,
        alt="Real missing-value counts and percentages by column",
    )


def _render_correlation(correlation: dict) -> None:
    if not correlation:
        st.info("At least two numeric columns are needed to calculate correlations.")
        return

    matrix = pd.DataFrame(correlation)
    labels = matrix.columns.astype(str).tolist()
    heatmap = [
        {
            "Column": labels[column_index],
            "Row": labels[row_index],
            "Correlation": float(matrix.iloc[row_index, column_index]),
        }
        for row_index in range(len(labels))
        for column_index in range(len(labels))
    ]
    heatmap_data = pd.DataFrame(heatmap)
    colors = theme_palette()
    st.echarts_chart(
        {
            "dataset": {"source": heatmap_data},
            "backgroundColor": colors["surface"],
            "textStyle": {"color": colors["text"]},
            "tooltip": {
                "position": "top",
                "formatter": "{b}",
            },
            "grid": {"left": 8, "right": 8, "top": 28, "bottom": 8, "containLabel": True},
            "xAxis": {
                "type": "category",
                "data": labels,
                "splitArea": {"show": True},
                "axisLabel": {"color": colors["muted"], "rotate": 25},
                "axisLine": {"lineStyle": {"color": colors["border"]}},
            },
            "yAxis": {
                "type": "category",
                "data": labels,
                "splitArea": {"show": True},
                "axisLabel": {"color": colors["muted"]},
                "axisLine": {"lineStyle": {"color": colors["border"]}},
            },
            "visualMap": {
                "min": -1,
                "max": 1,
                "calculable": False,
                "orient": "horizontal",
                "left": "center",
                "bottom": 0,
                "textStyle": {"color": colors["muted"]},
                "inRange": {"color": [colors["accent_soft"], colors["surface"], colors["accent"]]},
            },
            "series": [
                {
                    "type": "heatmap",
                    "encode": {"x": "Column", "y": "Row", "value": "Correlation"},
                    "label": {"show": len(labels) <= 8, "color": colors["text"]},
                    "emphasis": {"itemStyle": {"shadowBlur": 8, "shadowColor": colors["border"]}},
                }
            ],
        },
        key="dataset_correlation_chart",
        alt="Correlation heatmap computed from numeric columns in the uploaded dataset",
    )
    st.dataframe(
        matrix.reset_index(names="Column"),
        hide_index=True,
        alt="Correlation values computed from the uploaded dataset",
    )


def render_data_analysis() -> None:
    page_heading(
        "Data Analysis",
        "Review the uploaded dataset's structure, distributions, and quality.",
        ":material/analytics:",
    )

    dataset = st.session_state.get("uploaded_dataset")
    if not isinstance(dataset, pd.DataFrame):
        st.info("Upload a dataset before running analysis.")
        page_link("upload", "Upload a dataset", ":material/upload_file:")
        return

    target_choice = st.selectbox(
        "Target column for leakage checks",
        ["Not selected", *dataset.columns.tolist()],
        key="analysis_target_column",
        help="Choose a target to check for exact copies and near-perfect numeric correlation.",
    )
    target_column = None if target_choice == "Not selected" else target_choice

    try:
        report = analyze_uploaded_dataset(dataset)
        validation = validate_uploaded_dataset(dataset, target_column)
    except (KeyError, TypeError, ValueError) as error:
        st.error(f"Analysis could not be completed: {error}")
        return

    overview = report["overview"]
    missing_total = sum(item["count"] for item in report["missing_values"].values())
    with st.grid("auto", min_column_width=180, gap="small"):
        st.metric("Rows", f'{overview["total_rows"]:,}', border=True)
        st.metric("Columns", f'{overview["total_columns"]:,}', border=True)
        st.metric("Missing values", f"{missing_total:,}", border=True)
        st.metric("Duplicate rows", f'{overview["duplicate_rows"]:,}', border=True)

    st.space("medium")
    profile, quality = st.tabs(["Column profile", "Data quality"])
    with profile:
        column_profile, detail_profile = st.columns([1.1, 0.9], gap="large")
        with column_profile:
            with st.container(border=True):
                st.subheader("Column overview", icon=":material/table_chart:")
                profile_table = pd.DataFrame(report["column_types"]).T.reset_index(names="Column")
                st.dataframe(
                    profile_table,
                    hide_index=True,
                    alt="Types, unique values, and null counts for dataset columns",
                )
        with detail_profile:
            with st.container(border=True):
                st.subheader("Selected column", icon=":material/preview:")
                selected_column = st.selectbox(
                    "Column",
                    dataset.columns.tolist(),
                    key="analysis_profile_column",
                    label_visibility="collapsed",
                )
                try:
                    details = get_dataset_profile(dataset, selected_column)
                except (KeyError, TypeError, ValueError) as error:
                    st.error(f"Column profile could not be loaded: {error}")
                else:
                    st.caption(f'{details["dtype"]} · {details["unique_count"]:,} unique values')
                    with st.grid("auto", min_column_width=130, gap="small"):
                        st.metric("Rows", f'{details["total_count"]:,}', border=True)
                        st.metric("Missing", f'{details["missing_count"]:,}', border=True)
                        st.metric("Missing (%)", f'{details["missing_percentage"]:.2f}%', border=True)
                    if "statistics" in details:
                        st.dataframe(
                            pd.DataFrame([details["statistics"]]),
                            hide_index=True,
                            alt="Numeric statistics for the selected dataset column",
                        )
                    elif details.get("top_values"):
                        top_values = pd.DataFrame(
                            [
                                {"Value": value, "Count": count}
                                for value, count in details["top_values"].items()
                            ]
                        )
                        st.dataframe(
                            top_values,
                            hide_index=True,
                            alt="Most frequent real values in the selected column",
                        )

    with quality:
        quality_report = validation["data_quality"]
        quality_left, quality_right = st.columns([1, 1], gap="large")
        with quality_left:
            with st.container(border=True):
                st.subheader("Quality checks", icon=":material/verified:")
                st.metric("Status", "Valid" if quality_report["is_valid"] else "Needs attention", border=True)
                st.metric("Warnings", str(quality_report["total_warnings"]), border=True)
                st.metric("Issues", str(quality_report["total_issues"]), border=True)
                if quality_report["warnings"]:
                    st.dataframe(
                        pd.DataFrame(quality_report["warnings"]),
                        hide_index=True,
                        alt="Warnings reported by dataset validation",
                    )
                if quality_report["issues"]:
                    st.dataframe(
                        pd.DataFrame(quality_report["issues"]),
                        hide_index=True,
                        alt="Issues reported by dataset validation",
                    )
                if not quality_report["warnings"] and not quality_report["issues"]:
                    st.info("No quality warnings or issues were reported.")
        with quality_right:
            with st.container(border=True):
                st.subheader("Potential target leakage", icon=":material/warning:")
                leakage = validation["data_leakage"]
                if leakage is None:
                    st.info("Select a target column to run leakage checks.")
                elif not leakage["warnings"]:
                    st.success(f'No leakage indicators found for "{leakage["target_column"]}".')
                else:
                    st.warning(
                        f'{leakage["potential_leakage_count"]} potential leakage indicator(s) '
                        f'for "{leakage["target_column"]}".'
                    )
                    st.dataframe(
                        pd.DataFrame(leakage["warnings"]),
                        hide_index=True,
                        alt="Potential target leakage indicators detected in the selected dataset",
                    )

    st.space("medium")
    missing_tab, numeric_tab, categorical_tab, correlation_tab = st.tabs(
        ["Missing values", "Numeric summary", "Categorical summary", "Correlations"]
    )
    with missing_tab:
        st.subheader("Missing values by column")
        _render_missing_values(report["missing_values"])
    with numeric_tab:
        st.subheader("Numeric summary")
        if report["numerical_summary"]:
            numeric_summary = pd.DataFrame(report["numerical_summary"]).T.reset_index(names="Column")
            st.dataframe(
                numeric_summary,
                hide_index=True,
                alt="Descriptive statistics calculated from numeric dataset columns",
            )
        else:
            st.info("This dataset has no numeric columns to summarize.")
    with categorical_tab:
        st.subheader("Categorical summary")
        if report["categorical_summary"]:
            categorical_summary = pd.DataFrame(report["categorical_summary"]).T.reset_index(names="Column")
            st.dataframe(
                categorical_summary,
                hide_index=True,
                alt="Distinct counts and most frequent values for categorical columns",
            )
        else:
            st.info("This dataset has no categorical columns to summarize.")
    with correlation_tab:
        st.subheader("Numeric correlations")
        _render_correlation(report["correlation"])

    st.space("medium")
    st.subheader("Data preview")
    st.dataframe(
        dataset.head(25),
        hide_index=True,
        alt="First 25 rows of the uploaded dataset",
    )
