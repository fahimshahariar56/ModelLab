import pandas as pd
import streamlit as st

from components.common import page_heading, page_link
from services.ml_service import analyze_uploaded_dataset, validate_uploaded_dataset


def render_data_analysis() -> None:
    page_heading(
        "Data Analysis",
        "Review the uploaded dataset's structure and quality.",
        ":material/analytics:",
    )

    dataset = st.session_state.get("uploaded_dataset")
    if not isinstance(dataset, pd.DataFrame):
        st.info("Upload a dataset before running analysis.")
        page_link("upload", "Upload a dataset", ":material/upload_file:")
        return

    try:
        report = analyze_uploaded_dataset(dataset)
        validation = validate_uploaded_dataset(dataset)
    except Exception as error:
        st.error(f"Analysis failed: {error}")
        return

    overview = report["overview"]
    with st.grid("auto", min_column_width=180, gap="small"):
        st.metric("Rows", f'{overview["total_rows"]:,}', border=True)
        st.metric("Columns", f'{overview["total_columns"]:,}', border=True)
        st.metric("Missing values", str(sum(item["count"] for item in report["missing_values"].values())), border=True)
        st.metric("Duplicate rows", str(overview["duplicate_rows"]), border=True)

    st.space("medium")
    left, right = st.columns([1, 1], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Column profile", icon=":material/table_chart:")
            profile = pd.DataFrame(report["column_types"]).T.reset_index(names="Column")
            st.dataframe(profile, hide_index=True, alt="Types and null counts for dataset columns")
    with right:
        with st.container(border=True):
            st.subheader("Data quality", icon=":material/verified:")
            quality = validation["data_quality"]
            st.metric("Valid", "Yes" if quality["is_valid"] else "No", border=True)
            st.metric("Warnings", str(quality["total_warnings"]), border=True)
            if quality["warnings"]:
                st.dataframe(pd.DataFrame(quality["warnings"]), hide_index=True, alt="Data quality warnings")
            if quality["issues"]:
                st.dataframe(pd.DataFrame(quality["issues"]), hide_index=True, alt="Data quality issues")

    st.space("medium")
    st.subheader("Data preview")
    st.dataframe(dataset.head(25), hide_index=True, alt="First 25 rows of the uploaded dataset")
