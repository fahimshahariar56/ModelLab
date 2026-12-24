from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st


FRONTEND_DIR = Path(__file__).parent
ASSET_DIR = FRONTEND_DIR / "assets"

st.set_page_config(
    page_title="ModelLab",
    page_icon=":material/model_training:",
    layout="wide",
    initial_sidebar_state="auto",
)


def demo_dataset() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_age": [24, 31, 45, 28, 52, 37, 41, 33, 61, 29, 48, 36],
            "monthly_spend": [42.5, 68.0, 115.2, 54.0, 132.7, 77.5, 91.0, 63.2, 148.0, None, 109.9, 82.4],
            "sessions_per_week": [3, 5, 8, 4, 9, 6, 7, 5, 10, 4, 8, 6],
            "plan": ["Starter", "Pro", "Enterprise", "Starter", "Enterprise", "Pro", "Pro", "Starter", "Enterprise", "Starter", "Pro", "Pro"],
            "tenure_months": [2, 11, 34, 6, 42, 18, 26, 9, 55, 5, 31, 21],
            "churned": [1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0],
        }
    )


MODEL_SCORES = {
    "XGBoost": {"Accuracy": 96.8, "Precision": 95.1, "Recall": 94.6, "F1 score": 94.8},
    "Random forest": {"Accuracy": 94.2, "Precision": 92.4, "Recall": 91.8, "F1 score": 92.1},
    "LightGBM": {"Accuracy": 95.4, "Precision": 93.8, "Recall": 94.0, "F1 score": 93.9},
    "Logistic regression": {"Accuracy": 89.7, "Precision": 87.6, "Recall": 86.9, "F1 score": 87.2},
}

SAVED_MODELS = [
    {"name": "Churn predictor", "algorithm": "XGBoost", "version": "v2.4", "accuracy": 96.8, "updated": "2 hours ago"},
    {"name": "Demand forecaster", "algorithm": "LightGBM", "version": "v1.8", "accuracy": 95.4, "updated": "Yesterday"},
    {"name": "Lead scorer", "algorithm": "Random forest", "version": "v1.2", "accuracy": 94.2, "updated": "Jun 18, 2025"},
    {"name": "Fraud detector", "algorithm": "Logistic regression", "version": "v3.1", "accuracy": 89.7, "updated": "Jun 16, 2025"},
]

st.session_state.setdefault("dark_mode", True)
st.session_state.setdefault("uploaded_dataset", None)
st.session_state.setdefault("uploaded_dataset_name", "")
st.session_state.setdefault("last_experiment", None)
st.session_state.setdefault("email_notifications", True)
st.session_state.setdefault("weekly_summary", False)


def current_dataset() -> tuple[pd.DataFrame, str]:
    dataset = st.session_state.get("uploaded_dataset")
    if isinstance(dataset, pd.DataFrame):
        return dataset, st.session_state.get("uploaded_dataset_name", "Uploaded dataset")
    return demo_dataset(), "Customer churn sample"


def inject_theme_styles() -> None:
    dark = st.session_state.dark_mode
    palette = {
        "scheme": "dark" if dark else "light",
        "bg": "#0b1120" if dark else "#f5f7fb",
        "surface": "#111b2e" if dark else "#ffffff",
        "sidebar": "#0a1020" if dark else "#fbfcfe",
        "text": "#e6edf7" if dark else "#172033",
        "muted": "#9aa8bd" if dark else "#69778d",
        "border": "#243149" if dark else "#e4e9f1",
        "accent": "#60a5fa" if dark else "#2563eb",
        "accent_soft": "#172943" if dark else "#eef4ff",
        "hero": "#101b30" if dark else "#ffffff",
        "input": "#111b2e" if dark else "#ffffff",
        "hover": "#17243a" if dark else "#f1f5fb",
        "shadow": "0 16px 38px rgba(0, 0, 0, .20)" if dark else "0 12px 32px rgba(15, 23, 42, .055)",
    }
    st.html(
        f"""
        <style>
        :root {{
          color-scheme: {palette["scheme"]};
          --ml-bg: {palette["bg"]};
          --ml-surface: {palette["surface"]};
          --ml-sidebar: {palette["sidebar"]};
          --ml-text: {palette["text"]};
          --ml-muted: {palette["muted"]};
          --ml-border: {palette["border"]};
          --ml-accent: {palette["accent"]};
          --ml-accent-soft: {palette["accent_soft"]};
          --ml-hero: {palette["hero"]};
          --ml-input: {palette["input"]};
          --ml-hover: {palette["hover"]};
          --ml-shadow: {palette["shadow"]};
          font-family: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }}
        body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
          background: var(--ml-bg);
          color: var(--ml-text);
        }}
        [data-testid="stHeader"] {{ background: transparent; }}
        [data-testid="stMainBlockContainer"] {{ padding-top: 1.15rem; }}
        [data-testid="stSidebar"] {{
          background: var(--ml-sidebar);
          border-right: 1px solid var(--ml-border);
        }}
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] label {{ color: var(--ml-text); }}
        [data-testid="stSidebarNav"] {{ padding-top: .5rem; }}
        [data-testid="stSidebarNavLink"] {{
          border-radius: 10px;
          margin: 2px 8px;
          transition: background .18s ease, color .18s ease;
        }}
        [data-testid="stSidebarNavLink"]:hover {{ background: var(--ml-hover); }}
        [data-testid="stSidebarNavLink"][aria-current="page"] {{
          background: var(--ml-accent-soft);
          color: var(--ml-accent);
          font-weight: 650;
        }}
        [data-testid="stMarkdownContainer"] h1,
        [data-testid="stMarkdownContainer"] h2,
        [data-testid="stMarkdownContainer"] h3 {{ color: var(--ml-text); letter-spacing: -.025em; }}
        [data-testid="stMarkdownContainer"] strong {{ color: var(--ml-text); }}
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stCaptionContainer"] {{ color: var(--ml-muted); }}
        [data-testid="stWidgetLabel"] p,
        [data-testid="stBaseButton-secondary"] p,
        [data-testid="stBaseButton-tertiary"] p {{ color: var(--ml-text); }}
        [data-testid="stMetric"] {{
          background: var(--ml-surface);
          border: 1px solid var(--ml-border);
          border-radius: 14px;
          padding: 16px 18px;
          box-shadow: 0 2px 8px rgba(15, 23, 42, .025);
        }}
        [data-testid="stMetricLabel"] p {{ color: var(--ml-muted); font-weight: 550; }}
        [data-testid="stMetricValue"] {{ color: var(--ml-text); font-weight: 680; }}
        [data-testid="stDataFrame"], [data-testid="stTable"] {{
          border: 1px solid var(--ml-border);
          border-radius: 12px;
          overflow: hidden;
        }}
        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input,
        [data-testid="stSelectbox"] [data-baseweb="select"] > div,
        [data-testid="stMultiSelect"] [data-baseweb="select"] > div {{
          background: var(--ml-input);
          border-color: var(--ml-border);
          border-radius: 10px;
        }}
        [data-testid="stFileUploader"] section {{
          background: var(--ml-surface);
          border: 1px dashed var(--ml-border);
          border-radius: 16px;
        }}
        [data-testid="stFileUploader"] section:hover {{ border-color: var(--ml-accent); }}
        [data-testid="stBaseButton-secondary"],
        [data-testid="stBaseButton-tertiary"],
        [data-testid="stBaseButton-primary"] {{
          border-radius: 10px;
          transition: transform .16s ease, box-shadow .16s ease, background .16s ease;
        }}
        [data-testid="stBaseButton-secondary"]:hover,
        [data-testid="stBaseButton-primary"]:hover {{
          transform: translateY(-1px);
          box-shadow: var(--ml-shadow);
        }}
        .st-key-topbar [data-testid="stBaseButton-secondary"] {{
          background: var(--ml-surface);
          border-color: var(--ml-border);
          color: var(--ml-text);
        }}
        .st-key-topbar [data-testid="stBaseButton-secondary"] p {{
          color: var(--ml-text);
        }}
        .st-key-topbar [data-testid="stPopoverButton"] {{
          background: var(--ml-surface);
          border: 1px solid var(--ml-border);
          border-radius: 10px;
          color: var(--ml-text);
        }}
        .st-key-topbar [data-testid="stPopoverButton"] p,
        .st-key-topbar [data-testid="stPopoverButton"] svg {{
          color: var(--ml-text);
          fill: var(--ml-text);
        }}
        [data-testid="stMain"] a:not([href^="#"]),
        [data-testid="stSidebarNavLink"] {{
          color: var(--ml-accent);
        }}
        .ml-user-card, .ml-user-card strong {{ color: var(--ml-text); }}
        .st-key-welcome-panel {{
          background: linear-gradient(125deg, var(--ml-hero), var(--ml-accent-soft));
          border: 1px solid var(--ml-border);
          border-radius: 20px;
          padding: 1.25rem 1.5rem;
          box-shadow: var(--ml-shadow);
        }}
        .st-key-workflow-panel, .st-key-upload-panel {{
          background: var(--ml-surface);
          border-radius: 16px;
        }}
        .st-key-topbar {{
          border-bottom: 1px solid var(--ml-border);
          padding-bottom: .35rem;
          margin-bottom: .8rem;
        }}
        .ml-eyebrow {{
          color: var(--ml-accent);
          font-size: .75rem;
          font-weight: 700;
          letter-spacing: .11em;
          text-transform: uppercase;
        }}
        .ml-note {{
          border-left: 3px solid var(--ml-accent);
          background: var(--ml-accent-soft);
          border-radius: 0 10px 10px 0;
          color: var(--ml-text);
          padding: .8rem 1rem;
          margin: .5rem 0 1rem;
        }}
        .ml-avatar {{
          display: inline-flex;
          width: 38px;
          height: 38px;
          border-radius: 12px;
          align-items: center;
          justify-content: center;
          color: #fff;
          background: linear-gradient(145deg, #2563eb, #7c3aed);
          font-size: .8rem;
          font-weight: 700;
        }}
        .ml-user-card {{
          display: flex;
          align-items: center;
          gap: .65rem;
          padding: .8rem .35rem .2rem;
          border-top: 1px solid var(--ml-border);
          margin-top: 1.2rem;
        }}
        @media (max-width: 760px) {{
          [data-testid="stMainBlockContainer"] {{ padding: .65rem .8rem 1.5rem; }}
          .st-key-welcome-panel {{ padding: 1rem; border-radius: 16px; }}
          [data-testid="stMetric"] {{ padding: 12px; }}
        }}
        @media (prefers-reduced-motion: reduce) {{
          *, *::before, *::after {{ scroll-behavior: auto !important; transition-duration: .01ms !important; }}
        }}
        </style>
        """
    )


def echart_line(data: pd.DataFrame, x: str, y: str, alt: str, key: str) -> None:
    dark = st.session_state.dark_mode
    axis_color = "#9aa8bd" if dark else "#69778d"
    grid_color = "#29384f" if dark else "#dce3ed"
    st.echarts_chart(
        {
            "dataset": {"source": data},
            "tooltip": {"trigger": "axis"},
            "textStyle": {"color": "#c4cfdf" if dark else "#475569"},
            "grid": {"left": 12, "right": 16, "top": 18, "bottom": 8, "containLabel": True},
            "xAxis": {
                "type": "category",
                "boundaryGap": False,
                "axisTick": {"show": False},
                "axisLabel": {"color": axis_color},
                "axisLine": {"lineStyle": {"color": grid_color}},
            },
            "yAxis": {
                "type": "value",
                "axisLabel": {"color": axis_color},
                "splitLine": {"lineStyle": {"color": grid_color}},
            },
            "series": [
                {
                    "type": "line",
                    "color": "#60a5fa" if dark else "#2563eb",
                    "smooth": True,
                    "showSymbol": False,
                    "lineStyle": {"width": 3},
                    "areaStyle": {"opacity": 0.08},
                    "encode": {"x": x, "y": y},
                }
            ],
        },
        key=key,
        alt=alt,
    )


def echart_bar(data: pd.DataFrame, x: str, y: str, alt: str, key: str) -> None:
    dark = st.session_state.dark_mode
    axis_color = "#9aa8bd" if dark else "#69778d"
    grid_color = "#29384f" if dark else "#dce3ed"
    st.echarts_chart(
        {
            "dataset": {"source": data},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "textStyle": {"color": "#c4cfdf" if dark else "#475569"},
            "grid": {"left": 12, "right": 16, "top": 18, "bottom": 8, "containLabel": True},
            "xAxis": {
                "type": "category",
                "axisTick": {"show": False},
                "axisLabel": {"color": axis_color},
                "axisLine": {"lineStyle": {"color": grid_color}},
            },
            "yAxis": {
                "type": "value",
                "axisLabel": {"color": axis_color},
                "splitLine": {"lineStyle": {"color": grid_color}},
            },
            "series": [
                {
                    "type": "bar",
                    "itemStyle": {"color": "#60a5fa" if dark else "#2563eb"},
                    "barMaxWidth": 34,
                    "encode": {"x": x, "y": y},
                }
            ],
        },
        key=key,
        alt=alt,
    )


def page_heading(title: str, subtitle: str, icon: str) -> None:
    st.title(title, icon=icon)
    st.caption(subtitle)


def render_home() -> None:
    with st.container(key="welcome-panel"):
        st.markdown('<div class="ml-eyebrow">Your machine learning workspace</div>', unsafe_allow_html=True)
        st.subheader("Good afternoon, Alex")
        st.write("Your next great model starts with a good question. Pick up where you left off.")
        with st.container(horizontal=True):
            st.page_link(upload_page, label="Upload a dataset", icon=":material/upload_file:")
            st.page_link(train_page, label="Start an experiment", icon=":material/rocket_launch:")

    st.space("medium")
    metrics = [
        ("Datasets", "04", "+2 this month"),
        ("Experiments", "28", "+6 this week"),
        ("Models trained", "12", "+3 this month"),
    ]
    with st.grid("auto", min_column_width=220, gap="small"):
        for label, value, delta in metrics:
            st.metric(label, value, delta, border=True)
        st.metric("Best accuracy", "96.8%", border=True)

    st.space("medium")
    st.subheader("Workspace activity")
    activity_column, workflow_column = st.columns([1.55, 1], gap="large")
    with activity_column:
        with st.container(border=True):
            st.markdown("**Experiment activity**")
            st.caption("Successful runs over the last 7 days")
            activity = pd.DataFrame(
                {
                    "Day": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                    "Runs": [4, 7, 5, 9, 6, 11, 8],
                }
            )
            echart_line(activity, "Day", "Runs", "Experiment runs peaked on Saturday", "home_activity_chart")
    with workflow_column:
        with st.container(key="workflow-panel", border=True):
            st.markdown("**Your ML workflow**")
            st.caption("A clear path from raw data to useful predictions.")
            for number, (label, detail, icon) in enumerate(
                [
                    ("Prepare data", "Import and understand your dataset", ":material/database:"),
                    ("Train a model", "Configure an experiment", ":material/model_training:"),
                    ("Evaluate results", "Review metrics and compare runs", ":material/query_stats:"),
                ],
                start=1,
            ):
                st.markdown(f'**0{number} &nbsp; {icon} {label}**')
                st.caption(detail)
                if number < 3:
                    st.space("small")

    st.space("medium")
    recent_column, quick_column = st.columns([1.55, 1], gap="large")
    with recent_column:
        with st.container(border=True):
            st.markdown("**Recent activity**")
            recent = pd.DataFrame(
                {
                    "Experiment": ["Churn prediction · v2.4", "Demand forecast · v1.8", "Lead scoring · v1.2"],
                    "Status": ["Completed", "Completed", "In review"],
                    "Updated": ["12 min ago", "Yesterday", "Jun 18"],
                    "Score": ["96.8%", "95.4%", "94.2%"],
                }
            )
            st.dataframe(recent, hide_index=True, alt="Latest experiment activity and model scores")
    with quick_column:
        with st.container(border=True):
            st.markdown("**Quick actions**")
            st.page_link(analysis_page, label="Explore a dataset", icon=":material/analytics:")
            st.page_link(compare_page, label="Compare model runs", icon=":material/compare_arrows:")
            st.page_link(saved_page, label="Browse saved models", icon=":material/inventory_2:")


def render_upload() -> None:
    page_heading(
        "Upload dataset",
        "Bring your data into the workspace and get it ready for exploration.",
        ":material/upload_file:",
    )
    left, right = st.columns([1.35, 0.8], gap="large")
    with left:
        with st.container(key="upload-panel", border=True):
            st.markdown("**Add a CSV file**")
            st.caption("Drop a file here or browse from your computer. Up to 50 MB.")
            uploaded_file = st.file_uploader(
                "Choose a CSV file",
                type=["csv"],
                max_upload_size=50,
                key="dataset_upload",
                help="CSV files are parsed for this session only. No database or remote service is used.",
            )
            if uploaded_file is not None:
                try:
                    uploaded_file.seek(0)
                    uploaded_data = pd.read_csv(uploaded_file)
                except (UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError, ValueError) as error:
                    st.error(f"We couldn't read that CSV. Check the file format and try again. Details: {error}")
                else:
                    if uploaded_data.empty:
                        st.warning("This file has column headers but no data rows.")
                    else:
                        st.session_state.uploaded_dataset = uploaded_data
                        st.session_state.uploaded_dataset_name = uploaded_file.name
                        st.success(f"{uploaded_file.name} is ready for this session.")
                        st.caption(f"{len(uploaded_data):,} rows · {len(uploaded_data.columns):,} columns")
            sample = demo_dataset().to_csv(index=False).encode("utf-8")
            with st.container(horizontal=True):
                if st.button("Use the sample dataset", icon=":material/science:", key="load_sample_dataset"):
                    st.session_state.uploaded_dataset = demo_dataset()
                    st.session_state.uploaded_dataset_name = "Customer churn sample"
                    st.success("The sample dataset is ready to explore.")
                st.download_button(
                    "Download sample CSV",
                    data=sample,
                    file_name="customer_churn_sample.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    key="download_sample_csv",
                )
    with right:
        with st.container(border=True):
            st.markdown("**A few things to know**")
            for title, description, icon in [
                ("CSV format", "Comma-separated files work best.", ":material/description:"),
                ("Session only", "Uploaded data stays in this browser session.", ":material/lock:"),
                ("Ready to explore", "Review quality and columns on the analysis page.", ":material/insights:"),
            ]:
                st.markdown(f"**{icon} &nbsp; {title}**")
                st.caption(description)
                st.space("small")

    dataset, dataset_name = current_dataset()
    st.space("medium")
    st.subheader("Current dataset")
    st.caption(dataset_name)
    st.dataframe(dataset.head(8), hide_index=True, alt="Preview of the current dataset")


def render_analysis() -> None:
    dataset, dataset_name = current_dataset()
    page_heading(
        "Data analysis",
        f"Explore the shape, quality, and patterns in {dataset_name}.",
        ":material/analytics:",
    )
    row_count, column_count = dataset.shape
    missing_count = int(dataset.isna().sum().sum())
    duplicate_count = int(dataset.duplicated().sum())
    metric_columns = st.columns(4)
    metric_columns[0].metric("Rows", f"{row_count:,}", border=True)
    metric_columns[1].metric("Columns", str(column_count), border=True)
    metric_columns[2].metric("Missing values", f"{missing_count:,}", border=True)
    metric_columns[3].metric("Duplicate rows", f"{duplicate_count:,}", border=True)

    st.space("medium")
    quality_column, overview_column = st.columns([1, 1.2], gap="large")
    missing_by_column = dataset.isna().sum().rename_axis("Column").reset_index(name="Missing")
    with quality_column:
        with st.container(border=True):
            st.markdown("**Missing values**")
            st.caption("A quick view of data completeness by column")
            echart_bar(
                missing_by_column,
                "Column",
                "Missing",
                "Missing-value counts by dataset column",
                "missing_values_chart",
            )
    numeric_columns = dataset.select_dtypes(include="number").columns
    with overview_column:
        with st.container(border=True):
            st.markdown("**Numeric feature overview**")
            st.caption("Average values across numeric features")
            if len(numeric_columns):
                averages = dataset[numeric_columns].mean().fillna(0).rename_axis("Feature").reset_index(name="Average")
                echart_bar(averages, "Feature", "Average", "Average value for each numeric feature", "numeric_overview_chart")
            else:
                st.info("This dataset doesn't have numeric columns to summarize yet.")

    st.space("medium")
    summary_column, preview_column = st.columns([0.85, 1.4], gap="large")
    with summary_column:
        with st.container(border=True):
            st.markdown("**Column profile**")
            profile = pd.DataFrame(
                {
                    "Column": dataset.columns.astype(str),
                    "Type": [str(dtype) for dtype in dataset.dtypes],
                    "Missing": dataset.isna().sum().values,
                    "Unique": dataset.nunique(dropna=True).values,
                }
            )
            st.dataframe(profile, hide_index=True, alt="Data types, missing values, and unique values by column")
    with preview_column:
        with st.container(border=True):
            st.markdown("**Data preview**")
            st.caption(f"Showing up to 25 of {row_count:,} rows")
            st.dataframe(dataset.head(25), hide_index=True, alt="First 25 rows of the selected dataset")


def render_train() -> None:
    dataset, dataset_name = current_dataset()
    page_heading(
        "Train model",
        "Configure an experiment and review a UI-only training preview.",
        ":material/model_training:",
    )
    st.markdown(
        '<div class="ml-note">This workspace is a frontend demo. Submitting saves your experiment configuration to this session; it does not fit or persist a machine-learning model.</div>',
        unsafe_allow_html=True,
    )
    target_default = "churned" if "churned" in dataset.columns else str(dataset.columns[-1])
    with st.form("training_configuration"):
        st.markdown("**Experiment setup**")
        model_column, target_column = st.columns(2)
        with model_column:
            algorithm = st.selectbox(
                "Algorithm",
                ["XGBoost", "Random forest", "LightGBM", "Logistic regression"],
                key="training_algorithm",
                persist_state="session",
            )
        with target_column:
            target = st.selectbox(
                "Target column",
                dataset.columns.astype(str).tolist(),
                index=dataset.columns.astype(str).tolist().index(target_default),
                key="training_target",
                persist_state="session",
            )
        features = [str(column) for column in dataset.columns if str(column) != target]
        selected_features = st.multiselect(
            "Input features",
            features,
            default=features,
            key="training_features",
            persist_state="session",
        )
        st.markdown("**Training configuration**")
        config_columns = st.columns(3)
        with config_columns[0]:
            test_split = st.slider(
                "Test split",
                min_value=10,
                max_value=40,
                value=20,
                step=5,
                format="%d%%",
                key="training_test_split",
                persist_state="session",
            )
        with config_columns[1]:
            iterations = st.slider(
                "Training iterations",
                min_value=50,
                max_value=500,
                value=200,
                step=50,
                key="training_iterations",
                persist_state="session",
            )
        with config_columns[2]:
            learning_rate = st.select_slider(
                "Learning rate",
                options=[0.01, 0.05, 0.1, 0.2],
                value=0.05,
                key="training_learning_rate",
                persist_state="session",
            )
        submitted = st.form_submit_button(
            "Save experiment preview",
            type="primary",
            icon=":material/save:",
            width="stretch",
        )

    if submitted:
        if not selected_features:
            st.error("Choose at least one input feature before saving the preview.")
        else:
            st.session_state.last_experiment = {
                "algorithm": algorithm,
                "target": target,
                "features": selected_features,
                "test_split": test_split,
                "iterations": iterations,
                "learning_rate": learning_rate,
                "dataset": dataset_name,
            }
            st.success("Experiment configuration saved to this session. No model was trained.")

    last_experiment = st.session_state.get("last_experiment")
    if last_experiment:
        st.space("medium")
        with st.container(border=True):
            st.markdown("**Latest experiment preview**")
            st.caption(
                f'{last_experiment["algorithm"]} · {last_experiment["dataset"]} · target: {last_experiment["target"]}'
            )
            st.json(last_experiment, expanded=False)


def render_evaluate() -> None:
    page_heading(
        "Evaluate model",
        "Review a sample classification report and understand each metric at a glance.",
        ":material/query_stats:",
    )
    model_name = st.selectbox(
        "Select a model",
        list(MODEL_SCORES),
        key="evaluation_model",
        persist_state="session",
    )
    scores = MODEL_SCORES[model_name]
    metric_columns = st.columns(4)
    for column, label in zip(metric_columns, ["Accuracy", "Precision", "Recall", "F1 score"]):
        column.metric(label, f'{scores[label]:.1f}%', border=True)

    st.space("medium")
    matrix_column, performance_column = st.columns([1, 1.25], gap="large")
    with matrix_column:
        with st.container(border=True):
            st.markdown("**Confusion matrix**")
            st.caption("Sample validation set · actual vs. predicted")
            confusion = pd.DataFrame(
                [
                    {"Predicted": "Retained", "Actual": "Retained", "Count": 412},
                    {"Predicted": "Churned", "Actual": "Retained", "Count": 18},
                    {"Predicted": "Retained", "Actual": "Churned", "Count": 23},
                    {"Predicted": "Churned", "Actual": "Churned", "Count": 147},
                ]
            )
            st.echarts_chart(
                {
                    "dataset": {"source": confusion},
                    "tooltip": {"position": "top"},
                    "textStyle": {
                        "color": "#c4cfdf" if st.session_state.dark_mode else "#475569"
                    },
                    "grid": {"left": 8, "right": 8, "top": 12, "bottom": 12, "containLabel": True},
                    "xAxis": {
                        "type": "category",
                        "name": "Predicted",
                        "axisTick": {"show": False},
                        "axisLabel": {
                            "color": "#9aa8bd" if st.session_state.dark_mode else "#69778d"
                        },
                    },
                    "yAxis": {
                        "type": "category",
                        "name": "Actual",
                        "axisTick": {"show": False},
                        "axisLabel": {
                            "color": "#9aa8bd" if st.session_state.dark_mode else "#69778d"
                        },
                    },
                    "visualMap": {"min": 0, "max": 450, "calculable": False, "orient": "horizontal", "left": "center", "bottom": 0},
                    "series": [
                        {
                            "type": "heatmap",
                            "encode": {"x": "Predicted", "y": "Actual", "value": "Count"},
                            "label": {"show": True},
                            "emphasis": {"itemStyle": {"shadowBlur": 8, "shadowColor": "rgba(0, 0, 0, .25)"}},
                        }
                    ],
                },
                key="evaluation_confusion_matrix",
                alt="The sample model correctly classified most retained and churned customers",
            )
    with performance_column:
        with st.container(border=True):
            st.markdown("**Performance by metric**")
            st.caption(f"Sample validation scores for {model_name}")
            performance = pd.DataFrame(
                {"Metric": list(scores), "Score": list(scores.values())}
            )
            echart_bar(performance, "Metric", "Score", "Sample classification metrics, all above 85 percent", "evaluation_metrics_chart")

    st.space("small")
    st.caption("Evaluation values are illustrative placeholders and are not calculated from a trained model.")


def render_compare() -> None:
    page_heading(
        "Compare models",
        "See how saved experiment results stack up across the metrics that matter.",
        ":material/compare_arrows:",
    )
    selected_models = st.multiselect(
        "Models to compare",
        list(MODEL_SCORES),
        default=["XGBoost", "Random forest", "LightGBM"],
        key="comparison_models",
        persist_state="session",
    )
    if not selected_models:
        st.info("Select at least one model to see the comparison.")
        return

    comparison = pd.DataFrame(
        [
            {"Model": name, **MODEL_SCORES[name]}
            for name in selected_models
        ]
    )
    best_model = comparison.sort_values("Accuracy", ascending=False).iloc[0]
    st.markdown(
        f'**Top sample score:** {best_model["Model"]} &nbsp; · &nbsp; {best_model["Accuracy"]:.1f}% accuracy'
    )
    st.space("small")
    chart_column, table_column = st.columns([1.15, 1], gap="large")
    with chart_column:
        with st.container(border=True):
            st.markdown("**Metric comparison**")
            st.caption("Illustrative validation scores")
            wide_comparison = comparison[["Model", "Accuracy", "Precision", "Recall", "F1 score"]]
            st.echarts_chart(
                {
                    "dataset": {"source": wide_comparison},
                    "legend": {
                        "bottom": 0,
                        "textStyle": {
                            "color": "#c4cfdf" if st.session_state.dark_mode else "#475569"
                        },
                    },
                    "tooltip": {"trigger": "axis"},
                    "textStyle": {
                        "color": "#c4cfdf" if st.session_state.dark_mode else "#475569"
                    },
                    "grid": {"left": 12, "right": 16, "top": 16, "bottom": 36, "containLabel": True},
                    "xAxis": {
                        "type": "category",
                        "axisTick": {"show": False},
                        "axisLabel": {
                            "color": "#9aa8bd" if st.session_state.dark_mode else "#69778d"
                        },
                    },
                    "yAxis": {
                        "type": "value",
                        "min": 70,
                        "max": 100,
                        "name": "Score (%)",
                        "axisLabel": {
                            "color": "#9aa8bd" if st.session_state.dark_mode else "#69778d"
                        },
                    },
                    "series": [
                        {"type": "bar", "name": metric, "encode": {"x": "Model", "y": metric}, "barMaxWidth": 22}
                        for metric in ["Accuracy", "Precision", "Recall", "F1 score"]
                    ],
                },
                key="model_comparison_chart",
                alt="Illustrative model scores are close, with XGBoost leading on accuracy",
            )
    with table_column:
        with st.container(border=True):
            st.markdown("**At a glance**")
            st.dataframe(
                comparison,
                hide_index=True,
                column_config={
                    "Accuracy": st.column_config.ProgressColumn("Accuracy", min_value=0, max_value=100, format="%.1f%%"),
                    "Precision": st.column_config.ProgressColumn("Precision", min_value=0, max_value=100, format="%.1f%%"),
                    "Recall": st.column_config.ProgressColumn("Recall", min_value=0, max_value=100, format="%.1f%%"),
                    "F1 score": st.column_config.ProgressColumn("F1 score", min_value=0, max_value=100, format="%.1f%%"),
                },
                alt="Illustrative comparison of accuracy, precision, recall, and F1 score",
            )
    st.caption("Comparison values are placeholders for visual demonstration.")


def render_saved_models() -> None:
    page_heading(
        "Saved models",
        "A tidy library of models from your recent experiments.",
        ":material/inventory_2:",
    )
    count_column, accuracy_column, refresh_column = st.columns(3)
    count_column.metric("Models in library", str(len(SAVED_MODELS)), border=True)
    accuracy_column.metric("Average sample accuracy", "94.0%", border=True)
    refresh_column.metric("Latest update", "2 hours ago", border=True)
    st.space("medium")
    for start in range(0, len(SAVED_MODELS), 2):
        columns = st.columns(2, gap="large")
        for column, model in zip(columns, SAVED_MODELS[start : start + 2]):
            with column:
                with st.container(border=True):
                    st.markdown(f'### {model["name"]}')
                    st.caption(f'{model["algorithm"]}  ·  {model["version"]}  ·  Updated {model["updated"]}')
                    st.metric("Sample accuracy", f'{model["accuracy"]:.1f}%', border=True)
                    actions = st.columns(2)
                    with actions[0]:
                        st.page_link(evaluate_page, label="View evaluation", icon=":material/arrow_forward:")
                    with actions[1]:
                        st.download_button(
                            "Export details",
                            data=json.dumps(model, indent=2),
                            file_name=f'{model["name"].lower().replace(" ", "_")}_metadata.json',
                            mime="application/json",
                            icon=":material/download:",
                            key=f'export_{model["name"].lower().replace(" ", "_")}',
                        )
    st.caption("Model cards and metrics are illustrative placeholders; no model files are stored by this demo.")


def render_about() -> None:
    page_heading(
        "About ModelLab",
        "A thoughtful workspace for turning machine-learning ideas into experiments.",
        ":material/info:",
    )
    with st.container(key="welcome-panel"):
        st.markdown('<div class="ml-eyebrow">ModelLab · Experiment platform</div>', unsafe_allow_html=True)
        st.subheader("From raw data to confident decisions.")
        st.write(
            "ModelLab brings dataset exploration, experiment configuration, "
            "and model evaluation into one clear, focused workspace."
        )
    st.space("medium")
    st.subheader("Built around the way you work")
    first, second, third = st.columns(3)
    for column, icon, title, body in [
        (first, ":material/insights:", "Understand your data", "Spot gaps, review distributions, and get a feel for your features."),
        (second, ":material/tune:", "Shape experiments", "Keep model choices, targets, and training settings easy to compare."),
        (third, ":material/verified:", "Make better decisions", "Bring evaluation metrics into view and learn where each model shines."),
    ]:
        with column:
            with st.container(border=True):
                st.subheader(title, icon=icon)
                st.write(body)
    st.space("medium")
    left, right = st.columns([1.1, 0.9], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("**A simple workflow**")
            st.markdown("1. Add a dataset and review its quality.")
            st.markdown("2. Configure an experiment with a target and features.")
            st.markdown("3. Compare evaluation metrics and save what works.")
    with right:
        with st.container(border=True):
            st.markdown("**About this demo**")
            st.write("This interface is a frontend prototype. It uses sample values for visual demonstration and does not connect to ML services, APIs, or a database.")
            st.badge("Frontend demo", icon=":material/visibility:", color="blue")


def switch_appearance() -> None:
    st.session_state.dark_mode = not st.session_state.dark_mode


def render_settings() -> None:
    page_heading(
        "Settings",
        "Personalize your workspace and choose how ModelLab keeps you in the loop.",
        ":material/settings:",
    )
    appearance_column, preferences_column = st.columns([1, 1], gap="large")
    with appearance_column:
        with st.container(border=True):
            st.markdown("**Appearance**")
            st.caption("Choose the workspace theme that feels right.")
            current_mode = "Dark" if st.session_state.dark_mode else "Light"
            st.badge(f"{current_mode} mode is active", icon=":material/contrast:", color="blue")
            st.space("small")
            st.button(
                f"Switch to {'light' if st.session_state.dark_mode else 'dark'} mode",
                icon=":material/brightness_6:",
                on_click=switch_appearance,
                key="settings_theme_toggle",
            )
            st.caption("You can also change the theme from the sidebar at any time.")
    with preferences_column:
        with st.container(border=True):
            st.markdown("**Notifications**")
            st.caption("Manage local demo preferences for workspace updates.")
            st.toggle(
                "Experiment updates",
                key="email_notifications",
                help="Preference is stored for this browser session only.",
                persist_state="session",
            )
            st.toggle(
                "Weekly workspace summary",
                key="weekly_summary",
                help="Preference is stored for this browser session only.",
                persist_state="session",
            )
    st.space("medium")
    with st.container(border=True):
        st.markdown("**Workspace preferences**")
        st.caption("Your demo workspace is local to this session. Uploaded data and settings are not written to a database.")
        preference_columns = st.columns(3)
        preference_columns[0].metric("Workspace", "Personal", border=True)
        preference_columns[1].metric("Data retention", "Session only", border=True)
        preference_columns[2].metric("Plan", "Community", border=True)


def render_topbar(page: st.Page) -> None:
    with st.container(key="topbar"):
        crumb_column, notification_column, profile_column = st.columns([7, 1.4, 1.8], vertical_alignment="center")
        with crumb_column:
            st.caption(f"Workspace  /  {page.title}")
        with notification_column:
            with st.popover("Alerts", icon=":material/notifications:", help="Workspace notifications"):
                st.markdown("**You're all caught up**")
                st.caption("New experiment updates will appear here.")
        with profile_column:
            with st.popover("Alex Morgan", icon=":material/account_circle:", help="Profile and workspace"):
                st.markdown("**Alex Morgan**")
                st.caption("Personal workspace · Demo")
                st.page_link(settings_page, label="Workspace settings", icon=":material/settings:")


inject_theme_styles()
st.logo(
    str(ASSET_DIR / ("logo-dark.svg" if st.session_state.dark_mode else "logo-light.svg")),
    size="medium",
    icon_image=str(ASSET_DIR / "logo-mark.svg"),
    icon_size="small",
)

home_page = st.Page(
    render_home,
    title="Home",
    icon=":material/home:",
    help="See workspace metrics, recent experiment activity, and quick ways to get started.",
    default=True,
)
upload_page = st.Page(
    render_upload,
    title="Upload dataset",
    icon=":material/upload_file:",
    url_path="upload",
    help="Upload a CSV for this session, preview the rows, or try the included sample dataset.",
)
analysis_page = st.Page(
    render_analysis,
    title="Data analysis",
    icon=":material/analytics:",
    url_path="analysis",
    help="Review dataset shape, missing values, numeric features, and a sample of the data.",
)
train_page = st.Page(
    render_train,
    title="Train model",
    icon=":material/model_training:",
    url_path="train",
    help="Choose a model configuration and save a frontend-only experiment preview.",
)
evaluate_page = st.Page(
    render_evaluate,
    title="Evaluate model",
    icon=":material/query_stats:",
    url_path="evaluate",
    help="Explore illustrative classification metrics, a confusion matrix, and performance scores.",
)
compare_page = st.Page(
    render_compare,
    title="Compare models",
    icon=":material/compare_arrows:",
    url_path="compare",
    help="Compare sample model metrics in a chart and a sortable performance table.",
)
saved_page = st.Page(
    render_saved_models,
    title="Saved models",
    icon=":material/inventory_2:",
    url_path="saved-models",
    help="Browse sample model cards and export their illustrative metadata.",
)
about_page = st.Page(
    render_about,
    title="About",
    icon=":material/info:",
    url_path="about",
    help="Learn about the ModelLab workflow and the limits of this frontend demo.",
)
settings_page = st.Page(
    render_settings,
    title="Settings",
    icon=":material/settings:",
    url_path="settings",
    help="Adjust theme and session-only notification preferences.",
)

page = st.navigation(
    {
        "Workspace": [home_page, upload_page, analysis_page, train_page, evaluate_page, compare_page],
        "Library": [saved_page],
        "Resources": [about_page, settings_page],
    },
    position="sidebar",
)

with st.sidebar:
    st.toggle(
        "Dark mode",
        key="dark_mode",
        help="Switch the workspace between light and dark themes.",
    )
    st.markdown(
        '<div class="ml-user-card"><span class="ml-avatar">AM</span><div><strong>Alex Morgan</strong><br><span style="color:var(--ml-muted);font-size:.8rem">Personal workspace</span></div></div>',
        unsafe_allow_html=True,
    )

render_topbar(page)
page.run()
