
from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st


# ==========================================
# Project Paths
# ==========================================

FRONTEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = FRONTEND_DIR.parent

for path in (str(PROJECT_ROOT), str(FRONTEND_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)


# ==========================================
# Project Imports
# ==========================================

from database.init_db import setup_database

from config.theme import initialize_theme, inject_theme_styles
from components.sidebar import render_sidebar
from components.topbar import render_topbar


# ==========================================
# Database Initialization
# ==========================================

setup_database()


# ==========================================
# Page Render Functions
# ==========================================

def _render_home() -> None:
    from app_pages.home import render_home
    render_home()


def _render_upload_dataset() -> None:
    from app_pages.upload_dataset import render_upload_dataset
    render_upload_dataset()


def _render_data_analysis() -> None:
    from app_pages.data_analysis import render_data_analysis
    render_data_analysis()


def _render_train_model() -> None:
    from app_pages.train_model import render_train_model
    render_train_model()


def _render_evaluate_model() -> None:
    from app_pages.evaluate_model import render_evaluate_model
    render_evaluate_model()


def _render_compare_models() -> None:
    from app_pages.compare_models import render_compare_models
    render_compare_models()


def _render_saved_models() -> None:
    from app_pages.saved_models import render_saved_models
    render_saved_models()


def _render_about() -> None:
    from app_pages.about import render_about
    render_about()


def _render_settings() -> None:
    from app_pages.settings import render_settings
    render_settings()


# ==========================================
# Streamlit Configuration
# ==========================================

st.set_page_config(
    page_title="ModelLab",
    page_icon=":material/model_training:",
    layout="wide",
    initial_sidebar_state="auto",
)


# ==========================================
# Theme Initialization
# ==========================================

initialize_theme()
inject_theme_styles()


# ==========================================
# Page Configuration
# ==========================================

home_page = st.Page(
    _render_home,
    title="Home",
    icon=":material/home:",
    url_path="",
    default=True,
    help="View workspace status, uploaded datasets, experiments, and next actions."
)

upload_page = st.Page(
    _render_upload_dataset,
    title="Upload Dataset",
    icon=":material/upload_file:",
    url_path="upload",
    help="Upload a CSV dataset and make it available to the analysis and training pages."
)

analysis_page = st.Page(
    _render_data_analysis,
    title="Data Analysis",
    icon=":material/analytics:",
    url_path="analysis",
    help="Inspect the uploaded dataset's shape, quality, distributions, and column profile."
)

train_page = st.Page(
    _render_train_model,
    title="Train Model",
    icon=":material/model_training:",
    url_path="train",
    help="Configure and run a real model training experiment from the uploaded dataset."
)

evaluate_page = st.Page(
    _render_evaluate_model,
    title="Evaluate Model",
    icon=":material/query_stats:",
    url_path="evaluate",
    help="Review metrics and real output from completed experiments."
)

compare_page = st.Page(
    _render_compare_models,
    title="Compare Models",
    icon=":material/compare_arrows:",
    url_path="compare",
    help="Compare real experiment results across models and metrics."
)

saved_page = st.Page(
    _render_saved_models,
    title="Saved Models",
    icon=":material/inventory_2:",
    url_path="saved-models",
    help="Browse saved experiment models and their persisted metadata."
)

about_page = st.Page(
    _render_about,
    title="About",
    icon=":material/info:",
    url_path="about",
    help="Learn about ModelLab and the available machine-learning workflow."
)

settings_page = st.Page(
    _render_settings,
    title="Settings",
    icon=":material/settings:",
    url_path="settings",
    help="Configure workspace appearance and session settings."
)


# ==========================================
# Store Pages in Session State
# ==========================================

st.session_state.page_home = home_page
st.session_state.page_upload = upload_page
st.session_state.page_analysis = analysis_page
st.session_state.page_train = train_page
st.session_state.page_evaluate = evaluate_page
st.session_state.page_compare = compare_page
st.session_state.page_saved_models = saved_page
st.session_state.page_about = about_page
st.session_state.page_settings = settings_page


# ==========================================
# Navigation
# ==========================================

pages = {
    "Workspace": [
        home_page,
        upload_page,
        analysis_page,
        train_page,
        evaluate_page,
        compare_page,
    ],
    "Library": [
        saved_page,
    ],
    "Resources": [
        about_page,
        settings_page,
    ],
}


# ==========================================
# Render Application
# ==========================================

page = st.navigation(pages, position="sidebar")

render_sidebar()
render_topbar(page)

page.run()
