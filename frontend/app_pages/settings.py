import streamlit as st
import sqlite3

from components.common import page_heading
from config.theme import is_dark, toggle_theme
from services.ml_service import (
    fetch_experiments,
    remove_all_experiments,
    remove_experiment,
)


def render_settings() -> None:
    page_heading(
        "Settings",
        "Configure appearance and manage session data.",
        ":material/settings:",
    )

    left, right = st.columns([1, 1], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Appearance", icon=":material/contrast:")
            st.caption(f'Current theme: {"Dark" if is_dark() else "Light"}')
            st.button(
                "Switch to dark mode" if not is_dark() else "Switch to light mode",
                icon=":material/dark_mode:" if not is_dark() else ":material/light_mode:",
                on_click=toggle_theme,
                key="settings_theme_toggle",
            )
    with right:
        with st.container(border=True):
            st.subheader("Session data", icon=":material/database:")
            st.caption("Remove the uploaded dataset held in this browser session.")
            if st.button("Clear uploaded dataset", icon=":material/delete:", key="clear_uploaded_dataset"):
                st.session_state.uploaded_dataset = None
                st.session_state.uploaded_dataset_name = ""
                st.session_state.uploaded_dataset_path = ""
                st.session_state.uploaded_dataset_id = None
                st.success("Uploaded dataset cleared.")

    st.space("medium")
    with st.container(border=True):
        st.subheader("Experiment history", icon=":material/history:")
        st.caption(
            "History is retained by the ML Engine JSON tracker and synchronized to SQLite. "
            "Deleting an experiment keeps its saved model artifact."
        )
        try:
            experiments = fetch_experiments()
        except (OSError, RuntimeError, sqlite3.Error, TypeError, ValueError) as error:
            st.error(f"Experiment history could not be loaded: {error}")
            return

        if not experiments:
            st.info("No experiments have been recorded.")
        else:
            ordered = sorted(
                experiments,
                key=lambda item: item.get("created_at") or "",
                reverse=True,
            )
            st.dataframe(
                [
                    {
                        "Experiment": str(item.get("experiment_id") or "")[:8],
                        "Model": item.get("model_name"),
                        "Task": item.get("model_type"),
                        "Dataset": item.get("dataset_name"),
                        "Created": item.get("created_at"),
                        **{
                            name: value
                            for name, value in (item.get("metrics") or {}).items()
                            if isinstance(value, (int, float))
                            and not isinstance(value, bool)
                        },
                    }
                    for item in ordered
                ],
                hide_index=True,
                alt="Experiment history with datasets, algorithms, tasks, and recorded metrics",
            )
            options = {
                f'{item.get("model_name", "Model")} · {str(item.get("experiment_id", ""))[:8]}':
                    item.get("experiment_id")
                for item in ordered
            }
            labels = list(options)
            selected = st.selectbox(
                "Experiment to delete",
                labels,
                key="settings_experiment_to_delete",
            )
            selected_id = options[selected]
            st.checkbox(
                "Confirm deletion of the selected experiment record",
                key=f"confirm_experiment_delete_{selected_id}",
            )
            if st.button(
                "Delete selected experiment",
                icon=":material/delete:",
                key=f"delete_experiment_{selected_id}",
                disabled=not st.session_state.get(
                    f"confirm_experiment_delete_{selected_id}",
                    False,
                ),
            ):
                try:
                    removed = remove_experiment(selected_id)
                except (OSError, RuntimeError, sqlite3.Error, TypeError, ValueError) as error:
                    st.error(f"Experiment record could not be deleted: {error}")
                else:
                    if removed:
                        st.success("Experiment record deleted; its model artifact was retained.")
                        st.rerun()
                    else:
                        st.error("The selected experiment no longer exists.")

        st.divider()
        st.checkbox(
            "Confirm clearing all experiment history",
            key="confirm_clear_experiment_history",
        )
        if st.button(
            "Clear experiment history",
            icon=":material/delete_sweep:",
            key="clear_experiment_history",
            disabled=not st.session_state.get(
                "confirm_clear_experiment_history",
                False,
            ),
        ):
            try:
                remove_all_experiments()
            except (OSError, RuntimeError, sqlite3.Error, TypeError, ValueError) as error:
                st.error(f"Experiment history could not be cleared: {error}")
            else:
                st.success("Experiment history cleared. Saved model artifacts were retained.")
                st.rerun()
