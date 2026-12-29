import streamlit as st


def two_column_layout(left_ratio: float = 1.0, right_ratio: float = 1.0):
    return st.columns([left_ratio, right_ratio], gap="large")

