"""Customer Churn Prediction — Streamlit entrypoint.

Run with:

    streamlit run app.py

Data, metrics, plots and the trained model are produced by:

    python -m src.train
"""

from __future__ import annotations

import os
import sys

import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = [
    st.Page(
        "app_pages/predict.py",
        title="Predict",
        icon="🎯",
        url_path="predict",
        default=True,
    ),
    st.Page("app_pages/home.py", title="Home", icon="🏠", url_path="home"),
    st.Page("app_pages/eda.py", title="EDA", icon="📊", url_path="eda"),
    st.Page("app_pages/models.py", title="Models", icon="🤖", url_path="models"),
    st.Page("app_pages/results.py", title="Results", icon="📈", url_path="results"),
    st.Page("app_pages/insights.py", title="Insights", icon="💡", url_path="insights"),
]

navigation = st.navigation(pages, position="sidebar")

import app_shared as shared  # noqa: E402  (after page config)

st.sidebar.title("📡 Churn Predictor")
st.sidebar.caption("Telecom Industry · Mini Project")
shared.sidebar_summary()

navigation.run()
