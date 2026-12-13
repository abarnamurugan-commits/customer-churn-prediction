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
    st.Page("app_pages/home.py", title="Home", icon="🏠", url_path="home", default=True),
    st.Page("app_pages/predict.py", title="Predict", icon="🎯", url_path="predict"),
    st.Page("app_pages/eda.py", title="EDA", icon="📊", url_path="eda"),
    st.Page("app_pages/models.py", title="Models", icon="🤖", url_path="models"),
    st.Page("app_pages/insights.py", title="Insights", icon="💡", url_path="insights"),
    st.Page("app_pages/results.py", title="Results", icon="📈", url_path="results"),
]

# The navigation menu normally sits above everything in the sidebar. Hiding it
# lets us put the project title first and render our own links below it.
navigation = st.navigation(pages, position="hidden")

import app_shared as shared  # noqa: E402  (after page config)

st.sidebar.title("📡 Churn Predictor")
st.sidebar.caption("Telecom Industry · Mini Project")
st.sidebar.markdown("---")
for page in pages:
    st.sidebar.page_link(page)
shared.sidebar_summary()

navigation.run()
