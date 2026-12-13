"""Home page."""

from __future__ import annotations

import streamlit as st

import app_shared as shared
from src.data import model_features

df = shared.load_data()
results = shared.load_results()
metrics = shared.load_metrics() or {}
best_model = shared.best_model_name(results, metrics)
test = metrics.get("test", {})

st.title("📡 Customer Churn Prediction in Telecom Industry")
st.markdown("### A Machine Learning Mini Project")
st.markdown("---")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Customers", f"{len(df):,}")
col2.metric("Churn rate", f"{df['Churn'].mean() * 100:.1f}%")
col3.metric("Model features", len(model_features(df)))
if best_model and test:
    col4.metric(f"Best model · {best_model}", f"PR-AUC {shared.fmt(test.get('pr_auc'))}")
else:
    col4.metric("Best model", best_model or "not trained")

st.markdown("---")
st.markdown("## 🎯 Project objective")
st.write(
    """
    Churn is expensive: retaining an existing subscriber is far cheaper than
    acquiring a new one. This project compares **8 machine learning models**,
    selects one on out-of-fold PR-AUC, tunes its decision threshold, and exposes
    the saved pipeline for **real-time scoring** in this dashboard.
    """
)

col_a, col_b, col_c = st.columns(3)
col_a.success(
    "**Leakage-free**\n\nImputers, scalers and encoders are fitted only on the "
    "training split inside a scikit-learn pipeline."
)
col_b.info(
    "**Imbalance-aware**\n\nClass weights / `scale_pos_weight` and a tuned "
    "threshold instead of accuracy-only decisions."
)
col_c.warning(
    "**Explainable**\n\nPer-customer TreeSHAP contributions show which factors "
    "push the churn score up or down."
)

st.markdown("---")
st.markdown("## 📁 Dataset overview")
left, right = st.columns(2)
with left:
    st.markdown(
        """
        - **Source:** IBM Telco Customer Churn (Kaggle mirror)
        - **Rows:** 7,043 customers
        - **Columns:** 21 raw (19 predictors + customer ID + target)
        - **Model features:** 20 after adding engineered `NumServices`
        - **Target:** `Churn` (Yes / No → 1 / 0)
        """
    )
with right:
    st.markdown(
        """
        - **Demographics:** Gender, SeniorCitizen, Partner, Dependents
        - **Services:** PhoneService, InternetService, StreamingTV…
        - **Account:** Tenure, Contract, PaymentMethod, MonthlyCharges
        """
    )

st.info(
    "🧪 The 11 blank `TotalCharges` values belong to customers with `tenure = 0`, "
    "so they are set to **0** instead of being dropped. No customer segment is removed."
)

if test:
    st.markdown("## 🏆 Current model")
    row = st.columns(4)
    row[0].metric("ROC-AUC", shared.fmt(test.get("roc_auc")))
    row[1].metric("PR-AUC", shared.fmt(test.get("pr_auc")))
    row[2].metric("Recall", shared.fmt(test.get("recall")))
    row[3].metric("Precision", shared.fmt(test.get("precision")))
    st.caption(
        f"Selected on out-of-fold PR-AUC · calibrated probabilities · deployed "
        f"cost-optimal threshold {shared.fmt(test.get('threshold'))} gives high "
        "recall for a retention campaign · held-out test set."
    )

st.markdown("---")
st.markdown("## 👥 Team")
t1, t2 = st.columns(2)
t1.info("👩‍💻 **Abarna M** — ML models, dashboard, EDA")
t2.info("👩‍💻 **Hemalatha R** — Data preprocessing, presentation")

st.markdown("---")
st.markdown("## 🔍 Dataset preview")
st.dataframe(df.head(10), width="stretch")
