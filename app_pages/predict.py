"""Real-time customer scoring with per-customer explanations."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

import app_shared as shared
from src.explain import explain_customer
from src.predict import load_metadata, predict_customer

st.title("🎯 Score a Customer")
st.caption(
    "Enter a customer profile to score it with the persisted pipeline. "
    "The probability is compared with the tuned decision threshold."
)

model_ready, model_error = shared.model_available()
if not model_ready:
    st.warning(f"Prediction is unavailable. {model_error}")
    st.code("python -m src.train", language="bash")
    st.stop()

metadata = load_metadata()
threshold = float(metadata.get("threshold", 0.5))
model_name = metadata.get("model_name", "model")

with st.form("customer_form"):
    st.markdown("#### Customer profile")
    row1 = st.columns(3)
    gender = row1[0].selectbox("Gender", ["Female", "Male"])
    senior = row1[1].selectbox("Senior citizen", ["No", "Yes"])
    partner = row1[2].selectbox("Partner", ["No", "Yes"])

    row2 = st.columns(3)
    dependents = row2[0].selectbox("Dependents", ["No", "Yes"])
    tenure = row2[1].slider("Tenure (months)", 0, 72, 12)
    contract = row2[2].selectbox("Contract", ["Month-to-month", "One year", "Two year"])

    row3 = st.columns(3)
    internet = row3[0].selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    payment = row3[1].selectbox(
        "Payment method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )
    paperless = row3[2].selectbox("Paperless billing", ["Yes", "No"])

    st.markdown("#### Services")
    service_cols = st.columns(4)
    phone = service_cols[0].selectbox("Phone service", ["Yes", "No"])
    multiple = service_cols[1].selectbox(
        "Multiple lines", ["No", "Yes", "No phone service"]
    )
    online_security = service_cols[2].selectbox(
        "Online security", ["No", "Yes", "No internet service"]
    )
    online_backup = service_cols[3].selectbox(
        "Online backup", ["No", "Yes", "No internet service"]
    )

    service_cols_2 = st.columns(4)
    device = service_cols_2[0].selectbox(
        "Device protection", ["No", "Yes", "No internet service"]
    )
    support = service_cols_2[1].selectbox(
        "Tech support", ["No", "Yes", "No internet service"]
    )
    tv = service_cols_2[2].selectbox(
        "Streaming TV", ["No", "Yes", "No internet service"]
    )
    movies = service_cols_2[3].selectbox(
        "Streaming movies", ["No", "Yes", "No internet service"]
    )

    st.markdown("#### Billing")
    billing_cols = st.columns(2)
    monthly = billing_cols[0].number_input(
        "Monthly charges (USD)", min_value=0.0, max_value=200.0, value=70.0, step=0.5
    )
    total = billing_cols[1].number_input(
        "Total charges (USD)", min_value=0.0, max_value=10000.0, value=840.0, step=10.0
    )
    st.caption(
        "For brand-new customers (`tenure = 0`) total charges are treated as 0, "
        "matching the training rule."
    )

    submitted = st.form_submit_button("Predict churn risk", type="primary")

if submitted:
    payload = {
        "gender": gender,
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
    }

    try:
        outcome = predict_customer(payload)
        drivers = explain_customer(payload, metadata)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
    else:
        st.markdown("---")
        st.subheader("Result")
        left, middle, right = st.columns(3)
        left.metric("Churn probability", f"{outcome['percent']:.1f}%")
        middle.metric("Risk band", outcome["risk_band"])
        right.metric("Decision threshold", f"{outcome['threshold']:.3f}")

        st.progress(min(max(outcome["probability"], 0.0), 1.0))

        if outcome["risk_band"] == "High":
            st.error(
                f"⚠️ **High risk** — above the {outcome['threshold']:.1%} threshold. "
                "Trigger a retention offer and review the drivers below."
            )
        elif outcome["risk_band"] == "Medium":
            st.warning(
                "🟡 **Medium risk** — monitor this customer and consider a proactive "
                "check-in."
            )
        else:
            st.success("✅ **Low risk** — no immediate retention action needed.")

        st.caption(
            f"Scored with **{outcome['model_name']}**. Risk bands: high ≥ threshold, "
            "medium ≥ 60% of threshold, low otherwise."
        )

        if drivers:
            st.markdown("---")
            st.subheader("Why this score?")
            st.caption(
                "TreeSHAP contributions in log-odds. Red pushes the churn score up, "
                "green pushes it down. Values are relative to the model baseline."
            )
            ordered = list(reversed(drivers))
            labels = [item["feature"] for item in ordered]
            values = [item["contribution"] for item in ordered]
            colors = [shared.RED if value > 0 else shared.GREEN for value in values]
            figure = go.Figure(
                go.Bar(
                    x=values,
                    y=labels,
                    orientation="h",
                    marker_color=colors,
                    text=[f"{value:+.2f}" for value in values],
                    textposition="outside",
                )
            )
            figure.update_layout(
                height=320,
                margin=dict(l=10, r=30, t=10, b=10),
                xaxis_title="Impact on log-odds of churn",
                yaxis_title="",
                showlegend=False,
            )
            st.plotly_chart(figure, width="stretch")
        else:
            st.caption(
                "Per-customer explanations are available when the selected model is "
                f"tree-boosted (current: {model_name})."
            )

with st.expander("How the threshold and risk bands are defined"):
    st.write(
        f"The operational threshold **{threshold:.3f}** maximises F1 on out-of-fold "
        "predictions from 5-fold stratified cross-validation on the training set. "
        "The held-out test set was not used to choose it. Medium risk starts at "
        "60% of the threshold."
    )
