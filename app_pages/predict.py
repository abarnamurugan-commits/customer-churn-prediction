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
    "Probabilities are calibrated on out-of-fold training data; the offer "
    "decision uses a cost-aware threshold."
)

model_ready, model_error = shared.model_available()
if not model_ready:
    st.warning(f"Prediction is unavailable. {model_error}")
    st.code("python -m src.train", language="bash")
    st.stop()

metadata = load_metadata()
threshold = float(metadata.get("threshold", 0.5))
f1_threshold = float(metadata.get("f1_threshold", threshold))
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
        middle.metric("Risk tier", outcome["risk_band"])
        right.metric("Offer threshold", f"{outcome['threshold']:.1%}")

        st.progress(min(max(outcome["probability"], 0.0), 1.0))

        if outcome["risk_band"] == "High":
            st.error(
                f"⚠️ **High risk / priority** — calibrated churn probability is at "
                f"or above the priority cutoff ({outcome['f1_threshold']:.1%}). "
                "Offer a retention package and review the drivers below."
            )
        elif outcome["risk_band"] == "Medium":
            st.warning(
                f"🟡 **Medium risk / contact** — above the cost-optimal offer "
                f"threshold ({outcome['threshold']:.1%}) but below the priority "
                "cutoff. A targeted offer is expected to pay for itself."
            )
        else:
            st.success(
                "✅ **Low risk / no action** — below the cost-optimal offer "
                "threshold. Monitor this customer."
            )

        st.caption(
            f"Scored with **{outcome['model_name']}** using "
            f"{'calibrated' if outcome['calibrated'] else 'raw'} probabilities. "
            f"Offer threshold = {outcome['threshold']:.1%} (cost-optimal on OOF); "
            f"priority cutoff = {outcome['f1_threshold']:.1%} (F1-optimal on OOF)."
        )

        if drivers:
            st.markdown("---")
            st.subheader("Why this score?")
            st.caption(
                "TreeSHAP contributions in the underlying model's log-odds. Red "
                "pushes the churn score up, green pushes it down. Calibration "
                "rescales the final probability but preserves this ranking."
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

with st.expander("How probabilities, thresholds and risk tiers are defined"):
    st.write(
        f"""
        **Calibration.** {model_name} is trained with class weighting, which
        inflates raw scores. A Platt (sigmoid) calibrator is fitted on
        out-of-fold predictions from the training split, so a 30% score means
        roughly a 30% churn rate rather than an over-weighted rank.

        **Offer threshold ({threshold:.1%}).** Chosen on out-of-fold calibrated
        predictions to minimise expected cost, assuming a missed churner costs
        \\${shared.cfg.COST_FALSE_NEGATIVE:,.0f} and a retention offer costs
        \\${shared.cfg.COST_FALSE_POSITIVE:,.0f}. The held-out test set was not
        used to choose it.

        **Priority cutoff ({f1_threshold:.1%}).** The threshold that maximises
        F1 on out-of-fold predictions. Customers above it are the highest-value
        targets; customers between the offer and priority thresholds are still
        worth contacting because the expected cost trade-off is favourable.
        """
    )
