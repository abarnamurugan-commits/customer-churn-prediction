"""Data-derived insights and business recommendations."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

import app_shared as shared

df = shared.load_data()
results = shared.load_results()
metrics = shared.load_metrics() or {}
best = shared.best_model_name(results, metrics)
test = metrics.get("test", {})
cost = metrics.get("cost_analysis")

st.title("💡 Key Insights & Recommendations")
st.markdown("---")

churn_rate = df["Churn"].mean()
contract_rates = df.groupby("Contract")["Churn"].mean().sort_values(ascending=False)
internet_rates = df.groupby("InternetService")["Churn"].mean()
payment_rates = df.groupby("PaymentMethod")["Churn"].mean().sort_values(ascending=False)
tenure_churn = df.loc[df["Churn"] == 1, "tenure"].median()
tenure_stay = df.loc[df["Churn"] == 0, "tenure"].median()

if best and test:
    st.success(
        f"✅ **Best model:** {best} — PR-AUC {shared.fmt(test.get('pr_auc'))}, "
        f"recall {shared.fmt(test.get('recall'))}, F1 {shared.fmt(test.get('f1'))} "
        f"at threshold {shared.fmt(test.get('threshold'))}."
    )

st.markdown("## 🔑 Key findings")
left, right = st.columns(2)
with left:
    st.markdown(
        f"""
        **📊 Data insights (computed from the data):**
        - Churn rate: **{churn_rate:.1%}** ({int(df["Churn"].sum()):,} customers)
        - Month-to-month churn: **{contract_rates.get("Month-to-month", float("nan")):.1%}**
        - One-year churn: **{contract_rates.get("One year", float("nan")):.1%}**
        - Two-year churn: **{contract_rates.get("Two year", float("nan")):.1%}**
        - Median tenure: churners **{tenure_churn:.0f}** vs retained **{tenure_stay:.0f}** months
        - Highest-churn payment method: **{payment_rates.index[0]}** ({payment_rates.iloc[0]:.1%})
        """
    )
with right:
    st.markdown(
        f"""
        **🤖 Model insights:**
        - Selection metric: out-of-fold **PR-AUC**, not accuracy
        - Class weights / `scale_pos_weight` for the imbalanced target
        - Threshold tuned on out-of-fold predictions, never on the test set
        - Fiber-optic churn: **{internet_rates.get("Fiber optic", float("nan")):.1%}**
        - DSL churn: **{internet_rates.get("DSL", float("nan")):.1%}**
        - No-internet churn: **{internet_rates.get("No", float("nan")):.1%}**
        """
    )

if cost:
    st.markdown("---")
    st.markdown("## 💰 Retention economics (test-set simulation)")
    cols = st.columns(3)
    cols[0].metric("No-model cost", f"${cost['no_model_cost']:,.0f}")
    cols[1].metric("Cost-optimal threshold", f"{cost['optimal_threshold']:.2f}")
    cols[2].metric("Modelled savings", f"${cost['savings_vs_no_model']:,.0f}")
    st.caption(
        f"Assumes a missed churner costs ${cost['assumptions']['cost_false_negative']:,.0f} "
        f"and a retention offer costs ${cost['assumptions']['cost_false_positive']:,.0f}. "
        "Adjust both in the Results page simulator."
    )

st.markdown("---")
st.markdown("## 📈 Segment churn rates")
segment = (
    df.groupby("Contract", as_index=False)["Churn"].mean()
    .assign(churn_rate=lambda frame: frame["Churn"] * 100)
    .sort_values("churn_rate")
)
figure = px.bar(
    segment,
    x="churn_rate",
    y="Contract",
    orientation="h",
    text=segment["churn_rate"].map(lambda value: f"{value:.1f}%"),
    color="churn_rate",
    color_continuous_scale="Reds",
)
figure.update_layout(
    height=320,
    coloraxis_showscale=False,
    xaxis_title="Churn rate (%)",
    yaxis_title="",
    margin=dict(l=10, r=10, t=10, b=10),
)
st.plotly_chart(figure, width="stretch")

st.markdown("---")
st.markdown("## 💼 Business recommendations")
recommendations = [
    (
        "🎯",
        "Target month-to-month customers",
        f"Month-to-month churn is {contract_rates.get('Month-to-month', 0):.1%}. "
        "Offer incentives to move to annual or two-year contracts.",
    ),
    (
        "💰",
        "Review pricing for high-charge customers",
        "Monthly charges correlate with churn — consider loyalty discounts for "
        "high-value customers.",
    ),
    (
        "🕐",
        "Engage new customers early",
        f"The median churner leaves after {tenure_churn:.0f} months. Proactive "
        "onboarding in the first year is critical.",
    ),
    (
        "🌐",
        "Improve the fiber-optic experience",
        f"Fiber-optic churn is {internet_rates.get('Fiber optic', 0):.1%}. "
        "Investigate service quality and support response times.",
    ),
    (
        "🤖",
        "Operate the model monthly",
        "Score the active base with the saved pipeline, prioritise the high-risk "
        "band, and measure retention uplift against a holdout group.",
    ),
]

for icon, title, description in recommendations:
    with st.expander(f"{icon} {title}"):
        st.write(description)

st.markdown("---")
st.markdown("## 🏆 Model performance summary")
if not results.empty:
    summary = results.sort_values("test_pr_auc", ascending=False).head(5)[
        ["model", "test_pr_auc", "test_recall", "test_f1", "threshold"]
    ]
    summary.columns = ["Model", "PR-AUC", "Recall", "F1", "Threshold"]
    summary.index = ["🥇", "🥈", "🥉", "4", "5"][: len(summary)]
    st.dataframe(summary.round(3), width="stretch")

st.info(
    "📌 Ensemble models win on ranking quality, but the business decision is driven "
    "by the threshold: at the tuned threshold the selected model catches roughly "
    "three in four churners on the held-out test set."
)
