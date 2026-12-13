"""Interactive exploratory data analysis."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import app_shared as shared

df = shared.load_data()

st.title("📊 Exploratory Data Analysis")
st.caption(f"{len(df):,} customers · churn rate {df['Churn'].mean():.2%}")
st.markdown("---")

st.subheader("1. Churn distribution")
left, right = st.columns(2)
labels = df["Churn"].map({0: "No churn", 1: "Churn"})
donut = px.pie(
    names=labels.value_counts().index,
    values=labels.value_counts().values,
    hole=0.55,
    color=labels.value_counts().index,
    color_discrete_map={"No churn": shared.GREEN, "Churn": shared.RED},
)
donut.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=330)
left.plotly_chart(donut, width="stretch")

counts = labels.value_counts().reset_index()
counts.columns = ["status", "customers"]
bar = px.bar(
    counts,
    x="status",
    y="customers",
    color="status",
    color_discrete_map={"No churn": shared.GREEN, "Churn": shared.RED},
    text="customers",
)
bar.update_layout(showlegend=False, height=330, margin=dict(l=10, r=10, t=10, b=10))
right.plotly_chart(bar, width="stretch")
st.info(f"📌 {df['Churn'].mean():.1%} of customers churned — the target is imbalanced.")

st.markdown("---")
st.subheader("2. Tenure & monthly charges by churn")
left, right = st.columns(2)
df["Churn label"] = df["Churn"].map({0: "No churn", 1: "Churn"})
colors = {"No churn": shared.GREEN, "Churn": shared.RED}
tenure_box = px.box(
    df,
    x="Churn label",
    y="tenure",
    color="Churn label",
    color_discrete_map=colors,
    points=False,
)
tenure_box.update_layout(showlegend=False, height=380, margin=dict(l=10, r=10, t=30, b=10))
left.plotly_chart(tenure_box, width="stretch")

charges_box = px.box(
    df,
    x="Churn label",
    y="MonthlyCharges",
    color="Churn label",
    color_discrete_map=colors,
    points=False,
)
charges_box.update_layout(showlegend=False, height=380, margin=dict(l=10, r=10, t=30, b=10))
right.plotly_chart(charges_box, width="stretch")
st.info("📌 Churned customers have shorter tenure and slightly higher monthly charges.")

st.markdown("---")
st.subheader("3. Churn rate by contract and internet service")
left, right = st.columns(2)
contract = (
    df.groupby("Contract", as_index=False)["Churn"].mean().sort_values("Churn")
)
contract["churn_rate"] = contract["Churn"] * 100
contract_fig = px.bar(
    contract,
    x="churn_rate",
    y="Contract",
    orientation="h",
    text=contract["churn_rate"].map(lambda value: f"{value:.1f}%"),
    color="churn_rate",
    color_continuous_scale="Reds",
)
contract_fig.update_layout(
    height=340,
    coloraxis_showscale=False,
    xaxis_title="Churn rate (%)",
    yaxis_title="",
    margin=dict(l=10, r=10, t=10, b=10),
)
left.plotly_chart(contract_fig, width="stretch")

internet = (
    df.groupby("InternetService", as_index=False)["Churn"].mean().sort_values("Churn")
)
internet["churn_rate"] = internet["Churn"] * 100
internet_fig = px.bar(
    internet,
    x="churn_rate",
    y="InternetService",
    orientation="h",
    text=internet["churn_rate"].map(lambda value: f"{value:.1f}%"),
    color="churn_rate",
    color_continuous_scale="Reds",
)
internet_fig.update_layout(
    height=340,
    coloraxis_showscale=False,
    xaxis_title="Churn rate (%)",
    yaxis_title="",
    margin=dict(l=10, r=10, t=10, b=10),
)
right.plotly_chart(internet_fig, width="stretch")
st.info("📌 Month-to-month and fiber-optic customers are the highest-risk segments.")

st.markdown("---")
st.subheader("4. Correlation heatmap")
numeric = df.select_dtypes(include=["number"]).drop(columns=["Churn label"], errors="ignore")
correlation = numeric.corr().round(2)
heatmap = go.Figure(
    go.Heatmap(
        z=correlation.values,
        x=correlation.columns,
        y=correlation.index,
        colorscale="RdBu",
        zmid=0,
        text=correlation.values,
        texttemplate="%{text:.2f}",
        colorbar=dict(title="r"),
    )
)
heatmap.update_layout(height=520, margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(heatmap, width="stretch")
st.info(
    "📌 Tenure and TotalCharges are strongly correlated. Churn correlates "
    "negatively with tenure and positively with monthly charges."
)
