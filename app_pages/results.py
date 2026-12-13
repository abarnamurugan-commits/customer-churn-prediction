"""Results: interactive curves, threshold simulator and diagnostics."""

from __future__ import annotations

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

import app_shared as shared
from src import config
from src.evaluate import metrics_at_threshold

results = shared.load_results()
metrics = shared.load_metrics() or {}
best = shared.best_model_name(results, metrics)
predictions = shared.load_predictions()

st.title("📈 Results & Evaluation")
st.caption("All metrics are computed on the held-out 20% test set.")
st.markdown("---")

if results.empty:
    st.warning("No results found. Run `python -m src.train` first.")
    st.code("python -m src.train", language="bash")
    st.stop()

DETAIL_COLUMNS = {
    "model": "Model",
    "test_pr_auc": "PR-AUC",
    "test_pr_auc_ci_low": "PR-AUC CI low",
    "test_pr_auc_ci_high": "PR-AUC CI high",
    "test_roc_auc": "ROC-AUC",
    "test_precision": "Precision",
    "test_recall": "Recall",
    "test_f1": "F1",
    "test_accuracy": "Accuracy",
    "threshold": "F1 threshold",
    "cost_optimal_threshold": "Cost-optimal threshold",
}
# Tolerate an older comparison file (e.g. a stale deploy cache) by showing
# whichever columns are actually present.
available_columns = [
    column for column in DETAIL_COLUMNS if column in results.columns
]
table = results.sort_values("test_pr_auc", ascending=False)[available_columns].rename(
    columns=DETAIL_COLUMNS
)
table.index = range(1, len(table) + 1)
st.subheader("Model comparison — ranked by PR-AUC")
st.dataframe(table.round(3), width="stretch")
st.caption(
    "PR-AUC is threshold-independent and better suited to imbalanced churn data "
    "than accuracy. PR-AUC intervals are 95% percentile bootstrap CIs on the "
    "test set; overlapping intervals mean the top models are statistically "
    "indistinguishable. Threshold-dependent columns use each model's "
    "F1-optimal out-of-fold threshold so the models are compared fairly. The "
    "deployed threshold is cost-optimal and shown in the simulator."
)

chart = px.bar(
    results.sort_values("test_pr_auc"),
    x="test_pr_auc",
    y="model",
    orientation="h",
    color="test_pr_auc",
    color_continuous_scale="Blues",
    text=results.sort_values("test_pr_auc")["test_pr_auc"].map(
        lambda value: f"{value:.3f}"
    ),
)
chart.update_layout(
    height=380,
    coloraxis_showscale=False,
    xaxis_title="PR-AUC (average precision)",
    yaxis_title="",
    margin=dict(l=10, r=20, t=10, b=10),
)
st.plotly_chart(chart, width="stretch")

st.markdown("---")
tab_curves, tab_threshold, tab_diagnostics = st.tabs(
    ["ROC & PR curves", "Threshold / cost simulator", "Diagnostics"]
)

with tab_curves:
    if predictions is None:
        st.info("Run `python -m src.train` to generate test predictions.")
    else:
        left, right = st.columns(2)
        roc = go.Figure()
        pr = go.Figure()
        for model in results["model"]:
            if model not in predictions:
                continue
            y_true = predictions["y_true"]
            probability = predictions[model]
            fpr, tpr, _ = roc_curve(y_true, probability)
            roc_auc = results.loc[results["model"] == model, "test_roc_auc"].iloc[0]
            roc.add_trace(
                go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{model} ({roc_auc:.3f})")
            )

            precision, recall, _ = precision_recall_curve(y_true, probability)
            pr_auc = results.loc[results["model"] == model, "test_pr_auc"].iloc[0]
            pr.add_trace(
                go.Scatter(
                    x=recall, y=precision, mode="lines", name=f"{model} ({pr_auc:.3f})"
                )
            )

        roc.add_trace(
            go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash")
            )
        )
        roc.update_layout(
            title="ROC curves",
            xaxis_title="False positive rate",
            yaxis_title="True positive rate",
            height=480,
        )
        left.plotly_chart(roc, width="stretch")

        pr.update_layout(
            title="Precision–recall curves",
            xaxis_title="Recall",
            yaxis_title="Precision",
            height=480,
        )
        right.plotly_chart(pr, width="stretch")

with tab_threshold:
    if predictions is None:
        st.info("Run `python -m src.train` to enable the simulator.")
    else:
        available = [model for model in results["model"] if model in predictions]
        default_index = available.index(best) if best in available else 0
        controls = st.columns(3)
        selected = controls[0].selectbox("Model", available, index=default_index)
        row = results.loc[results["model"] == selected].iloc[0]
        default_threshold = float(row["threshold"])
        if selected == best:
            default_threshold = float(metrics.get("threshold", default_threshold))
        threshold = controls[1].slider(
            "Decision threshold", 0.05, 0.95, default_threshold, 0.01
        )
        st.caption(
            "Adjust the threshold to trade missed churners (false negatives) against "
            "unnecessary offers (false positives). For the deployed model the "
            f"cost-optimal threshold is {float(metrics.get('threshold', default_threshold)):.1%} "
            f"and the F1-optimal threshold is {float(metrics.get('f1_threshold', row['threshold'])):.1%}."
        )

        cost_cols = st.columns(2)
        cost_fn = cost_cols[0].number_input(
            "Cost of a missed churner (USD)",
            min_value=0.0,
            value=float(config.COST_FALSE_NEGATIVE),
            step=50.0,
        )
        cost_fp = cost_cols[1].number_input(
            "Cost of a retention offer (USD)",
            min_value=0.0,
            value=float(config.COST_FALSE_POSITIVE),
            step=10.0,
        )

        y_true = predictions["y_true"]
        probability = predictions[selected]
        current = metrics_at_threshold(y_true, probability, threshold)
        test_cost = current["fn"] * cost_fn + current["fp"] * cost_fp
        no_model_cost = int(y_true.sum()) * cost_fn
        flag_all_cost = int((y_true == 0).sum()) * cost_fp

        stats = st.columns(4)
        stats[0].metric("Recall", shared.fmt(current["recall"]))
        stats[1].metric("Precision", shared.fmt(current["precision"]))
        stats[2].metric("F1", shared.fmt(current["f1"]))
        stats[3].metric("Expected cost", f"${test_cost:,.0f}")

        comparison = st.columns(3)
        comparison[0].metric("No model", f"${no_model_cost:,.0f}")
        comparison[1].metric("Flag everyone", f"${flag_all_cost:,.0f}")
        comparison[2].metric(
            "Savings vs no model", f"${no_model_cost - test_cost:,.0f}"
        )

        confusion = np.array([[current["tn"], current["fp"]], [current["fn"], current["tp"]]])
        matrix = go.Figure(
            go.Heatmap(
                z=confusion,
                x=["Predicted no churn", "Predicted churn"],
                y=["Actual no churn", "Actual churn"],
                colorscale="Blues",
                text=confusion,
                texttemplate="%{text}",
                showscale=False,
            )
        )
        matrix.update_layout(height=330, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(matrix, width="stretch")

with tab_diagnostics:
    cost_path = shared.cfg.FIGURES_DIR / "cost_threshold_curve.png"
    calibration_path = shared.cfg.FIGURES_DIR / "calibration_curve.png"
    left, right = st.columns(2)
    if cost_path.exists():
        left.image(str(cost_path), caption="Expected cost by threshold", width="stretch")
    if calibration_path.exists():
        right.image(
            str(calibration_path),
            caption="Calibration of the selected model",
            width="stretch",
        )

    cost = metrics.get("cost_analysis")
    if cost:
        lines = [
            "**Cost assumptions:** "
            f"missed churner **\\${cost['assumptions']['cost_false_negative']:,.0f}**, "
            f"retention offer **\\${cost['assumptions']['cost_false_positive']:,.0f}**.",
            "",
        ]
        if "operational_threshold" in cost:
            lines.append(
                f"- Deployed (OOF cost-optimal) threshold: "
                f"**{cost['operational_threshold']:.2f}**"
            )
        if "test_cost_at_operational_threshold" in cost:
            lines.append(
                f"- Test cost at the deployed threshold: "
                f"**\\${cost['test_cost_at_operational_threshold']:,.0f}**"
            )
        if "test_cost_at_f1_threshold" in cost:
            lines.append(
                f"- Test cost at the F1-optimal threshold: "
                f"**\\${cost['test_cost_at_f1_threshold']:,.0f}**"
            )
        if "no_model_cost" in cost:
            lines.append(f"- Cost with no model: **\\${cost['no_model_cost']:,.0f}**")
        if "savings_vs_no_model" in cost:
            lines.append(
                f"- Modelled savings: **\\${cost['savings_vs_no_model']:,.0f}**"
            )
        if "oracle_cost_on_test" in cost:
            lines.append(
                f"- Oracle minimum on this test set: "
                f"**\\${cost['oracle_cost_on_test']:,.0f}** at threshold "
                f"{cost['oracle_threshold_on_test']:.2f} (diagnostic only — not "
                "an achievable out-of-sample estimate)"
            )
        st.markdown("\n".join(lines))

    calibration = metrics.get("calibration")
    if calibration:
        st.markdown(
            f"""
            **Calibration:** {calibration['method']} on out-of-fold training scores.
            Brier score on the test set improved from
            **{calibration['brier_raw_test']:.4f}** (raw) to
            **{calibration['brier_calibrated_test']:.4f}** (calibrated), so the
            displayed probabilities are honest rather than over-weighted.
            """
        )

    intervals = (metrics.get("confidence_intervals") or {}).get("metrics", {})
    if intervals:
        st.markdown("**95% bootstrap confidence intervals (selected model):**")
        ci_rows = {
            metric: {
                "point": values["point"],
                "low": values["low"],
                "high": values["high"],
            }
            for metric, values in intervals.items()
        }
        st.dataframe(ci_rows, width="stretch")
    st.info(
        "The deployed threshold is cost-optimal on out-of-fold predictions; the "
        "F1-optimal threshold is kept for model comparison. A lower threshold "
        "usually makes sense because missing a churner costs far more than a "
        "wasted offer."
    )
