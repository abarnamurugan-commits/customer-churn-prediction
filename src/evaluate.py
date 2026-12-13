"""Metric calculation and report figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import FIGURES_DIR

PALETTE = [
    "#2c7bb6",
    "#d7191c",
    "#1a9641",
    "#fdae61",
    "#7b3294",
    "#008837",
    "#e66101",
    "#5e3c99",
]


def metrics_at_threshold(
    y_true: pd.Series, y_prob: np.ndarray, threshold: float
) -> dict:
    """Full metric set for a probability output at a fixed threshold."""
    y_prob = np.asarray(y_prob, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "threshold": round(float(threshold), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def best_f1_threshold(y_true: pd.Series, y_prob: np.ndarray) -> float:
    """Threshold that maximises F1 on the supplied probabilities."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    denominator = precision + recall
    f1 = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator != 0,
    )
    # The last precision/recall pair has no matching threshold.
    best_index = int(np.nanargmax(f1[:-1])) if len(thresholds) > 1 else 0
    if len(thresholds) == 0:
        return 0.5
    return float(thresholds[best_index])


def roc_points(y_true: pd.Series, y_prob: np.ndarray):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return fpr, tpr, auc(fpr, tpr)


def pr_points(y_true: pd.Series, y_prob: np.ndarray):
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    return recall, precision, average_precision_score(y_true, y_prob)


def save_confusion_matrix(
    y_true, y_pred, path: Path, title: str, subtitle: str | None = None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        confusion_matrix(y_true, y_pred, labels=[0, 1]),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No churn", "Churn"],
        yticklabels=["No churn", "Churn"],
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    if subtitle:
        ax.text(
            0.5,
            -0.18,
            subtitle,
            ha="center",
            va="top",
            transform=ax.transAxes,
            fontsize=9,
            color="#555555",
        )
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_curve_plot(
    curves: dict[str, tuple[np.ndarray, np.ndarray, float]],
    path: Path,
    kind: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for index, (name, (x, y, score)) in enumerate(curves.items()):
        ax.plot(
            x,
            y,
            lw=2,
            color=PALETTE[index % len(PALETTE)],
            label=f"{name} ({kind} = {score:.3f})",
        )
    if kind == "AUC":
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random guess")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title("ROC curves — all models (test set)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
    else:
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision–recall curves — all models (test set)")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left" if kind == "AUC" else "lower left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_comparison_chart(results: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = results.sort_values("test_pr_auc", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#2c7bb6"] * len(ordered)
    colors[-1] = "#d7191c"
    bars = ax.barh(ordered["model"], ordered["test_pr_auc"], color=colors)
    for bar, value in zip(bars, ordered["test_pr_auc"]):
        ax.text(
            value + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            fontsize=9,
        )
    ax.set_xlabel("PR-AUC (average precision)")
    ax.set_title("Model comparison — PR-AUC on the held-out test set")
    ax.set_xlim(0, max(0.8, float(ordered["test_pr_auc"].max()) + 0.1))
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_comparison_table(results: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "model",
        "test_pr_auc",
        "test_roc_auc",
        "test_precision",
        "test_recall",
        "test_f1",
        "threshold",
        "test_accuracy",
    ]
    table = results[columns].copy()
    table.columns = ["Model", "PR-AUC", "ROC-AUC", "Precision", "Recall", "F1", "Threshold", "Accuracy"]

    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.axis("off")
    rendered = ax.table(
        cellText=table.round(4).values,
        colLabels=table.columns,
        cellLoc="center",
        loc="center",
    )
    rendered.auto_set_font_size(False)
    rendered.set_fontsize(9)
    rendered.scale(1, 1.9)
    for column in range(len(table.columns)):
        rendered[(0, column)].set_facecolor("#2c7bb6")
        rendered[(0, column)].set_text_props(color="white", fontweight="bold")
        rendered[(1, column)].set_facecolor("#d4edda")
    ax.set_title("Model comparison — held-out test metrics", fontsize=13, fontweight="bold", pad=16)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def cost_analysis(
    y_true: pd.Series,
    y_prob: np.ndarray,
    cost_false_negative: float,
    cost_false_positive: float,
) -> pd.DataFrame:
    """Expected cost of each decision threshold given FN/FP costs."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)

    predictions = y_prob[None, :] >= thresholds[:, None]
    false_positive = (predictions & (y_true == 0)[None, :]).sum(axis=1)
    false_negative = (~predictions & (y_true == 1)[None, :]).sum(axis=1)
    cost = (
        false_negative * cost_false_negative
        + false_positive * cost_false_positive
    )

    return pd.DataFrame(
        {
            "threshold": thresholds,
            "false_positive": false_positive.astype(int),
            "false_negative": false_negative.astype(int),
            "cost": np.round(cost, 2),
        }
    )


def save_cost_curve(
    curve: pd.DataFrame,
    path: Path,
    f1_threshold: float | None = None,
    title: str = "Expected retention cost by decision threshold",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    best = curve.loc[curve["cost"].idxmin()]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(curve["threshold"], curve["cost"], lw=2.2, color="#2c7bb6")
    ax.scatter(
        [best["threshold"]],
        [best["cost"]],
        color="#d7191c",
        zorder=5,
        label=f"Cost-optimal threshold = {best['threshold']:.2f}",
    )
    if f1_threshold is not None:
        at_f1 = curve.iloc[
            (curve["threshold"] - f1_threshold).abs().argmin()
        ]
        ax.scatter(
            [at_f1["threshold"]],
            [at_f1["cost"]],
            color="#1a9641",
            zorder=5,
            label=f"F1-optimal threshold = {at_f1['threshold']:.2f}",
        )
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Expected cost (USD)")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_calibration_curve(
    y_true: pd.Series, y_prob: np.ndarray, path: Path, n_bins: int = 10
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    observed, predicted = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="quantile")
    brier = brier_score_loss(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    ax.plot(predicted, observed, marker="o", lw=2, color="#2c7bb6", label="Model")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed churn rate")
    ax.set_title(f"Calibration curve (Brier score = {brier:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def aggregate_feature_importance(
    encoded_names, importances, original_features: list[str]
) -> pd.Series:
    """Sum encoded importance back to the original feature names."""
    totals = {feature: 0.0 for feature in original_features}
    for name, value in zip(encoded_names, importances):
        match = max(
            (
                feature
                for feature in original_features
                if name == feature or name.startswith(f"{feature}_")
            ),
            key=len,
            default=None,
        )
        target = match or name
        totals[target] = totals.get(target, 0.0) + abs(float(value))

    series = pd.Series(totals).sort_values(ascending=False)
    total = series.sum()
    return series / total if total else series


def save_feature_importance(importance: pd.Series, path: Path, top_n: int = 12) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    top = importance.head(top_n).sort_values()
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.barh(top.index, top.values, color="#2c7bb6")
    ax.set_xlabel("Relative importance (XGBoost gain)")
    ax.set_title("Feature importance — best model")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def default_figures_dir() -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return FIGURES_DIR
