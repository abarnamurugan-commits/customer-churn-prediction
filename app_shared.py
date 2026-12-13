"""Shared data access, formatting and small UI helpers for the dashboard."""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src import config as cfg
from src.data import load_dataset
from src.predict import MissingArtifactError, load_metadata, load_model

GREEN = "#2e7d32"
RED = "#c62828"
BLUE = "#2c7bb6"
AMBER = "#f2a900"


def fmt(value, digits: int = 3, suffix: str = "") -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    try:
        return f"{float(value):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return "—"


def render_figure(fig) -> None:
    st.pyplot(fig)
    plt.close(fig)


def _fingerprint(path) -> tuple[float, int]:
    """File identity used to invalidate Streamlit caches after a redeploy."""
    try:
        stat = path.stat()
        return (stat.st_mtime, stat.st_size)
    except OSError:
        return (0.0, 0)


@st.cache_data(show_spinner=False)
def _load_data_cached(_fingerprint_value: tuple) -> pd.DataFrame:
    return load_dataset()


def load_data() -> pd.DataFrame:
    return _load_data_cached(_fingerprint(cfg.DATA_PATH))


@st.cache_data(show_spinner=False)
def _load_results_cached(
    _comparison_fingerprint: tuple, _legacy_fingerprint: tuple
) -> pd.DataFrame:
    if cfg.COMPARISON_PATH.exists():
        return pd.read_csv(cfg.COMPARISON_PATH)

    legacy = cfg.PROJECT_ROOT / "notebooks" / "outputs" / "model_comparison.csv"
    if legacy.exists():
        old = pd.read_csv(legacy)
        old.columns = [column.strip() for column in old.columns]
        return pd.DataFrame(
            {
                "model": old["Model"],
                "test_accuracy": old["Accuracy"] / 100,
                "test_precision": old["Precision"] / 100,
                "test_recall": old["Recall"] / 100,
                "test_f1": old["F1 Score"] / 100,
                "test_roc_auc": np.nan,
                "test_pr_auc": np.nan,
                "threshold": 0.5,
            }
        )

    return pd.DataFrame(
        columns=[
            "model",
            "test_accuracy",
            "test_precision",
            "test_recall",
            "test_f1",
            "test_roc_auc",
            "test_pr_auc",
            "threshold",
        ]
    )


def load_results() -> pd.DataFrame:
    legacy = cfg.PROJECT_ROOT / "notebooks" / "outputs" / "model_comparison.csv"
    return _load_results_cached(
        _fingerprint(cfg.COMPARISON_PATH), _fingerprint(legacy)
    )


@st.cache_data(show_spinner=False)
def _load_metrics_cached(_fingerprint_value: tuple) -> dict | None:
    if cfg.METRICS_PATH.exists():
        return json.loads(cfg.METRICS_PATH.read_text(encoding="utf-8"))
    return None


def load_metrics() -> dict | None:
    return _load_metrics_cached(_fingerprint(cfg.METRICS_PATH))


@st.cache_data(show_spinner=False)
def _load_predictions_cached(_fingerprint_value: tuple) -> pd.DataFrame | None:
    if cfg.TEST_PREDICTIONS_PATH.exists():
        return pd.read_csv(cfg.TEST_PREDICTIONS_PATH)
    return None


def load_predictions() -> pd.DataFrame | None:
    return _load_predictions_cached(_fingerprint(cfg.TEST_PREDICTIONS_PATH))


@st.cache_data(show_spinner=False)
def _load_tuning_cached(_fingerprint_value: tuple) -> pd.DataFrame | None:
    if cfg.TUNING_PATH.exists():
        return pd.read_csv(cfg.TUNING_PATH)
    return None


def load_tuning() -> pd.DataFrame | None:
    return _load_tuning_cached(_fingerprint(cfg.TUNING_PATH))


@st.cache_resource(show_spinner=False)
def _model_available_cached(
    _fingerprint_value: tuple,
) -> tuple[bool, str]:
    try:
        load_model()
        load_metadata()
        return True, ""
    except MissingArtifactError as exc:
        return False, str(exc)
    except Exception as exc:  # corrupted artifact or version mismatch
        return False, f"Could not load the saved model: {exc}"


def model_available() -> tuple[bool, str]:
    artifact = _fingerprint(cfg.MODEL_PATH)
    metadata = _fingerprint(cfg.METADATA_PATH)
    calibrator = _fingerprint(cfg.CALIBRATOR_PATH)
    return _model_available_cached((artifact, metadata, calibrator))


def best_model_name(results: pd.DataFrame, metrics: dict | None) -> str | None:
    if metrics and metrics.get("model_name"):
        return str(metrics["model_name"])
    if results.empty:
        return None
    if "test_pr_auc" in results and results["test_pr_auc"].notna().any():
        return str(results.sort_values("test_pr_auc", ascending=False).iloc[0]["model"])
    return str(results.sort_values("test_accuracy", ascending=False).iloc[0]["model"])


def sidebar_summary() -> None:
    metrics = load_metrics()
    model = (metrics or {}).get("model_name")
    st.sidebar.markdown("---")
    if model:
        st.sidebar.markdown("**Active model**")
        st.sidebar.markdown(f"🤖 {model}")
        test = (metrics or {}).get("test", {})
        if test:
            st.sidebar.caption(
                f"Recall@op {fmt(test.get('recall'))} · "
                f"PR-AUC {fmt(test.get('pr_auc'))} · "
                f"thr {fmt(test.get('threshold'), 2)}"
            )
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Team**")
    st.sidebar.markdown("👩‍💻 Abarna M")
    st.sidebar.markdown("👩‍💻 Hemalatha R")
    st.sidebar.caption("Customer Churn Prediction · 2026")
