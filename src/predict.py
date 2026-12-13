"""Inference helpers shared by the Streamlit app and tests."""

from __future__ import annotations

import json
from functools import lru_cache

import joblib
import pandas as pd

from src import config
from src.data import add_features


class MissingArtifactError(RuntimeError):
    """Raised when the trained model or metadata has not been generated yet."""


@lru_cache(maxsize=1)
def load_metadata() -> dict:
    if not config.METADATA_PATH.exists():
        raise MissingArtifactError(
            "Model metadata not found. Run `python -m src.train` first."
        )
    return json.loads(config.METADATA_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_model():
    if not config.MODEL_PATH.exists():
        raise MissingArtifactError(
            "Trained model not found. Run `python -m src.train` first."
        )
    return joblib.load(config.MODEL_PATH)


@lru_cache(maxsize=1)
def load_calibrator():
    """Return the saved calibrator, or ``None`` for uncalibrated artifacts."""
    if not config.CALIBRATOR_PATH.exists():
        return None
    return joblib.load(config.CALIBRATOR_PATH)


def prepare_input(payload: dict, metadata: dict | None = None) -> pd.DataFrame:
    """Validate a single customer record and return a model-ready frame."""
    metadata = metadata or load_metadata()
    required = set(metadata["features"]) - {"NumServices"}
    missing = required - set(payload)
    if missing:
        raise ValueError(f"Missing required fields: {sorted(missing)}")

    record = {key: payload[key] for key in required}
    frame = pd.DataFrame([record])

    frame["TotalCharges"] = pd.to_numeric(frame["TotalCharges"], errors="coerce")
    frame["MonthlyCharges"] = pd.to_numeric(frame["MonthlyCharges"], errors="coerce")
    frame["tenure"] = pd.to_numeric(frame["tenure"], errors="coerce").astype(int)

    if frame.loc[0, "tenure"] == 0:
        frame.loc[0, "TotalCharges"] = 0.0

    frame = add_features(frame)
    return frame[metadata["features"]]


def risk_band(
    probability: float, threshold: float, high_threshold: float | None = None
) -> str:
    """Tier a calibrated probability against the action and priority cutoffs.

    ``threshold`` is the cost-optimal action cutoff (anyone at or above it
    receives a retention offer). ``high_threshold`` is the F1-optimal cutoff
    used as the priority tier, so a customer at 8% churn is "medium", not
    "high", even though the economics still justify contacting them.
    """
    high = threshold if high_threshold is None else max(high_threshold, threshold)
    if probability >= high:
        return "High"
    if probability >= threshold:
        return "Medium"
    return "Low"


def predict_customer(payload: dict, metadata: dict | None = None) -> dict:
    """Score one customer and return probability, decision and risk band.

    The probability is calibrated when a calibrator artifact is present. The
    decision uses the operational (cost-aware) threshold; the F1-optimal
    priority threshold is returned too so reports and the UI can show both.
    """
    from src.calibration import apply_calibration

    metadata = metadata or load_metadata()
    model = load_model()
    features = prepare_input(payload, metadata)

    raw_probability = float(model.predict_proba(features)[0, 1])
    calibrator = load_calibrator()
    probability = float(apply_calibration([raw_probability], calibrator)[0])

    threshold = float(metadata["threshold"])
    f1_threshold = float(metadata.get("f1_threshold", threshold))
    return {
        "model_name": metadata["model_name"],
        "probability": round(probability, 4),
        "raw_probability": round(raw_probability, 4),
        "percent": round(probability * 100, 2),
        "threshold": round(threshold, 4),
        "f1_threshold": round(f1_threshold, 4),
        "calibrated": calibrator is not None,
        "will_churn": bool(probability >= threshold),
        "risk_band": risk_band(probability, threshold, f1_threshold),
    }
