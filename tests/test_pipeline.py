"""Phase 1 regression tests for cleaning, preprocessing and inference."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src import config
from src.data import clean, load_dataset, load_raw, model_features
from src.features import build_pipeline, split_feature_types
from src.predict import MissingArtifactError, predict_customer

PAYLOAD = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.0,
    "TotalCharges": 85.0,
}


@pytest.fixture(scope="session")
def dataset() -> pd.DataFrame:
    return load_dataset()


def test_raw_dataset_shape() -> None:
    raw = load_raw()
    assert raw.shape == (7043, 21)


def test_cleaning_keeps_all_rows_and_handles_new_customers(dataset) -> None:
    assert len(dataset) == 7043
    assert dataset["Churn"].isin([0, 1]).all()
    assert dataset["TotalCharges"].notna().all()

    new_customers = dataset[dataset["tenure"] == 0]
    assert len(new_customers) == 11
    assert (new_customers["TotalCharges"] == 0).all()


def test_features_exclude_id_and_target(dataset) -> None:
    features = model_features(dataset)
    assert config.ID_COLUMN not in features
    assert config.TARGET not in features
    assert "NumServices" in features


def test_feature_type_split(dataset) -> None:
    numeric, categorical = split_feature_types(dataset)
    assert "MonthlyCharges" in numeric
    assert "TotalCharges" in numeric
    assert "Contract" in categorical
    assert "PaymentMethod" in categorical
    assert set(numeric).isdisjoint(categorical)


def test_preprocessor_is_fitted_on_training_data_only(dataset) -> None:
    """The scaler must learn train statistics, never full-dataset statistics."""
    numeric, categorical = split_feature_types(dataset)
    X = dataset[model_features(dataset)]
    y = dataset["Churn"]
    X_train, X_test, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=config.RANDOM_STATE
    )

    pipeline = build_pipeline(LogisticRegression(max_iter=500), numeric, categorical)
    pipeline.fit(X_train, y_train)

    scaler = (
        pipeline.named_steps["preprocessor"]
        .named_transformers_["numeric"]
        .named_steps["scaler"]
    )
    position = numeric.index("tenure")
    assert np.isclose(scaler.mean_[position], X_train["tenure"].mean())
    assert not np.isclose(scaler.mean_[position], X["tenure"].mean())


def test_trained_artifacts_exist() -> None:
    if not config.MODEL_PATH.exists() or not config.METADATA_PATH.exists():
        pytest.skip("Run `python -m src.train` to generate model artifacts.")
    metadata = json.loads(config.METADATA_PATH.read_text(encoding="utf-8"))
    assert metadata["model_name"]
    assert 0 < metadata["threshold"] < 1
    assert 0 < metadata["f1_threshold"] < 1
    assert metadata["test_metrics"]["pr_auc"] > 0.5
    assert config.CALIBRATOR_PATH.exists()
    assert metadata["calibration"]["method"] == "sigmoid"
    assert (
        metadata["calibration"]["brier_calibrated_test"]
        <= metadata["calibration"]["brier_raw_test"]
    )
    interval = metadata["confidence_intervals"]["metrics"]["pr_auc"]
    assert interval["low"] <= interval["high"]
    assert "operational_threshold" in metadata["cost_analysis"]


def test_predict_customer_returns_valid_output() -> None:
    if not config.MODEL_PATH.exists():
        pytest.skip("Run `python -m src.train` to generate model artifacts.")
    result = predict_customer(PAYLOAD)
    assert 0.0 <= result["probability"] <= 1.0
    assert result["risk_band"] in {"Low", "Medium", "High"}
    assert isinstance(result["will_churn"], bool)
    assert result["calibrated"] is True


def test_cost_analysis_prefers_lower_threshold_when_misses_are_costly() -> None:
    from src.evaluate import cost_analysis

    y_true = pd.Series([0, 0, 1, 1, 1, 0, 1, 0])
    y_prob = np.array([0.1, 0.2, 0.3, 0.4, 0.9, 0.35, 0.6, 0.05])
    curve = cost_analysis(y_true, y_prob, cost_false_negative=500, cost_false_positive=50)
    best = curve.loc[curve["cost"].idxmin()]
    assert 0.05 <= best["threshold"] <= 0.95
    assert curve["cost"].min() < curve.iloc[-1]["cost"]


def test_explain_customer_ranks_drivers() -> None:
    if not config.MODEL_PATH.exists():
        pytest.skip("Run `python -m src.train` to generate model artifacts.")
    from src.explain import explain_customer

    drivers = explain_customer(PAYLOAD, top_n=5)
    assert isinstance(drivers, list)
    if drivers:
        assert len(drivers) <= 5
        contributions = [abs(item["contribution"]) for item in drivers]
        assert contributions == sorted(contributions, reverse=True)
        assert all(isinstance(item["feature"], str) for item in drivers)
