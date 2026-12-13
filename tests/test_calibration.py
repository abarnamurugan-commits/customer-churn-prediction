"""Tests for probability calibration, risk tiers and bootstrap intervals."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss

from src.calibration import apply_calibration, fit_calibrator
from src.evaluate import (
    bootstrap_confidence_intervals,
    bootstrap_paired_difference,
)
from src.predict import risk_band


def _inflated_scores(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, 3000)
    raw = np.clip(0.2 + 0.55 * y + rng.normal(0, 0.12, len(y)), 0.01, 0.99)
    return y, raw


def test_sigmoid_calibration_is_monotonic_and_bounded() -> None:
    y, raw = _inflated_scores()
    calibrator = fit_calibrator(y, raw, method="sigmoid")

    grid = np.linspace(0.0, 1.0, 101)
    calibrated = calibrator.transform(grid)
    assert np.all(calibrated >= 0.0)
    assert np.all(calibrated <= 1.0)
    assert np.all(np.diff(calibrated) >= -1e-9)


def test_calibration_reduces_brier_on_inflated_scores() -> None:
    y, raw = _inflated_scores()
    calibrator = fit_calibrator(y, raw, method="sigmoid")
    calibrated = apply_calibration(raw, calibrator)

    assert brier_score_loss(y, calibrated) < brier_score_loss(y, raw)


def test_isotonic_calibration_is_supported() -> None:
    y, raw = _inflated_scores()
    calibrator = fit_calibrator(y, raw, method="isotonic")
    calibrated = calibrator.transform(np.linspace(0, 1, 50))
    assert np.all((calibrated >= 0.0) & (calibrated <= 1.0))


def test_risk_band_uses_action_and_priority_cutoffs() -> None:
    assert risk_band(0.05, 0.07, 0.32) == "Low"
    assert risk_band(0.10, 0.07, 0.32) == "Medium"
    assert risk_band(0.40, 0.07, 0.32) == "High"


def test_bootstrap_intervals_are_ordered() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 600)
    probability = np.clip(0.15 + 0.6 * y + rng.normal(0, 0.1, len(y)), 0.01, 0.99)

    result = bootstrap_confidence_intervals(
        y, probability, threshold=0.4, iterations=100, random_state=7
    )
    assert result["valid_resamples"] > 50
    for metric in ("pr_auc", "roc_auc", "recall", "precision", "f1", "brier"):
        interval = result["metrics"][metric]
        assert interval["low"] is not None
        assert interval["low"] <= interval["high"]


def test_paired_bootstrap_detects_a_clear_ranking_gap() -> None:
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 800)
    strong = np.clip(0.1 + 0.8 * y + rng.normal(0, 0.1, len(y)), 0.01, 0.99)
    weak = np.clip(0.5 + rng.normal(0, 0.05, len(y)), 0.01, 0.99)

    result = bootstrap_paired_difference(
        y, strong, weak, metric="pr_auc", iterations=200, random_state=5
    )
    assert result["observed_difference"] > 0
    assert result["low"] > 0
    assert result["p_value_two_sided"] < 0.05
