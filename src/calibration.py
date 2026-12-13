"""Post-hoc probability calibration.

Class-weighted classifiers (``class_weight='balanced'``, ``scale_pos_weight``)
are trained to rank churners well, but their raw scores are not probabilities:
the positive class is deliberately over-weighted, so predicted probabilities
sit far above the observed churn rate.

Calibration is fitted on out-of-fold predictions from the *training* split
only. The held-out test set is never used to fit or select the calibrator, so
the reported probabilities remain honest out-of-sample estimates.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

_EPSILON = 1e-6


def _logit(probabilities: np.ndarray) -> np.ndarray:
    """Clip probabilities away from 0/1 and return the log-odds matrix."""
    clipped = np.clip(np.asarray(probabilities, dtype=float), _EPSILON, 1 - _EPSILON)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


class ProbabilityCalibrator:
    """Map raw classifier scores to calibrated probabilities.

    ``method='sigmoid'`` fits Platt scaling (a logistic regression on the
    log-odds). It is monotonic, so ranking metrics such as PR-AUC and ROC-AUC
    are unchanged while the probability scale is corrected.
    ``method='isotonic'`` fits a non-parametric monotonic mapping.
    """

    def __init__(self, method: str = "sigmoid") -> None:
        if method not in {"sigmoid", "isotonic"}:
            raise ValueError(
                f"Unsupported calibration method {method!r}; "
                "expected 'sigmoid' or 'isotonic'."
            )
        self.method = method

    def fit(self, y_true, y_prob) -> "ProbabilityCalibrator":
        y = np.asarray(y_true, dtype=int)
        probabilities = np.asarray(y_prob, dtype=float)

        if self.method == "isotonic":
            self.model_ = IsotonicRegression(
                out_of_bounds="clip", y_min=0.0, y_max=1.0
            )
            self.model_.fit(probabilities, y)
        else:
            self.model_ = LogisticRegression(
                C=1e6, solver="lbfgs", max_iter=1000, random_state=0
            )
            self.model_.fit(_logit(probabilities), y)
        return self

    def transform(self, y_prob) -> np.ndarray:
        probabilities = np.asarray(y_prob, dtype=float)
        if self.method == "isotonic":
            calibrated = self.model_.predict(probabilities)
        else:
            calibrated = self.model_.predict_proba(_logit(probabilities))[:, 1]
        return np.clip(np.asarray(calibrated, dtype=float), 0.0, 1.0)


def fit_calibrator(
    y_true, y_prob, method: str = "sigmoid"
) -> ProbabilityCalibrator:
    """Fit a calibrator on out-of-fold scores."""
    return ProbabilityCalibrator(method=method).fit(y_true, y_prob)


def apply_calibration(
    y_prob, calibrator: ProbabilityCalibrator | None
) -> np.ndarray:
    """Apply a calibrator, passing raw probabilities through when absent."""
    if calibrator is None:
        return np.asarray(y_prob, dtype=float)
    return calibrator.transform(y_prob)
