"""Hyperparameter search for the strongest candidate models.

Search runs only on the training split, scoring by average precision
(PR-AUC) with stratified K-fold cross-validation. The resulting parameters
are then evaluated with the outer cross-validation in ``src.train`` so that
model selection stays comparable across tuned and untuned candidates.
"""

from __future__ import annotations

import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from src import config
from src.features import build_pipeline


def parameter_spaces() -> dict[str, dict]:
    """Search spaces for the models where tuning is worth the cost."""
    return {
        "Logistic Regression": {
            "C": [0.01, 0.1, 0.5, 1.0, 2.0, 5.0],
            "solver": ["lbfgs", "liblinear"],
        },
        "Random Forest": {
            "n_estimators": [200, 300, 500],
            "max_depth": [None, 8, 12, 20],
            "min_samples_leaf": [1, 2, 5, 10],
            "max_features": ["sqrt", 0.5],
            "class_weight": ["balanced", "balanced_subsample"],
        },
        "Gradient Boosting": {
            "max_iter": [200, 300, 500],
            "learning_rate": [0.03, 0.05, 0.08],
            "max_leaf_nodes": [15, 31, 63],
            "l2_regularization": [0.0, 1.0, 5.0],
            "min_samples_leaf": [10, 20, 40],
        },
        "XGBoost": {
            "n_estimators": [200, 300, 500],
            "learning_rate": [0.03, 0.05, 0.08],
            "max_depth": [3, 4, 5, 6],
            "subsample": [0.8, 0.9, 1.0],
            "colsample_bytree": [0.7, 0.9, 1.0],
            "min_child_weight": [1, 3, 5],
        },
    }


N_ITER = {
    "Logistic Regression": 8,
    "Random Forest": 10,
    "Gradient Boosting": 12,
    "XGBoost": 15,
}


def tune_estimators(
    base_estimators: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numeric_features: list[str],
    categorical_features: list[str],
) -> tuple[dict, pd.DataFrame]:
    """Return classifiers with tuned parameters plus a results table."""
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=config.RANDOM_STATE)
    tuned = dict(base_estimators)
    records = []

    for name, space in parameter_spaces().items():
        pipeline = build_pipeline(
            clone(base_estimators[name]), numeric_features, categorical_features
        )
        prefixed_space = {f"classifier__{key}": value for key, value in space.items()}
        search = RandomizedSearchCV(
            pipeline,
            param_distributions=prefixed_space,
            n_iter=N_ITER[name],
            scoring="average_precision",
            cv=cv,
            refit=False,
            random_state=config.RANDOM_STATE,
            n_jobs=1,
            error_score="raise",
        )
        search.fit(X_train, y_train)

        best_params = {
            key.removeprefix("classifier__"): value
            for key, value in search.best_params_.items()
        }
        tuned[name] = clone(base_estimators[name]).set_params(**best_params)
        records.append(
            {
                "model": name,
                "cv_pr_auc": round(float(search.best_score_), 4),
                "best_params": best_params,
                "candidates_tried": len(search.cv_results_["params"]),
            }
        )
        print(f"  tuned {name:<20} best CV PR-AUC={search.best_score_:.4f}")
        print(f"    {best_params}")

    return tuned, pd.DataFrame(records)
