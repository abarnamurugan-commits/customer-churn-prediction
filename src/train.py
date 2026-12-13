"""Train, cross-validate, select and persist the churn model.

Run from the repository root:

    python -m src.train

Outputs
-------
models/best_model.joblib      fitted scikit-learn pipeline (preprocessing + model)
models/calibrator.joblib      Platt/isotonic probability calibrator
models/metadata.json          thresholds, calibration, CIs, features, metrics, versions
reports/model_comparison.csv  CV and held-out metrics for every candidate
reports/metrics.json          summary used by the Streamlit app
reports/tuning_results.csv    randomized-search results for tuned candidates
reports/test_predictions.csv  held-out probabilities for every model
reports/cost_analysis.csv     expected cost at each decision threshold
reports/figures/*.png         ROC, PR, calibration, cost, importance and comparison plots
"""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src import config
from src.calibration import apply_calibration, fit_calibrator
from src.data import load_dataset, model_features
from src.evaluate import (
    aggregate_feature_importance,
    best_cost_threshold,
    best_f1_threshold,
    bootstrap_confidence_intervals,
    bootstrap_paired_difference,
    bootstrap_rank_intervals,
    cost_analysis,
    default_figures_dir,
    metrics_at_threshold,
    pr_points,
    roc_points,
    save_calibration_curve,
    save_comparison_chart,
    save_comparison_table,
    save_confusion_matrix,
    save_cost_curve,
    save_curve_plot,
    save_feature_importance,
)
from src.features import build_pipeline, split_feature_types
from src.tuning import tune_estimators


def build_models(scale_pos_weight: float) -> dict:
    """Candidate classifiers with class-imbalance handling where supported."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=config.RANDOM_STATE
        ),
        "SVM": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        ),
        "KNN": KNeighborsClassifier(n_neighbors=9, weights="distance", n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        ),
        "ANN": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=1e-4,
            early_stopping=True,
            max_iter=400,
            random_state=config.RANDOM_STATE,
        ),
    }


def main() -> None:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    figures = default_figures_dir()

    print("Loading and cleaning data...")
    df = load_dataset()
    features = model_features(df)
    numeric_features, categorical_features = split_feature_types(df)

    X = df[features]
    y = df[config.TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )
    print(
        f"  rows={len(df):,} | train={len(X_train):,} | test={len(X_test):,} "
        f"| churn rate={y.mean():.2%}"
    )
    print(f"  numeric={numeric_features}")
    print(f"  categorical={categorical_features}")

    negative, positive = int((y_train == 0).sum()), int((y_train == 1).sum())
    scale_pos_weight = negative / max(positive, 1)

    models = build_models(scale_pos_weight)
    cv = StratifiedKFold(
        n_splits=config.N_SPLITS, shuffle=True, random_state=config.RANDOM_STATE
    )

    print("\nTuning the strongest candidates (3-fold inner CV, PR-AUC)...")
    models, tuning_results = tune_estimators(
        models, X_train, y_train, numeric_features, categorical_features
    )
    tuning_table = tuning_results.copy()
    tuning_table["best_params"] = tuning_table["best_params"].apply(
        lambda params: json.dumps(params, sort_keys=True)
    )
    tuning_table.to_csv(config.TUNING_PATH, index=False)
    print(f"Saved tuning results to {config.TUNING_PATH}")

    print("\nCross-validating candidates (out-of-fold probabilities)...")
    oof_probabilities: dict[str, np.ndarray] = {}
    thresholds: dict[str, float] = {}
    cost_thresholds: dict[str, float] = {}
    cv_rows: dict[str, dict] = {}
    for name, estimator in models.items():
        pipeline = build_pipeline(estimator, numeric_features, categorical_features)
        oof = cross_val_predict(
            pipeline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]
        oof_probabilities[name] = oof
        threshold = best_f1_threshold(y_train, oof)
        thresholds[name] = threshold
        cost_thresholds[name] = best_cost_threshold(
            y_train,
            oof,
            config.COST_FALSE_NEGATIVE,
            config.COST_FALSE_POSITIVE,
        )
        cv_metrics = metrics_at_threshold(y_train, oof, threshold)
        cv_metrics["pr_auc_unthresholded"] = round(
            float(average_precision_score(y_train, oof)), 4
        )
        cv_rows[name] = cv_metrics
        print(
            f"  {name:<20} OOF PR-AUC={cv_metrics['pr_auc']:.4f} "
            f"F1={cv_metrics['f1']:.4f} recall={cv_metrics['recall']:.4f} "
            f"@ threshold={threshold:.3f}"
        )

    # Model selection uses the threshold-independent OOF PR-AUC.
    best_name = max(cv_rows, key=lambda name: cv_rows[name]["pr_auc"])
    print(f"\nSelected model (highest OOF PR-AUC): {best_name}")

    # --- Calibrate the selected model on out-of-fold scores ---------------
    print(
        f"\nFitting {config.CALIBRATION_METHOD} calibration on out-of-fold "
        "training predictions (test set untouched)..."
    )
    best_oof_raw = oof_probabilities[best_name]
    calibrator = fit_calibrator(
        y_train, best_oof_raw, method=config.CALIBRATION_METHOD
    )
    best_oof_calibrated = apply_calibration(best_oof_raw, calibrator)
    f1_threshold = best_f1_threshold(y_train, best_oof_calibrated)
    operational_threshold = best_cost_threshold(
        y_train,
        best_oof_calibrated,
        config.COST_FALSE_NEGATIVE,
        config.COST_FALSE_POSITIVE,
    )
    cv_rows[best_name] = metrics_at_threshold(
        y_train, best_oof_calibrated, f1_threshold
    )
    cv_rows[best_name]["pr_auc_unthresholded"] = round(
        float(average_precision_score(y_train, best_oof_calibrated)), 4
    )
    print(
        f"  F1-optimal threshold={f1_threshold:.3f} | "
        f"cost-optimal (deployed) threshold={operational_threshold:.3f}"
    )
    print(
        f"  Brier: raw OOF={brier_score_loss(y_train, best_oof_raw):.4f} -> "
        f"calibrated OOF={brier_score_loss(y_train, best_oof_calibrated):.4f}"
    )

    print("\nFitting all candidates on the full training set...")
    fitted: dict[str, object] = {}
    test_probabilities: dict[str, np.ndarray] = {}
    best_test_raw: np.ndarray | None = None
    rows = []
    for name, estimator in models.items():
        pipeline = build_pipeline(
            clone(estimator), numeric_features, categorical_features
        )
        pipeline.fit(X_train, y_train)
        fitted[name] = pipeline
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        test_probabilities[name] = probabilities

        if name == best_name:
            best_test_raw = probabilities
            scoring_probability = apply_calibration(probabilities, calibrator)
            # Comparison metrics use each model's F1-optimal threshold so the
            # table compares models, not deployment policies. The deployed
            # cost-optimal threshold is reported separately below.
            scoring_threshold = f1_threshold
        else:
            scoring_probability = probabilities
            scoring_threshold = thresholds[name]

        test_metrics = metrics_at_threshold(
            y_test, scoring_probability, scoring_threshold
        )
        rank_ci = bootstrap_rank_intervals(
            y_test,
            scoring_probability,
            iterations=config.BOOTSTRAP_ITERATIONS,
            confidence=config.BOOTSTRAP_CONFIDENCE,
            random_state=config.RANDOM_STATE,
        )
        rows.append(
            {
                "model": name,
                "cv_roc_auc": cv_rows[name]["roc_auc"],
                "cv_pr_auc": cv_rows[name]["pr_auc"],
                "cv_precision": cv_rows[name]["precision"],
                "cv_recall": cv_rows[name]["recall"],
                "cv_f1": cv_rows[name]["f1"],
                "threshold": round(scoring_threshold, 4),
                "cost_optimal_threshold": round(
                    operational_threshold
                    if name == best_name
                    else cost_thresholds[name],
                    4,
                ),
                "test_accuracy": test_metrics["accuracy"],
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_f1": test_metrics["f1"],
                "test_roc_auc": test_metrics["roc_auc"],
                "test_pr_auc": test_metrics["pr_auc"],
                "test_pr_auc_ci_low": rank_ci.get("pr_auc", (None, None))[0],
                "test_pr_auc_ci_high": rank_ci.get("pr_auc", (None, None))[1],
                "test_roc_auc_ci_low": rank_ci.get("roc_auc", (None, None))[0],
                "test_roc_auc_ci_high": rank_ci.get("roc_auc", (None, None))[1],
                "calibrated": name == best_name,
            }
        )
        print(
            f"  {name:<20} test PR-AUC={test_metrics['pr_auc']:.4f} "
            f"F1={test_metrics['f1']:.4f} recall={test_metrics['recall']:.4f} "
            f"ROC-AUC={test_metrics['roc_auc']:.4f}"
        )

    assert best_test_raw is not None
    best_test_prob = apply_calibration(best_test_raw, calibrator)

    predictions = pd.DataFrame({"y_true": y_test.to_numpy()})
    for name, probability in test_probabilities.items():
        column = (
            apply_calibration(probability, calibrator)
            if name == best_name
            else probability
        )
        predictions[name] = np.round(column, 6)
    predictions.to_csv(config.TEST_PREDICTIONS_PATH, index=False)
    print(f"Saved test predictions to {config.TEST_PREDICTIONS_PATH}")

    results = pd.DataFrame(rows).sort_values(
        "test_pr_auc", ascending=False
    ).reset_index(drop=True)
    results.to_csv(config.COMPARISON_PATH, index=False)
    print(f"\nSaved comparison table to {config.COMPARISON_PATH}")

    best_model = fitted[best_name]
    best_test_metrics = metrics_at_threshold(
        y_test, best_test_prob, operational_threshold
    )
    best_f1_metrics = metrics_at_threshold(y_test, best_test_prob, f1_threshold)
    best_test_pred = (best_test_prob >= operational_threshold).astype(int)

    # --- Bootstrap confidence intervals (test set) ------------------------
    print("\nBootstrapping test-set confidence intervals...")
    test_ci = bootstrap_confidence_intervals(
        y_test,
        best_test_prob,
        operational_threshold,
        iterations=config.BOOTSTRAP_ITERATIONS,
        confidence=config.BOOTSTRAP_CONFIDENCE,
        random_state=config.RANDOM_STATE,
    )

    # --- Paired comparison with the runner-up -----------------------------
    runner_up = str(results.iloc[1]["model"]) if len(results) > 1 else None
    significance = None
    if runner_up is not None:
        significance = {
            "compared_with": runner_up,
            **bootstrap_paired_difference(
                y_test,
                best_test_prob,
                test_probabilities[runner_up],
                metric="pr_auc",
                iterations=config.BOOTSTRAP_ITERATIONS,
                confidence=config.BOOTSTRAP_CONFIDENCE,
                random_state=config.RANDOM_STATE,
            ),
        }
        print(
            f"  vs {runner_up}: PR-AUC difference "
            f"{significance['observed_difference']:+.4f} "
            f"(95% CI {significance['low']:+.4f} to {significance['high']:+.4f}, "
            f"p={significance['p_value_two_sided']:.3f})"
        )

    # --- Cost analysis (test set) ----------------------------------------
    cost_curve = cost_analysis(
        y_test,
        best_test_prob,
        config.COST_FALSE_NEGATIVE,
        config.COST_FALSE_POSITIVE,
    )
    cost_curve.to_csv(config.REPORTS_DIR / "cost_analysis.csv", index=False)
    cost_at_operational = cost_curve.iloc[
        (cost_curve["threshold"] - operational_threshold).abs().argmin()
    ]
    cost_at_f1 = cost_curve.iloc[
        (cost_curve["threshold"] - f1_threshold).abs().argmin()
    ]
    cost_oracle = cost_curve.loc[cost_curve["cost"].idxmin()]
    no_model_cost = config.COST_FALSE_NEGATIVE * int(y_test.sum())
    full_recall_cost = config.COST_FALSE_POSITIVE * int((y_test == 0).sum())
    cost_summary = {
        "assumptions": {
            "cost_false_negative": config.COST_FALSE_NEGATIVE,
            "cost_false_positive": config.COST_FALSE_POSITIVE,
        },
        "operational_threshold": float(operational_threshold),
        "f1_threshold": float(f1_threshold),
        "test_cost_at_operational_threshold": float(cost_at_operational["cost"]),
        "test_cost_at_f1_threshold": float(cost_at_f1["cost"]),
        "no_model_cost": float(no_model_cost),
        "flag_everyone_cost": float(full_recall_cost),
        "savings_vs_no_model": float(no_model_cost - cost_at_operational["cost"]),
        "oracle_threshold_on_test": float(cost_oracle["threshold"]),
        "oracle_cost_on_test": float(cost_oracle["cost"]),
    }
    save_cost_curve(
        cost_curve,
        figures / "cost_threshold_curve.png",
        f1_threshold=f1_threshold,
        operational_threshold=operational_threshold,
    )
    save_calibration_curve(
        y_test,
        best_test_prob,
        figures / "calibration_curve.png",
    )

    calibration_summary = {
        "method": config.CALIBRATION_METHOD,
        "fitted_on": "out-of-fold predictions from the training split",
        "brier_raw_oof": round(float(brier_score_loss(y_train, best_oof_raw)), 4),
        "brier_calibrated_oof": round(
            float(brier_score_loss(y_train, best_oof_calibrated)), 4
        ),
        "brier_raw_test": round(float(brier_score_loss(y_test, best_test_raw)), 4),
        "brier_calibrated_test": round(
            float(brier_score_loss(y_test, best_test_prob)), 4
        ),
    }

    # --- Global feature importance ---------------------------------------
    classifier = best_model.named_steps["classifier"]
    preprocessor = best_model.named_steps["preprocessor"]
    feature_importance = None
    if hasattr(classifier, "feature_importances_"):
        encoded_names = preprocessor.get_feature_names_out()
        feature_importance = aggregate_feature_importance(
            encoded_names, classifier.feature_importances_, features
        )
        save_feature_importance(
            feature_importance, figures / "feature_importance.png"
        )

    # --- Baseline ---------------------------------------------------------
    baseline = DummyClassifier(strategy="prior", random_state=config.RANDOM_STATE)
    baseline.fit(X_train, y_train)
    baseline_prob = baseline.predict_proba(X_test)[:, 1]
    baseline_metrics = metrics_at_threshold(y_test, baseline_prob, 0.5)
    baseline_metrics["pr_auc"] = round(
        float(average_precision_score(y_test, baseline_prob)), 4
    )

    # --- Persist model and calibrator -------------------------------------
    joblib.dump(best_model, config.MODEL_PATH, compress=3)
    print(f"Saved model to {config.MODEL_PATH}")
    joblib.dump(calibrator, config.CALIBRATOR_PATH, compress=3)
    print(f"Saved probability calibrator to {config.CALIBRATOR_PATH}")

    metadata = {
        "model_name": best_name,
        "threshold": round(float(operational_threshold), 4),
        "f1_threshold": round(float(f1_threshold), 4),
        "threshold_policy": (
            "deployed threshold is cost-optimal on out-of-fold predictions; "
            "F1-optimal threshold kept for reporting"
        ),
        "selection_metric": "out-of-fold PR-AUC (average precision)",
        "calibration": calibration_summary,
        "features": features,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "target": config.TARGET,
        "test_metrics": best_test_metrics,
        "test_metrics_at_f1_threshold": best_f1_metrics,
        "cv_metrics": cv_rows[best_name],
        "baseline_test_metrics": baseline_metrics,
        "cost_analysis": cost_summary,
        "confidence_intervals": test_ci,
        "runner_up_comparison": significance,
        "feature_importance": (
            feature_importance.head(10).round(4).to_dict()
            if feature_importance is not None
            else {}
        ),
        "tuning": {
            "tuned_models": tuning_results["model"].tolist(),
            "results": tuning_results.drop(columns=["best_params"]).to_dict(
                orient="records"
            ),
            "best_params": tuning_results.set_index("model")["best_params"].to_dict(),
        },
        "dataset": {
            "rows": int(len(df)),
            "churn_rate": round(float(y.mean()), 4),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "training": {
            "random_state": config.RANDOM_STATE,
            "test_size": config.TEST_SIZE,
            "cv_folds": config.N_SPLITS,
            "calibration_method": config.CALIBRATION_METHOD,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "class_balance": {"negative": negative, "positive": positive},
            "scale_pos_weight": round(float(scale_pos_weight), 4),
        },
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    config.METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    metrics_summary = {
        "model_name": best_name,
        "threshold": metadata["threshold"],
        "f1_threshold": metadata["f1_threshold"],
        "selection_metric": metadata["selection_metric"],
        "calibration": calibration_summary,
        "test": best_test_metrics,
        "test_at_f1_threshold": best_f1_metrics,
        "cv": cv_rows[best_name],
        "baseline_test": baseline_metrics,
        "cost_analysis": cost_summary,
        "confidence_intervals": test_ci,
        "runner_up_comparison": significance,
        "dataset": metadata["dataset"],
        "trained_at": metadata["training"]["trained_at"],
    }
    config.METRICS_PATH.write_text(
        json.dumps(metrics_summary, indent=2), encoding="utf-8"
    )

    # --- Figures ----------------------------------------------------------
    roc_curves = {
        name: roc_points(y_test, probability)
        for name, probability in test_probabilities.items()
    }
    pr_curves = {
        name: pr_points(y_test, probability)
        for name, probability in test_probabilities.items()
    }
    save_curve_plot(roc_curves, figures / "roc_curve_all_models.png", "AUC")
    save_curve_plot(pr_curves, figures / "pr_curve_all_models.png", "AP")
    save_confusion_matrix(
        y_test,
        best_test_pred,
        figures / "confusion_matrix_best_model.png",
        title=f"{best_name} — confusion matrix (test set)",
        subtitle=(
            f"deployed threshold={operational_threshold:.3f} | "
            f"recall={best_test_metrics['recall']:.3f} | "
            f"precision={best_test_metrics['precision']:.3f}"
        ),
    )
    save_comparison_chart(results, figures / "model_comparison_chart.png")
    save_comparison_table(results, figures / "model_comparison_table.png")

    print("\nTop results:")
    print(
        results[
            [
                "model",
                "cv_pr_auc",
                "test_pr_auc",
                "test_pr_auc_ci_low",
                "test_pr_auc_ci_high",
                "test_roc_auc",
                "test_precision",
                "test_recall",
                "test_f1",
                "threshold",
            ]
        ].to_string(index=False)
    )
    print(f"\nBest model: {best_name}")
    print(
        f"  test: PR-AUC={best_test_metrics['pr_auc']:.4f} "
        f"(95% CI {test_ci['metrics']['pr_auc']['low']:.4f}-"
        f"{test_ci['metrics']['pr_auc']['high']:.4f}) "
        f"ROC-AUC={best_test_metrics['roc_auc']:.4f} "
        f"F1={best_test_metrics['f1']:.4f} "
        f"recall={best_test_metrics['recall']:.4f} "
        f"precision={best_test_metrics['precision']:.4f} "
        f"@ deployed threshold={operational_threshold:.3f}"
    )
    print(
        f"  calibrated Brier: test {calibration_summary['brier_raw_test']:.4f} -> "
        f"{calibration_summary['brier_calibrated_test']:.4f}"
    )
    print(
        f"  cost: deployed threshold={cost_summary['operational_threshold']:.2f} "
        f"cost=${cost_summary['test_cost_at_operational_threshold']:,.0f} "
        f"(F1 threshold ${cost_summary['test_cost_at_f1_threshold']:,.0f}, "
        f"no model ${cost_summary['no_model_cost']:,.0f})"
    )
    print("\nTraining complete.")


if __name__ == "__main__":
    main()
