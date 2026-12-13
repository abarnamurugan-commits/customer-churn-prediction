"""Central configuration for the churn prediction project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "Churn Prediction Dataset.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MODEL_PATH = MODELS_DIR / "best_model.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"
CALIBRATOR_PATH = MODELS_DIR / "calibrator.joblib"
COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
METRICS_PATH = REPORTS_DIR / "metrics.json"
TEST_PREDICTIONS_PATH = REPORTS_DIR / "test_predictions.csv"
TUNING_PATH = REPORTS_DIR / "tuning_results.csv"

TARGET = "Churn"
ID_COLUMN = "customerID"

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5

# Cost assumptions for the threshold / cost simulator (USD).
# Missing a churner costs far more than a wasted retention offer.
COST_FALSE_NEGATIVE = 500.0
COST_FALSE_POSITIVE = 50.0

# Probability calibration fitted on out-of-fold training predictions. Platt
# scaling keeps the model's ranking intact while correcting the probability
# scale inflated by class weighting.
CALIBRATION_METHOD = "sigmoid"

# Bootstrap resamples for confidence intervals in the reports.
BOOTSTRAP_ITERATIONS = 1000
BOOTSTRAP_CONFIDENCE = 0.95

# Selection is threshold-independent (PR-AUC / average precision).
# The decision threshold is tuned separately for F1 on out-of-fold predictions.
SELECTION_METRIC = "pr_auc"
