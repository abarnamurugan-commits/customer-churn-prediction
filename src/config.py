"""Central configuration for the churn prediction project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "Churn Prediction Dataset.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MODEL_PATH = MODELS_DIR / "best_model.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"
COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
METRICS_PATH = REPORTS_DIR / "metrics.json"

TARGET = "Churn"
ID_COLUMN = "customerID"

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5

# Selection is threshold-independent (PR-AUC / average precision).
# The decision threshold is tuned separately for F1 on out-of-fold predictions.
SELECTION_METRIC = "pr_auc"
