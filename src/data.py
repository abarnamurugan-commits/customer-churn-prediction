"""Data loading and cleaning.

Cleaning rules are deterministic and do not use test-set statistics, so they
are safe to apply before the train/test split.
"""

from __future__ import annotations

import pandas as pd

from src.config import DATA_PATH, ID_COLUMN, TARGET

# Service columns used to derive the number of subscribed services.
SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def load_raw(path=DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV exactly as distributed."""
    return pd.read_csv(path)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic feature engineering shared by training and inference."""
    out = df.copy()
    out["NumServices"] = (out[SERVICE_COLUMNS] == "Yes").sum(axis=1)
    return out


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce types and apply domain-aware missing-value handling.

    The 11 blank ``TotalCharges`` values all belong to customers with
    ``tenure == 0``. Those customers have not been billed yet, so the correct
    value is 0, not the population median and certainly not a dropped row.

    Any remaining missing numeric value is imputed inside the model pipeline
    (fitted on training data only), so no test-set statistics leak in.
    """
    out = df.copy()

    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    new_customer = out["TotalCharges"].isna() & (out["tenure"] == 0)
    out.loc[new_customer, "TotalCharges"] = 0.0

    out["Churn"] = out["Churn"].map({"Yes": 1, "No": 0}).astype(int)

    for column in out.columns:
        if not pd.api.types.is_numeric_dtype(out[column]):
            out[column] = out[column].astype(str).str.strip()

    return add_features(out)


def load_dataset(path=DATA_PATH) -> pd.DataFrame:
    """Load a cleaned dataset with the customer ID retained (for dashboards)."""
    return clean(load_raw(path))


def model_features(df: pd.DataFrame) -> list[str]:
    """Columns used as model inputs (no ID, no target)."""
    drop = {ID_COLUMN, TARGET}
    return [column for column in df.columns if column not in drop]
