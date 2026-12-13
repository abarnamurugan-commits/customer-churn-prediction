"""Feature preprocessing built as a scikit-learn transformer.

All statistics (imputation values, scaling parameters, category vocabularies)
are learned inside ``fit`` on training data only. This prevents the leakage
that occurs when a scaler is fitted before the train/test split.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import ID_COLUMN, TARGET


def split_feature_types(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (numeric_features, categorical_features)."""
    excluded = {ID_COLUMN, TARGET}
    candidates = [column for column in df.columns if column not in excluded]

    categorical = [
        column
        for column in candidates
        if pd.api.types.is_object_dtype(df[column])
        or pd.api.types.is_string_dtype(df[column])
        or isinstance(df[column].dtype, pd.CategoricalDtype)
    ]
    numeric = [column for column in candidates if column not in categorical]
    return numeric, categorical


def build_preprocessor(
    numeric_features: list[str], categorical_features: list[str]
) -> ColumnTransformer:
    """Numeric imputation + scaling, one-hot encoding for nominal features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_pipeline(classifier, numeric_features, categorical_features) -> Pipeline:
    """Preprocessing + classifier as a single serializable estimator."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
            ("classifier", classifier),
        ]
    )
