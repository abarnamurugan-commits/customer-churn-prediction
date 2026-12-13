"""Per-customer explanations for gradient-boosted models.

Uses XGBoost's built-in ``pred_contribs`` (TreeSHAP values), so no extra
explainability dependency is required. Contributions are expressed as impact
on the model's log-odds output, then aggregated back to the original features.
"""

from __future__ import annotations

import numpy as np
import xgboost as xgb

from src.predict import load_metadata, load_model, prepare_input


def _original_feature(name: str, features: list[str]) -> str:
    match = max(
        (
            feature
            for feature in features
            if name == feature or name.startswith(f"{feature}_")
        ),
        key=len,
        default=None,
    )
    return match or name


def explain_customer(
    payload: dict, metadata: dict | None = None, top_n: int = 6
) -> list[dict]:
    """Return the strongest signed drivers for one customer.

    Returns an empty list when the selected model is not tree-boosted.
    """
    metadata = metadata or load_metadata()
    model = load_model()
    classifier = model.named_steps["classifier"]
    if not hasattr(classifier, "get_booster"):
        return []

    features = prepare_input(payload, metadata)
    preprocessor = model.named_steps["preprocessor"]
    transformed = preprocessor.transform(features)
    encoded_names = list(preprocessor.get_feature_names_out())

    matrix = xgb.DMatrix(np.asarray(transformed))
    contributions = classifier.get_booster().predict(matrix, pred_contribs=True)[0][:-1]

    aggregated: dict[str, float] = {}
    for name, value in zip(encoded_names, contributions):
        original = _original_feature(name, metadata["features"])
        aggregated[original] = aggregated.get(original, 0.0) + float(value)

    ranked = sorted(aggregated.items(), key=lambda item: abs(item[1]), reverse=True)
    return [
        {"feature": feature, "contribution": round(value, 4)}
        for feature, value in ranked[:top_n]
    ]
