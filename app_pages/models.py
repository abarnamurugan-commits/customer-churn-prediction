"""Model catalogue, parameters and tuning results."""

from __future__ import annotations

import streamlit as st

import app_shared as shared

results = shared.load_results()
metrics = shared.load_metrics() or {}
best = shared.best_model_name(results, metrics)
tuning = shared.load_tuning()

st.title("🤖 Machine Learning Models")
st.markdown("---")
st.write(
    "8 classifiers share the same leakage-free preprocessing, 5-fold stratified "
    "cross-validation and held-out test set. The four strongest candidates are "
    "hyperparameter-tuned on the training split."
)

if best:
    st.success(
        f"Selected model: **{best}** — chosen by out-of-fold PR-AUC. Its "
        "probabilities are calibrated on out-of-fold predictions and deployed at "
        "a cost-optimal threshold. PR-AUC confidence intervals show that the top "
        "few models are close, so treat the ranking as a shortlist rather than a "
        "decisive win."
    )
    comparison = metrics.get("runner_up_comparison")
    if comparison:
        st.caption(
            f"Paired bootstrap vs **{comparison['compared_with']}** on the test "
            f"set: PR-AUC difference "
            f"{comparison['observed_difference']:+.3f} "
            f"(95% CI {comparison['low']:+.3f} to {comparison['high']:+.3f}, "
            f"two-sided p={comparison['p_value_two_sided']:.2f}). This is a "
            "descriptive check, not the selection criterion."
        )

models_info = {
    "Logistic Regression": {
        "icon": "📐",
        "desc": "Linear baseline estimating churn probability with a sigmoid.",
        "params": "class_weight='balanced', tuned C and solver",
    },
    "SVM": {
        "icon": "📏",
        "desc": "RBF support-vector classifier with balanced class weights.",
        "params": "kernel='rbf', C=1.0, probability=True, class_weight='balanced'",
    },
    "Decision Tree": {
        "icon": "🌿",
        "desc": "Shallow, interpretable tree with balanced class weights.",
        "params": "max_depth=5, min_samples_leaf=20",
    },
    "Random Forest": {
        "icon": "🌲",
        "desc": "Bagged ensemble of trees; tuned for depth and leaf size.",
        "params": "tuned n_estimators, max_depth, max_features, class_weight",
    },
    "KNN": {
        "icon": "🔵",
        "desc": "Distance-weighted nearest neighbours on the scaled feature space.",
        "params": "n_neighbors=9, weights='distance'",
    },
    "Gradient Boosting": {
        "icon": "🚀",
        "desc": "Histogram gradient boosting with balanced class weights.",
        "params": "tuned learning_rate, max_iter, max_leaf_nodes, l2",
    },
    "XGBoost": {
        "icon": "⚡",
        "desc": "Regularised gradient boosting tuned for class imbalance.",
        "params": "tuned depth, learning rate, subsampling; scale_pos_weight",
    },
    "ANN": {
        "icon": "🧠",
        "desc": "Multi-layer perceptron with two hidden layers and early stopping.",
        "params": "hidden_layer_sizes=(64, 32), early_stopping=True",
    },
}

if not results.empty:
    metrics_map = results.set_index("model").to_dict("index")
else:
    metrics_map = {}

for name, info in models_info.items():
    row = metrics_map.get(name, {})
    star = " ⭐" if name == best else ""
    label = (
        f"{info['icon']} {name} — PR-AUC {shared.fmt(row.get('test_pr_auc'))} "
        f"· Recall {shared.fmt(row.get('test_recall'))}{star}"
    )
    with st.expander(label):
        st.write(f"**Description:** {info['desc']}")
        st.code(f"Parameters: {info['params']}", language="python")
        if row:
            cols = st.columns(4)
            cols[0].metric("ROC-AUC", shared.fmt(row.get("test_roc_auc")))
            pr_value = shared.fmt(row.get("test_pr_auc"))
            pr_ci_low = row.get("test_pr_auc_ci_low")
            pr_ci_high = row.get("test_pr_auc_ci_high")
            if pr_ci_low is not None and pr_ci_high is not None:
                pr_value = (
                    f"{pr_value} [{shared.fmt(pr_ci_low)}–{shared.fmt(pr_ci_high)}]"
                )
            cols[1].metric("PR-AUC (95% CI)", pr_value)
            cols[2].metric("Recall", shared.fmt(row.get("test_recall")))
            cols[3].metric("F1", shared.fmt(row.get("test_f1")))

if tuning is not None and not tuning.empty:
    st.markdown("---")
    st.subheader("Hyperparameter tuning")
    st.caption(
        "RandomizedSearchCV with 3-fold stratified inner CV on the training split, "
        "scoring by average precision (PR-AUC)."
    )
    display = tuning.copy()
    display["cv_pr_auc"] = display["cv_pr_auc"].round(4)
    st.dataframe(display, width="stretch")

st.markdown("---")
st.subheader("Global feature importance")
importance_path = shared.cfg.FIGURES_DIR / "feature_importance.png"
if importance_path.exists():
    st.image(str(importance_path), width="stretch")
    st.caption(
        "XGBoost gain importance aggregated from one-hot columns back to the "
        "original features."
    )
else:
    st.info("Run `python -m src.train` to generate the feature-importance chart.")

st.markdown("---")
st.subheader("Common pipeline")
st.code(
    """from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

preprocessor = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", model)])
pipeline.fit(X_train, y_train)  # preprocessing fitted on train only
    """,
    language="python",
)
