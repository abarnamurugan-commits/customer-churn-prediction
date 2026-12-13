"""Customer Churn Prediction — Streamlit dashboard.

Data, metrics and the trained model are produced by the reproducible pipeline:

    python -m src.train

The app only reads the resulting artifacts (reports/, models/), never trains.
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src import config as cfg
from src.data import load_dataset, model_features
from src.predict import (
    MissingArtifactError,
    load_metadata,
    load_model,
    predict_customer,
)

# ─── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

GREEN = "#2e7d32"
RED = "#c62828"
BLUE = "#2c7bb6"


# ─── Helpers ───────────────────────────────────────────────────────────────────
def fmt(value, digits: int = 3, suffix: str = "") -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{value:.{digits}f}{suffix}"


def render_figure(fig) -> None:
    st.pyplot(fig)
    plt.close(fig)


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    return load_dataset()


@st.cache_data(show_spinner=False)
def load_results() -> pd.DataFrame:
    if cfg.COMPARISON_PATH.exists():
        return pd.read_csv(cfg.COMPARISON_PATH)

    legacy = cfg.PROJECT_ROOT / "notebooks" / "outputs" / "model_comparison.csv"
    if legacy.exists():
        old = pd.read_csv(legacy)
        old.columns = [column.strip() for column in old.columns]
        return pd.DataFrame(
            {
                "model": old["Model"],
                "test_accuracy": old["Accuracy"] / 100,
                "test_precision": old["Precision"] / 100,
                "test_recall": old["Recall"] / 100,
                "test_f1": old["F1 Score"] / 100,
                "test_roc_auc": np.nan,
                "test_pr_auc": np.nan,
                "threshold": 0.5,
            }
        )

    return pd.DataFrame(
        columns=[
            "model",
            "test_accuracy",
            "test_precision",
            "test_recall",
            "test_f1",
            "test_roc_auc",
            "test_pr_auc",
            "threshold",
        ]
    )


@st.cache_data(show_spinner=False)
def load_metrics() -> dict | None:
    if cfg.METRICS_PATH.exists():
        return json.loads(cfg.METRICS_PATH.read_text(encoding="utf-8"))
    return None


@st.cache_resource(show_spinner=False)
def model_available() -> tuple[bool, str]:
    try:
        load_model()
        load_metadata()
        return True, ""
    except MissingArtifactError as exc:
        return False, str(exc)
    except Exception as exc:  # corrupted artifact or version mismatch
        return False, f"Could not load the saved model: {exc}"


def best_model_name(results: pd.DataFrame) -> str | None:
    if results.empty:
        return None
    if "test_pr_auc" in results and results["test_pr_auc"].notna().any():
        return str(results.sort_values("test_pr_auc", ascending=False).iloc[0]["model"])
    return str(results.sort_values("test_accuracy", ascending=False).iloc[0]["model"])


# ─── Load artifacts ────────────────────────────────────────────────────────────
try:
    df = load_data()
except FileNotFoundError:
    st.error("Dataset not found at `data/Churn Prediction Dataset.csv`.")
    st.stop()

results_df = load_results()
metrics = load_metrics()
best_model = (metrics or {}).get("model_name") or best_model_name(results_df)
best_test = (metrics or {}).get("test", {})
model_ready, model_error = model_available()

# ─── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("📡 Churn Predictor")
st.sidebar.markdown("**Telecom Industry · Mini Project**")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate to",
    ["🏠 Home", "🎯 Predict", "📊 EDA", "🤖 Models", "📈 Results", "💡 Insights"],
)

st.sidebar.markdown("---")
if best_model:
    st.sidebar.markdown("**Active model**")
    st.sidebar.markdown(f"🤖 {best_model}")
    if best_test:
        st.sidebar.caption(
            f"F1 {best_test.get('f1', float('nan')):.3f} · "
            f"Recall {best_test.get('recall', float('nan')):.3f} · "
            f"PR-AUC {best_test.get('pr_auc', float('nan')):.3f}"
        )
st.sidebar.markdown("---")
st.sidebar.markdown("**Team Members**")
st.sidebar.markdown("👩‍💻 Abarna M")
st.sidebar.markdown("👩‍💻 Hemalatha R")
st.sidebar.markdown("---")
st.sidebar.caption("Customer Churn Prediction · 2026")

# ══════════════════════════════════════════════════════════════════════════════
# HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.title("📡 Customer Churn Prediction in Telecom Industry")
    st.markdown("### A Machine Learning Mini Project")
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Customers", f"{len(df):,}")
    col2.metric("Churn rate", f"{df['Churn'].mean() * 100:.1f}%")
    col3.metric("Model features", len(model_features(df)))
    if best_test:
        col4.metric(
            f"Best model · {best_model}",
            f"F1 {best_test.get('f1', float('nan')):.3f}",
            f"recall {best_test.get('recall', float('nan')):.3f}",
        )
    else:
        col4.metric("Best model", best_model or "not trained")

    st.markdown("---")
    st.markdown("## 🎯 Project Objective")
    st.write(
        """
        Customer churn — when subscribers leave a service provider — is a critical
        challenge in telecom. This project builds a reproducible pipeline that compares
        **8 machine learning models**, selects one on out-of-fold PR-AUC, tunes its
        decision threshold, and deploys the saved pipeline for **real-time scoring**.
        """
    )

    st.markdown("## 📁 Dataset Overview")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            """
            - **Source:** IBM Telco Customer Churn (Kaggle mirror)
            - **Rows:** 7,043 customers
            - **Columns:** 21 (20 model features + target)
            - **Target:** `Churn` (Yes / No → 1 / 0)
            """
        )
    with col_b:
        st.markdown(
            """
            - **Demographics:** Gender, SeniorCitizen, Partner, Dependents
            - **Services:** PhoneService, InternetService, StreamingTV…
            - **Account:** Tenure, Contract, PaymentMethod, MonthlyCharges
            """
        )

    st.info(
        "🧪 Cleaning rule: the 11 blank `TotalCharges` values belong to customers "
        "with `tenure = 0`, so they are set to **0** instead of being dropped. "
        "All imputers and scalers are fitted inside the model pipeline on training data only."
    )

    st.markdown("## 👥 Team")
    t1, t2 = st.columns(2)
    t1.info("👩‍💻 **Abarna M** — ML models, dashboard, EDA")
    t2.info("👩‍💻 **Hemalatha R** — Data preprocessing, presentation")

    st.markdown("## 🔍 Dataset Preview")
    st.dataframe(df.head(10), width="stretch")

# ══════════════════════════════════════════════════════════════════════════════
# PREDICT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Predict":
    st.title("🎯 Score a Customer")
    st.caption(
        "The form below feeds the persisted scikit-learn pipeline. "
        "The probability is compared with the tuned decision threshold."
    )

    if not model_ready:
        st.warning(f"Prediction is unavailable. {model_error}")
        st.code("python -m src.train", language="bash")
        st.stop()

    metadata = load_metadata()
    threshold = float(metadata["threshold"])

    with st.form("customer_form"):
        st.markdown("#### Customer profile")
        row1 = st.columns(3)
        gender = row1[0].selectbox("Gender", ["Female", "Male"])
        senior = row1[1].selectbox("Senior citizen", ["No", "Yes"])
        partner = row1[2].selectbox("Partner", ["No", "Yes"])

        row2 = st.columns(3)
        dependents = row2[0].selectbox("Dependents", ["No", "Yes"])
        tenure = row2[1].slider("Tenure (months)", 0, 72, 12)
        contract = row2[2].selectbox(
            "Contract", ["Month-to-month", "One year", "Two year"]
        )

        row3 = st.columns(3)
        internet = row3[0].selectbox(
            "Internet service", ["DSL", "Fiber optic", "No"]
        )
        payment = row3[1].selectbox(
            "Payment method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        paperless = row3[2].selectbox("Paperless billing", ["Yes", "No"])

        st.markdown("#### Services")
        service_cols = st.columns(4)
        phone = service_cols[0].selectbox("Phone service", ["Yes", "No"])
        multiple = service_cols[1].selectbox(
            "Multiple lines", ["No", "Yes", "No phone service"]
        )
        online_security = service_cols[2].selectbox(
            "Online security", ["No", "Yes", "No internet service"]
        )
        online_backup = service_cols[3].selectbox(
            "Online backup", ["No", "Yes", "No internet service"]
        )

        service_cols_2 = st.columns(4)
        device = service_cols_2[0].selectbox(
            "Device protection", ["No", "Yes", "No internet service"]
        )
        support = service_cols_2[1].selectbox(
            "Tech support", ["No", "Yes", "No internet service"]
        )
        tv = service_cols_2[2].selectbox(
            "Streaming TV", ["No", "Yes", "No internet service"]
        )
        movies = service_cols_2[3].selectbox(
            "Streaming movies", ["No", "Yes", "No internet service"]
        )

        st.markdown("#### Billing")
        billing_cols = st.columns(2)
        monthly = billing_cols[0].number_input(
            "Monthly charges (USD)", min_value=0.0, max_value=200.0, value=70.0, step=0.5
        )
        total = billing_cols[1].number_input(
            "Total charges (USD)", min_value=0.0, max_value=10000.0, value=840.0, step=10.0
        )
        st.caption(
            "For brand-new customers (`tenure = 0`) total charges are treated as 0, "
            "matching the training rule."
        )

        submitted = st.form_submit_button("Predict churn risk", type="primary")

    if submitted:
        payload = {
            "gender": gender,
            "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
        }
        try:
            outcome = predict_customer(payload, metadata)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
        else:
            st.markdown("---")
            st.subheader("Result")
            left, middle, right = st.columns(3)
            left.metric("Churn probability", f"{outcome['percent']:.1f}%")
            middle.metric("Risk band", outcome["risk_band"])
            right.metric("Decision threshold", f"{outcome['threshold']:.3f}")

            st.progress(min(max(outcome["probability"], 0.0), 1.0))
            if outcome["risk_band"] == "High":
                st.error(
                    f"⚠️ **High risk** — the model scores this customer above the "
                    f"{outcome['threshold']:.1%} threshold. Trigger a retention offer."
                )
            elif outcome["risk_band"] == "Medium":
                st.warning(
                    "🟡 **Medium risk** — monitor this customer and consider a "
                    "proactive check-in."
                )
            else:
                st.success("✅ **Low risk** — no immediate retention action needed.")

            st.caption(
                f"Scored with **{outcome['model_name']}**. "
                "Risk bands: high ≥ threshold, medium ≥ 60% of threshold, low otherwise."
            )

    with st.expander("How the threshold was chosen"):
        st.write(
            f"The threshold **{threshold:.3f}** maximises F1 on out-of-fold "
            "predictions from 5-fold stratified cross-validation on the training set. "
            "The held-out test set was not used for threshold selection."
        )

# ══════════════════════════════════════════════════════════════════════════════
# EDA
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 EDA":
    st.title("📊 Exploratory Data Analysis")
    st.caption(f"{len(df):,} customers · churn rate {df['Churn'].mean():.2%}")
    st.markdown("---")

    st.subheader("1. Churn distribution")
    fig1, ax1 = plt.subplots(1, 2, figsize=(11, 4))
    churn_counts = df["Churn"].map({0: "No churn", 1: "Churn"}).value_counts()
    ax1[0].pie(
        churn_counts,
        labels=churn_counts.index,
        autopct="%1.1f%%",
        colors=[GREEN, RED],
        startangle=90,
    )
    ax1[0].set_title("Churn proportion")
    sns.countplot(
        x="Churn",
        data=df,
        hue="Churn",
        palette=[GREEN, RED],
        legend=False,
        ax=ax1[1],
    )
    ax1[1].set_xticks([0, 1], ["No churn", "Churn"])
    ax1[1].set_title("Churn count")
    fig1.tight_layout()
    render_figure(fig1)
    st.info(f"📌 {df['Churn'].mean():.1%} of customers churned — the target is imbalanced.")

    st.markdown("---")
    st.subheader("2. Tenure & monthly charges by churn")
    fig2, ax2 = plt.subplots(1, 2, figsize=(12, 4))
    sns.boxplot(
        x="Churn", y="tenure", data=df, hue="Churn",
        palette=[GREEN, RED], legend=False, ax=ax2[0],
    )
    ax2[0].set_xticks([0, 1], ["No churn", "Churn"])
    ax2[0].set_title("Tenure by churn")
    sns.boxplot(
        x="Churn", y="MonthlyCharges", data=df, hue="Churn",
        palette=[GREEN, RED], legend=False, ax=ax2[1],
    )
    ax2[1].set_xticks([0, 1], ["No churn", "Churn"])
    ax2[1].set_title("Monthly charges by churn")
    fig2.tight_layout()
    render_figure(fig2)
    st.info("📌 Churned customers tend to have shorter tenure and higher monthly charges.")

    st.markdown("---")
    st.subheader("3. Contract type vs churn")
    fig3, ax3 = plt.subplots(figsize=(9, 4))
    sns.countplot(x="Contract", hue="Churn", data=df, palette=[GREEN, RED], ax=ax3)
    ax3.set_title("Contract type vs churn")
    ax3.legend(title="Churn", labels=["No churn", "Churn"])
    fig3.tight_layout()
    render_figure(fig3)
    st.info("📌 Month-to-month customers churn far more than long-term contracts.")

    st.markdown("---")
    st.subheader("4. Correlation heatmap")
    fig4, ax4 = plt.subplots(figsize=(9, 6))
    numeric_df = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax4)
    ax4.set_title("Correlation heatmap (target included)")
    fig4.tight_layout()
    render_figure(fig4)
    st.info(
        "📌 Tenure and TotalCharges are strongly correlated. Churn correlates "
        "negatively with tenure and positively with monthly charges."
    )

# ══════════════════════════════════════════════════════════════════════════════
# MODELS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Models":
    st.title("🤖 Machine Learning Models")
    st.markdown("---")
    st.write(
        "8 classifiers are evaluated with the same preprocessing pipeline, "
        "5-fold stratified CV and a single held-out test set."
    )

    models_info = {
        "Logistic Regression": {
            "icon": "📐",
            "desc": "Linear baseline estimating churn probability with a sigmoid.",
            "params": "max_iter=1000, class_weight='balanced'",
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
            "desc": "Bagged ensemble of 300 trees; reduces variance versus one tree.",
            "params": "n_estimators=300, class_weight='balanced_subsample'",
        },
        "KNN": {
            "icon": "🔵",
            "desc": "Distance-weighted nearest neighbours on the scaled feature space.",
            "params": "n_neighbors=9, weights='distance'",
        },
        "Gradient Boosting": {
            "icon": "🚀",
            "desc": "Histogram gradient boosting with balanced class weights.",
            "params": "max_iter=300, learning_rate=0.05, class_weight='balanced'",
        },
        "XGBoost": {
            "icon": "⚡",
            "desc": "Regularised gradient boosting tuned for class imbalance.",
            "params": "n_estimators=300, learning_rate=0.05, scale_pos_weight",
        },
        "ANN": {
            "icon": "🧠",
            "desc": "Multi-layer perceptron with two hidden layers and early stopping.",
            "params": "hidden_layer_sizes=(64, 32), early_stopping=True",
        },
    }

    metrics_map = results_df.set_index("model").to_dict("index") if not results_df.empty else {}
    for name, info in models_info.items():
        row = metrics_map.get(name, {})
        pr_auc = row.get("test_pr_auc")
        f1 = row.get("test_f1")
        star = " ⭐" if name == best_model else ""
        label = f"{info['icon']} {name} — PR-AUC {fmt(pr_auc)} · F1 {fmt(f1)}{star}"
        with st.expander(label):
            st.write(f"**Description:** {info['desc']}")
            st.code(f"Parameters: {info['params']}", language="python")
            if row:
                cols = st.columns(4)
                cols[0].metric("ROC-AUC", fmt(row.get("test_roc_auc")))
                cols[1].metric("PR-AUC", fmt(row.get("test_pr_auc")))
                cols[2].metric("Recall", fmt(row.get("test_recall")))
                cols[3].metric("F1", fmt(row.get("test_f1")))

    st.markdown("---")
    st.markdown("### ⚙️ Common pipeline")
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

# ══════════════════════════════════════════════════════════════════════════════
# RESULTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Results":
    st.title("📈 Results & Evaluation")
    st.markdown("---")

    if results_df.empty:
        st.warning("No results found. Run `python -m src.train` first.")
        st.code("python -m src.train", language="bash")
        st.stop()

    st.subheader("Model comparison — held-out test set")
    display_df = results_df.copy()
    display_df = display_df.sort_values("test_pr_auc", ascending=False)
    display_df = display_df[
        [
            "model",
            "test_pr_auc",
            "test_roc_auc",
            "test_precision",
            "test_recall",
            "test_f1",
            "test_accuracy",
            "threshold",
        ]
    ].rename(
        columns={
            "model": "Model",
            "test_pr_auc": "PR-AUC",
            "test_roc_auc": "ROC-AUC",
            "test_precision": "Precision",
            "test_recall": "Recall",
            "test_f1": "F1",
            "test_accuracy": "Accuracy",
            "threshold": "Threshold",
        }
    )
    display_df.index = range(1, len(display_df) + 1)
    st.dataframe(
        display_df.round(3),
        width="stretch",
    )
    st.caption(
        "Models are ranked by PR-AUC (average precision), the selection metric. "
        "Thresholds maximise F1 on out-of-fold predictions."
    )

    st.markdown("---")
    st.subheader("PR-AUC comparison")
    fig, ax = plt.subplots(figsize=(9, 5))
    ordered = results_df.sort_values("test_pr_auc", ascending=True)
    colors = [RED if model == best_model else BLUE for model in ordered["model"]]
    bars = ax.barh(ordered["model"], ordered["test_pr_auc"], color=colors)
    for bar, value in zip(bars, ordered["test_pr_auc"]):
        ax.text(
            value + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            fontsize=9,
        )
    ax.set_xlabel("PR-AUC (average precision)")
    ax.set_title("Model comparison — PR-AUC")
    ax.set_xlim(0, max(0.8, float(ordered["test_pr_auc"].max()) + 0.1))
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    render_figure(fig)

    st.markdown("---")
    roc_path = cfg.FIGURES_DIR / "roc_curve_all_models.png"
    pr_path = cfg.FIGURES_DIR / "pr_curve_all_models.png"
    confusion_path = cfg.FIGURES_DIR / "confusion_matrix_best_model.png"

    tab1, tab2, tab3 = st.tabs(["ROC curves", "Precision–recall", "Best model"])
    with tab1:
        if roc_path.exists():
            st.image(str(roc_path), caption="ROC curves — all models", width="stretch")
        else:
            st.info("Run `python -m src.train` to generate the ROC curve.")
    with tab2:
        if pr_path.exists():
            st.image(str(pr_path), caption="Precision–recall curves — all models", width="stretch")
        else:
            st.info("Run `python -m src.train` to generate the PR curve.")
    with tab3:
        if confusion_path.exists():
            st.image(
                str(confusion_path),
                caption=f"{best_model} — confusion matrix at the tuned threshold",
                width="stretch",
            )
        else:
            st.info("Run `python -m src.train` to generate the confusion matrix.")
        if best_test:
            st.markdown(
                f"- **Threshold:** {best_test.get('threshold', float('nan')):.3f}\n"
                f"- **True positives:** {best_test.get('tp', '—')}\n"
                f"- **False negatives:** {best_test.get('fn', '—')}\n"
                f"- **False positives:** {best_test.get('fp', '—')}\n"
                f"- **True negatives:** {best_test.get('tn', '—')}"
            )

# ══════════════════════════════════════════════════════════════════════════════
# INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "💡 Insights":
    st.title("💡 Key Insights & Recommendations")
    st.markdown("---")

    churn_rate = df["Churn"].mean()
    contract_rates = df.groupby("Contract")["Churn"].mean().sort_values(ascending=False)
    internet_rates = df.groupby("InternetService")["Churn"].mean()
    tenure_churn = df.loc[df["Churn"] == 1, "tenure"].median()
    tenure_stay = df.loc[df["Churn"] == 0, "tenure"].median()

    if best_test:
        st.success(
            f"✅ **Best model:** {best_model} — PR-AUC "
            f"{fmt(best_test.get('pr_auc'))}, recall {fmt(best_test.get('recall'))}, "
            f"F1 {fmt(best_test.get('f1'))} at threshold {fmt(best_test.get('threshold'))}."
        )

    st.markdown("## 🔑 Key findings")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f"""
            **📊 Data insights (computed from the data):**
            - Churn rate: **{churn_rate:.1%}** ({int(df["Churn"].sum()):,} customers)
            - Month-to-month churn: **{contract_rates.get("Month-to-month", float("nan")):.1%}**
            - One-year churn: **{contract_rates.get("One year", float("nan")):.1%}**
            - Two-year churn: **{contract_rates.get("Two year", float("nan")):.1%}**
            - Median tenure: churners **{tenure_churn:.0f}** vs retained **{tenure_stay:.0f}** months
            """
        )
    with col2:
        st.markdown(
            f"""
            **🤖 Model insights:**
            - Selection metric: out-of-fold **PR-AUC**, robust to class imbalance
            - Class weights / `scale_pos_weight` used for imbalanced learners
            - Threshold tuned on out-of-fold predictions, not on the test set
            - Fiber-optic churn: **{internet_rates.get("Fiber optic", float("nan")):.1%}**
            - DSL churn: **{internet_rates.get("DSL", float("nan")):.1%}**
            """
        )

    st.markdown("---")
    st.markdown("## 💼 Business recommendations")
    recs = [
        (
            "🎯",
            "Target month-to-month customers",
            f"Month-to-month churn is {contract_rates.get('Month-to-month', 0):.1%}. "
            "Offer incentives to move to annual or two-year contracts.",
        ),
        (
            "💰",
            "Review pricing for high-charge customers",
            "Monthly charges correlate with churn — consider loyalty discounts "
            "for high-value customers.",
        ),
        (
            "🕐",
            "Engage new customers early",
            f"The median churner leaves after {tenure_churn:.0f} months. Proactive "
            "onboarding in the first year is critical.",
        ),
        (
            "🌐",
            "Improve fiber-optic experience",
            f"Fiber-optic churn is {internet_rates.get('Fiber optic', 0):.1%}. "
            "Investigate service quality and support response times.",
        ),
        (
            "🤖",
            "Operate the model monthly",
            "Score the active base with the saved pipeline, prioritise the high-risk "
            "band, and track retention uplift against a control group.",
        ),
    ]
    for icon, title, description in recs:
        with st.expander(f"{icon} {title}"):
            st.write(description)

    st.markdown("---")
    st.markdown("## 🏆 Model performance summary")
    if not results_df.empty:
        summary = results_df.sort_values("test_pr_auc", ascending=False).head(5)
        summary = summary[["model", "test_pr_auc", "test_recall", "test_f1", "threshold"]]
        summary.columns = ["Model", "PR-AUC", "Recall", "F1", "Threshold"]
        summary.index = ["🥇", "🥈", "🥉", "4", "5"][: len(summary)]
        st.dataframe(summary.round(3), width="stretch")

    st.info(
        "📌 Ensemble models win on ranking quality, but the business decision is "
        "driven by the chosen threshold: at the tuned threshold the best model "
        "catches roughly three in four churners on the held-out test set."
    )
