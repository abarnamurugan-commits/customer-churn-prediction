# Customer Churn Prediction in Telecom Industry

Predicting customer churn for a telecom company with a reproducible machine
learning pipeline and an interactive Streamlit dashboard.

🔗 **Live demo:** https://customer-churn-prediction-wugmeeus2jeveh4zqdnf45.streamlit.app/

## Problem statement

Customer churn — subscribers leaving a service provider — is a major challenge
in telecom, where retention is cheaper than acquisition. This project predicts
which customers are likely to churn so that retention teams can act early.

## Objectives

- Explore the drivers of churn.
- Train and compare 8 classifiers with identical, leakage-free preprocessing.
- Select a model on a threshold-independent metric (PR-AUC) and tune its
  decision threshold.
- Deploy the saved pipeline for real-time scoring in Streamlit.

## Dataset

- **Source:** IBM Telco Customer Churn (Kaggle mirror)
- **Rows:** 7,043 customers
- **Columns:** 21 (20 model features + `Churn` target)
- **Target:** `Churn` — 26.5% positive class
- **Cleaning:** 11 blank `TotalCharges` values belong to customers with
  `tenure = 0`; they are set to `0` rather than dropped, so no customer segment
  is removed. All imputers/scalers are fitted inside the model pipeline on the
  training split only.

## Tech stack

- **Language:** Python 3.11
- **ML:** scikit-learn, XGBoost, pandas, NumPy
- **Visualisation:** Matplotlib, Seaborn, Plotly
- **Dashboard:** Streamlit (multipage)
- **Explainability:** TreeSHAP via XGBoost `pred_contribs`
- **Deployment:** Streamlit Community Cloud
- **Version control:** Git & GitHub

## Methodology

1. **Data cleaning:** type coercion, domain-aware `TotalCharges` handling,
   deterministic feature engineering (`NumServices`).
2. **EDA:** churn distribution, tenure/charges box plots, contract analysis,
   correlation heatmap.
3. **Preprocessing:** `ColumnTransformer` — median imputation + `StandardScaler`
   for numeric features, `OneHotEncoder(handle_unknown="ignore")` for nominal
   features. Fitted on training data only (no leakage).
4. **Validation:** stratified 80/20 train–test split and 5-fold stratified
   cross-validation on the training set.
5. **Models:** Logistic Regression, SVM, Decision Tree, Random Forest, KNN,
   Gradient Boosting, XGBoost, ANN (MLP). Imbalance handled with class weights /
   `scale_pos_weight` where supported.
6. **Tuning:** `RandomizedSearchCV` (3-fold inner CV, PR-AUC scoring) for the four
   strongest candidates — Logistic Regression, Random Forest, Gradient Boosting
   and XGBoost. Search runs on the training split only.
7. **Selection:** highest out-of-fold **PR-AUC** (average precision).
8. **Threshold:** tuned on out-of-fold probabilities to maximise F1; the test set
   is only used for the final report and the cost simulation.
9. **Diagnostics:** calibration curve (Brier score), cost-vs-threshold curve,
   global feature importance and per-customer TreeSHAP contributions.
10. **Deployment:** the fitted pipeline is serialised to `models/best_model.joblib`
    and used by the Streamlit app.

## Results (held-out test set)

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **XGBoost** ⭐ | **0.662** | 0.844 | 0.535 | **0.749** | 0.624 |
| Gradient Boosting | 0.658 | 0.843 | 0.563 | 0.709 | 0.627 |
| Random Forest | 0.653 | 0.844 | 0.563 | 0.701 | 0.625 |
| ANN | 0.642 | 0.842 | 0.527 | 0.757 | 0.621 |
| Logistic Regression | 0.634 | 0.842 | 0.524 | 0.746 | 0.616 |
| Decision Tree | 0.618 | 0.833 | 0.556 | 0.717 | 0.626 |
| SVM | 0.593 | 0.824 | 0.560 | 0.701 | 0.622 |
| KNN | 0.573 | 0.790 | 0.513 | 0.650 | 0.573 |

The tuned threshold moves recall from roughly 49% in the original
accuracy-only experiment to **75%**, which matters more than raw accuracy for a
retention use case. Full metrics, plots and thresholds are in `reports/`.

## Retention economics

`reports/metrics.json` also contains a cost simulation using an illustrative
**$500 cost per missed churner** and **$50 per retention offer**:

| Strategy | Expected cost |
|---|---|
| No model (miss every churner) | $187,000 |
| Flag every customer | $51,750 |
| Selected model at cost-optimal threshold (0.17) | **$35,900** |

The cost-optimal threshold is lower than the F1-optimal one because false
negatives are ten times more expensive than false positives. The Results page
lets you change both costs interactively.

## Project structure

```
customer-churn-prediction/
├── data/
│   └── Churn Prediction Dataset.csv
├── src/
│   ├── config.py          # paths and constants
│   ├── data.py            # loading, cleaning, feature engineering
│   ├── features.py        # leakage-free preprocessing pipeline
│   ├── evaluate.py        # metrics, cost, calibration and report figures
│   ├── tuning.py          # RandomizedSearchCV for the strongest candidates
│   ├── train.py           # CV, selection, persistence (python -m src.train)
│   ├── predict.py         # inference helpers used by the app
│   └── explain.py         # per-customer TreeSHAP contributions
├── models/
│   ├── best_model.joblib  # fitted preprocessing + classifier
│   └── metadata.json      # threshold, features, metrics, versions
├── reports/
│   ├── model_comparison.csv
│   ├── metrics.json
│   ├── tuning_results.csv
│   ├── test_predictions.csv
│   ├── cost_analysis.csv
│   └── figures/           # ROC, PR, calibration, cost, importance, comparison
├── notebooks/
│   └── churn_analysis.ipynb   # exploratory notebook
├── tests/                 # pipeline, artifact and dashboard smoke tests
├── app.py                 # Streamlit entrypoint (st.navigation)
├── app_shared.py          # cached data/metric loaders and UI helpers
├── app_pages/             # Home, Predict, EDA, Models, Results, Insights
├── requirements.txt
└── requirements-dev.txt
```

## How to run locally

```bash
git clone https://github.com/abarnamurugancommits/customer-churn-prediction.git
cd customer-churn-prediction
python -m pip install -r requirements.txt

# regenerate models/ and reports/ (takes a few minutes with tuning)
python -m src.train

# launch the dashboard
streamlit run app.py
```

Run the tests with:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Dashboard features

- **Home** — project overview, dataset facts, headline metrics
- **Predict** — score an individual customer; probability, risk band, tuned
  threshold and a TreeSHAP "why this score?" chart
- **EDA** — interactive Plotly churn patterns and correlation heatmap
- **Models** — architectures, tuning results and per-model metrics
- **Results** — comparison table, ROC/PR curves, confusion matrix and an
  interactive threshold / cost simulator
- **Insights** — data-derived findings and business recommendations

## Limitations and future work

- Randomized search covers four models with fixed search budgets; a follow-up
  could use Optuna with nested CV for stronger guarantees.
- The model is trained on a public IBM Telco dataset; production use requires
  retraining on the operator's own data and periodic monitoring for drift.
- Calibration is measured but not applied; isotonic/Platt scaling may improve
  probability reliability.
- Planned: GitHub Actions CI, Docker image, model card and batch-scoring CLI.

## Authors

- Abarna M
- Hemalatha R

B.Tech, Artificial Intelligence and Data Science

## License

This project is for academic purposes.
