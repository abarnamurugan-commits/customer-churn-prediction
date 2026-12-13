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
- Select a model on a threshold-independent metric (PR-AUC) and report bootstrap
  confidence intervals around the test metrics.
- Calibrate the deployed probabilities so a "30% churn" score means roughly 30%,
  not an over-weighted rank.
- Choose the operating threshold from expected retention economics, while keeping
  the F1-optimal threshold for model comparison.
- Deploy the saved pipeline for real-time scoring in Streamlit.

## Dataset

- **Source:** IBM Telco Customer Churn (Kaggle mirror)
- **Rows:** 7,043 customers
- **Columns:** 21 raw (19 predictors + customer ID + `Churn` target);
  20 model features after adding `NumServices`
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
7. **Selection:** highest out-of-fold **PR-AUC** (average precision), reported
   with 95% percentile bootstrap confidence intervals on the test set.
8. **Calibration:** a Platt (sigmoid) calibrator is fitted on out-of-fold
   training predictions. Class weighting inflates raw scores; calibration
   corrects the probability scale without changing the ranking. The test set is
   not used to fit the calibrator.
9. **Thresholds:** two operating points are chosen on out-of-fold calibrated
   probabilities — one maximising F1 (used for like-for-like model comparison)
   and one minimising expected cost (used for deployment). The test set is only
   used for the final report and the cost simulation.
10. **Diagnostics:** calibration curve (Brier score), cost-vs-threshold curve
    with both operating points, global feature importance and per-customer
    TreeSHAP contributions.
11. **Deployment:** the fitted pipeline is serialised to
    `models/best_model.joblib`, the calibrator to `models/calibrator.joblib`, and
    both are used by the Streamlit app.

## Results (held-out test set)

| Model | PR-AUC (95% CI) | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **XGBoost** ⭐ | **0.662** [0.608–0.711] | 0.844 | 0.535 | **0.749** | 0.624 |
| Gradient Boosting | 0.658 [0.604–0.708] | 0.842 | 0.563 | 0.709 | 0.627 |
| Random Forest | 0.653 [0.602–0.704] | 0.844 | 0.563 | 0.700 | 0.625 |
| ANN | 0.642 [0.590–0.694] | 0.842 | 0.527 | 0.757 | 0.621 |
| Logistic Regression | 0.634 [0.580–0.684] | 0.842 | 0.524 | 0.746 | 0.616 |
| Decision Tree | 0.618 [0.566–0.665] | 0.833 | 0.556 | 0.717 | 0.626 |
| SVM | 0.592 [0.538–0.651] | 0.824 | 0.560 | 0.700 | 0.622 |
| KNN | 0.572 [0.517–0.620] | 0.790 | 0.513 | 0.650 | 0.573 |

Threshold-dependent columns use each model's F1-optimal out-of-fold threshold
so the models are compared fairly. **The top models' PR-AUC intervals overlap
heavily**, so the ranking should be read as a shortlist: XGBoost is a reasonable
choice, not a statistically decisive winner. A paired bootstrap against
Gradient Boosting gives a PR-AUC difference of **+0.004** (95% CI −0.005 to
+0.013, two-sided p = 0.46). Calibration cuts the deployed model's test Brier
score from 0.163 (raw) to **0.136**, so the app's displayed probabilities are
honest out-of-sample estimates. Full metrics and plots are in `reports/`.

## Retention economics

`reports/metrics.json` also contains a cost simulation using an illustrative
**\$500 cost per missed churner** and **\$50 per retention offer**:

| Strategy | Expected cost (test set) |
|---|---|
| No model (miss every churner) | $187,000 |
| Flag every customer | $51,750 |
| F1-optimal threshold (0.323) | $58,750 |
| **Deployed cost-optimal threshold (0.070)** | **$36,800** |
| Oracle minimum on this test set (0.10) | $36,000 |

The deployed threshold is chosen on **out-of-fold** predictions, not the test
set. With a 10:1 false-negative/false-positive cost ratio, the optimal
probability cutoff is near 9% (theoretical value
`$50 / ($500 + $50) = 0.091`); the fitted value of 0.070 is close and yields
\$36,800 on the test set, within \$800 of the oracle. The Results page lets you
change both costs interactively.

Because the deployed threshold is low, the app separates **action** from
**priority**: every customer above 7.0% receives an offer, while the F1-optimal
32.3% cutoff defines the high-priority tier.

## Project structure

```
customer-churn-prediction/
├── data/
│   └── Churn Prediction Dataset.csv
├── src/
│   ├── config.py          # paths and constants
│   ├── data.py            # loading, cleaning, feature engineering
│   ├── features.py        # leakage-free preprocessing pipeline
│   ├── calibration.py     # Platt/isotonic probability calibration
│   ├── evaluate.py        # metrics, cost, bootstrap CIs and report figures
│   ├── tuning.py          # RandomizedSearchCV for the strongest candidates
│   ├── train.py           # CV, selection, calibration, persistence
│   ├── predict.py         # inference helpers used by the app
│   └── explain.py         # per-customer TreeSHAP contributions
├── models/
│   ├── best_model.joblib  # fitted preprocessing + classifier
│   ├── calibrator.joblib  # post-hoc probability calibrator
│   └── metadata.json      # thresholds, features, metrics, CIs, versions
├── reports/
│   ├── model_comparison.csv
│   ├── metrics.json
│   ├── tuning_results.csv
│   ├── test_predictions.csv
│   ├── cost_analysis.csv
│   └── figures/           # ROC, PR, calibration, cost, importance, comparison
├── notebooks/
│   └── churn_analysis.ipynb   # exploratory notebook
├── tests/                 # pipeline, calibration, artifact and dashboard tests
├── app.py                 # Streamlit entrypoint (st.navigation)
├── app_shared.py          # cached data/metric loaders and UI helpers
├── app_pages/             # Home, Predict, EDA, Models, Insights, Results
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
- **Predict** — score an individual customer; calibrated probability, risk tier,
  cost-optimal offer threshold, F1 priority cutoff and a TreeSHAP "why this
  score?" chart
- **EDA** — interactive Plotly churn patterns and correlation heatmap
- **Models** — architectures, tuning results and per-model metrics with PR-AUC
  confidence intervals
- **Results** — comparison table with CIs, ROC/PR curves, confusion matrix,
  calibration diagnostics and an interactive threshold / cost simulator
- **Insights** — data-derived findings and business recommendations

## Limitations and future work

- **Single holdout split.** Test metrics carry sampling uncertainty: XGBoost's
  PR-AUC is 0.662 with a 95% CI of 0.608–0.711, and Gradient Boosting and Random
  Forest overlap it. Repeated/nested CV or a paired bootstrap test would give
  stronger model-selection guarantees.
- **No temporal validation.** The data is split randomly, which assumes the
  churn process is stationary. A time-based split and drift monitoring are
  needed before production use.
- **No fairness audit.** Churn scores may differ by gender or age group; this is
  not yet measured.
- Randomized search covers four models with fixed search budgets; a follow-up
  could use Optuna with nested CV.
- The model is trained on a public IBM Telco dataset; production use requires
  retraining on the operator's own data.
- Calibration is fitted on out-of-fold scores from one training split; probability
  drift should be monitored alongside ranking metrics.
- Planned: GitHub Actions CI, Docker image, model card, batch-scoring CLI and a
  fairness report.

## Authors

- Abarna M
- Hemalatha R

B.Tech, Artificial Intelligence and Data Science

## License

This project is for academic purposes.
