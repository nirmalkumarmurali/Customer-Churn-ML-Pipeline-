# Customer Churn Prediction — ML Pipeline

A supervised machine learning pipeline that predicts customer churn for an e-commerce business, with an interactive analytics dashboard for business stakeholders.

---

## Overview

Customer churn is one of the highest-impact problems in e-commerce. This project builds an end-to-end ML pipeline — from raw customer data to a production-ready Random Forest classifier — and packages the results in an interactive HTML dashboard. The goal is to identify at-risk customers before they churn so retention efforts can be targeted effectively.

**Key results:**
- **96.67% accuracy** and **0.8883 F1 score** on held-out test data
- **0.9884 ROC-AUC** — strong discrimination between churners and loyal customers
- **15.5% baseline churn rate** in the dataset, handled with class balancing
- Top churn driver identified: `engagement_score`

---

## Dataset

| Property | Value |
|---|---|
| Customers | 6,000 |
| Features | 14 |
| Target | `churned` (Yes / No) |
| Churn rate | 15.5% (929 / 6,000) |
| Train / Test split | 80 / 20 (stratified) |

### Features

| Feature | Description |
|---|---|
| `account_age_months` | How long the customer has been active |
| `avg_order_value` | Average spend per order |
| `total_orders` | Total number of orders placed |
| `days_since_last_purchase` | Recency of last purchase |
| `discount_usage_rate` | Proportion of orders using a discount |
| `return_rate` | Proportion of orders returned |
| `customer_support_tickets` | Number of support interactions |
| `loyalty_member` | Whether the customer is in the loyalty programme |
| `browsing_frequency_per_week` | Average weekly browsing sessions |
| `cart_abandonment_rate` | Proportion of carts not converted |
| `product_review_score_avg` | Average review score left |
| `engagement_score` | Composite engagement metric |
| `satisfaction_score` | Post-purchase satisfaction rating |
| `price_sensitivity_index` | Price sensitivity behavioural score |

---

## Models

Three classifiers were trained and compared:

| Model | Accuracy | F1 Score | ROC-AUC |
|---|---|---|---|
| **Random Forest** ✓ | **96.67%** | **0.8883** | **0.9884** |
| Logistic Regression | 96.58% | 0.8864 | 0.9791 |
| Gradient Boosting | 96.17% | 0.8743 | 0.9851 |

Random Forest was selected as the best model based on F1 score (most relevant for imbalanced classification).

### Class imbalance handling

The dataset has a 15.5% churn rate. `class_weight='balanced'` was applied to the Random Forest, which automatically adjusts sample weights inversely proportional to class frequency — preventing the model from simply predicting "no churn" for every customer.

---

## Pipeline

```
Raw CSVs
  └─ ecommerce_customer_features.csv
  └─ ecommerce_customer_targets.csv
        │
        ▼
  Data merging & exploration
        │
        ▼
  Preprocessing
    · Label encoding (loyalty_member, churned)
    · StandardScaler (fit on train, applied to test)
    · Scaler saved → scaler.pkl
        │
        ▼
  Model training (3 models)
    · class_weight='balanced' on Random Forest
    · 80/20 stratified train/test split
        │
        ▼
  Evaluation
    · Accuracy, F1, Classification report
    · Confusion matrix
    · ROC-AUC curve
    · 5-fold stratified cross-validation
        │
        ▼
  MLflow experiment tracking
    · Parameters, metrics, model artifact logged
        │
        ▼
  Inference function
    · predict_churn(customer_dict) → probability + label
        │
        ▼
  Interactive HTML dashboard
    · customer_churn_dashboard.html
```

---

## Key Improvements Over a Baseline

| Gap | Fix applied |
|---|---|
| Class imbalance | `class_weight='balanced'` on Random Forest |
| Single train/test split unreliable | 5-fold stratified cross-validation |
| No probability calibration metrics | ROC-AUC score + curve |
| No full evaluation output | `classification_report` + confusion matrix plot |
| Scaler not persisted | `joblib.dump(scaler, 'scaler.pkl')` |
| No inference path for new data | `predict_churn()` function |

### Cross-validation results (Random Forest)

| Metric | Mean | Std |
|---|---|---|
| Accuracy | ~96.6% | ±0.3% |
| F1 Score | ~0.887 | ±0.008 |
| ROC-AUC | ~0.988 | ±0.003 |

Low variance across folds confirms the model generalises well and the single split result was not a statistical fluke.

---

## Inference — predict_churn()

Once the notebook has been run, use the `predict_churn()` function to score a new customer without re-training:

```python
result = predict_churn({
    "account_age_months": 6,
    "avg_order_value": 35.0,
    "total_orders": 2,
    "days_since_last_purchase": 60,
    "discount_usage_rate": 0.8,
    "return_rate": 0.3,
    "customer_support_tickets": 3,
    "loyalty_member": 0,          # 0 = No, 1 = Yes
    "browsing_frequency_per_week": 1.0,
    "cart_abandonment_rate": 0.9,
    "product_review_score_avg": 2.5,
    "engagement_score": 1.5,
    "satisfaction_score": 4.0,
    "price_sensitivity_index": 9.0
})

# Returns:
# {'prediction': 1, 'label': 'Churn', 'churn_probability': 0.87}
```

---

## Interactive Dashboard

Open `customer_churn_dashboard.html` directly in any browser — no server, no dependencies.

**Sections:**

| # | Section | Content |
|---|---|---|
| KPI strip | Hero metrics | Accuracy · F1 · ROC-AUC · Churn rate · High-risk count |
| 01 | Model Performance | Metric cards for all 3 models + interactive indicator chart |
| 02 | Confusion Matrix | Heatmap with % labels + TN / FP / FN / TP breakdown panel |
| 03 | Feature Importance | Top 10 churn drivers, sorted horizontal bar |
| 04 | Churn Distribution | Donut pie (churn split) + Risk Segments bar (High / Medium / Low) |
| 05 | Business Insights | Scatter — engagement score vs churn probability per customer |

All charts are interactive (zoom, pan, hover tooltips, PNG export via the Plotly toolbar). Fully responsive — works on desktop and tablet.

To regenerate the dashboard after re-running the notebook:

```bash
python build_dashboard.py
```

---

## Files

```
customer_churn_ml_pipeline.ipynb   # Full ML pipeline (Jupyter / Colab)
build_dashboard.py                 # Generates customer_churn_dashboard.html
customer_churn_dashboard.html      # Interactive dashboard — open in browser
scaler.pkl                         # Fitted StandardScaler for inference
mlruns/                            # MLflow experiment tracking artifacts
```

---

## Requirements

```
pandas
numpy
scikit-learn
matplotlib
joblib
mlflow
plotly
```

Install with:

```bash
pip install pandas numpy scikit-learn matplotlib joblib mlflow plotly
```

The notebook is designed to run in **Google Colab** (free GPU/CPU). `build_dashboard.py` runs locally with Python 3.8+.

---

## Results Summary

> A Random Forest classifier trained on 6,000 e-commerce customers achieves **96.67% accuracy** and a **0.9884 ROC-AUC**, correctly identifying 85.5% of churners (recall) with 92.4% precision. The top churn driver is `engagement_score`, followed by `satisfaction_score` and `account_age_months` — suggesting that retention efforts should prioritise re-engagement campaigns for customers showing declining activity.
