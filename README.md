# Customer Churn Prediction

**Intern ID:** CITS5770

![Python](https://img.shields.io/badge/python-3.11-blue)
![Poetry](https://img.shields.io/badge/dependency--manager-poetry-60A5FA)
![License](https://img.shields.io/badge/license-MIT-green)

A production-style customer churn prediction system built on the IBM Telco
Customer Churn dataset — covering data cleaning, EDA, cross-validated model
selection, evaluation, and an interactive Streamlit dashboard.

---

## Overview

This project predicts telecom customer churn using the IBM Telco Customer
Churn dataset. It is structured as a production-style analytics repository
with modular Python source code, reproducible training, evaluation
artifacts, and a Streamlit dashboard for stakeholder use.

## Problem Statement

Customer churn directly impacts recurring revenue. The goal is to classify
whether a customer is likely to churn and estimate churn probability so
retention actions can be prioritized.

## Features

- Strict raw-data loading with explicit file validation
- Data cleaning and target encoding pipeline
- End-to-end sklearn `Pipeline` with `ColumnTransformer`
- Model selection with 5-fold stratified cross-validation
- Test-set evaluation with metrics and diagnostic plots
- Top-15 feature importance extraction
- Single and batch prediction support with one saved artifact
- Streamlit dashboard with artifact-driven analytics and prediction UI
- Unit tests for preprocessing, features, and prediction behavior

## Project Structure

```text
Customer-Churn-Prediction/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   └── eda.ipynb
├── src/
│   ├── config.py
│   ├── load_data.py
│   ├── preprocess.py
│   ├── features.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── utils.py
├── tests/
├── models/
├── dashboard/
│   └── app.py
├── outputs/
│   ├── figures/
│   └── reports/
├── pyproject.toml
├── README.md
└── main.py
```

## Installation

1. Install [Poetry](https://python-poetry.org/docs/#installation).
2. Install dependencies:
```bash
   poetry install
```
3. Place the dataset at:
Dataset source: [Kaggle – Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## Usage

Run all commands from the project root.

**Train pipeline and generate artifacts**
```bash
poetry run python main.py --train
```

**Evaluate saved model on the test set**
```bash
poetry run python main.py --evaluate
```

**Predict a single customer**
```bash
poetry run python main.py --predict --customer-json '{"gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":12,"PhoneService":"Yes","MultipleLines":"No","InternetService":"DSL","OnlineSecurity":"Yes","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No","StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":60.5,"TotalCharges":726.0}'
```

**Predict on a batch CSV**
```bash
poetry run python main.py --predict --input-csv data/processed/churn_clean.csv --output-csv outputs/reports/batch_predictions.csv
```

**Launch the dashboard**
```bash
poetry run streamlit run dashboard/app.py
```

## Results

Cross-validation results are saved to `outputs/reports/cv_results.csv`:

- `model`
- `cv_f1`
- `cv_roc_auc`

Test-set metrics are saved to `outputs/reports/test_metrics.json`:

- Accuracy
- Precision
- Recall
- F1
- ROC AUC

### Model Comparison

| Model                | CV F1 | CV ROC AUC |
|-----------------------|------:|-----------:|
| Logistic Regression    | *generated at runtime* | *generated at runtime* |
| Decision Tree           | *generated at runtime* | *generated at runtime* |
| Random Forest           | *generated at runtime* | *generated at runtime* |

*Populate this table after running `--train`; values are written to `outputs/reports/cv_results.csv`.*

## Screenshots

| Dashboard Home | Model Performance | Prediction |
|---|---|---|
| *placeholder* | *placeholder* | *placeholder* |

## Future Improvements

- Calibrated probabilities and threshold tuning
- Drift monitoring and scheduled retraining
- Explainability with SHAP
- API deployment for real-time scoring

## Tech Stack

- **Language:** Python 3.11
- **Data:** Pandas, NumPy
- **ML:** scikit-learn
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Dashboard:** Streamlit
- **Dependency management:** Poetry
- **Testing:** Pytest

## License

This project is licensed under the [MIT License](LICENSE).
