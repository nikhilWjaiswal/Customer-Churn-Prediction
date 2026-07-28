# Customer Churn Prediction

## Project Overview
This project predicts telecom customer churn using the IBM Telco Customer Churn dataset. It is structured as a production-style analytics repository with modular Python source code, reproducible training, evaluation artifacts, and a Streamlit dashboard for stakeholder use.

## Problem Statement
Customer churn directly impacts recurring revenue. The goal is to classify whether a customer is likely to churn and estimate churn probability so retention actions can be prioritized.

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
1. Install Poetry.
2. Install dependencies:
   ```bash
   poetry install
   ```
3. Place dataset at:
   `data/raw/Telco-Customer-Churn.csv`

Dataset source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Usage
Run from project root.

### Train pipeline and generate artifacts
```bash
poetry run python main.py --train
```

### Evaluate saved model
```bash
poetry run python main.py --evaluate
```

### Predict single customer
```bash
poetry run python main.py --predict --customer-json "{\"gender\":\"Female\",\"SeniorCitizen\":0,\"Partner\":\"Yes\",\"Dependents\":\"No\",\"tenure\":12,\"PhoneService\":\"Yes\",\"MultipleLines\":\"No\",\"InternetService\":\"DSL\",\"OnlineSecurity\":\"Yes\",\"OnlineBackup\":\"No\",\"DeviceProtection\":\"No\",\"TechSupport\":\"No\",\"StreamingTV\":\"No\",\"StreamingMovies\":\"No\",\"Contract\":\"Month-to-month\",\"PaperlessBilling\":\"Yes\",\"PaymentMethod\":\"Electronic check\",\"MonthlyCharges\":60.5,\"TotalCharges\":726.0}"
```

### Predict batch CSV
```bash
poetry run python main.py --predict --input-csv data/processed/churn_clean.csv --output-csv outputs/reports/batch_predictions.csv
```

### Launch dashboard
```bash
poetry run streamlit run dashboard/app.py
```

## Results
Cross-validation results are saved in `outputs/reports/cv_results.csv` with:
- `model`
- `cv_f1`
- `cv_roc_auc`

Test metrics are saved in `outputs/reports/test_metrics.json`:
- Accuracy
- Precision
- Recall
- F1
- ROC AUC

## Model Comparison Table
| Model | CV F1 | CV ROC AUC |
|---|---:|---:|
| logistic_regression | generated at runtime | generated at runtime |
| decision_tree | generated at runtime | generated at runtime |
| random_forest | generated at runtime | generated at runtime |

## Screenshots
- Dashboard home page
- Model performance page
- Prediction page

## Future Improvements
- Calibrated probabilities and threshold tuning
- Drift monitoring and scheduled retraining
- Explainability with SHAP
- API deployment for real-time scoring

## Tech Stack
- Python 3.11
- Pandas, NumPy
- scikit-learn
- Matplotlib, Seaborn, Plotly
- Streamlit
- Poetry
- Pytest

## License
MIT License.

