"""Central project configuration."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RAW_DATA_FILE = RAW_DATA_DIR / "Telco-Customer-Churn.csv"
PROCESSED_DATA_FILE = PROCESSED_DATA_DIR / "churn_clean.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_FILE = MODELS_DIR / "churn_model.joblib"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"

KAGGLE_DATASET_URL = "https://www.kaggle.com/datasets/blastchar/telco-customer-churn"
TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_COLUMNS = [column for column in FEATURE_COLUMNS if column not in NUMERIC_COLUMNS]

TARGET_MAPPING = {"No": 0, "Yes": 1}
INVERSE_TARGET_MAPPING = {0: "No", 1: "Yes"}

TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5
FEATURE_IMPORTANCE_TOP_N = 15

FIGURE_PATHS = {
    "churn_distribution": FIGURES_DIR / "churn_distribution.png",
    "gender_vs_churn": FIGURES_DIR / "gender_vs_churn.png",
    "contract_vs_churn": FIGURES_DIR / "contract_vs_churn.png",
    "internet_vs_churn": FIGURES_DIR / "internet_service_vs_churn.png",
    "monthly_hist_by_churn": FIGURES_DIR / "monthly_charges_hist_by_churn.png",
    "tenure_hist_by_churn": FIGURES_DIR / "tenure_hist_by_churn.png",
    "correlation_heatmap": FIGURES_DIR / "correlation_heatmap.png",
    "monthly_box_by_churn": FIGURES_DIR / "monthly_charges_box_by_churn.png",
    "tenure_box_by_churn": FIGURES_DIR / "tenure_box_by_churn.png",
    "feature_importance": FIGURES_DIR / "feature_importance_top15.png",
    "confusion_matrix": FIGURES_DIR / "confusion_matrix.png",
    "roc_curve": FIGURES_DIR / "roc_curve.png",
    "precision_recall_curve": FIGURES_DIR / "precision_recall_curve.png",
}

CV_RESULTS_FILE = REPORTS_DIR / "cv_results.csv"
TEST_METRICS_FILE = REPORTS_DIR / "test_metrics.json"
CLASSIFICATION_REPORT_FILE = REPORTS_DIR / "classification_report.txt"
PREDICTIONS_OUTPUT_FILE = REPORTS_DIR / "batch_predictions.csv"


def ensure_project_directories() -> None:
    """Create project directories required by the pipeline."""
    for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, FIGURES_DIR, REPORTS_DIR, NOTEBOOKS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

