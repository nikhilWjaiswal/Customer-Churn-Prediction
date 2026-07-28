"""Streamlit dashboard for customer churn analytics."""

from __future__ import annotations

import sys
from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src import config
from src.predict import load_trained_pipeline, predict_batch_dataframe, predict_single_customer
from src.utils import load_json


def main() -> None:
    """Render dashboard with page navigation."""
    st.set_page_config(page_title="Customer Churn Dashboard", layout="wide")
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        [
            "Home",
            "Dataset Overview",
            "EDA",
            "Model Performance",
            "Predict Customer",
            "Business Insights",
        ],
    )

    if page == "Home":
        render_home()
    elif page == "Dataset Overview":
        render_dataset_overview()
    elif page == "EDA":
        render_eda()
    elif page == "Model Performance":
        render_model_performance()
    elif page == "Predict Customer":
        render_predict_customer()
    else:
        render_business_insights()


def render_home() -> None:
    """Render home page."""
    st.title("Customer Churn Prediction")
    st.write("Production-ready churn analytics project with model selection, evaluation, and deployment dashboard.")
    metrics = _load_test_metrics()
    if metrics:
        cols = st.columns(5)
        keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
        labels = ["Accuracy", "Precision", "Recall", "F1", "ROC AUC"]
        for col, key, label in zip(cols, keys, labels):
            col.metric(label, f"{metrics[key]:.3f}")


def render_dataset_overview() -> None:
    """Render dataset summary page."""
    st.title("Dataset Overview")
    dataframe = _load_processed_data()
    if dataframe is None:
        return
    st.write(f"Rows: {len(dataframe):,} | Columns: {dataframe.shape[1]}")
    st.dataframe(dataframe.head(20), use_container_width=True)
    churn_rate = dataframe[config.TARGET_COLUMN].mean() * 100
    st.metric("Churn Rate", f"{churn_rate:.2f}%")
    summary = dataframe.describe(include="all").transpose()
    st.dataframe(summary, use_container_width=True)


def render_eda() -> None:
    """Render saved EDA visuals."""
    st.title("Exploratory Data Analysis")
    image_paths = [
        config.FIGURE_PATHS["churn_distribution"],
        config.FIGURE_PATHS["gender_vs_churn"],
        config.FIGURE_PATHS["contract_vs_churn"],
        config.FIGURE_PATHS["internet_vs_churn"],
        config.FIGURE_PATHS["monthly_hist_by_churn"],
        config.FIGURE_PATHS["tenure_hist_by_churn"],
        config.FIGURE_PATHS["correlation_heatmap"],
        config.FIGURE_PATHS["monthly_box_by_churn"],
        config.FIGURE_PATHS["tenure_box_by_churn"],
    ]
    for image_path in image_paths:
        if image_path.exists():
            st.image(str(image_path), caption=image_path.stem.replace("_", " ").title(), use_container_width=True)
        else:
            st.warning(f"Missing figure: {image_path.name}. Run `python main.py --train`.")


def render_model_performance() -> None:
    """Render model CV and test performance reports."""
    st.title("Model Performance")
    metrics = _load_test_metrics()
    if metrics:
        cols = st.columns(5)
        cols[0].metric("Accuracy", f"{metrics['accuracy']:.3f}")
        cols[1].metric("Precision", f"{metrics['precision']:.3f}")
        cols[2].metric("Recall", f"{metrics['recall']:.3f}")
        cols[3].metric("F1", f"{metrics['f1']:.3f}")
        cols[4].metric("ROC AUC", f"{metrics['roc_auc']:.3f}")
    cv_path = config.CV_RESULTS_FILE
    if cv_path.exists():
        st.subheader("Cross-Validation Comparison")
        cv_df = pd.read_csv(cv_path)
        st.dataframe(cv_df, use_container_width=True)
    for key in ["confusion_matrix", "roc_curve", "precision_recall_curve", "feature_importance"]:
        image_path = config.FIGURE_PATHS[key]
        if image_path.exists():
            st.image(str(image_path), caption=image_path.stem.replace("_", " ").title(), use_container_width=True)
    if config.CLASSIFICATION_REPORT_FILE.exists():
        st.subheader("Classification Report")
        st.text(config.CLASSIFICATION_REPORT_FILE.read_text(encoding="utf-8"))


def render_predict_customer() -> None:
    """Render prediction inputs for single and batch scoring."""
    st.title("Predict Customer")
    model = _load_model_for_dashboard()
    if model is None:
        return

    st.subheader("Single Customer Prediction")
    customer = _collect_single_customer_input()
    if st.button("Predict Single Customer", type="primary"):
        result = predict_single_customer(model, customer=customer)
        st.success(f"Prediction: {result['prediction']}")
        st.metric("Churn Probability", f"{result['churn_probability']:.3f}")

    st.subheader("Batch Prediction")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None and st.button("Predict Batch"):
        batch_df = pd.read_csv(uploaded)
        predicted_df = predict_batch_dataframe(model, batch_df)
        st.dataframe(predicted_df, use_container_width=True)
        csv_bytes = predicted_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Predictions CSV",
            data=BytesIO(csv_bytes),
            file_name="batch_predictions.csv",
            mime="text/csv",
        )


def render_business_insights() -> None:
    """Render business-focused summaries."""
    st.title("Business Insights")
    dataframe = _load_processed_data()
    if dataframe is None:
        return
    contract_view = dataframe.groupby("Contract", as_index=False)[config.TARGET_COLUMN].mean()
    contract_view["churn_rate_pct"] = contract_view[config.TARGET_COLUMN] * 100
    fig_contract = px.bar(contract_view, x="Contract", y="churn_rate_pct", title="Churn Rate by Contract (%)")
    st.plotly_chart(fig_contract, use_container_width=True)

    tenure_bins = pd.cut(dataframe["tenure"], bins=[0, 12, 24, 48, 72], include_lowest=True)
    tenure_view = dataframe.groupby(tenure_bins, as_index=False)[config.TARGET_COLUMN].mean()
    tenure_view["churn_rate_pct"] = tenure_view[config.TARGET_COLUMN] * 100
    fig_tenure = px.line(tenure_view, x="tenure", y="churn_rate_pct", markers=True, title="Churn vs Tenure Band (%)")
    st.plotly_chart(fig_tenure, use_container_width=True)

    high_risk = dataframe[dataframe[config.TARGET_COLUMN] == 1]
    avg_monthly_charge = high_risk["MonthlyCharges"].mean()
    st.metric("Avg Monthly Charge (Churned Customers)", f"{avg_monthly_charge:.2f}")


def _load_model_for_dashboard():
    try:
        return load_trained_pipeline()
    except FileNotFoundError as error:
        st.error(str(error))
        st.info("Train the model first using `python main.py --train`.")
        return None


def _load_processed_data() -> pd.DataFrame | None:
    if not config.PROCESSED_DATA_FILE.exists():
        st.warning("Processed data is missing. Run `python main.py --train` first.")
        return None
    return pd.read_csv(config.PROCESSED_DATA_FILE)


def _load_test_metrics() -> dict[str, float] | None:
    if not config.TEST_METRICS_FILE.exists():
        return None
    return load_json(config.TEST_METRICS_FILE)


def _collect_single_customer_input() -> dict[str, str | int | float]:
    col1, col2, col3 = st.columns(3)
    customer = {
        "gender": col1.selectbox("Gender", ["Male", "Female"]),
        "SeniorCitizen": col1.selectbox("Senior Citizen", [0, 1]),
        "Partner": col1.selectbox("Partner", ["Yes", "No"]),
        "Dependents": col1.selectbox("Dependents", ["Yes", "No"]),
        "tenure": int(col1.number_input("Tenure", min_value=0, max_value=72, value=12)),
        "PhoneService": col2.selectbox("Phone Service", ["Yes", "No"]),
        "MultipleLines": col2.selectbox("Multiple Lines", ["No", "Yes", "No phone service"]),
        "InternetService": col2.selectbox("Internet Service", ["DSL", "Fiber optic", "No"]),
        "OnlineSecurity": col2.selectbox("Online Security", ["No", "Yes", "No internet service"]),
        "OnlineBackup": col2.selectbox("Online Backup", ["No", "Yes", "No internet service"]),
        "DeviceProtection": col3.selectbox("Device Protection", ["No", "Yes", "No internet service"]),
        "TechSupport": col3.selectbox("Tech Support", ["No", "Yes", "No internet service"]),
        "StreamingTV": col3.selectbox("Streaming TV", ["No", "Yes", "No internet service"]),
        "StreamingMovies": col3.selectbox("Streaming Movies", ["No", "Yes", "No internet service"]),
        "Contract": col2.selectbox("Contract", ["Month-to-month", "One year", "Two year"]),
        "PaperlessBilling": col3.selectbox("Paperless Billing", ["Yes", "No"]),
        "PaymentMethod": col3.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        ),
        "MonthlyCharges": float(col1.number_input("Monthly Charges", min_value=0.0, max_value=200.0, value=70.0)),
        "TotalCharges": float(col2.number_input("Total Charges", min_value=0.0, max_value=10000.0, value=850.0)),
    }
    return customer


if __name__ == "__main__":
    main()

