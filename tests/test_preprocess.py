"""Tests for preprocessing logic."""

from __future__ import annotations

import pandas as pd

from src.preprocess import clean_dataset


def test_total_charges_conversion_handles_blanks_and_whitespace() -> None:
    """TotalCharges blanks and whitespace values should be coerced and imputed."""
    df = pd.DataFrame(
        {
            "customerID": ["A", "B", "C", "D"],
            "gender": ["Male"] * 4,
            "SeniorCitizen": [0, 1, 0, 1],
            "Partner": ["Yes", "No", "No", "Yes"],
            "Dependents": ["No"] * 4,
            "tenure": [1, 2, 3, 4],
            "PhoneService": ["Yes"] * 4,
            "MultipleLines": ["No"] * 4,
            "InternetService": ["DSL"] * 4,
            "OnlineSecurity": ["No"] * 4,
            "OnlineBackup": ["No"] * 4,
            "DeviceProtection": ["No"] * 4,
            "TechSupport": ["No"] * 4,
            "StreamingTV": ["No"] * 4,
            "StreamingMovies": ["No"] * 4,
            "Contract": ["Month-to-month"] * 4,
            "PaperlessBilling": ["Yes"] * 4,
            "PaymentMethod": ["Electronic check"] * 4,
            "MonthlyCharges": [20.0, 30.0, 40.0, 50.0],
            "TotalCharges": ["20", " ", "\t", "30.5"],
            "Churn": ["No", "Yes", "No", "Yes"],
        }
    )
    cleaned = clean_dataset(df)
    assert cleaned["TotalCharges"].isna().sum() == 0
    assert cleaned.loc[1, "TotalCharges"] == cleaned.loc[2, "TotalCharges"]
    assert str(cleaned["SeniorCitizen"].dtype) == "category"

