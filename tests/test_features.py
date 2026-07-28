"""Tests for feature transformation utilities."""

from __future__ import annotations

import pandas as pd

from src.features import get_transformed_feature_count
from src.preprocess import build_preprocessor


def test_transformed_shape_matches_expected_feature_count() -> None:
    """Transformed matrix width should match generated feature name count."""
    x_data = pd.DataFrame(
        {
            "gender": ["Male", "Female", "Female"],
            "SeniorCitizen": ["0", "1", "0"],
            "Partner": ["Yes", "No", "Yes"],
            "Dependents": ["No", "No", "Yes"],
            "tenure": [1, 24, 48],
            "PhoneService": ["Yes", "Yes", "No"],
            "MultipleLines": ["No", "Yes", "No phone service"],
            "InternetService": ["DSL", "Fiber optic", "No"],
            "OnlineSecurity": ["No", "Yes", "No internet service"],
            "OnlineBackup": ["Yes", "No", "No internet service"],
            "DeviceProtection": ["No", "Yes", "No internet service"],
            "TechSupport": ["No", "Yes", "No internet service"],
            "StreamingTV": ["No", "Yes", "No internet service"],
            "StreamingMovies": ["No", "Yes", "No internet service"],
            "Contract": ["Month-to-month", "One year", "Two year"],
            "PaperlessBilling": ["Yes", "No", "Yes"],
            "PaymentMethod": ["Electronic check", "Mailed check", "Credit card (automatic)"],
            "MonthlyCharges": [29.0, 80.5, 65.2],
            "TotalCharges": [29.0, 1932.0, 3010.0],
        }
    )
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(x_data)
    assert transformed.shape[1] == get_transformed_feature_count(preprocessor)

