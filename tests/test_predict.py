"""Tests for prediction module."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.predict import predict_single_customer
from src.preprocess import build_pipeline


def test_single_customer_prediction_probability_bounds() -> None:
    """Single prediction should return valid label and bounded probability."""
    rows: list[dict[str, str | int | float]] = []
    for i in range(40):
        rows.append(
            {
                "gender": "Male" if i % 2 == 0 else "Female",
                "SeniorCitizen": str(i % 2),
                "Partner": "Yes" if i % 3 == 0 else "No",
                "Dependents": "No" if i % 4 else "Yes",
                "tenure": int(i + 1),
                "PhoneService": "Yes",
                "MultipleLines": "Yes" if i % 3 == 0 else "No",
                "InternetService": "Fiber optic" if i % 2 else "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes" if i % 2 else "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes" if i % 2 else "No",
                "StreamingMovies": "Yes" if i % 2 else "No",
                "Contract": "Month-to-month" if i < 20 else "Two year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": float(40 + i),
                "TotalCharges": float((40 + i) * (i + 1)),
            }
        )
    x_data = pd.DataFrame(rows)
    y_data = np.array([1 if i < 20 else 0 for i in range(40)])
    model = LogisticRegression(class_weight="balanced", max_iter=500)
    pipeline = build_pipeline(model)
    pipeline.fit(x_data, y_data)
    result = predict_single_customer(pipeline, customer=rows[0])
    assert result["prediction"] in {"Yes", "No"}
    assert 0.0 <= result["churn_probability"] <= 1.0

