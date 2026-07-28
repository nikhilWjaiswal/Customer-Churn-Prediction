"""Prediction interfaces for trained churn model."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src import config
from src.utils import get_logger

logger = get_logger(__name__)


def load_trained_pipeline(model_path: Path = config.MODEL_FILE) -> Pipeline:
    """Load trained churn pipeline from disk."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at {model_path}. Run training first.")
    model = joblib.load(model_path)
    if not isinstance(model, Pipeline):
        raise TypeError("Loaded artifact is not a sklearn Pipeline.")
    return model


def predict_single_customer(
    model: Pipeline,
    customer: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Predict churn for one customer using dict input or keyword fields."""
    payload = dict(customer or {})
    payload.update(kwargs)
    input_df = _validate_prediction_input(pd.DataFrame([payload]))
    probability = float(_predict_probabilities(model, input_df)[0])
    prediction_value = int(model.predict(input_df)[0])
    return {
        "prediction": "Yes" if prediction_value == 1 else "No",
        "churn_probability": probability,
    }


def predict_batch_dataframe(model: Pipeline, dataframe: pd.DataFrame) -> pd.DataFrame:
    """Predict churn for a batch dataframe."""
    input_df = _validate_prediction_input(dataframe.copy())
    probabilities = _predict_probabilities(model, input_df)
    predictions = model.predict(input_df)
    output = input_df.copy()
    output["prediction"] = ["Yes" if value == 1 else "No" for value in predictions]
    output["churn_probability"] = probabilities
    return output


def predict_batch_csv(model: Pipeline, input_csv_path: Path, output_csv_path: Path | None = None) -> pd.DataFrame:
    """Predict churn for batch input CSV and optionally save output CSV."""
    batch_df = pd.read_csv(input_csv_path)
    predictions_df = predict_batch_dataframe(model, batch_df)
    if output_csv_path is not None:
        output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        predictions_df.to_csv(output_csv_path, index=False)
        logger.info("Saved batch predictions to %s", output_csv_path)
    return predictions_df


def _validate_prediction_input(dataframe: pd.DataFrame) -> pd.DataFrame:
    missing = [feature for feature in config.FEATURE_COLUMNS if feature not in dataframe.columns]
    if missing:
        raise ValueError(f"Missing feature columns for prediction: {missing}")
    ordered = dataframe[config.FEATURE_COLUMNS].copy()
    ordered["SeniorCitizen"] = ordered["SeniorCitizen"].astype(str)
    ordered["TotalCharges"] = pd.to_numeric(ordered["TotalCharges"], errors="coerce")
    if ordered["TotalCharges"].isna().any():
        fallback = ordered["TotalCharges"].dropna().median()
        replacement = 0.0 if pd.isna(fallback) else float(fallback)
        ordered["TotalCharges"] = ordered["TotalCharges"].fillna(replacement)
    return ordered


def _predict_probabilities(model: Pipeline, dataframe: pd.DataFrame) -> list[float]:
    classes = list(model.named_steps["model"].classes_)
    positive_index = classes.index(1)
    probabilities = model.predict_proba(dataframe)[:, positive_index]
    return [float(value) for value in probabilities]

