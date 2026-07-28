"""Data cleaning and preprocessing."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.utils import get_logger

logger = get_logger(__name__)


def convert_total_charges(series: pd.Series) -> pd.Series:
    """Convert TotalCharges values to numeric with whitespace-safe coercion."""
    normalized = series.astype(str).str.strip().replace("", np.nan)
    return pd.to_numeric(normalized, errors="coerce")


def clean_dataset(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Clean raw dataframe and return model-ready table."""
    cleaned = dataframe.copy()
    if config.ID_COLUMN in cleaned.columns:
        cleaned = cleaned.drop(columns=[config.ID_COLUMN])
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    cleaned["TotalCharges"] = convert_total_charges(cleaned["TotalCharges"])
    total_charges_median = cleaned["TotalCharges"].median()
    cleaned["TotalCharges"] = cleaned["TotalCharges"].fillna(total_charges_median)
    cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].astype(str).astype("category")
    logger.info("TotalCharges NaN values imputed with median: %.4f", float(total_charges_median))
    logger.info("Cleaned dataset shape: %s", cleaned.shape)
    return cleaned


def encode_target(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Map target Churn from Yes/No to 1/0."""
    encoded = dataframe.copy()
    encoded[config.TARGET_COLUMN] = encoded[config.TARGET_COLUMN].map(config.TARGET_MAPPING)
    if encoded[config.TARGET_COLUMN].isna().any():
        invalid_values = dataframe.loc[encoded[config.TARGET_COLUMN].isna(), config.TARGET_COLUMN].unique()
        raise ValueError(f"Invalid churn labels encountered: {invalid_values}")
    encoded[config.TARGET_COLUMN] = encoded[config.TARGET_COLUMN].astype(int)
    return encoded


def save_clean_data(dataframe: pd.DataFrame) -> None:
    """Persist cleaned data into processed directory."""
    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(config.PROCESSED_DATA_FILE, index=False)
    logger.info("Saved cleaned dataset to %s", config.PROCESSED_DATA_FILE)


def load_or_create_clean_data() -> pd.DataFrame:
    """Load processed dataset if available, otherwise build from raw input."""
    if config.PROCESSED_DATA_FILE.exists():
        cleaned = pd.read_csv(config.PROCESSED_DATA_FILE)
        cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].astype(str).astype("category")
        return cleaned
    from src.load_data import load_raw_data

    raw = load_raw_data()
    cleaned = encode_target(clean_dataset(raw))
    save_clean_data(cleaned)
    return cleaned


def split_features_target(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split dataframe into feature matrix and target vector."""
    missing_columns = [column for column in config.FEATURE_COLUMNS if column not in dataframe.columns]
    if missing_columns:
        raise ValueError(f"Missing required feature columns: {missing_columns}")
    x_data = dataframe[config.FEATURE_COLUMNS].copy()
    y_data = dataframe[config.TARGET_COLUMN].astype(int).copy()
    return x_data, y_data


def build_preprocessor() -> ColumnTransformer:
    """Build feature preprocessing transformer."""
    return ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), config.CATEGORICAL_COLUMNS),
            ("numeric", StandardScaler(), config.NUMERIC_COLUMNS),
        ]
    )


def build_pipeline(model: Any) -> Pipeline:
    """Build end-to-end pipeline with preprocessing and model."""
    return Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", model)])


def split_data(
    x_data: pd.DataFrame, y_data: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create stratified train and test splits."""
    logger.info("Applying stratified split because churn target is imbalanced.")
    return train_test_split(
        x_data,
        y_data,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y_data,
    )

