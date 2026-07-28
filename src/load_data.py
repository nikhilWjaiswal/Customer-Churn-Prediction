"""Dataset loading utilities."""

from __future__ import annotations

import pandas as pd

from src import config
from src.utils import get_logger

logger = get_logger(__name__)


def load_raw_data() -> pd.DataFrame:
    """Load raw churn data from disk and log schema diagnostics."""
    if not config.RAW_DATA_FILE.exists():
        message = (
            f"Dataset not found at expected path: {config.RAW_DATA_FILE}. "
            f"Download IBM Telco Customer Churn CSV from {config.KAGGLE_DATASET_URL} "
            "and place it in data/raw/."
        )
        raise FileNotFoundError(message)

    dataframe = pd.read_csv(config.RAW_DATA_FILE)
    log_dataset_profile(dataframe)
    return dataframe


def log_dataset_profile(dataframe: pd.DataFrame) -> None:
    """Log shape, dtypes, missing values, and duplicate count."""
    logger.info("Loaded raw dataset with shape: %s", dataframe.shape)
    logger.info("Data types:\n%s", dataframe.dtypes.to_string())
    logger.info("Missing values by column:\n%s", dataframe.isna().sum().to_string())
    logger.info("Duplicate row count: %d", dataframe.duplicated().sum())

