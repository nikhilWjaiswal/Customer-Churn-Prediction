"""EDA and feature importance routines."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from src import config
from src.utils import get_logger

logger = get_logger(__name__)
sns.set_theme(style="whitegrid")


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return transformed feature names from a fitted preprocessor."""
    return preprocessor.get_feature_names_out().tolist()


def get_transformed_feature_count(preprocessor: ColumnTransformer) -> int:
    """Return transformed feature count from a fitted preprocessor."""
    return len(get_transformed_feature_names(preprocessor))


def generate_eda_figures(dataframe: pd.DataFrame) -> None:
    """Generate and save required EDA figures."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _plot_churn_distribution(dataframe)
    _plot_categorical_churn(dataframe, "gender", config.FIGURE_PATHS["gender_vs_churn"], "Gender vs Churn")
    _plot_categorical_churn(dataframe, "Contract", config.FIGURE_PATHS["contract_vs_churn"], "Contract vs Churn")
    _plot_categorical_churn(
        dataframe,
        "InternetService",
        config.FIGURE_PATHS["internet_vs_churn"],
        "Internet Service vs Churn",
    )
    _plot_histogram_by_churn(dataframe, "MonthlyCharges", config.FIGURE_PATHS["monthly_hist_by_churn"])
    _plot_histogram_by_churn(dataframe, "tenure", config.FIGURE_PATHS["tenure_hist_by_churn"])
    _plot_correlation_heatmap(dataframe)
    _plot_box_by_churn(dataframe, "MonthlyCharges", config.FIGURE_PATHS["monthly_box_by_churn"])
    _plot_box_by_churn(dataframe, "tenure", config.FIGURE_PATHS["tenure_box_by_churn"])


def extract_feature_importance(pipeline: Pipeline, top_n: int = config.FEATURE_IMPORTANCE_TOP_N) -> pd.DataFrame:
    """Extract top feature importance values from trained pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    feature_names = get_transformed_feature_names(preprocessor)

    if hasattr(model, "feature_importances_"):
        scores = model.feature_importances_
        method = "Model feature_importances_"
    elif hasattr(model, "coef_"):
        scores = abs(model.coef_).ravel()
        method = "Absolute logistic regression coefficients"
    else:
        raise ValueError("Model does not expose supported feature importance attributes.")

    importance = pd.DataFrame({"feature": feature_names, "importance": scores})
    importance = importance.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)
    importance["method"] = method
    return importance


def save_feature_importance_chart(importance_df: pd.DataFrame) -> None:
    """Save top feature importance plot."""
    plt.figure(figsize=(10, 6))
    sns.barplot(data=importance_df, x="importance", y="feature", hue="method", dodge=False, legend=False)
    method = importance_df["method"].iloc[0]
    plt.title(f"Top {len(importance_df)} Feature Importance ({method})")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(config.FIGURE_PATHS["feature_importance"])
    plt.close()
    logger.info("Saved feature importance chart to %s", config.FIGURE_PATHS["feature_importance"])


def _plot_churn_distribution(dataframe: pd.DataFrame) -> None:
    churn_rate = dataframe[config.TARGET_COLUMN].mean()
    imbalance = max(churn_rate, 1 - churn_rate) * 100
    logger.info("Target imbalance: %.2f%% majority class share", imbalance)
    plt.figure(figsize=(6, 4))
    sns.countplot(x=config.TARGET_COLUMN, data=dataframe)
    plt.title(f"Churn Distribution (Majority Class Share: {imbalance:.2f}%)")
    plt.xlabel("Churn")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(config.FIGURE_PATHS["churn_distribution"])
    plt.close()


def _plot_categorical_churn(dataframe: pd.DataFrame, column: str, output_path: Any, title: str) -> None:
    plt.figure(figsize=(8, 5))
    sns.countplot(data=dataframe, x=column, hue=config.TARGET_COLUMN)
    plt.title(title)
    plt.xlabel(column)
    plt.ylabel("Count")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def _plot_histogram_by_churn(dataframe: pd.DataFrame, column: str, output_path: Any) -> None:
    plt.figure(figsize=(8, 5))
    sns.histplot(data=dataframe, x=column, hue=config.TARGET_COLUMN, kde=True, bins=30, stat="density")
    plt.title(f"{column} Distribution by Churn")
    plt.xlabel(column)
    plt.ylabel("Density")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def _plot_correlation_heatmap(dataframe: pd.DataFrame) -> None:
    numeric = dataframe.select_dtypes(include=["number"])
    plt.figure(figsize=(8, 6))
    sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", fmt=".2f", square=True)
    plt.title("Correlation Heatmap (Numeric Features)")
    plt.tight_layout()
    plt.savefig(config.FIGURE_PATHS["correlation_heatmap"])
    plt.close()


def _plot_box_by_churn(dataframe: pd.DataFrame, column: str, output_path: Any) -> None:
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=dataframe, x=config.TARGET_COLUMN, y=column)
    plt.title(f"{column} by Churn")
    plt.xlabel("Churn")
    plt.ylabel(column)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

