"""Model evaluation routines."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from src import config
from src.utils import get_logger, save_json

logger = get_logger(__name__)


def evaluate_pipeline(pipeline: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    """Evaluate trained pipeline on held-out test data and save artifacts."""
    predictions = pipeline.predict(x_test)
    probabilities = _positive_class_probabilities(pipeline, x_test)
    metrics = compute_classification_metrics(y_test, predictions, probabilities)
    save_json(metrics, config.TEST_METRICS_FILE)
    _save_classification_report(y_test, predictions)
    _save_confusion_matrix(y_test, predictions)
    _save_roc_curve(y_test, probabilities)
    _save_precision_recall_curve(y_test, probabilities)
    logger.info("Saved evaluation metrics and plots under %s", config.OUTPUTS_DIR)
    return metrics


def compute_classification_metrics(
    y_true: pd.Series, y_pred: pd.Series, y_score: pd.Series
) -> dict[str, float]:
    """Return core classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
    }


def _positive_class_probabilities(pipeline: Pipeline, x_data: pd.DataFrame) -> pd.Series:
    model = pipeline.named_steps["model"]
    classes = list(model.classes_)
    positive_index = classes.index(1)
    scores = pipeline.predict_proba(x_data)[:, positive_index]
    return pd.Series(scores, index=x_data.index)


def _save_classification_report(y_true: pd.Series, y_pred: pd.Series) -> None:
    report_text = classification_report(y_true, y_pred, digits=4, zero_division=0)
    config.CLASSIFICATION_REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.CLASSIFICATION_REPORT_FILE.write_text(report_text, encoding="utf-8")


def _save_confusion_matrix(y_true: pd.Series, y_pred: pd.Series) -> None:
    matrix = confusion_matrix(y_true, y_pred)
    display = ConfusionMatrixDisplay(confusion_matrix=matrix)
    display.plot(cmap="Blues")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(config.FIGURE_PATHS["confusion_matrix"])
    plt.close()


def _save_roc_curve(y_true: pd.Series, y_score: pd.Series) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(8, 5))
    plt.plot(fpr, tpr, label=f"ROC AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(config.FIGURE_PATHS["roc_curve"])
    plt.close()


def _save_precision_recall_curve(y_true: pd.Series, y_score: pd.Series) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    pr_auc = auc(recall, precision)
    plt.figure(figsize=(8, 5))
    plt.plot(recall, precision, label=f"PR AUC = {pr_auc:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(config.FIGURE_PATHS["precision_recall_curve"])
    plt.close()

