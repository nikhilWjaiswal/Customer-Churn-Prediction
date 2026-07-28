"""Training workflow."""

from __future__ import annotations

from dataclasses import dataclass

import joblib
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.evaluate import evaluate_pipeline
from src.features import extract_feature_importance, generate_eda_figures, save_feature_importance_chart
from src.load_data import load_raw_data
from src.preprocess import clean_dataset, encode_target, save_clean_data, split_data, split_features_target, build_pipeline
from src.utils import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class TrainingArtifacts:
    """Container for training outputs."""

    best_model_name: str
    cv_results: pd.DataFrame
    test_metrics: dict[str, float]


def get_candidate_models() -> dict[str, ClassifierMixin]:
    """Return baseline model candidates with imbalance-aware weights."""
    return {
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=config.RANDOM_STATE,
        ),
        "decision_tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def run_training_workflow() -> TrainingArtifacts:
    """Execute full data-to-model workflow and persist artifacts."""
    config.ensure_project_directories()
    raw = load_raw_data()
    cleaned = encode_target(clean_dataset(raw))
    save_clean_data(cleaned)
    generate_eda_figures(cleaned)
    x_data, y_data = split_features_target(cleaned)
    x_train, x_test, y_train, y_test = split_data(x_data, y_data)
    cv_results, best_model_name = select_best_model_by_cv(x_train, y_train)
    best_pipeline = build_pipeline(get_candidate_models()[best_model_name])
    best_pipeline.fit(x_train, y_train)
    joblib.dump(best_pipeline, config.MODEL_FILE)
    logger.info("Saved trained pipeline to %s", config.MODEL_FILE)
    test_metrics = evaluate_pipeline(best_pipeline, x_test, y_test)
    importance = extract_feature_importance(best_pipeline)
    save_feature_importance_chart(importance)
    cv_results.to_csv(config.CV_RESULTS_FILE, index=False)
    logger.info("Saved CV report to %s", config.CV_RESULTS_FILE)
    return TrainingArtifacts(best_model_name=best_model_name, cv_results=cv_results, test_metrics=test_metrics)


def select_best_model_by_cv(x_train: pd.DataFrame, y_train: pd.Series) -> tuple[pd.DataFrame, str]:
    """Run stratified CV across models and return ranking plus winner."""
    splitter = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    records: list[dict[str, float | str]] = []
    for model_name, model in get_candidate_models().items():
        pipeline = build_pipeline(model)
        scores = cross_validate(
            estimator=pipeline,
            X=x_train,
            y=y_train,
            cv=splitter,
            scoring={"f1": "f1", "roc_auc": "roc_auc"},
            n_jobs=-1,
            return_train_score=False,
        )
        mean_f1 = float(scores["test_f1"].mean())
        mean_roc_auc = float(scores["test_roc_auc"].mean())
        records.append({"model": model_name, "cv_f1": mean_f1, "cv_roc_auc": mean_roc_auc})
        logger.info("CV metrics for %s | F1: %.4f | ROC AUC: %.4f", model_name, mean_f1, mean_roc_auc)
    cv_results = pd.DataFrame(records).sort_values("cv_f1", ascending=False).reset_index(drop=True)
    best_model_name = str(cv_results.loc[0, "model"])
    logger.info("Selected best model by CV F1: %s", best_model_name)
    return cv_results, best_model_name

