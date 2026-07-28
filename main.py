"""Command line entrypoint for customer churn workflow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src import config
from src.evaluate import evaluate_pipeline
from src.predict import load_trained_pipeline, predict_batch_csv, predict_single_customer
from src.preprocess import load_or_create_clean_data, split_data, split_features_target
from src.train import run_training_workflow
from src.utils import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Customer Churn Prediction CLI")
    parser.add_argument("--train", action="store_true", help="Run training workflow.")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate saved model on processed data split.")
    parser.add_argument("--predict", action="store_true", help="Run prediction using saved model.")
    parser.add_argument("--input-csv", type=Path, default=None, help="Batch input CSV for prediction.")
    parser.add_argument("--output-csv", type=Path, default=config.PREDICTIONS_OUTPUT_FILE, help="Batch output CSV path.")
    parser.add_argument("--customer-json", type=str, default=None, help="Single customer JSON payload.")
    args = parser.parse_args()
    selected = [args.train, args.evaluate, args.predict]
    if sum(selected) != 1:
        parser.error("Select exactly one mode: --train or --evaluate or --predict")
    return args


def run_evaluation_only() -> dict[str, float]:
    """Evaluate saved model using deterministic split on cleaned data."""
    cleaned = load_or_create_clean_data()
    x_data, y_data = split_features_target(cleaned)
    _, x_test, _, y_test = split_data(x_data, y_data)
    pipeline = load_trained_pipeline()
    return evaluate_pipeline(pipeline, x_test, y_test)


def run_prediction_mode(args: argparse.Namespace) -> Any:
    """Execute prediction mode for single or batch input."""
    model = load_trained_pipeline()
    if args.input_csv is not None:
        predictions = predict_batch_csv(model, args.input_csv, args.output_csv)
        logger.info("Batch predictions generated for %d rows.", len(predictions))
        return predictions
    if args.customer_json is None:
        raise ValueError("Provide --customer-json for single prediction or --input-csv for batch prediction.")
    customer_payload = json.loads(args.customer_json)
    result = predict_single_customer(model, customer=customer_payload)
    logger.info("Single customer prediction: %s", result)
    return result


def main() -> None:
    """Program entrypoint."""
    config.ensure_project_directories()
    args = parse_args()
    if args.train:
        artifacts = run_training_workflow()
        logger.info("Training complete. Best model: %s", artifacts.best_model_name)
    elif args.evaluate:
        metrics = run_evaluation_only()
        logger.info("Evaluation metrics: %s", metrics)
    else:
        run_prediction_mode(args)


if __name__ == "__main__":
    main()

