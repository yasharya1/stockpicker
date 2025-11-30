"""Experiment orchestration - run full stock selection pipeline."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from .config import (
    DEFAULT_BENCHMARK,
    END_DATE,
    FORWARD_HORIZON_MONTHS,
    MAX_MISSING_FEATURES_PCT,
    MIN_MARKET_CAP,
    MIN_PRICE,
    OUTPERFORMANCE_THRESHOLD,
    RESULTS_DIR,
    START_DATE,
    TRAIN_TEST_SPLIT_DATE,
)
from .data import (
    fetch_all_fundamentals,
    fetch_benchmark_data,
    fetch_price_data,
    load_universe,
)
from .features import compute_all_features, compute_labels
from .models import StockModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_experiment(
    universe: List[str],
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    train_test_split_date: str = TRAIN_TEST_SPLIT_DATE,
    benchmark: str = DEFAULT_BENCHMARK,
    models: List[str] = ["logistic", "xgboost", "lightgbm"],
    task: str = "classification",
    output_dir: Optional[Path] = None,
) -> Dict:
    """
    Run full stock selection experiment.

    Pipeline:
    1. Fetch price and fundamental data
    2. Compute features for all tickers
    3. Compute labels for training
    4. Split into train/test by date
    5. Train specified models
    6. Evaluate and compare
    7. Generate outputs

    Args:
        universe: List of ticker symbols
        start_date: Start date for historical data
        end_date: End date
        train_test_split_date: Date to split train/test
        benchmark: Benchmark index ticker
        models: List of model types to train
        task: 'classification' or 'regression'
        output_dir: Directory for outputs (defaults to RESULTS_DIR)

    Returns:
        Dictionary with:
        - models: Trained model objects
        - results: Evaluation metrics
        - predictions: DataFrame with scores
        - feature_importance: Feature importance per model
    """
    output_dir = output_dir or RESULTS_DIR
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Starting experiment with {len(universe)} stocks")
    logger.info(f"Models: {models}, Task: {task}")

    # Step 1: Fetch data
    logger.info("Fetching price data...")
    price_data = fetch_price_data(universe, start_date, end_date)

    logger.info("Fetching benchmark data...")
    benchmark_prices = fetch_benchmark_data(benchmark, start_date, end_date)

    logger.info("Fetching fundamentals...")
    fundamentals_df = fetch_all_fundamentals(universe)

    # Step 2: Compute features
    logger.info("Computing features for all stocks...")
    feature_list = []

    for ticker in universe:
        if ticker not in fundamentals_df.index:
            logger.warning(f"No fundamentals for {ticker}, skipping")
            continue

        try:
            fundamentals = fundamentals_df.loc[ticker].to_dict()

            # Compute features as of end_date
            features = compute_all_features(
                ticker=ticker,
                price_data=price_data,
                fundamentals=fundamentals,
                benchmark_prices=benchmark_prices,
                as_of_date=end_date,
            )

            feature_list.append(features)

        except Exception as e:
            logger.error(f"Error computing features for {ticker}: {e}")
            continue

    features_df = pd.DataFrame(feature_list)
    logger.info(f"Computed features for {len(features_df)} stocks")

    # Filter stocks by quality criteria
    logger.info("Filtering stocks by quality criteria...")
    initial_count = len(features_df)

    # Remove low-price stocks
    if "current_price" in features_df.columns:
        features_df = features_df[features_df["current_price"] >= MIN_PRICE]

    # Remove small-cap stocks
    if "market_cap" in features_df.columns:
        features_df = features_df[
            (features_df["market_cap"] >= MIN_MARKET_CAP) | features_df["market_cap"].isna()
        ]

    # Remove stocks with too many missing features
    feature_cols = [c for c in features_df.columns if c not in ["ticker", "sector", "current_price", "market_cap"]]
    missing_pct = features_df[feature_cols].isna().mean(axis=1)
    features_df = features_df[missing_pct <= MAX_MISSING_FEATURES_PCT]

    logger.info(f"Filtered from {initial_count} to {len(features_df)} stocks")

    # Step 3: Compute labels for training
    logger.info("Computing labels for model training...")

    # For training, we need to compute labels from historical points
    # For MVP, we'll use train_test_split_date as our training cutoff
    # and compute labels from that point forward

    labels_list = []

    for ticker in features_df["ticker"]:
        try:
            labels = compute_labels(
                ticker=ticker,
                current_date=train_test_split_date,
                price_data=price_data,
                benchmark_prices=benchmark_prices,
                forward_months=FORWARD_HORIZON_MONTHS,
                outperformance_threshold=OUTPERFORMANCE_THRESHOLD,
            )

            labels["ticker"] = ticker
            labels_list.append(labels)

        except Exception as e:
            logger.error(f"Error computing labels for {ticker}: {e}")
            continue

    labels_df = pd.DataFrame(labels_list)
    labels_df = labels_df[labels_df["outperformed"].notna()]  # Remove stocks without valid labels

    logger.info(f"Computed labels for {len(labels_df)} stocks")

    # Merge features and labels
    train_data = features_df.merge(labels_df, on="ticker", how="inner")
    logger.info(f"Training data: {len(train_data)} stocks")

    # Step 4: Prepare train/test split
    # For MVP: Use all labeled data for training, predict on current universe
    X_cols = [c for c in train_data.columns if c not in [
        "ticker", "sector", "current_price", "market_cap",
        "future_return", "benchmark_return", "excess_return", "outperformed"
    ]]

    X_train = train_data[X_cols]

    if task == "classification":
        y_train = train_data["outperformed"]
    else:
        y_train = train_data["excess_return"]

    logger.info(f"Training features: {len(X_cols)} columns")
    logger.info(f"Training samples: {len(X_train)}")

    # Step 5: Train models
    trained_models = {}
    results = {}

    for model_name in models:
        logger.info(f"Training {model_name} model...")

        try:
            model = StockModel(model_type=model_name, task=task)
            model.train(X_train, y_train)

            trained_models[model_name] = model

            # Evaluate on training data (for MVP - in production use validation set)
            metrics = model.evaluate(X_train, y_train)
            results[model_name] = metrics

            logger.info(f"{model_name} metrics: {metrics}")

        except Exception as e:
            logger.error(f"Error training {model_name}: {e}")
            continue

    # Step 6: Generate predictions for current universe
    logger.info("Generating predictions for current universe...")

    X_current = features_df[X_cols]
    predictions_df = features_df[["ticker", "current_price", "market_cap", "sector"]].copy()

    for model_name, model in trained_models.items():
        try:
            if task == "classification":
                # Get probability of outperformance
                proba = model.predict_proba(X_current)[:, 1]
                predictions_df[f"{model_name}_score"] = proba
            else:
                # Get predicted excess return
                preds = model.predict(X_current)
                predictions_df[f"{model_name}_score"] = preds

        except Exception as e:
            logger.error(f"Error generating predictions for {model_name}: {e}")
            continue

    # Step 7: Extract feature importance
    feature_importance = {}

    for model_name, model in trained_models.items():
        try:
            importance = model.get_feature_importance()
            feature_importance[model_name] = importance
        except Exception as e:
            logger.warning(f"Could not extract feature importance for {model_name}: {e}")
            continue

    # Return results
    return {
        "models": trained_models,
        "results": results,
        "predictions": predictions_df,
        "feature_importance": feature_importance,
        "train_data": train_data,
        "output_dir": output_dir,
    }


# Output generation functions will be added in Step 13
