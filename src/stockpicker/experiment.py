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
            features["ticker"] = ticker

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

    # Check if we have any features
    if features_df.empty:
        raise ValueError("No features computed for any stocks. Check data availability and feature computation.")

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


def generate_outputs(experiment_results: Dict, output_dir: Optional[Path] = None):
    """
    Generate output files from experiment results.

    Outputs:
    - rankings_{model}.csv - All stocks ranked by score
    - top_picks_{model}.csv - Top N picks with features
    - feature_importance_{model}.csv - Feature importance
    - evaluation_metrics.json - Model performance metrics
    - peer_comparison.xlsx - Excel with top picks comparison

    Args:
        experiment_results: Results dictionary from run_experiment()
        output_dir: Directory for outputs (defaults to output_dir from results)
    """
    from .config import TOP_N_PICKS, FEATURE_IMPORTANCE_TOP_N

    output_dir = output_dir or experiment_results["output_dir"]
    output_dir = Path(output_dir)

    predictions_df = experiment_results["predictions"]
    feature_importance = experiment_results["feature_importance"]
    metrics = experiment_results["results"]
    trained_models = experiment_results["models"]

    # Get model names from predictions columns
    model_names = [col.replace("_score", "") for col in predictions_df.columns if col.endswith("_score")]

    logger.info(f"Generating outputs for {len(model_names)} models...")

    # 1. Save rankings for each model
    for model_name in model_names:
        score_col = f"{model_name}_score"

        if score_col not in predictions_df.columns:
            continue

        # Sort by score
        ranked = predictions_df.sort_values(score_col, ascending=False).copy()
        ranked["rank"] = range(1, len(ranked) + 1)

        # Save full rankings
        rankings_file = output_dir / f"rankings_{model_name}.csv"
        ranked.to_csv(rankings_file, index=False)
        logger.info(f"Saved rankings to {rankings_file}")

        # Save top picks with all columns
        top_picks = ranked.head(TOP_N_PICKS)
        top_picks_file = output_dir / f"top_picks_{model_name}.csv"
        top_picks.to_csv(top_picks_file, index=False)
        logger.info(f"Saved top {TOP_N_PICKS} picks to {top_picks_file}")

    # 2. Save feature importance for each model
    for model_name, importance in feature_importance.items():
        importance_file = output_dir / f"feature_importance_{model_name}.csv"

        importance_df = importance.head(FEATURE_IMPORTANCE_TOP_N).to_frame("importance")
        importance_df.to_csv(importance_file)
        logger.info(f"Saved feature importance to {importance_file}")

    # 3. Save evaluation metrics as JSON
    metrics_file = output_dir / "evaluation_metrics.json"

    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"Saved evaluation metrics to {metrics_file}")

    # 4. Create peer comparison Excel file
    try:
        # Get top picks from best model (use first model as default)
        best_model = model_names[0]
        score_col = f"{best_model}_score"

        top_stocks = predictions_df.nlargest(5, score_col)

        # Create Excel writer
        excel_file = output_dir / "peer_comparison_top5.xlsx"

        with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
            # Main comparison sheet
            top_stocks.to_excel(writer, sheet_name="Top Picks", index=False)

            # Feature importance sheet
            if best_model in feature_importance:
                importance_df = feature_importance[best_model].head(20).to_frame("importance")
                importance_df.to_excel(writer, sheet_name="Feature Importance")

            # Metrics sheet
            metrics_df = pd.DataFrame(metrics).T
            metrics_df.to_excel(writer, sheet_name="Model Metrics")

        logger.info(f"Saved peer comparison to {excel_file}")

    except Exception as e:
        logger.error(f"Error creating Excel file: {e}")

    # 5. Create summary report
    summary_file = output_dir / "summary_report.txt"

    with open(summary_file, "w") as f:
        f.write("Stock Picker Experiment Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Run date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Universe size: {len(predictions_df)} stocks\n")
        f.write(f"Models trained: {', '.join(model_names)}\n\n")

        f.write("Model Performance:\n")
        f.write("-" * 50 + "\n")
        for model_name, model_metrics in metrics.items():
            f.write(f"\n{model_name}:\n")
            for metric, value in model_metrics.items():
                f.write(f"  {metric}: {value:.4f}\n")

        f.write("\n" + "=" * 50 + "\n")
        f.write(f"\nTop {TOP_N_PICKS} Picks ({model_names[0]}):\n")
        f.write("-" * 50 + "\n")

        score_col = f"{model_names[0]}_score"
        top = predictions_df.nlargest(TOP_N_PICKS, score_col)[["ticker", score_col, "sector"]]

        for idx, row in top.iterrows():
            f.write(f"{row['ticker']:6s} - Score: {row[score_col]:.4f} - Sector: {row['sector']}\n")

    logger.info(f"Saved summary report to {summary_file}")
    logger.info(f"All outputs saved to {output_dir}")

