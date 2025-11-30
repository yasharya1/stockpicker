"""CLI entry point for stock picker framework."""

import argparse
import logging
import sys
from pathlib import Path

from .config import RESULTS_DIR
from .data import load_universe
from .experiment import run_experiment, generate_outputs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Stock Picker ML Framework - Quantitative stock selection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default S&P 100 universe and XGBoost
  python -m stockpicker

  # Run with custom universe and multiple models
  python -m stockpicker --universe SP100 --models xgboost lightgbm rf

  # Run classification task
  python -m stockpicker --task classification --models logistic xgboost

  # Run regression task to predict excess returns
  python -m stockpicker --task regression --models ridge xgboost

  # Custom ticker list
  python -m stockpicker --universe "AAPL,MSFT,GOOGL,TSLA" --models xgboost
        """
    )

    parser.add_argument(
        "--universe",
        type=str,
        default="SP100",
        help="Stock universe: SP100, SP500, CUSTOM, or comma-separated tickers (default: SP100)"
    )

    parser.add_argument(
        "--models",
        nargs="+",
        default=["xgboost"],
        choices=["logistic", "ridge", "xgboost", "lightgbm", "rf"],
        help="Models to train (default: xgboost)"
    )

    parser.add_argument(
        "--task",
        type=str,
        default="classification",
        choices=["classification", "regression"],
        help="Task type: classification (predict outperformance) or regression (predict returns)"
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(RESULTS_DIR),
        help=f"Output directory for results (default: {RESULTS_DIR})"
    )

    parser.add_argument(
        "--no-outputs",
        action="store_true",
        help="Skip generating output files (only run experiment)"
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Print header
    print("=" * 70)
    print("Stock Picker ML Framework")
    print("=" * 70)
    print()

    try:
        # Load universe
        logger.info(f"Loading universe: {args.universe}")
        universe = load_universe(args.universe)

        print(f"Universe: {args.universe} ({len(universe)} stocks)")
        print(f"Models: {', '.join(args.models)}")
        print(f"Task: {args.task}")
        print(f"Output directory: {args.output_dir}")
        print()

        # Run experiment
        logger.info("Starting experiment...")
        print("-" * 70)

        results = run_experiment(
            universe=universe,
            models=args.models,
            task=args.task,
            output_dir=Path(args.output_dir),
        )

        print("-" * 70)
        print()

        # Print summary
        print("Experiment completed successfully!")
        print()
        print("Model Performance:")
        for model_name, metrics in results["results"].items():
            print(f"\n{model_name}:")
            for metric, value in metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    print(f"  {metric}: {value:.4f}")
                else:
                    print(f"  {metric}: {value}")

        # Show top predictions
        predictions = results["predictions"]

        if not predictions.empty:
            print()
            print("=" * 70)
            print("Top 10 Stock Picks (by first model):")
            print("=" * 70)

            # Get first model's score column
            score_cols = [c for c in predictions.columns if c.endswith("_score")]

            if score_cols:
                score_col = score_cols[0]
                top10 = predictions.nlargest(10, score_col)

                print(f"{'Rank':<6} {'Ticker':<8} {'Score':<10} {'Sector':<20}")
                print("-" * 70)

                for idx, (_, row) in enumerate(top10.iterrows(), 1):
                    ticker = row.get("ticker", "N/A")
                    score = row.get(score_col, 0)
                    sector = row.get("sector", "N/A")
                    print(f"{idx:<6} {ticker:<8} {score:<10.4f} {sector:<20}")

        # Generate outputs
        if not args.no_outputs:
            print()
            print("=" * 70)
            print("Generating output files...")
            generate_outputs(results)
            print(f"\nAll outputs saved to: {args.output_dir}")

        print()
        print("=" * 70)
        print("Done!")
        print("=" * 70)

    except Exception as e:
        logger.error(f"Error running experiment: {e}", exc_info=True)
        print(f"\nError: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
