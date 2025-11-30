# Stock Picker ML Framework

A quantitative stock selection framework using machine learning to identify outperforming stocks based on fundamentals, technicals, and DCF analysis.

## Overview

This framework uses tree-based ML models (XGBoost, LightGBM, Random Forest) along with baseline models (Logistic/Ridge Regression) to:
- **Classify** stocks as likely to outperform vs underperform relative to benchmark
- **Predict** expected excess returns over a forward horizon
- **Rank** stocks by predicted performance for investment decisions

The system is designed for equity research competitions and quantitative stock screening.

## Features

### Data Pipeline
- Fetches historical prices and fundamentals from **yfinance** (Yahoo Finance)
- Caches data locally to avoid repeated API calls
- Supports flexible stock universes (S&P 100, S&P 500, custom lists)

### Feature Engineering (~30 features)
- **Valuation**: P/E, P/B, EV/EBITDA, FCF yield, sector-relative metrics
- **Growth**: Revenue growth, earnings growth, margin metrics
- **Quality**: ROE, ROIC, debt ratios, liquidity ratios
- **Momentum**: Returns over multiple windows, price vs moving averages, relative returns
- **DCF**: Simplified automated DCF model with intrinsic value estimates

### Models
- **Baseline**: Logistic Regression, Ridge Regression
- **Tree-based**: XGBoost, LightGBM, Random Forest
- Both classification (predict outperformance) and regression (predict returns) supported

### Outputs
- Ranked stock lists with scores
- Top N picks with detailed features
- Feature importance analysis
- Excel comparison sheets
- Model performance metrics

## Installation

### Prerequisites
- Python 3.9+
- pip or conda

### Setup

1. Clone or navigate to this repository:
```bash
cd stockpicker
```

2. Install the package with dependencies:
```bash
pip install -e .
```

Or install with development tools:
```bash
pip install -e ".[dev]"
```

## Quick Start

### Basic Usage

Run with default settings (S&P 100, XGBoost model):
```bash
python -m stockpicker
```

### Common Use Cases

**Train multiple models:**
```bash
python -m stockpicker --models xgboost lightgbm rf
```

**Classification task (predict which stocks will outperform):**
```bash
python -m stockpicker --task classification --models logistic xgboost
```

**Regression task (predict excess returns):**
```bash
python -m stockpicker --task regression --models ridge xgboost
```

**Custom stock list:**
```bash
python -m stockpicker --universe "AAPL,MSFT,GOOGL,AMZN,TSLA,NVDA" --models xgboost
```

**Specify output directory:**
```bash
python -m stockpicker --output-dir ./my_results --models xgboost lightgbm
```

## Output Files

After running an experiment, you'll find these files in the output directory (`output/results/` by default):

- **`rankings_{model}.csv`** - All stocks ranked by predicted score
- **`top_picks_{model}.csv`** - Top 10 picks with all features
- **`feature_importance_{model}.csv`** - Most important features for the model
- **`evaluation_metrics.json`** - Model performance metrics (accuracy, precision, etc.)
- **`peer_comparison_top5.xlsx`** - Excel workbook with top 5 stocks, features, and metrics
- **`summary_report.txt`** - Human-readable summary

## Configuration

Key settings can be modified in `src/stockpicker/config.py`:

- `DEFAULT_BENCHMARK` - Benchmark index (default: S&P 500)
- `LOOKBACK_YEARS` - Years of historical data to fetch
- `FORWARD_HORIZON_MONTHS` - Prediction horizon (default: 12 months)
- `OUTPERFORMANCE_THRESHOLD` - Threshold for classification labels (default: 5%)
- `TRAIN_TEST_SPLIT_DATE` - Date for train/test split
- Model hyperparameters in `MODEL_CONFIGS`

## Project Structure

```
stockpicker/
├── src/stockpicker/
│   ├── __init__.py
│   ├── __main__.py         # CLI entry point
│   ├── config.py           # Configuration constants
│   ├── data.py             # Data fetching from yfinance
│   ├── features.py         # Feature engineering
│   ├── models.py           # ML model wrappers
│   └── experiment.py       # Orchestration pipeline
├── tests/                  # Unit tests
├── data/cache/             # Cached data (gitignored)
├── output/results/         # Results (gitignored)
├── pyproject.toml          # Package configuration
└── README.md
```

## Using as a Library

You can also use the framework programmatically:

```python
from stockpicker.data import load_universe
from stockpicker.experiment import run_experiment, generate_outputs

# Load stock universe
universe = load_universe("SP100")

# Run experiment
results = run_experiment(
    universe=universe,
    models=["xgboost", "lightgbm"],
    task="classification"
)

# Generate output files
generate_outputs(results)

# Access results
predictions = results["predictions"]
top_10 = predictions.nlargest(10, "xgboost_score")
print(top_10[["ticker", "xgboost_score", "sector"]])
```

## Workflow for Competitions

1. **Pre-competition**: Train and validate models on historical data
   ```bash
   python -m stockpicker --models xgboost lightgbm rf
   ```

2. **When case is received**: Adapt universe to case constraints
   ```bash
   python -m stockpicker --universe "TICKER1,TICKER2,..." --models xgboost
   ```

3. **Review outputs**: Check `top_picks_xgboost.csv` and `peer_comparison_top5.xlsx`

4. **Manual selection**: Apply qualitative filters to top-ranked stocks

5. **Build detailed DCF**: Use the framework's rough DCF as starting point, refine in Excel

## MVP Limitations & Future Enhancements

### Current Limitations
- Uses **current fundamentals** as proxy for historical (yfinance limitation)
- Single train/test split (not rolling window validation)
- Simplified DCF model (constant WACC, generic assumptions)
- No hyperparameter tuning

### Planned Enhancements
- Integrate proper historical fundamentals data source
- Rolling time-window cross-validation
- Automated hyperparameter tuning (GridSearchCV)
- More sophisticated DCF with company-specific assumptions
- Sector-specific models
- Ensemble methods

## Troubleshooting

**Issue: "No data returned from yfinance"**
- Check internet connection
- Verify ticker symbols are valid
- Some tickers may not have complete data

**Issue: "Too many missing features"**
- Some stocks lack fundamental data in yfinance
- Adjust `MAX_MISSING_FEATURES_PCT` in config.py
- Use a larger universe to have more valid stocks

**Issue: "Not enough future data for labels"**
- Adjust `TRAIN_TEST_SPLIT_DATE` to earlier date
- Reduce `FORWARD_HORIZON_MONTHS` if needed

## Development

Run tests:
```bash
pytest tests/
```

Format code:
```bash
black src/
```

## License

MIT License - see LICENSE file for details

## Contributing

Contributions welcome! Please open an issue or submit a pull request.
