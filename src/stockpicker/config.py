"""Configuration constants for the stock picker framework."""

from datetime import datetime, timedelta
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
OUTPUT_DIR = PROJECT_ROOT / "output"
RESULTS_DIR = OUTPUT_DIR / "results"

# Ensure directories exist
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Data fetching parameters
DEFAULT_BENCHMARK = "^GSPC"  # S&P 500 index
LOOKBACK_YEARS = 5  # How many years of historical data to fetch
FORWARD_HORIZON_MONTHS = 12  # Prediction horizon in months

# Date ranges for training
# Calculate dates relative to today
TODAY = datetime.now().date()
END_DATE = TODAY.strftime("%Y-%m-%d")
START_DATE = (TODAY - timedelta(days=365 * LOOKBACK_YEARS)).strftime("%Y-%m-%d")
TRAIN_TEST_SPLIT_DATE = "2022-01-01"  # Time-based split for training/testing

# Labeling parameters
OUTPERFORMANCE_THRESHOLD = 0.05  # 5% excess return for classification label
MIN_FUTURE_DATA_DAYS = 250  # Minimum trading days needed for forward returns (approx 1 year)

# Feature engineering
MOVING_AVERAGE_WINDOWS = [50, 200]  # Days for moving averages
RETURN_WINDOWS = [21, 63, 126, 252]  # Days for returns (1M, 3M, 6M, 12M approx)

# DCF parameters (simplified model)
DCF_TERMINAL_GROWTH = 0.025  # 2.5% perpetual growth rate
DCF_WACC = 0.10  # 10% discount rate (simplified)
DCF_PROJECTION_YEARS = 5  # Years to project cash flows

# Model parameters
RANDOM_STATE = 42  # For reproducibility
TEST_SIZE = 0.3  # If using random split (not recommended for time series)
MIN_SAMPLES_PER_CLASS = 10  # Minimum samples needed to train classifier

# Data quality thresholds
MAX_MISSING_FEATURES_PCT = 0.20  # Drop stocks with > 20% missing features
MIN_PRICE = 1.0  # Minimum stock price to avoid penny stocks
MIN_MARKET_CAP = 100_000_000  # $100M minimum market cap

# Model configurations
MODEL_CONFIGS = {
    "logistic": {
        "C": 1.0,
        "max_iter": 1000,
        "random_state": RANDOM_STATE,
    },
    "ridge": {
        "alpha": 1.0,
        "random_state": RANDOM_STATE,
    },
    "xgboost": {
        "n_estimators": 100,
        "max_depth": 4,
        "learning_rate": 0.1,
        "random_state": RANDOM_STATE,
        "eval_metric": "logloss",
    },
    "lightgbm": {
        "n_estimators": 100,
        "num_leaves": 31,
        "learning_rate": 0.1,
        "random_state": RANDOM_STATE,
        "verbose": -1,
    },
    "rf": {
        "n_estimators": 100,
        "max_depth": 6,
        "random_state": RANDOM_STATE,
    },
}

# Stock universe definitions
# S&P 100 stocks (subset for faster testing)
SP100_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "BRK.B", "UNH", "XOM",
    "JNJ", "V", "PG", "MA", "HD", "CVX", "MRK", "ABBV", "PEP", "COST",
    "AVGO", "KO", "TMO", "MCD", "CSCO", "ACN", "ABT", "WMT", "DHR", "ADBE",
    "CRM", "NFLX", "NKE", "TXN", "BAC", "DIS", "AMD", "PM", "ORCL", "VZ",
    "CMCSA", "QCOM", "NEE", "COP", "UPS", "RTX", "INTC", "LOW", "HON", "INTU",
    "UNP", "AMGN", "PFE", "SPGI", "AMAT", "T", "CVS", "BMY", "GE", "DE",
    "CAT", "BA", "LMT", "SCHW", "MDT", "GS", "AXP", "GILD", "IBM", "MMM",
    "ADI", "AMT", "BLK", "SYK", "ISRG", "VRTX", "CB", "BKNG", "TJX", "MO",
    "C", "ZTS", "CI", "REGN", "PLD", "MDLZ", "LRCX", "SO", "DUK", "BSX",
    "NOC", "TMUS", "USB", "EOG", "SLB", "HUM", "BDX", "MS", "PNC", "MMC",
]

# Alternative universes can be loaded from CSV
CUSTOM_UNIVERSE_FILE = DATA_DIR / "custom_universe.csv"

# Output settings
TOP_N_PICKS = 10  # Number of top picks to highlight in output
FEATURE_IMPORTANCE_TOP_N = 20  # Top N features to display
