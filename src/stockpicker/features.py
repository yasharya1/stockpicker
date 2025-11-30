"""Feature engineering for stock selection."""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import (
    DEFAULT_BENCHMARK,
    MOVING_AVERAGE_WINDOWS,
    RETURN_WINDOWS,
    DCF_TERMINAL_GROWTH,
    DCF_WACC,
    DCF_PROJECTION_YEARS,
)
from .data import (
    calculate_moving_averages,
    calculate_returns,
    fetch_benchmark_data,
    get_ticker_prices,
)

logger = logging.getLogger(__name__)


def compute_momentum_features(
    ticker: str,
    price_data: pd.DataFrame,
    benchmark_prices: Optional[pd.Series] = None,
    as_of_date: Optional[str] = None,
) -> Dict[str, float]:
    """
    Compute momentum and technical features for a stock.

    Args:
        ticker: Ticker symbol
        price_data: Multi-ticker DataFrame with (Date, Ticker) MultiIndex
        benchmark_prices: Series with benchmark prices (Date index)
        as_of_date: Compute features as of this date (defaults to last available)

    Returns:
        Dictionary of momentum features
    """
    features = {}

    # Get prices for this ticker
    prices = get_ticker_prices(ticker, price_data)

    if prices.empty:
        logger.warning(f"No price data for {ticker}")
        return features

    # Filter up to as_of_date if specified
    if as_of_date:
        prices = prices[prices.index <= as_of_date]

    if prices.empty:
        return features

    # Use close prices
    close_prices = prices["Close"]

    # Calculate returns over different windows
    returns = calculate_returns(close_prices, windows=RETURN_WINDOWS)

    # Get the most recent values (as of as_of_date or last available)
    latest_returns = returns.iloc[-1]

    for col in returns.columns:
        features[f"momentum_{col}"] = latest_returns[col]

    # Calculate moving averages and deviations
    ma_data = calculate_moving_averages(close_prices, windows=MOVING_AVERAGE_WINDOWS)
    latest_ma = ma_data.iloc[-1]

    for window in MOVING_AVERAGE_WINDOWS:
        dev_col = f"price_vs_ma_{window}d"
        features[f"momentum_{dev_col}"] = latest_ma[dev_col]

    # Relative returns vs benchmark (if provided)
    if benchmark_prices is not None:
        # Align dates
        aligned = pd.DataFrame({"stock": close_prices, "benchmark": benchmark_prices})
        aligned = aligned.dropna()

        if len(aligned) > 0:
            # Calculate relative returns
            for window in RETURN_WINDOWS:
                if len(aligned) > window:
                    stock_ret = (aligned["stock"].iloc[-1] / aligned["stock"].iloc[-window - 1]) - 1
                    bench_ret = (
                        aligned["benchmark"].iloc[-1] / aligned["benchmark"].iloc[-window - 1]
                    ) - 1
                    rel_ret = stock_ret - bench_ret

                    features[f"momentum_relative_return_{window}d"] = rel_ret

    return features


# Placeholder for other feature categories (will be added in Steps 6-8)
