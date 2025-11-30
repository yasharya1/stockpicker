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


def compute_valuation_features(
    fundamentals: Dict,
    sector_medians: Optional[Dict] = None,
) -> Dict[str, float]:
    """
    Compute valuation features from fundamental data.

    Args:
        fundamentals: Dictionary with fundamental metrics for a ticker
        sector_medians: Optional dict with sector median values for relative metrics

    Returns:
        Dictionary of valuation features
    """
    features = {}

    # Basic valuation ratios
    features["valuation_pe_trailing"] = fundamentals.get("trailing_pe")
    features["valuation_pe_forward"] = fundamentals.get("forward_pe")
    features["valuation_pb"] = fundamentals.get("price_to_book")
    features["valuation_ps"] = fundamentals.get("price_to_sales")
    features["valuation_peg"] = fundamentals.get("peg_ratio")

    # EV-based metrics
    ev = fundamentals.get("enterprise_value")
    ebitda = fundamentals.get("ebitda")
    market_cap = fundamentals.get("market_cap")

    if ev and ebitda and ebitda > 0:
        features["valuation_ev_ebitda"] = ev / ebitda
    else:
        features["valuation_ev_ebitda"] = None

    if ev and market_cap and market_cap > 0:
        features["valuation_ev_mc_ratio"] = ev / market_cap
    else:
        features["valuation_ev_mc_ratio"] = None

    # FCF yield
    fcf = fundamentals.get("free_cash_flow")
    if fcf and market_cap and market_cap > 0:
        features["valuation_fcf_yield"] = fcf / market_cap
    else:
        features["valuation_fcf_yield"] = None

    # Sector-relative metrics
    if sector_medians:
        sector = fundamentals.get("sector")
        if sector and sector in sector_medians:
            sector_pe = sector_medians[sector].get("trailing_pe")
            stock_pe = fundamentals.get("trailing_pe")

            if sector_pe and stock_pe and sector_pe > 0:
                features["valuation_pe_vs_sector"] = stock_pe / sector_pe - 1
            else:
                features["valuation_pe_vs_sector"] = None
        else:
            features["valuation_pe_vs_sector"] = None
    else:
        features["valuation_pe_vs_sector"] = None

    return features


def compute_growth_features(fundamentals: Dict, price_history: Optional[pd.DataFrame] = None) -> Dict[str, float]:
    """
    Compute growth-related features.

    Args:
        fundamentals: Dictionary with fundamental metrics for a ticker
        price_history: Optional DataFrame with historical prices for computing historical growth

    Returns:
        Dictionary of growth features
    """
    features = {}

    # Growth rates from fundamentals
    features["growth_revenue"] = fundamentals.get("revenue_growth")
    features["growth_earnings"] = fundamentals.get("earnings_growth")

    # Margin metrics (current level - trends require historical data)
    features["growth_gross_margin"] = fundamentals.get("gross_margin")
    features["growth_operating_margin"] = fundamentals.get("operating_margin")
    features["growth_profit_margin"] = fundamentals.get("profit_margin")

    # For MVP, we can't compute margin trends without historical fundamentals
    # This would be added with proper historical data
    features["growth_margin_trend"] = None

    return features


def compute_quality_features(fundamentals: Dict, price_history: Optional[pd.DataFrame] = None) -> Dict[str, float]:
    """
    Compute quality and risk features.

    Args:
        fundamentals: Dictionary with fundamental metrics for a ticker
        price_history: Optional DataFrame with historical prices

    Returns:
        Dictionary of quality features
    """
    features = {}

    # Profitability metrics
    features["quality_roe"] = fundamentals.get("return_on_equity")
    features["quality_roa"] = fundamentals.get("return_on_assets")

    # Calculate ROIC approximation
    # ROIC ≈ EBITDA * (1 - tax_rate) / (Debt + Equity)
    # Simplified: use ROE as proxy for now (proper ROIC requires more data)
    roe = fundamentals.get("return_on_equity")
    features["quality_roic_proxy"] = roe  # Simplified for MVP

    # Leverage and liquidity
    features["quality_debt_to_equity"] = fundamentals.get("debt_to_equity")
    features["quality_current_ratio"] = fundamentals.get("current_ratio")
    features["quality_quick_ratio"] = fundamentals.get("quick_ratio")

    # Risk metrics
    features["quality_beta"] = fundamentals.get("beta")

    # Earnings stability/volatility
    # For MVP, we can't compute this without historical quarterly data
    # Would require historical EPS data
    features["quality_earnings_volatility"] = None

    # Dividend yield (quality indicator for some strategies)
    features["quality_dividend_yield"] = fundamentals.get("dividend_yield")

    return features


# Placeholder for DCF features (will be added in Step 8)
