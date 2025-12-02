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

    # Use close prices - ensure it's a Series
    close_prices = prices["Close"]
    if isinstance(close_prices, pd.DataFrame):
        close_prices = close_prices.squeeze()  # Convert single-column DataFrame to Series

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


def compute_dcf_features(
    fundamentals: Dict,
    current_price: Optional[float] = None,
) -> Dict[str, float]:
    """
    Compute simplified DCF valuation features.

    Simplified model:
    - Use FCF as starting point
    - Project 5 years with growth rate
    - Terminal value with perpetual growth
    - Discount at WACC

    Args:
        fundamentals: Dictionary with fundamental metrics
        current_price: Current stock price

    Returns:
        Dictionary of DCF features
    """
    features = {}

    fcf = fundamentals.get("free_cash_flow")
    shares = fundamentals.get("shares_outstanding")
    revenue_growth = fundamentals.get("revenue_growth")

    if not fcf or not shares or shares == 0:
        features["dcf_intrinsic_value_per_share"] = None
        features["dcf_upside_pct"] = None
        features["dcf_value_tier"] = None
        return features

    # Estimate growth rate (use revenue growth if available, else conservative 5%)
    if revenue_growth and revenue_growth > -0.5:  # Sanity check
        growth_rate = min(revenue_growth, 0.25)  # Cap at 25% for reasonableness
    else:
        growth_rate = 0.05  # Default 5%

    # Project FCF for DCF_PROJECTION_YEARS
    projected_fcf = []
    current_fcf = fcf

    for year in range(DCF_PROJECTION_YEARS):
        current_fcf = current_fcf * (1 + growth_rate)
        projected_fcf.append(current_fcf)

    # Calculate terminal value
    terminal_fcf = projected_fcf[-1] * (1 + DCF_TERMINAL_GROWTH)
    terminal_value = terminal_fcf / (DCF_WACC - DCF_TERMINAL_GROWTH)

    # Discount cash flows to present value
    pv_fcf = sum([cf / ((1 + DCF_WACC) ** (i + 1)) for i, cf in enumerate(projected_fcf)])
    pv_terminal = terminal_value / ((1 + DCF_WACC) ** DCF_PROJECTION_YEARS)

    # Total enterprise value
    enterprise_value = pv_fcf + pv_terminal

    # Intrinsic value per share (simplified - not accounting for debt/cash)
    intrinsic_value_per_share = enterprise_value / shares

    features["dcf_intrinsic_value_per_share"] = intrinsic_value_per_share

    # Upside percentage
    if current_price and current_price > 0:
        upside_pct = (intrinsic_value_per_share / current_price) - 1
        features["dcf_upside_pct"] = upside_pct

        # Value tier classification
        if upside_pct > 0.50:  # >50% upside
            features["dcf_value_tier"] = 4  # Deep value
        elif upside_pct > 0.20:  # 20-50% upside
            features["dcf_value_tier"] = 3  # Value
        elif upside_pct > -0.10:  # -10% to 20% upside
            features["dcf_value_tier"] = 2  # Fair
        else:  # <-10% (overvalued)
            features["dcf_value_tier"] = 1  # Expensive
    else:
        features["dcf_upside_pct"] = None
        features["dcf_value_tier"] = None

    return features


def compute_all_features(
    ticker: str,
    price_data: pd.DataFrame,
    fundamentals: Dict,
    benchmark_prices: Optional[pd.Series] = None,
    sector_medians: Optional[Dict] = None,
    as_of_date: Optional[str] = None,
) -> pd.Series:
    """
    Compute all features for a ticker.

    Args:
        ticker: Ticker symbol
        price_data: Multi-ticker price DataFrame
        fundamentals: Fundamental data dictionary for ticker
        benchmark_prices: Benchmark price series
        sector_medians: Sector median values
        as_of_date: Compute features as of this date

    Returns:
        Series with all features
    """
    all_features = {}

    # Get current price
    ticker_prices = get_ticker_prices(ticker, price_data)
    if as_of_date and not ticker_prices.empty:
        ticker_prices = ticker_prices[ticker_prices.index <= as_of_date]

    current_price = ticker_prices["Close"].iloc[-1] if not ticker_prices.empty else None

    # Compute each feature category
    momentum = compute_momentum_features(ticker, price_data, benchmark_prices, as_of_date)
    valuation = compute_valuation_features(fundamentals, sector_medians)
    growth = compute_growth_features(fundamentals, ticker_prices)
    quality = compute_quality_features(fundamentals, ticker_prices)
    dcf = compute_dcf_features(fundamentals, current_price)

    # Combine all features
    all_features.update(momentum)
    all_features.update(valuation)
    all_features.update(growth)
    all_features.update(quality)
    all_features.update(dcf)

    # Add meta features
    all_features["ticker"] = ticker
    all_features["current_price"] = current_price
    all_features["market_cap"] = fundamentals.get("market_cap")
    all_features["sector"] = fundamentals.get("sector")

    return pd.Series(all_features)


def compute_labels(
    ticker: str,
    current_date: str,
    price_data: pd.DataFrame,
    benchmark_prices: pd.Series,
    forward_months: int = 12,
    outperformance_threshold: float = 0.05,
) -> Dict[str, float]:
    """
    Compute forward-looking labels for model training.

    Args:
        ticker: Ticker symbol
        current_date: Date to compute labels from
        price_data: Multi-ticker price DataFrame
        benchmark_prices: Benchmark price series
        forward_months: Number of months to look ahead (default 12)
        outperformance_threshold: Threshold for binary classification (default 5%)

    Returns:
        Dictionary with label values:
        - future_return: Stock return over forward period
        - benchmark_return: Benchmark return over same period
        - excess_return: Difference (stock - benchmark)
        - outperformed: Binary (1 if excess_return > threshold, else 0)
    """
    labels = {
        "future_return": None,
        "benchmark_return": None,
        "excess_return": None,
        "outperformed": None,
    }

    # Get stock prices
    ticker_prices = get_ticker_prices(ticker, price_data)

    if ticker_prices.empty:
        logger.warning(f"No price data for {ticker}")
        return labels

    # Filter to get current date and forward period
    current_date_dt = pd.to_datetime(current_date)
    ticker_prices = ticker_prices[ticker_prices.index >= current_date_dt]

    if ticker_prices.empty:
        return labels

    # Approximate forward date (forward_months * 21 trading days)
    forward_days = forward_months * 21

    if len(ticker_prices) <= forward_days:
        # Not enough future data
        return labels

    # Get prices
    current_price = ticker_prices["Close"].iloc[0]
    future_price = ticker_prices["Close"].iloc[forward_days]

    # Calculate stock return
    stock_return = (future_price / current_price) - 1
    labels["future_return"] = stock_return

    # Calculate benchmark return
    benchmark_aligned = benchmark_prices[benchmark_prices.index >= current_date_dt]

    if len(benchmark_aligned) > forward_days:
        bench_current = benchmark_aligned.iloc[0]
        bench_future = benchmark_aligned.iloc[forward_days]
        bench_return = (bench_future / bench_current) - 1
        labels["benchmark_return"] = bench_return

        # Calculate excess return
        excess = stock_return - bench_return
        labels["excess_return"] = excess

        # Binary label
        labels["outperformed"] = 1 if excess > outperformance_threshold else 0

    return labels
