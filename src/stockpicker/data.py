"""Data fetching and caching from yfinance."""

import hashlib
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import yfinance as yf

from .config import CACHE_DIR, DEFAULT_BENCHMARK, END_DATE, START_DATE

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _get_cache_path(cache_key: str, cache_type: str = "parquet") -> Path:
    """Generate cache file path from key."""
    file_ext = "parquet" if cache_type == "parquet" else "json"
    return CACHE_DIR / f"{cache_key}.{file_ext}"


def _hash_params(**kwargs) -> str:
    """Create hash from parameters for cache key."""
    param_str = json.dumps(kwargs, sort_keys=True)
    return hashlib.md5(param_str.encode()).hexdigest()


def fetch_price_data(
    tickers: List[str],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Fetch historical price data for list of tickers.

    Args:
        tickers: List of ticker symbols
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format
        use_cache: Whether to use cached data if available

    Returns:
        DataFrame with MultiIndex (Date, Ticker) and columns: Open, High, Low, Close, Volume
    """
    start_date = start_date or START_DATE
    end_date = end_date or END_DATE

    # Create cache key
    cache_key = f"prices_{_hash_params(tickers=sorted(tickers), start=start_date, end=end_date)}"
    cache_path = _get_cache_path(cache_key)

    # Try to load from cache
    if use_cache and cache_path.exists():
        logger.info(f"Loading price data from cache: {cache_path.name}")
        return pd.read_parquet(cache_path)

    # Fetch fresh data
    logger.info(f"Fetching price data for {len(tickers)} tickers from {start_date} to {end_date}")

    try:
        # Download data for all tickers at once
        data = yf.download(
            tickers,
            start=start_date,
            end=end_date,
            auto_adjust=True,  # Adjust for splits and dividends
            progress=False,
            threads=True,
        )

        if data.empty:
            raise ValueError("No data returned from yfinance")

        # Reshape data to have MultiIndex (Date, Ticker)
        if len(tickers) == 1:
            # Single ticker case - yfinance returns single-level columns
            ticker = tickers[0]
            data["Ticker"] = ticker
            data = data.reset_index()
            data = data.set_index(["Date", "Ticker"])
        else:
            # Multiple tickers - yfinance returns MultiIndex columns (metric, ticker)
            # Stack to get (Date, Ticker) as index
            data = data.stack(level=1, future_stack=True)
            data.index.names = ["Date", "Ticker"]

        # Keep only essential columns
        essential_cols = ["Open", "High", "Low", "Close", "Volume"]
        data = data[[col for col in essential_cols if col in data.columns]]

        # Cache the result
        data.to_parquet(cache_path)
        logger.info(f"Cached price data to {cache_path.name}")

        return data

    except Exception as e:
        logger.error(f"Error fetching price data: {e}")
        raise


def fetch_benchmark_data(
    benchmark: str = DEFAULT_BENCHMARK,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    use_cache: bool = True,
) -> pd.Series:
    """
    Fetch benchmark index data.

    Args:
        benchmark: Benchmark ticker (e.g., '^GSPC' for S&P 500)
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format
        use_cache: Whether to use cached data

    Returns:
        Series with Date index and Close prices
    """
    df = fetch_price_data([benchmark], start_date, end_date, use_cache)

    # Extract close prices and return as Series
    close_prices = df.xs(benchmark, level="Ticker")["Close"]

    # Ensure it's a Series (handle case where it might be a single-column DataFrame)
    if isinstance(close_prices, pd.DataFrame):
        close_prices = close_prices.squeeze()

    return close_prices


def get_ticker_prices(
    ticker: str,
    price_data: pd.DataFrame,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Extract price data for a single ticker from multi-ticker DataFrame.

    Args:
        ticker: Ticker symbol
        price_data: Multi-ticker price DataFrame with (Date, Ticker) MultiIndex
        start_date: Optional start date filter
        end_date: Optional end date filter

    Returns:
        DataFrame with Date index and price columns for the ticker
    """
    try:
        df = price_data.xs(ticker, level="Ticker")

        if start_date:
            df = df[df.index >= start_date]
        if end_date:
            df = df[df.index <= end_date]

        return df

    except KeyError:
        logger.warning(f"Ticker {ticker} not found in price data")
        return pd.DataFrame()


def calculate_returns(
    prices: pd.Series,
    windows: List[int] = [21, 63, 126, 252],
) -> pd.DataFrame:
    """
    Calculate returns over multiple time windows.

    Args:
        prices: Series of prices with Date index
        windows: List of lookback windows in trading days

    Returns:
        DataFrame with columns for each return window
    """
    returns = pd.DataFrame(index=prices.index)

    for window in windows:
        col_name = f"return_{window}d"
        returns[col_name] = prices.pct_change(periods=window)

    return returns


def calculate_moving_averages(
    prices: pd.Series,
    windows: List[int] = [50, 200],
) -> pd.DataFrame:
    """
    Calculate simple moving averages.

    Args:
        prices: Series of prices with Date index
        windows: List of MA windows in trading days

    Returns:
        DataFrame with columns for each MA and price deviation from MA
    """
    ma_data = pd.DataFrame(index=prices.index)

    for window in windows:
        ma_col = f"ma_{window}d"
        dev_col = f"price_vs_ma_{window}d"

        ma_data[ma_col] = prices.rolling(window=window).mean()
        ma_data[dev_col] = (prices / ma_data[ma_col] - 1)  # % deviation from MA

    return ma_data


def load_universe(universe_name: str) -> List[str]:
    """
    Load stock universe by name.

    Args:
        universe_name: Name of universe ('SP100', 'SP500', 'CUSTOM')

    Returns:
        List of ticker symbols
    """
    from .config import SP100_TICKERS, CUSTOM_UNIVERSE_FILE

    if universe_name.upper() == "SP100":
        return SP100_TICKERS

    elif universe_name.upper() == "SP500":
        # For SP500, we'd need to fetch the list (simplified for MVP)
        logger.warning("SP500 universe not fully implemented, using SP100 instead")
        return SP100_TICKERS

    elif universe_name.upper() == "CUSTOM":
        # Load from CSV file
        if CUSTOM_UNIVERSE_FILE.exists():
            df = pd.read_csv(CUSTOM_UNIVERSE_FILE)
            if "ticker" in df.columns:
                return df["ticker"].tolist()
            else:
                return df.iloc[:, 0].tolist()
        else:
            raise FileNotFoundError(f"Custom universe file not found: {CUSTOM_UNIVERSE_FILE}")

    else:
        # Assume it's a comma-separated list
        return [t.strip() for t in universe_name.split(",")]


def fetch_fundamentals(ticker: str, use_cache: bool = True) -> Dict:
    """
    Fetch fundamental data for a single ticker.

    Args:
        ticker: Ticker symbol
        use_cache: Whether to use cached data (expires after 24 hours)

    Returns:
        Dictionary with fundamental metrics
    """
    cache_key = f"fundamentals_{ticker}"
    cache_path = _get_cache_path(cache_key, cache_type="json")

    # Check cache age (expire after 24 hours)
    if use_cache and cache_path.exists():
        cache_age = datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime)
        if cache_age < timedelta(hours=24):
            logger.debug(f"Loading fundamentals for {ticker} from cache")
            with open(cache_path, "r") as f:
                return json.load(f)

    # Fetch fresh data
    logger.info(f"Fetching fundamentals for {ticker}")

    try:
        stock = yf.Ticker(ticker)
        info = stock.info

        # Extract key metrics (handle missing data gracefully)
        fundamentals = {
            "ticker": ticker,
            "fetched_at": datetime.now().isoformat(),
            # Valuation metrics
            "market_cap": info.get("marketCap"),
            "enterprise_value": info.get("enterpriseValue"),
            "trailing_pe": info.get("trailingPE"),
            "forward_pe": info.get("forwardPE"),
            "price_to_book": info.get("priceToBook"),
            "price_to_sales": info.get("priceToSalesTrailing12Months"),
            "peg_ratio": info.get("pegRatio"),
            # Growth metrics
            "revenue_growth": info.get("revenueGrowth"),
            "earnings_growth": info.get("earningsGrowth"),
            # Quality/Risk metrics
            "return_on_equity": info.get("returnOnEquity"),
            "return_on_assets": info.get("returnOnAssets"),
            "debt_to_equity": info.get("debtToEquity"),
            "current_ratio": info.get("currentRatio"),
            "quick_ratio": info.get("quickRatio"),
            # Profitability
            "gross_margin": info.get("grossMargins"),
            "operating_margin": info.get("operatingMargins"),
            "profit_margin": info.get("profitMargins"),
            "ebitda": info.get("ebitda"),
            # Cash flow
            "free_cash_flow": info.get("freeCashflow"),
            "operating_cash_flow": info.get("operatingCashflow"),
            # Other
            "beta": info.get("beta"),
            "dividend_yield": info.get("dividendYield"),
            "shares_outstanding": info.get("sharesOutstanding"),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
        }

        # Cache the result
        with open(cache_path, "w") as f:
            json.dump(fundamentals, f, indent=2)

        return fundamentals

    except Exception as e:
        logger.error(f"Error fetching fundamentals for {ticker}: {e}")
        # Return empty dict with ticker
        return {"ticker": ticker, "error": str(e)}


def fetch_all_fundamentals(
    tickers: List[str],
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Fetch fundamentals for multiple tickers.

    Args:
        tickers: List of ticker symbols
        use_cache: Whether to use cached data

    Returns:
        DataFrame with tickers as index and fundamental metrics as columns
    """
    fundamentals_list = []

    for ticker in tickers:
        try:
            fund = fetch_fundamentals(ticker, use_cache)
            fundamentals_list.append(fund)
        except Exception as e:
            logger.warning(f"Skipping {ticker} due to error: {e}")
            continue

    df = pd.DataFrame(fundamentals_list)

    if not df.empty and "ticker" in df.columns:
        df = df.set_index("ticker")

    return df


def get_historical_fundamentals(
    tickers: List[str],
    dates: Optional[List[str]] = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Get historical fundamentals for tickers at specific dates.

    NOTE: For MVP, this uses CURRENT fundamentals as a proxy for historical.
    This is a simplification - in production, you'd want historical fundamental data.

    Args:
        tickers: List of ticker symbols
        dates: List of dates (for MVP, ignored - uses current data)
        use_cache: Whether to use cached data

    Returns:
        DataFrame with (ticker, date) MultiIndex and fundamental metrics
    """
    logger.warning(
        "Using current fundamentals as proxy for historical data (MVP simplification)"
    )

    # Fetch current fundamentals
    current_funds = fetch_all_fundamentals(tickers, use_cache)

    if dates is None:
        # Return as-is with today's date
        current_funds["date"] = datetime.now().date()
        current_funds = current_funds.reset_index().set_index(["ticker", "date"])
    else:
        # Replicate for each date (MVP approximation)
        dfs = []
        for date in dates:
            df = current_funds.copy()
            df["date"] = pd.to_datetime(date).date()
            df = df.reset_index().set_index(["ticker", "date"])
            dfs.append(df)

        current_funds = pd.concat(dfs)

    return current_funds
