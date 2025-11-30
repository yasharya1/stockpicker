"""Tests for feature engineering functions."""

import pandas as pd
import pytest

from stockpicker.features import (
    compute_valuation_features,
    compute_growth_features,
    compute_quality_features,
    compute_dcf_features,
)


def test_valuation_features_basic():
    """Test basic valuation feature computation."""
    fundamentals = {
        "trailing_pe": 20.0,
        "forward_pe": 18.0,
        "price_to_book": 3.5,
        "price_to_sales": 2.0,
        "enterprise_value": 1_000_000_000,
        "ebitda": 100_000_000,
        "market_cap": 800_000_000,
        "free_cash_flow": 50_000_000,
    }

    features = compute_valuation_features(fundamentals)

    # Check that features are computed
    assert features["valuation_pe_trailing"] == 20.0
    assert features["valuation_pe_forward"] == 18.0
    assert features["valuation_pb"] == 3.5

    # Check calculated features
    assert features["valuation_ev_ebitda"] == 10.0
    assert features["valuation_fcf_yield"] == pytest.approx(0.0625)


def test_valuation_features_missing_data():
    """Test valuation features handle missing data gracefully."""
    fundamentals = {
        "trailing_pe": None,
        "forward_pe": 18.0,
    }

    features = compute_valuation_features(fundamentals)

    assert features["valuation_pe_trailing"] is None
    assert features["valuation_pe_forward"] == 18.0


def test_growth_features():
    """Test growth feature computation."""
    fundamentals = {
        "revenue_growth": 0.15,
        "earnings_growth": 0.20,
        "gross_margin": 0.40,
        "operating_margin": 0.25,
        "profit_margin": 0.15,
    }

    features = compute_growth_features(fundamentals)

    assert features["growth_revenue"] == 0.15
    assert features["growth_earnings"] == 0.20
    assert features["growth_gross_margin"] == 0.40


def test_quality_features():
    """Test quality feature computation."""
    fundamentals = {
        "return_on_equity": 0.20,
        "return_on_assets": 0.10,
        "debt_to_equity": 0.5,
        "current_ratio": 2.0,
        "beta": 1.2,
        "dividend_yield": 0.02,
    }

    features = compute_quality_features(fundamentals)

    assert features["quality_roe"] == 0.20
    assert features["quality_roa"] == 0.10
    assert features["quality_debt_to_equity"] == 0.5
    assert features["quality_beta"] == 1.2


def test_dcf_features_basic():
    """Test DCF feature computation."""
    fundamentals = {
        "free_cash_flow": 100_000_000,
        "shares_outstanding": 10_000_000,
        "revenue_growth": 0.10,
    }

    current_price = 50.0

    features = compute_dcf_features(fundamentals, current_price)

    # Should compute intrinsic value
    assert features["dcf_intrinsic_value_per_share"] is not None
    assert features["dcf_upside_pct"] is not None
    assert features["dcf_value_tier"] is not None

    # Intrinsic value should be positive
    assert features["dcf_intrinsic_value_per_share"] > 0


def test_dcf_features_missing_data():
    """Test DCF handles missing data."""
    fundamentals = {
        "free_cash_flow": None,
        "shares_outstanding": 10_000_000,
    }

    features = compute_dcf_features(fundamentals, 50.0)

    # Should return None for all DCF features
    assert features["dcf_intrinsic_value_per_share"] is None
    assert features["dcf_upside_pct"] is None


def test_dcf_value_tiers():
    """Test DCF value tier classification."""
    fundamentals = {
        "free_cash_flow": 100_000_000,
        "shares_outstanding": 10_000_000,
        "revenue_growth": 0.10,
    }

    # Test different price scenarios
    # High price (overvalued) - tier 1
    features_expensive = compute_dcf_features(fundamentals, current_price=1000.0)
    # Intrinsic will be much lower than 1000
    assert features_expensive["dcf_upside_pct"] < -0.10

    # Low price (undervalued) - tier should be higher
    features_cheap = compute_dcf_features(fundamentals, current_price=10.0)
    # Intrinsic will be much higher than 10
    assert features_cheap["dcf_upside_pct"] > 0.20
