"""Tests for data fetching functions."""

import pytest
from stockpicker.data import load_universe


def test_load_universe_sp100():
    """Test loading S&P 100 universe."""
    universe = load_universe("SP100")

    assert isinstance(universe, list)
    assert len(universe) > 0
    assert "AAPL" in universe
    assert "MSFT" in universe


def test_load_universe_custom_tickers():
    """Test loading custom ticker list."""
    universe = load_universe("AAPL,MSFT,GOOGL")

    assert universe == ["AAPL", "MSFT", "GOOGL"]


def test_load_universe_with_spaces():
    """Test loading tickers with spaces."""
    universe = load_universe("AAPL, MSFT, GOOGL")

    # Should strip spaces
    assert universe == ["AAPL", "MSFT", "GOOGL"]


def test_load_universe_case_insensitive():
    """Test that universe name is case insensitive."""
    universe_lower = load_universe("sp100")
    universe_upper = load_universe("SP100")

    assert universe_lower == universe_upper
