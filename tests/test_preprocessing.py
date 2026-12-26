"""Tests for data.preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data import preprocessing


def _sample_prices() -> pd.DataFrame:
    dates = pd.date_range("2023-01-01", periods=5, freq="D")
    return pd.DataFrame(
        {
            "AAPL": [100.0, np.nan, 102.0, 103.0, 104.0],
            "MSFT": [200.0, 201.0, np.nan, np.nan, 204.0],
            "GOOGL": [90.0, 91.0, 92.0, 93.0, 94.0],
        },
        index=dates,
    )


# --- missing_value_summary -----------------------------------------------------------


def test_missing_value_summary_counts_and_percentages():
    summary = preprocessing.missing_value_summary(_sample_prices())

    assert summary.loc["AAPL", "missing_count"] == 1
    assert summary.loc["MSFT", "missing_count"] == 2
    assert summary.loc["GOOGL", "missing_count"] == 0
    assert summary.loc["MSFT", "missing_pct"] == pytest.approx(40.0)


def test_missing_value_summary_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        preprocessing.missing_value_summary(pd.DataFrame())


# --- forward_fill_prices --------------------------------------------------------------


def test_forward_fill_prices_fills_gaps():
    filled = preprocessing.forward_fill_prices(_sample_prices())

    assert filled["AAPL"].isna().sum() == 0
    assert filled.loc[_sample_prices().index[1], "AAPL"] == 100.0


def test_forward_fill_prices_respects_limit():
    filled = preprocessing.forward_fill_prices(_sample_prices(), limit=1)

    # MSFT has two consecutive NaNs; limit=1 should leave the second one unfilled.
    dates = _sample_prices().index
    assert filled.loc[dates[2], "MSFT"] == 201.0
    assert pd.isna(filled.loc[dates[3], "MSFT"])


def test_forward_fill_prices_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        preprocessing.forward_fill_prices(pd.DataFrame())


def test_forward_fill_prices_invalid_limit_raises():
    with pytest.raises(ValueError, match="limit"):
        preprocessing.forward_fill_prices(_sample_prices(), limit=0)


# --- drop_rows_with_missing_data ------------------------------------------------------


def test_drop_rows_with_missing_data_default_drops_any_missing_row():
    result = preprocessing.drop_rows_with_missing_data(_sample_prices())

    # Rows at index 0 and 4 are the only fully-populated rows.
    assert len(result) == 2
    assert result.isna().sum().sum() == 0


def test_drop_rows_with_missing_data_threshold_allows_partial_rows():
    result = preprocessing.drop_rows_with_missing_data(_sample_prices(), max_missing_assets=1)

    # Rows with at most 1 missing asset survive: all rows except none have >1 missing.
    assert len(result) == 5


def test_drop_rows_with_missing_data_negative_threshold_raises():
    with pytest.raises(ValueError, match="max_missing_assets"):
        preprocessing.drop_rows_with_missing_data(_sample_prices(), max_missing_assets=-1)


def test_drop_rows_with_missing_data_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        preprocessing.drop_rows_with_missing_data(pd.DataFrame())


# --- align_to_common_dates -------------------------------------------------------------


def test_align_to_common_dates_keeps_only_fully_populated_rows():
    result = preprocessing.align_to_common_dates(_sample_prices())

    dates = _sample_prices().index
    assert list(result.index) == [dates[0], dates[4]]
    assert result.isna().sum().sum() == 0


def test_align_to_common_dates_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        preprocessing.align_to_common_dates(pd.DataFrame())


def test_align_to_common_dates_no_common_dates_raises():
    dates = pd.date_range("2023-01-01", periods=2, freq="D")
    all_nan = pd.DataFrame({"AAPL": [np.nan, 1.0], "MSFT": [1.0, np.nan]}, index=dates)

    with pytest.raises(ValueError, match="No common trading dates"):
        preprocessing.align_to_common_dates(all_nan)
