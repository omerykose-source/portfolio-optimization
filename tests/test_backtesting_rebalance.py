"""Tests for backtesting.rebalance (pure schedule mechanics, no prices/weights)."""

from __future__ import annotations

import pandas as pd
import pytest

from backtesting.rebalance import generate_rebalance_dates


def test_monthly_schedule_uses_last_available_business_day_per_month():
    # 70 business days from 2023-01-02: covers Jan, Feb, Mar fully, April partially.
    index = pd.bdate_range("2023-01-02", periods=70)

    result = generate_rebalance_dates(index, frequency="monthly")

    assert result.tolist() == [
        pd.Timestamp("2023-01-31"),
        pd.Timestamp("2023-02-28"),
        pd.Timestamp("2023-03-31"),
        index[-1],  # partial final month: last available date, not month-end
    ]


def test_quarterly_schedule():
    index = pd.bdate_range("2023-01-02", periods=70)

    result = generate_rebalance_dates(index, frequency="quarterly")

    assert result.tolist() == [pd.Timestamp("2023-03-31"), index[-1]]


def test_yearly_schedule():
    index = pd.bdate_range("2021-01-04", periods=800)

    result = generate_rebalance_dates(index, frequency="yearly")

    assert result[0] == pd.Timestamp("2021-12-31")
    assert result[1] == pd.Timestamp("2022-12-30")  # last business day of 2022
    assert result[-1] == index[-1]


def test_result_is_a_subset_of_the_input_index():
    index = pd.bdate_range("2023-01-02", periods=70)
    result = generate_rebalance_dates(index, frequency="monthly")
    assert set(result).issubset(set(index))


def test_result_has_no_duplicates():
    index = pd.bdate_range("2023-01-02", periods=500)
    result = generate_rebalance_dates(index, frequency="monthly")
    assert len(result) == len(set(result))


def test_result_is_sorted():
    index = pd.bdate_range("2023-01-02", periods=500)
    result = generate_rebalance_dates(index, frequency="quarterly")
    assert result.is_monotonic_increasing


def test_rejects_empty_index():
    with pytest.raises(ValueError, match="empty"):
        generate_rebalance_dates(pd.DatetimeIndex([]))


def test_rejects_unsorted_index():
    index = pd.DatetimeIndex(["2023-02-01", "2023-01-01"])
    with pytest.raises(ValueError, match="sorted"):
        generate_rebalance_dates(index)


def test_rejects_unknown_frequency():
    index = pd.bdate_range("2023-01-02", periods=10)
    with pytest.raises(ValueError, match="Unknown rebalance frequency"):
        generate_rebalance_dates(index, frequency="weekly")
