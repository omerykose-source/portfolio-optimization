"""Tests for portfolio.constraints."""

from __future__ import annotations

import numpy as np
import pytest

from portfolio import constraints


def test_long_only_bounds_default():
    result = constraints.long_only_bounds(3)
    assert result == ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0))


def test_long_only_bounds_custom_max_weight():
    result = constraints.long_only_bounds(4, max_weight=0.4)
    assert result == ((0.0, 0.4),) * 4


def test_long_only_bounds_invalid_n_assets():
    with pytest.raises(ValueError, match="n_assets"):
        constraints.long_only_bounds(0)


def test_long_only_bounds_max_weight_out_of_range():
    with pytest.raises(ValueError, match="max_weight"):
        constraints.long_only_bounds(3, max_weight=1.5)
    with pytest.raises(ValueError, match="max_weight"):
        constraints.long_only_bounds(3, max_weight=0.0)


def test_long_only_bounds_max_weight_too_small_for_full_investment():
    # 3 assets need at least 1/3 ~= 0.333 on average to sum to 1.
    with pytest.raises(ValueError, match="fully invested"):
        constraints.long_only_bounds(3, max_weight=0.2)


def test_fully_invested_constraint_zero_at_sum_one():
    constraint = constraints.fully_invested_constraint()
    assert constraint["type"] == "eq"
    assert constraint["fun"](np.array([0.3, 0.3, 0.4])) == pytest.approx(0.0)
    assert constraint["fun"](np.array([0.5, 0.5, 0.5])) == pytest.approx(0.5)


def test_target_return_constraint_zero_at_target():
    mu = np.array([0.05, 0.10])
    constraint = constraints.target_return_constraint(mu, target_return=0.075)
    assert constraint["type"] == "eq"
    assert constraint["fun"](np.array([0.5, 0.5])) == pytest.approx(0.0)
    assert constraint["fun"](np.array([1.0, 0.0])) == pytest.approx(0.05 - 0.075)
