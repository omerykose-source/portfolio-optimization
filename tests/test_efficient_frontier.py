"""Tests for portfolio.efficient_frontier.

Tests the financial data produced (target returns achieved, bounds
respected, monotonicity, branch selection), not the plotting layer — see
visualization/plots.py for that. No network access.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio.efficient_frontier import generate_efficient_frontier
from portfolio.optimizer import PortfolioOptimizer


def _four_asset_fixture() -> tuple[pd.Series, pd.DataFrame]:
    mu = pd.Series({"A": 0.08, "B": 0.12, "C": 0.15, "D": 0.06})
    sigma = pd.DataFrame(
        [
            [0.04, 0.01, 0.02, 0.00],
            [0.01, 0.09, 0.03, 0.01],
            [0.02, 0.03, 0.16, 0.02],
            [0.00, 0.01, 0.02, 0.02],
        ],
        index=mu.index,
        columns=mu.index,
    )
    return mu, sigma


def _linear_mu_fixture() -> tuple[pd.Series, pd.DataFrame]:
    mu = pd.Series({"A": 0.05, "B": 0.10, "C": 0.15, "D": 0.20})
    sigma = pd.DataFrame(
        [
            [0.04, 0.01, 0.02, 0.00],
            [0.01, 0.09, 0.03, 0.01],
            [0.02, 0.03, 0.16, 0.02],
            [0.00, 0.01, 0.02, 0.25],
        ],
        index=mu.index,
        columns=mu.index,
    )
    return mu, sigma


def test_generate_efficient_frontier_returns_requested_points():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)
    frontier = generate_efficient_frontier(optimizer, n_points=25, risk_free_rate=0.03)
    assert len(frontier) == 25


def test_generate_efficient_frontier_volatility_finite_and_nonnegative():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)
    frontier = generate_efficient_frontier(optimizer, n_points=20, risk_free_rate=0.03)
    assert np.isfinite(frontier["volatility"]).all()
    assert (frontier["volatility"] >= 0).all()


def test_generate_efficient_frontier_expected_return_increases_monotonically():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)
    frontier = generate_efficient_frontier(optimizer, n_points=20, risk_free_rate=0.03)
    assert frontier["expected_return"].is_monotonic_increasing


def test_generate_efficient_frontier_weights_within_bounds_and_fully_invested():
    mu, sigma = _four_asset_fixture()
    max_weight = 0.5
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=max_weight)
    frontier = generate_efficient_frontier(optimizer, n_points=20, risk_free_rate=0.03)

    weight_cols = [c for c in frontier.columns if c.startswith("weight_")]
    assert (frontier[weight_cols] >= -1e-6).all().all()
    assert (frontier[weight_cols] <= max_weight + 1e-6).all().all()
    assert frontier[weight_cols].sum(axis=1).to_numpy() == pytest.approx(
        np.ones(len(frontier)), abs=1e-6
    )


def test_generate_efficient_frontier_each_point_achieves_its_target():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)
    frontier = generate_efficient_frontier(optimizer, n_points=20, risk_free_rate=0.03)
    assert frontier["expected_return"].to_numpy() == pytest.approx(
        frontier["target_return"].to_numpy(), abs=1e-4
    )


def test_generate_efficient_frontier_first_point_is_global_min_variance():
    # Section 9's branch-selection requirement: the grid's lower bound is
    # the global min-variance portfolio's return, not the absolute
    # minimum feasible return, so the displayed frontier excludes the
    # inefficient lower branch.
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)
    min_variance_result = optimizer.min_variance(risk_free_rate=0.03)
    frontier = generate_efficient_frontier(optimizer, n_points=20, risk_free_rate=0.03)

    assert frontier["expected_return"].iloc[0] == pytest.approx(
        min_variance_result.expected_return, abs=1e-4
    )
    assert frontier["volatility"].iloc[0] == pytest.approx(min_variance_result.volatility, abs=1e-4)


def test_generate_efficient_frontier_last_point_is_constrained_max_return():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)
    _, max_feasible_return = optimizer.feasible_return_range()
    frontier = generate_efficient_frontier(optimizer, n_points=20, risk_free_rate=0.03)

    assert frontier["target_return"].iloc[-1] == pytest.approx(max_feasible_return, abs=1e-6)
    assert frontier["expected_return"].iloc[-1] == pytest.approx(max_feasible_return, abs=1e-4)


def test_generate_efficient_frontier_max_sharpe_within_feasible_return_range():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)
    max_sharpe_result = optimizer.max_sharpe(risk_free_rate=0.03)
    frontier = generate_efficient_frontier(optimizer, n_points=20, risk_free_rate=0.03)

    assert (
        frontier["expected_return"].min() - 1e-6
        <= max_sharpe_result.expected_return
        <= frontier["expected_return"].max() + 1e-6
    )


def test_generate_efficient_frontier_rejects_too_few_points():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)
    with pytest.raises(ValueError, match="n_points"):
        generate_efficient_frontier(optimizer, n_points=1)


def test_generate_efficient_frontier_weight_columns_match_asset_labels():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)
    frontier = generate_efficient_frontier(optimizer, n_points=10)
    for asset in mu.index:
        assert f"weight_{asset}" in frontier.columns


def test_generate_efficient_frontier_collapses_at_max_weight_boundary():
    # max_weight=25% with 4 assets forces a single feasible portfolio
    # (equal weights); the whole grid should collapse onto that one
    # point's return rather than erroring or silently dropping rows.
    mu, sigma = _linear_mu_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=0.25)
    frontier = generate_efficient_frontier(optimizer, n_points=10, risk_free_rate=0.03)

    assert len(frontier) == 10
    assert frontier["expected_return"].to_numpy() == pytest.approx(
        np.full(10, float(mu.mean())), abs=1e-4
    )
