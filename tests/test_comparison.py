"""Tests for portfolio.comparison.

This is a historical/in-sample comparison, not backtesting — these tests
verify the comparison math and structure, not predictive quality. No
network access.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio import metrics
from portfolio.comparison import (
    STRATEGY_EQUAL_WEIGHT,
    STRATEGY_MAX_SHARPE,
    STRATEGY_MIN_VARIANCE,
    STRATEGY_RISK_PARITY,
    STRATEGY_TARGET_RETURN,
    compare_strategies,
)
from portfolio.optimizer import PortfolioOptimizer, equal_weight_portfolio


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


# ---------------------------------------------------------------------------
# Per-strategy correctness
# ---------------------------------------------------------------------------


def test_equal_weight_row_matches_independent_metrics_calls():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)
    rf = 0.03

    summary, weights = compare_strategies(optimizer, risk_free_rate=rf)

    w = equal_weight_portfolio(4)
    assert weights.loc[STRATEGY_EQUAL_WEIGHT].to_numpy() == pytest.approx([0.25, 0.25, 0.25, 0.25])
    assert summary.loc[STRATEGY_EQUAL_WEIGHT, "Expected Return"] == pytest.approx(
        metrics.portfolio_return(w, mu)
    )
    assert summary.loc[STRATEGY_EQUAL_WEIGHT, "Volatility"] == pytest.approx(
        metrics.portfolio_volatility(w, sigma)
    )
    assert summary.loc[STRATEGY_EQUAL_WEIGHT, "Sharpe Ratio"] == pytest.approx(
        metrics.sharpe_ratio(w, mu, sigma, risk_free_rate=rf)
    )


def test_min_variance_row_matches_direct_optimizer_call():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=0.4)
    rf = 0.03

    summary, weights = compare_strategies(optimizer, risk_free_rate=rf)
    direct = optimizer.min_variance(risk_free_rate=rf)

    assert weights.loc[STRATEGY_MIN_VARIANCE].to_numpy() == pytest.approx(direct.weights.to_numpy())
    assert summary.loc[STRATEGY_MIN_VARIANCE, "Expected Return"] == pytest.approx(direct.expected_return)
    assert summary.loc[STRATEGY_MIN_VARIANCE, "Volatility"] == pytest.approx(direct.volatility)
    assert summary.loc[STRATEGY_MIN_VARIANCE, "Sharpe Ratio"] == pytest.approx(direct.sharpe_ratio)


def test_max_sharpe_row_matches_direct_optimizer_call():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=0.4)
    rf = 0.03

    summary, weights = compare_strategies(optimizer, risk_free_rate=rf)
    direct = optimizer.max_sharpe(risk_free_rate=rf)

    assert weights.loc[STRATEGY_MAX_SHARPE].to_numpy() == pytest.approx(direct.weights.to_numpy())
    assert summary.loc[STRATEGY_MAX_SHARPE, "Sharpe Ratio"] == pytest.approx(direct.sharpe_ratio)


def test_target_return_included_matches_target_and_direct_optimizer_call():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=0.4)
    rf = 0.03
    target = 0.11

    summary, weights = compare_strategies(optimizer, risk_free_rate=rf, target_return=target)
    direct = optimizer.target_return(target_return=target, risk_free_rate=rf)

    assert STRATEGY_TARGET_RETURN in summary.index
    assert summary.loc[STRATEGY_TARGET_RETURN, "Expected Return"] == pytest.approx(target, abs=1e-4)
    assert weights.loc[STRATEGY_TARGET_RETURN].to_numpy() == pytest.approx(direct.weights.to_numpy())
    assert summary.loc[STRATEGY_TARGET_RETURN, "Sharpe Ratio"] == pytest.approx(direct.sharpe_ratio)


def test_target_return_excluded_when_none():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)

    summary, weights = compare_strategies(optimizer, risk_free_rate=0.03, target_return=None)

    assert STRATEGY_TARGET_RETURN not in summary.index
    assert STRATEGY_TARGET_RETURN not in weights.index


# ---------------------------------------------------------------------------
# Risk-free-rate consistency (protects the Phase 4.5 fix across all 4 rows)
# ---------------------------------------------------------------------------


def test_all_sharpe_ratios_use_the_same_risk_free_rate():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=0.4)
    rf = 0.05

    summary, weights = compare_strategies(optimizer, risk_free_rate=rf, target_return=0.11)

    for strategy_name in summary.index:
        w = weights.loc[strategy_name].to_numpy()
        expected_sharpe = metrics.sharpe_ratio(w, mu, sigma, risk_free_rate=rf)
        assert summary.loc[strategy_name, "Sharpe Ratio"] == pytest.approx(expected_sharpe)


def test_changing_risk_free_rate_changes_sharpe_for_every_row():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=0.4)

    summary_low, weights_low = compare_strategies(optimizer, risk_free_rate=0.0, target_return=0.11)
    summary_high, weights_high = compare_strategies(optimizer, risk_free_rate=0.05, target_return=0.11)

    for strategy_name in summary_low.index:
        assert summary_low.loc[strategy_name, "Sharpe Ratio"] != pytest.approx(
            summary_high.loc[strategy_name, "Sharpe Ratio"]
        )

    # Equal Weight / Min Variance / Target Return: risk_free_rate is
    # reporting-only, so weights must NOT move.
    for strategy_name in (STRATEGY_EQUAL_WEIGHT, STRATEGY_MIN_VARIANCE, STRATEGY_TARGET_RETURN):
        assert weights_low.loc[strategy_name].to_numpy() == pytest.approx(
            weights_high.loc[strategy_name].to_numpy(), abs=1e-4
        )

    # Max Sharpe: risk_free_rate IS part of its objective, so weights MAY
    # (and here, do) change.
    assert not np.allclose(
        weights_low.loc[STRATEGY_MAX_SHARPE].to_numpy(),
        weights_high.loc[STRATEGY_MAX_SHARPE].to_numpy(),
        atol=1e-4,
    )


# ---------------------------------------------------------------------------
# max_weight consistency (section 12)
# ---------------------------------------------------------------------------


def test_all_optimized_strategies_respect_the_optimizers_max_weight():
    mu, sigma = _four_asset_fixture()
    max_weight = 0.30
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=max_weight)

    summary, weights = compare_strategies(optimizer, risk_free_rate=0.03, target_return=0.10)

    assert (weights <= max_weight + 1e-6).all().all()
    assert (summary["Max Asset Weight"] <= max_weight + 1e-6).all()


def test_comparison_never_uses_a_different_default_max_weight():
    # Explicit regression for section 12: the comparison must use the
    # SAME optimizer/max_weight it was given, never silently re-construct
    # one with the default max_weight=1.0.
    mu, sigma = _four_asset_fixture()
    restrictive_optimizer = PortfolioOptimizer(
        expected_returns=mu, covariance_matrix=sigma, max_weight=0.30
    )

    summary, weights = compare_strategies(restrictive_optimizer, risk_free_rate=0.03)

    # If this had silently used max_weight=1.0, Max Sharpe/Min Variance
    # could concentrate above 30% -- assert they never do.
    assert (weights.loc[STRATEGY_MIN_VARIANCE] <= 0.30 + 1e-6).all()
    assert (weights.loc[STRATEGY_MAX_SHARPE] <= 0.30 + 1e-6).all()


# ---------------------------------------------------------------------------
# Structural output (section 15)
# ---------------------------------------------------------------------------


def test_summary_index_order_is_deterministic():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)

    summary, weights = compare_strategies(optimizer, risk_free_rate=0.03, target_return=0.11)

    assert list(summary.index) == [
        STRATEGY_EQUAL_WEIGHT,
        STRATEGY_MIN_VARIANCE,
        STRATEGY_MAX_SHARPE,
        STRATEGY_RISK_PARITY,
        STRATEGY_TARGET_RETURN,
    ]
    assert list(weights.index) == list(summary.index)


def test_summary_contains_expected_columns():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)

    summary, _ = compare_strategies(optimizer, risk_free_rate=0.03)

    for column in ("Expected Return", "Volatility", "Sharpe Ratio", "Max Asset Weight"):
        assert column in summary.columns


def test_weights_preserve_asset_labels():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)

    _, weights = compare_strategies(optimizer, risk_free_rate=0.03)

    assert list(weights.columns) == list(mu.index)


def test_weights_sum_to_one_for_every_strategy():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=0.4)

    _, weights = compare_strategies(optimizer, risk_free_rate=0.03, target_return=0.11)

    assert weights.sum(axis=1).to_numpy() == pytest.approx(np.ones(len(weights)), abs=1e-6)


def test_no_nan_metrics_for_ordinary_positive_volatility_case():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=0.4)

    summary, _ = compare_strategies(optimizer, risk_free_rate=0.03, target_return=0.11)

    assert not summary.isna().any().any()


# ---------------------------------------------------------------------------
# Phase 14 — Risk Parity integration (section 18/34)
# ---------------------------------------------------------------------------


def test_risk_parity_row_weights_match_direct_optimizer_call():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=0.5)

    _, weights = compare_strategies(optimizer, risk_free_rate=0.03)
    direct_result = optimizer.risk_parity()

    np.testing.assert_allclose(
        weights.loc[STRATEGY_RISK_PARITY].to_numpy(), direct_result.weights.to_numpy()
    )


def test_risk_parity_expected_return_evaluated_with_selected_mu_not_used_to_choose_weights():
    sigma = pd.DataFrame(np.diag([0.01, 0.04]), index=["A", "B"], columns=["A", "B"])
    mu_a = pd.Series({"A": 0.08, "B": 0.10})
    mu_b = pd.Series({"A": -0.90, "B": 3.0})  # wildly different

    optimizer_a = PortfolioOptimizer(mu_a, sigma, max_weight=1.0)
    optimizer_b = PortfolioOptimizer(mu_b, sigma, max_weight=1.0)

    summary_a, weights_a = compare_strategies(optimizer_a, risk_free_rate=0.02)
    summary_b, weights_b = compare_strategies(optimizer_b, risk_free_rate=0.02)

    # Changing mu changes the REPORTED expected return for Risk Parity...
    assert summary_a.loc[STRATEGY_RISK_PARITY, "Expected Return"] != pytest.approx(
        summary_b.loc[STRATEGY_RISK_PARITY, "Expected Return"]
    )
    # ...but never its WEIGHTS.
    np.testing.assert_allclose(
        weights_a.loc[STRATEGY_RISK_PARITY].to_numpy(), weights_b.loc[STRATEGY_RISK_PARITY].to_numpy()
    )


def test_risk_parity_expected_return_matches_manual_portfolio_return():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=0.5)

    summary, weights = compare_strategies(optimizer, risk_free_rate=0.03)
    manual_expected_return = metrics.portfolio_return(weights.loc[STRATEGY_RISK_PARITY], mu)

    assert summary.loc[STRATEGY_RISK_PARITY, "Expected Return"] == pytest.approx(manual_expected_return)
