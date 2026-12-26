"""Tests for portfolio.optimizer.

Expected values are, where practical, computed analytically (independent
of the optimizer's own code) rather than by re-invoking the module under
test, so a bug in the solver wiring cannot silently pass by agreeing with
itself. No test touches the network.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from portfolio import metrics
from portfolio import optimizer as optimizer_module
from portfolio.optimizer import (
    OptimizationError,
    PortfolioOptimizer,
    equal_weight_portfolio,
)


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
# equal_weight_portfolio
# ---------------------------------------------------------------------------


def test_equal_weight_portfolio():
    result = equal_weight_portfolio(4)
    assert result.tolist() == [0.25, 0.25, 0.25, 0.25]


def test_equal_weight_portfolio_invalid_n_assets():
    with pytest.raises(ValueError, match="n_assets"):
        equal_weight_portfolio(0)


# ---------------------------------------------------------------------------
# PortfolioOptimizer.equal_weight() — the Phase 8 benchmark method
# ---------------------------------------------------------------------------


def test_equal_weight_matches_independent_metrics_calls():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)

    result = optimizer.equal_weight(risk_free_rate=0.03)

    w = equal_weight_portfolio(4)
    assert result.weights.to_numpy() == pytest.approx(w)
    assert result.expected_return == pytest.approx(metrics.portfolio_return(w, mu))
    assert result.volatility == pytest.approx(metrics.portfolio_volatility(w, sigma))
    assert result.sharpe_ratio == pytest.approx(
        metrics.sharpe_ratio(w, mu, sigma, risk_free_rate=0.03)
    )


def test_equal_weight_never_calls_the_solver(monkeypatch):
    # "Do not run SciPy merely to generate equal weights" -- enforce it:
    # if minimize() is called at all, this test fails.
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)
    monkeypatch.setattr(optimizer_module, "minimize", _fail_if_called_minimize)

    result = optimizer.equal_weight()
    assert result.weights.sum() == pytest.approx(1.0)


def _fail_if_called_minimize(*args, **kwargs):
    raise AssertionError("equal_weight() must not call scipy.optimize.minimize")


def test_equal_weight_respects_max_weight_boundary():
    # 4 assets x 25% max: equal weight IS the only feasible portfolio,
    # and must be reachable without error (the invariant documented in
    # PortfolioOptimizer.__init__: construction succeeding guarantees
    # 1/n_assets <= max_weight).
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=0.25)

    result = optimizer.equal_weight()

    assert result.weights.to_numpy() == pytest.approx([0.25, 0.25, 0.25, 0.25])
    assert (result.weights <= 0.25 + 1e-9).all()


def test_equal_weight_rejects_non_finite_risk_free_rate():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)
    with pytest.raises(ValueError, match="finite"):
        optimizer.equal_weight(risk_free_rate=float("nan"))


def test_equal_weight_risk_free_rate_changes_sharpe_not_weights():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)

    result_rf0 = optimizer.equal_weight(risk_free_rate=0.0)
    result_rf3 = optimizer.equal_weight(risk_free_rate=0.03)

    assert result_rf0.weights.to_numpy() == pytest.approx(result_rf3.weights.to_numpy())
    assert result_rf0.expected_return == pytest.approx(result_rf3.expected_return)
    assert result_rf0.volatility == pytest.approx(result_rf3.volatility)
    assert result_rf0.sharpe_ratio != pytest.approx(result_rf3.sharpe_ratio)


def test_equal_weight_single_asset_is_trivial():
    mu = pd.Series({"A": 0.07})
    sigma = pd.DataFrame([[0.05]], index=["A"], columns=["A"])
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)

    result = optimizer.equal_weight()

    assert result.weights["A"] == pytest.approx(1.0)
    assert result.expected_return == pytest.approx(0.07)


@pytest.mark.parametrize("n_assets,max_weight", [(4, 1.0), (4, 0.30), (4, 0.25), (3, 0.5), (2, 0.5)])
def test_successful_construction_always_implies_equal_weight_feasible(n_assets, max_weight):
    # Documents and protects the relationship Phase 8 relies on: the
    # optimizer already rejects any globally infeasible setup where
    # n_assets * max_weight < 1 (see long_only_bounds), so ANY optimizer
    # that successfully constructs necessarily has 1/n_assets <=
    # max_weight -- meaning equal_weight() can never fail on that basis.
    assert 1.0 / n_assets <= max_weight + 1e-12

    mu = pd.Series({f"A{i}": 0.05 + 0.01 * i for i in range(n_assets)})
    sigma = pd.DataFrame(np.eye(n_assets) * 0.04, index=mu.index, columns=mu.index)
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=max_weight)

    result = optimizer.equal_weight()
    assert result.weights.sum() == pytest.approx(1.0)
    assert (result.weights <= max_weight + 1e-9).all()


# ---------------------------------------------------------------------------
# Minimum variance — analytical 2-asset check
# ---------------------------------------------------------------------------


def test_min_variance_two_asset_matches_analytical_solution():
    # Two uncorrelated assets: analytical min-variance weights are
    # w_i proportional to 1/variance_i (independent of mu entirely).
    mu = pd.Series({"A": 0.05, "B": 0.08})
    sigma = pd.DataFrame([[0.04, 0.0], [0.0, 0.09]], index=["A", "B"], columns=["A", "B"])

    expected_w_a = 0.09 / (0.04 + 0.09)
    expected_w_b = 0.04 / (0.04 + 0.09)
    expected_variance = (0.04 * 0.09) / (0.04 + 0.09)

    result = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma).min_variance()

    assert result.weights["A"] == pytest.approx(expected_w_a, abs=1e-4)
    assert result.weights["B"] == pytest.approx(expected_w_b, abs=1e-4)
    # lower-variance asset (A, var=0.04) gets more weight than the
    # higher-variance asset (B, var=0.09)
    assert result.weights["A"] > result.weights["B"]
    assert result.weights.sum() == pytest.approx(1.0)
    assert (result.weights >= 0).all()
    assert (result.weights <= 1).all()
    assert result.volatility == pytest.approx(np.sqrt(expected_variance), abs=1e-4)
    assert result.volatility == pytest.approx(
        metrics.portfolio_volatility(result.weights.to_numpy(), sigma), abs=1e-8
    )


def test_min_variance_four_asset_weights_are_valid_and_optimal():
    mu, sigma = _four_asset_fixture()
    result = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma).min_variance()

    assert result.weights.sum() == pytest.approx(1.0)
    assert (result.weights >= -1e-8).all()
    assert (result.weights <= 1 + 1e-8).all()

    # no other long-only, fully invested portfolio should have lower
    # variance — spot-check against equal-weight and a couple of
    # arbitrary feasible portfolios.
    min_var = metrics.portfolio_variance(result.weights.to_numpy(), sigma)
    for other in [
        equal_weight_portfolio(4),
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.array([0.25, 0.0, 0.25, 0.5]),
    ]:
        assert min_var <= metrics.portfolio_variance(other, sigma) + 1e-8


def test_min_variance_reports_sharpe_consistent_with_metrics():
    # min_variance's risk_free_rate is a reporting-only parameter; the
    # Sharpe it reports must match an independent metrics.sharpe_ratio
    # call on the same weights and rate.
    mu, sigma = _four_asset_fixture()
    rf = 0.03

    result = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma).min_variance(
        risk_free_rate=rf
    )

    expected_sharpe = metrics.sharpe_ratio(result.weights.to_numpy(), mu, sigma, risk_free_rate=rf)
    assert result.sharpe_ratio == pytest.approx(expected_sharpe)


def test_min_variance_risk_free_rate_changes_sharpe_not_weights():
    # risk_free_rate plays no part in the minimum-variance objective, so
    # it must change the reported Sharpe without moving the weights,
    # expected_return, or volatility at all.
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)

    result_rf0 = optimizer.min_variance(risk_free_rate=0.0)
    result_rf3 = optimizer.min_variance(risk_free_rate=0.03)

    assert result_rf0.weights.to_numpy() == pytest.approx(result_rf3.weights.to_numpy(), abs=1e-10)
    assert result_rf0.expected_return == pytest.approx(result_rf3.expected_return)
    assert result_rf0.volatility == pytest.approx(result_rf3.volatility)
    assert result_rf0.sharpe_ratio != pytest.approx(result_rf3.sharpe_ratio)


def test_min_variance_rejects_non_finite_risk_free_rate():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)
    with pytest.raises(ValueError, match="finite"):
        optimizer.min_variance(risk_free_rate=float("inf"))


# ---------------------------------------------------------------------------
# Maximum Sharpe
# ---------------------------------------------------------------------------


def test_max_sharpe_two_asset_matches_analytical_tangency_portfolio():
    mu = pd.Series({"A": 0.10, "B": 0.15})
    sigma = pd.DataFrame([[0.04, 0.0], [0.0, 0.09]], index=["A", "B"], columns=["A", "B"])
    rf = 0.02

    # Analytical unconstrained tangency portfolio: w ∝ Sigma^-1 @ (mu - rf),
    # normalized to sum to 1. Both raw weights come out positive here, so
    # the long-only constraint doesn't bind and this must equal the
    # constrained optimum.
    excess = mu.to_numpy() - rf
    raw = np.linalg.inv(sigma.to_numpy()) @ excess
    expected_weights = raw / raw.sum()

    result = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma).max_sharpe(
        risk_free_rate=rf
    )

    assert result.weights.to_numpy() == pytest.approx(expected_weights, abs=1e-4)
    assert result.weights.sum() == pytest.approx(1.0)


def test_max_sharpe_matches_metrics_and_beats_equal_weight_in_sample():
    mu, sigma = _four_asset_fixture()
    rf = 0.03

    result = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma).max_sharpe(
        risk_free_rate=rf
    )

    assert result.weights.sum() == pytest.approx(1.0)
    assert (result.weights >= -1e-8).all()
    assert (result.weights <= 1 + 1e-8).all()

    independent_sharpe = metrics.sharpe_ratio(result.weights.to_numpy(), mu, sigma, risk_free_rate=rf)
    assert result.sharpe_ratio == pytest.approx(independent_sharpe)

    equal_weight_sharpe = metrics.sharpe_ratio(
        equal_weight_portfolio(4), mu, sigma, risk_free_rate=rf
    )
    # In-sample only: the optimizer is scored on the exact mu/Sigma it
    # optimized against, so it must weakly dominate equal-weight here.
    # This is NOT a claim that max-Sharpe beats equal-weight out-of-sample.
    assert result.sharpe_ratio >= equal_weight_sharpe - 1e-8


def test_max_sharpe_risk_free_rate_is_used_for_both_objective_and_reporting():
    # Unlike min_variance/target_return, risk_free_rate for max_sharpe is
    # part of the optimization objective itself, so different rates
    # generally produce different optimal weights (not just a different
    # reported Sharpe) -- and each result's Sharpe must still match an
    # independent metrics.sharpe_ratio call using that SAME rate.
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)

    low_rf_result = optimizer.max_sharpe(risk_free_rate=0.0)
    high_rf_result = optimizer.max_sharpe(risk_free_rate=0.10)

    assert not np.allclose(
        low_rf_result.weights.to_numpy(), high_rf_result.weights.to_numpy(), atol=1e-4
    )
    assert low_rf_result.sharpe_ratio == pytest.approx(
        metrics.sharpe_ratio(low_rf_result.weights.to_numpy(), mu, sigma, risk_free_rate=0.0)
    )
    assert high_rf_result.sharpe_ratio == pytest.approx(
        metrics.sharpe_ratio(high_rf_result.weights.to_numpy(), mu, sigma, risk_free_rate=0.10)
    )


def test_max_sharpe_rejects_non_finite_risk_free_rate():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)
    with pytest.raises(ValueError, match="finite"):
        optimizer.max_sharpe(risk_free_rate=float("nan"))


# ---------------------------------------------------------------------------
# Target return
# ---------------------------------------------------------------------------


def test_target_return_matches_target_and_independent_volatility():
    mu, sigma = _four_asset_fixture()
    target = 0.10

    result = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma).target_return(
        target_return=target
    )

    assert result.expected_return == pytest.approx(target, abs=1e-4)
    assert result.weights.sum() == pytest.approx(1.0)
    assert (result.weights >= -1e-8).all()
    assert (result.weights <= 1 + 1e-8).all()
    assert result.volatility == pytest.approx(
        metrics.portfolio_volatility(result.weights.to_numpy(), sigma), abs=1e-8
    )


def test_target_return_infeasible_above_max_raises():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)
    with pytest.raises(ValueError, match="infeasible"):
        optimizer.target_return(target_return=float(mu.max()) + 0.10)


def test_target_return_infeasible_below_min_raises():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)
    with pytest.raises(ValueError, match="infeasible"):
        optimizer.target_return(target_return=float(mu.min()) - 0.10)


def test_target_return_rejects_non_finite_target():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)
    with pytest.raises(ValueError, match="finite"):
        optimizer.target_return(target_return=float("inf"))


def test_target_return_rejects_non_finite_risk_free_rate():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)
    with pytest.raises(ValueError, match="finite"):
        optimizer.target_return(target_return=0.10, risk_free_rate=float("nan"))


def test_target_return_reports_sharpe_consistent_with_metrics():
    mu, sigma = _four_asset_fixture()
    rf = 0.03

    result = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma).target_return(
        target_return=0.10, risk_free_rate=rf
    )

    expected_sharpe = metrics.sharpe_ratio(result.weights.to_numpy(), mu, sigma, risk_free_rate=rf)
    assert result.sharpe_ratio == pytest.approx(expected_sharpe)


def test_target_return_risk_free_rate_changes_sharpe_not_weights():
    # risk_free_rate plays no part in the target-return objective/
    # constraints, so it must change the reported Sharpe without moving
    # the weights, expected_return, or volatility.
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)

    result_rf0 = optimizer.target_return(target_return=0.10, risk_free_rate=0.0)
    result_rf3 = optimizer.target_return(target_return=0.10, risk_free_rate=0.03)

    assert result_rf0.weights.to_numpy() == pytest.approx(result_rf3.weights.to_numpy(), abs=1e-4)
    assert result_rf0.expected_return == pytest.approx(result_rf3.expected_return, abs=1e-6)
    assert result_rf0.volatility == pytest.approx(result_rf3.volatility, abs=1e-6)
    assert result_rf0.sharpe_ratio != pytest.approx(result_rf3.sharpe_ratio)


# ---------------------------------------------------------------------------
# Single-asset behavior
# ---------------------------------------------------------------------------


def _single_asset_optimizer(expected_return: float = 0.07, variance: float = 0.05) -> PortfolioOptimizer:
    mu = pd.Series({"A": expected_return})
    sigma = pd.DataFrame([[variance]], index=["A"], columns=["A"])
    return PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)


def test_single_asset_min_variance_is_trivial():
    result = _single_asset_optimizer().min_variance()
    assert result.weights["A"] == pytest.approx(1.0)
    assert result.expected_return == pytest.approx(0.07)
    assert result.volatility == pytest.approx(np.sqrt(0.05))


def test_single_asset_max_sharpe_is_trivial():
    result = _single_asset_optimizer().max_sharpe(risk_free_rate=0.01)
    assert result.weights["A"] == pytest.approx(1.0)
    assert result.sharpe_ratio == pytest.approx((0.07 - 0.01) / np.sqrt(0.05))


def test_single_asset_target_return_matching_succeeds():
    result = _single_asset_optimizer().target_return(target_return=0.07)
    assert result.weights["A"] == pytest.approx(1.0)


def test_single_asset_target_return_mismatch_raises():
    with pytest.raises(ValueError, match="infeasible"):
        _single_asset_optimizer().target_return(target_return=0.10)


# ---------------------------------------------------------------------------
# Input validation edge cases
# ---------------------------------------------------------------------------


def test_optimizer_rejects_non_square_covariance():
    mu = pd.Series({"A": 0.05, "B": 0.08})
    sigma = np.array([[0.04, 0.01, 0.0], [0.01, 0.09, 0.0]])
    with pytest.raises(ValueError, match="square"):
        PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)


def test_optimizer_rejects_dimension_mismatch():
    mu = pd.Series({"A": 0.05, "B": 0.08, "C": 0.10})
    sigma = pd.DataFrame(np.eye(2) * 0.04)
    with pytest.raises(ValueError, match="dimensions must match"):
        PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)


def test_optimizer_rejects_label_mismatch():
    mu = pd.Series({"A": 0.05, "B": 0.08})
    sigma = pd.DataFrame([[0.04, 0.0], [0.0, 0.09]], index=["B", "A"], columns=["B", "A"])
    with pytest.raises(ValueError, match="labels do not match"):
        PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)


def test_optimizer_rejects_asymmetric_covariance():
    mu = pd.Series({"A": 0.05, "B": 0.08})
    sigma = [[0.04, 0.01], [0.02, 0.09]]
    with pytest.raises(ValueError, match="symmetric"):
        PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)


def test_optimizer_rejects_nan_expected_returns():
    mu = [0.05, float("nan")]
    sigma = [[0.04, 0.0], [0.0, 0.09]]
    with pytest.raises(ValueError, match="NaN|infinite"):
        PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)


def test_optimizer_rejects_infinite_covariance():
    mu = [0.05, 0.08]
    sigma = [[0.04, 0.0], [0.0, float("inf")]]
    with pytest.raises(ValueError, match="NaN|infinite"):
        PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)


def test_optimizer_rejects_empty_universe():
    with pytest.raises(ValueError, match="at least one asset"):
        PortfolioOptimizer(expected_returns=np.array([]), covariance_matrix=np.empty((0, 0)))


def test_optimizer_handles_near_singular_covariance():
    # A and B are highly collinear (correlation ~0.9975) — near-singular
    # but still a mathematically valid (PSD) covariance matrix.
    mu = pd.Series({"A": 0.08, "B": 0.081, "C": 0.12})
    sigma = pd.DataFrame(
        [[0.04, 0.0399, 0.01], [0.0399, 0.04, 0.01], [0.01, 0.01, 0.09]],
        index=mu.index,
        columns=mu.index,
    )

    result = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma).min_variance()

    assert result.weights.sum() == pytest.approx(1.0, abs=1e-4)
    assert (result.weights >= -1e-6).all()
    assert (result.weights <= 1 + 1e-6).all()
    assert np.isfinite(result.volatility)


# ---------------------------------------------------------------------------
# Solver-failure handling (mocked)
# ---------------------------------------------------------------------------


def test_optimizer_raises_on_solver_non_convergence(monkeypatch):
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)

    fake_result = SimpleNamespace(success=False, message="mock failure", status=9, x=np.zeros(4))
    monkeypatch.setattr(optimizer_module, "minimize", lambda *a, **k: fake_result)

    with pytest.raises(OptimizationError, match="did not converge"):
        optimizer.min_variance()


def test_optimizer_raises_on_solver_weights_not_summing_to_one(monkeypatch):
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)

    fake_result = SimpleNamespace(
        success=True, message="ok", status=0, x=np.array([0.1, 0.1, 0.1, 0.1])
    )
    monkeypatch.setattr(optimizer_module, "minimize", lambda *a, **k: fake_result)

    with pytest.raises(OptimizationError, match="sum to"):
        optimizer.min_variance()


def test_optimizer_raises_on_solver_non_finite_weights(monkeypatch):
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)

    fake_result = SimpleNamespace(
        success=True, message="ok", status=0, x=np.array([float("nan"), 0.5, 0.5, 0.0])
    )
    monkeypatch.setattr(optimizer_module, "minimize", lambda *a, **k: fake_result)

    with pytest.raises(OptimizationError, match="non-finite"):
        optimizer.min_variance()


def test_optimizer_raises_on_solver_bounds_violation(monkeypatch):
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)

    fake_result = SimpleNamespace(
        success=True, message="ok", status=0, x=np.array([1.5, -0.5, 0.0, 0.0])
    )
    monkeypatch.setattr(optimizer_module, "minimize", lambda *a, **k: fake_result)

    with pytest.raises(OptimizationError, match="bounds"):
        optimizer.min_variance()


def test_optimizer_tolerates_trivial_floating_point_noise(monkeypatch):
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)

    # sums to 1 + 1e-9 -- trivial noise, should be accepted and renormalized
    fake_result = SimpleNamespace(
        success=True,
        message="ok",
        status=0,
        x=np.array([0.25, 0.25, 0.25, 0.25 + 1e-9]),
    )
    monkeypatch.setattr(optimizer_module, "minimize", lambda *a, **k: fake_result)

    result = optimizer.min_variance()
    assert result.weights.sum() == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Configurable max_weight
# ---------------------------------------------------------------------------


def _linear_mu_fixture() -> tuple[pd.Series, pd.DataFrame]:
    # Expected returns deliberately in a clean arithmetic progression
    # (5/10/15/20%) so feasible-return-range math is hand-verifiable.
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


def test_max_weight_bounds_respected_across_all_strategies():
    mu, sigma = _four_asset_fixture()
    max_weight = 0.30
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=max_weight)

    results = [
        optimizer.min_variance(risk_free_rate=0.03),
        optimizer.max_sharpe(risk_free_rate=0.03),
        optimizer.target_return(target_return=0.10, risk_free_rate=0.03),
    ]
    for result in results:
        assert (result.weights <= max_weight + 1e-6).all()
        assert (result.weights >= -1e-8).all()
        assert result.weights.sum() == pytest.approx(1.0)


def test_max_weight_infeasible_fully_invested_setup_rejected():
    # 3 assets x 30% max = 90% < 100%: full investment is impossible.
    mu = pd.Series({"A": 0.05, "B": 0.10, "C": 0.15})
    sigma = pd.DataFrame(np.eye(3) * 0.04, index=mu.index, columns=mu.index)
    with pytest.raises(ValueError, match="fully invested"):
        PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=0.30)


def test_max_weight_boundary_forces_equal_weights():
    # 4 assets x 25% max = exactly 100%: the ONLY fully invested
    # portfolio is equal weights, so Min Variance and Max Sharpe must
    # both collapse to it regardless of mu/Sigma.
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=0.25)

    min_variance_result = optimizer.min_variance()
    max_sharpe_result = optimizer.max_sharpe(risk_free_rate=0.03)

    expected = np.array([0.25, 0.25, 0.25, 0.25])
    assert min_variance_result.weights.to_numpy() == pytest.approx(expected, abs=1e-6)
    assert max_sharpe_result.weights.to_numpy() == pytest.approx(expected, abs=1e-6)


def test_max_weight_default_matches_prior_behavior():
    mu, sigma = _four_asset_fixture()
    default_optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)
    explicit_optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=1.0)

    cases = [
        ("min_variance", {"risk_free_rate": 0.03}),
        ("max_sharpe", {"risk_free_rate": 0.03}),
        ("target_return", {"target_return": 0.10, "risk_free_rate": 0.03}),
    ]
    for method_name, kwargs in cases:
        default_result = getattr(default_optimizer, method_name)(**kwargs)
        explicit_result = getattr(explicit_optimizer, method_name)(**kwargs)
        assert default_result.weights.to_numpy() == pytest.approx(
            explicit_result.weights.to_numpy(), abs=1e-8
        )
        assert default_result.expected_return == pytest.approx(explicit_result.expected_return)
        assert default_result.volatility == pytest.approx(explicit_result.volatility)


# ---------------------------------------------------------------------------
# feasible_return_range / target-return feasibility under max_weight
# ---------------------------------------------------------------------------


def test_feasible_return_range_matches_min_max_mu_when_unconstrained():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=1.0)
    min_return, max_return = optimizer.feasible_return_range()
    assert min_return == pytest.approx(float(mu.min()))
    assert max_return == pytest.approx(float(mu.max()))


def test_feasible_return_range_max_weight_50pct_matches_manual_calculation():
    # Manual: max = 0.5*20% + 0.5*15% = 17.5%; min = 0.5*5% + 0.5*10% = 7.5%
    mu, sigma = _linear_mu_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=0.50)

    min_return, max_return = optimizer.feasible_return_range()

    assert min_return == pytest.approx(0.075)
    assert max_return == pytest.approx(0.175)


def test_feasible_return_range_boundary_collapses_to_single_value():
    # 4 assets x 25% max: the only portfolio is equal weights, so the
    # feasible range collapses to the simple average of mu.
    mu, sigma = _linear_mu_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=0.25)

    min_return, max_return = optimizer.feasible_return_range()

    expected = float(mu.mean())
    assert min_return == pytest.approx(expected)
    assert max_return == pytest.approx(expected)


def test_target_return_feasibility_with_max_weight_25pct():
    mu, sigma = _linear_mu_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=0.25)

    result = optimizer.target_return(target_return=0.125)
    assert result.expected_return == pytest.approx(0.125, abs=1e-4)
    assert result.weights.to_numpy() == pytest.approx([0.25, 0.25, 0.25, 0.25], abs=1e-6)

    with pytest.raises(ValueError, match="infeasible"):
        optimizer.target_return(target_return=0.20)  # D's own 20% is out of reach
    with pytest.raises(ValueError, match="infeasible"):
        optimizer.target_return(target_return=0.05)  # A's own 5% is out of reach


def test_target_return_feasibility_with_max_weight_50pct():
    mu, sigma = _linear_mu_fixture()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=0.50)

    # within the manually-verified [7.5%, 17.5%] range
    low = optimizer.target_return(target_return=0.075)
    high = optimizer.target_return(target_return=0.175)
    assert low.expected_return == pytest.approx(0.075, abs=1e-4)
    assert high.expected_return == pytest.approx(0.175, abs=1e-4)

    with pytest.raises(ValueError, match="infeasible"):
        optimizer.target_return(target_return=0.20)
    with pytest.raises(ValueError, match="infeasible"):
        optimizer.target_return(target_return=0.05)


# ---------------------------------------------------------------------------
# max_weight input validation
# ---------------------------------------------------------------------------


def test_max_weight_rejects_out_of_range_values():
    mu, sigma = _four_asset_fixture()
    with pytest.raises(ValueError, match="max_weight"):
        PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=1.5)
    with pytest.raises(ValueError, match="max_weight"):
        PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=0.0)


# ---------------------------------------------------------------------------
# Phase 14 — Risk Parity / Equal Risk Contribution
# ---------------------------------------------------------------------------


def test_risk_parity_two_asset_diagonal_matches_inverse_volatility():
    # Section 27: sigma=[0.10, 0.20] -> inverse vol [10, 5] -> weights
    # ~[2/3, 1/3]. Expected values derived independently by hand, not
    # from the production function.
    sigma = pd.DataFrame(np.diag([0.01, 0.04]), index=["A", "B"], columns=["A", "B"])
    mu = pd.Series({"A": 0.08, "B": 0.10})  # irrelevant to the result -- see independence tests below
    optimizer = PortfolioOptimizer(mu, sigma, max_weight=1.0)
    result = optimizer.risk_parity()

    assert result.weights["A"] == pytest.approx(2 / 3, abs=1e-3)
    assert result.weights["B"] == pytest.approx(1 / 3, abs=1e-3)
    assert result.normalized_risk_contributions["A"] == pytest.approx(0.5, abs=1e-3)
    assert result.normalized_risk_contributions["B"] == pytest.approx(0.5, abs=1e-3)


def test_risk_parity_three_asset_diagonal_matches_inverse_volatility():
    # Section 28: vol 10%/20%/40% -> inverse vol 10/5/2.5 -> normalize.
    inv_vol = np.array([10.0, 5.0, 2.5])
    expected_weights = inv_vol / inv_vol.sum()
    sigma = pd.DataFrame(np.diag([0.01, 0.04, 0.16]), index=["A", "B", "C"], columns=["A", "B", "C"])
    mu = pd.Series({"A": 0.05, "B": 0.05, "C": 0.05})
    optimizer = PortfolioOptimizer(mu, sigma, max_weight=1.0)
    result = optimizer.risk_parity()

    np.testing.assert_allclose(result.weights.to_numpy(), expected_weights, atol=1e-3)
    np.testing.assert_allclose(
        result.normalized_risk_contributions.to_numpy(), np.full(3, 1 / 3), atol=1e-3
    )


def test_risk_parity_correlated_assets_approximately_equal_risk_contribution():
    # Section 29: non-zero correlations -- inverse-volatility weights are
    # NOT assumed correct here; only the resulting normalized risk
    # contributions are checked for approximate equality.
    sigma = pd.DataFrame(
        [[0.04, 0.015, 0.01], [0.015, 0.09, 0.02], [0.01, 0.02, 0.0625]],
        index=["A", "B", "C"], columns=["A", "B", "C"],
    )
    mu = pd.Series({"A": 0.07, "B": 0.09, "C": 0.06})
    optimizer = PortfolioOptimizer(mu, sigma, max_weight=1.0)
    result = optimizer.risk_parity()

    assert result.weights.sum() == pytest.approx(1.0, abs=1e-6)
    assert (result.weights >= -1e-9).all()
    assert (result.weights <= 1.0 + 1e-6).all()
    assert np.all(np.isfinite(result.weights.to_numpy()))
    np.testing.assert_allclose(
        result.normalized_risk_contributions.to_numpy(), np.full(3, 1 / 3), atol=5e-3
    )


def test_risk_parity_tight_max_weight_binds_and_reports_unequal_contributions():
    # Section 30: unconstrained ERC for vol=10%/20%/40% would want more
    # than 40% on the lowest-vol asset; a 0.40 cap must bind.
    inv_vol = np.array([10.0, 5.0, 2.5])
    unconstrained_weights = inv_vol / inv_vol.sum()
    assert unconstrained_weights[0] > 0.40  # confirms the cap actually binds for this fixture

    sigma = pd.DataFrame(np.diag([0.01, 0.04, 0.16]), index=["A", "B", "C"], columns=["A", "B", "C"])
    mu = pd.Series({"A": 0.05, "B": 0.05, "C": 0.05})
    optimizer = PortfolioOptimizer(mu, sigma, max_weight=0.40)
    result = optimizer.risk_parity()

    assert result.weights["A"] == pytest.approx(0.40, abs=1e-3)
    assert (result.weights <= 0.40 + 1e-6).all()
    assert result.weights.sum() == pytest.approx(1.0, abs=1e-6)
    # Solver still returns a valid result -- no exception -- even though
    # exact equal risk contribution is infeasible under this cap.
    nrc = result.normalized_risk_contributions.to_numpy()
    assert not np.allclose(nrc, 1 / 3, atol=1e-3)
    assert nrc.sum() == pytest.approx(1.0, abs=1e-6)


def test_risk_parity_equal_volatility_symmetric_case_gives_equal_weights():
    # Section 31: identical variances, symmetric correlations -> equal
    # capital weights (not just equal risk contribution).
    sigma = pd.DataFrame(
        [[0.04, 0.01, 0.01], [0.01, 0.04, 0.01], [0.01, 0.01, 0.04]],
        index=["A", "B", "C"], columns=["A", "B", "C"],
    )
    mu = pd.Series({"A": 0.08, "B": 0.08, "C": 0.08})
    optimizer = PortfolioOptimizer(mu, sigma, max_weight=1.0)
    result = optimizer.risk_parity()
    np.testing.assert_allclose(result.weights.to_numpy(), np.full(3, 1 / 3), atol=1e-3)


def test_risk_parity_single_asset_trivial_full_allocation():
    mu = pd.Series({"A": 0.08})
    sigma = pd.DataFrame([[0.04]], index=["A"], columns=["A"])
    optimizer = PortfolioOptimizer(mu, sigma)
    result = optimizer.risk_parity()
    assert result.weights["A"] == pytest.approx(1.0)
    assert result.normalized_risk_contributions["A"] == pytest.approx(1.0)
    assert result.risk_contributions["A"] == pytest.approx(result.volatility)


def test_risk_parity_rejects_zero_volatility_assets():
    # Section 13: a zero-variance asset with zero correlation to
    # everything else makes total volatility potentially tiny/zero at
    # some iterates; verify construction with an all-zero covariance
    # (degenerate) raises cleanly rather than producing inf/nan.
    mu = pd.Series({"A": 0.05, "B": 0.05})
    sigma = pd.DataFrame(np.zeros((2, 2)), index=["A", "B"], columns=["A", "B"])
    optimizer = PortfolioOptimizer(mu, sigma)
    with pytest.raises(OptimizationError):
        optimizer.risk_parity()


def test_risk_parity_invariant_sum_of_risk_contributions_equals_volatility():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(mu, sigma, max_weight=0.5)
    result = optimizer.risk_parity()
    assert result.risk_contributions.sum() == pytest.approx(result.volatility, abs=1e-6)
    assert result.normalized_risk_contributions.sum() == pytest.approx(1.0, abs=1e-6)


def test_risk_parity_weights_preserve_asset_labels():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(mu, sigma, max_weight=0.5)
    result = optimizer.risk_parity()
    assert list(result.weights.index) == list(mu.index)
    assert list(result.risk_contributions.index) == list(mu.index)
    assert list(result.normalized_risk_contributions.index) == list(mu.index)


def test_risk_parity_reordered_covariance_labels_give_consistent_weights():
    mu, sigma = _four_asset_fixture()
    reordered_labels = ["D", "B", "A", "C"]
    sigma_reordered = sigma.loc[reordered_labels, reordered_labels]
    mu_reordered = mu.loc[reordered_labels]

    result_original = PortfolioOptimizer(mu, sigma, max_weight=0.5).risk_parity()
    result_reordered = PortfolioOptimizer(mu_reordered, sigma_reordered, max_weight=0.5).risk_parity()

    for asset in mu.index:
        assert result_original.weights[asset] == pytest.approx(result_reordered.weights[asset], abs=1e-4)


# ---------------------------------------------------------------------------
# Section 15 — Expected-return independence (THE critical Risk Parity property)
# ---------------------------------------------------------------------------


def test_risk_parity_weights_unaffected_by_expected_returns():
    _, sigma = _four_asset_fixture()
    mu_a = pd.Series({"A": 0.08, "B": 0.12, "C": 0.15, "D": 0.06})
    mu_b = pd.Series({"A": -0.50, "B": 2.0, "C": 0.01, "D": -1.0})  # wildly different mu

    result_a = PortfolioOptimizer(mu_a, sigma, max_weight=0.5).risk_parity()
    result_b = PortfolioOptimizer(mu_b, sigma, max_weight=0.5).risk_parity()

    np.testing.assert_allclose(result_a.weights.to_numpy(), result_b.weights.to_numpy(), atol=1e-4)


def test_risk_parity_weights_unaffected_by_black_litterman_views_same_covariance():
    # Section 23: same covariance, different BL views -> identical Risk
    # Parity target weights.
    from portfolio.black_litterman import AbsoluteView, black_litterman_posterior_returns

    _, sigma = _four_asset_fixture()
    bl_no_view = black_litterman_posterior_returns(sigma)
    bl_with_view = black_litterman_posterior_returns(
        sigma, views=[AbsoluteView(asset="C", expected_return=0.5, confidence=0.9)]
    )

    result_no_view = PortfolioOptimizer(bl_no_view.posterior_returns, sigma, max_weight=0.5).risk_parity()
    result_with_view = PortfolioOptimizer(bl_with_view.posterior_returns, sigma, max_weight=0.5).risk_parity()

    np.testing.assert_allclose(
        result_no_view.weights.to_numpy(), result_with_view.weights.to_numpy(), atol=1e-4
    )


def test_risk_parity_weights_change_between_sample_and_ledoit_wolf_covariance():
    # Section 16: covariance choice CAN change Risk Parity weights
    # (unlike expected-return choice, which never does).
    from portfolio.estimators import ledoit_wolf_covariance, sample_covariance

    rng = np.random.default_rng(23)
    n_days, n_assets = 80, 4  # short window -> sample vs Ledoit-Wolf differ meaningfully
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    tickers = [f"A{i}" for i in range(n_assets)]
    returns = pd.DataFrame({t: rng.normal(0.0004, 0.02, size=n_days) for t in tickers}, index=dates)
    mu = pd.Series({t: 0.08 for t in tickers})

    sample_sigma = sample_covariance(returns, periods_per_year=252)
    lw_sigma = ledoit_wolf_covariance(returns, periods_per_year=252)

    result_sample = PortfolioOptimizer(mu, sample_sigma, max_weight=1.0).risk_parity()
    result_lw = PortfolioOptimizer(mu, lw_sigma, max_weight=1.0).risk_parity()

    assert np.all(np.isfinite(result_sample.weights.to_numpy()))
    assert np.all(np.isfinite(result_lw.weights.to_numpy()))
    # Not asserting which is "better" -- just that covariance choice can
    # (and in this fixture, does) move the weights.
    assert not np.allclose(result_sample.weights.to_numpy(), result_lw.weights.to_numpy(), atol=1e-4)


# ---------------------------------------------------------------------------
# risk_budgets validation
# ---------------------------------------------------------------------------


def test_risk_parity_custom_risk_budgets_shift_normalized_contributions():
    sigma = pd.DataFrame(np.diag([0.04, 0.04]), index=["A", "B"], columns=["A", "B"])
    mu = pd.Series({"A": 0.08, "B": 0.08})
    optimizer = PortfolioOptimizer(mu, sigma, max_weight=1.0)

    equal_result = optimizer.risk_parity()
    skewed_result = optimizer.risk_parity(risk_budgets=[0.75, 0.25])

    assert equal_result.normalized_risk_contributions["A"] == pytest.approx(0.5, abs=1e-3)
    assert skewed_result.normalized_risk_contributions["A"] == pytest.approx(0.75, abs=1e-3)
    assert skewed_result.normalized_risk_contributions["B"] == pytest.approx(0.25, abs=1e-3)


def test_risk_parity_rejects_risk_budgets_with_wrong_length():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(mu, sigma)
    with pytest.raises(ValueError, match="length"):
        optimizer.risk_parity(risk_budgets=[0.5, 0.5])


def test_risk_parity_rejects_negative_risk_budgets():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(mu, sigma)
    with pytest.raises(ValueError, match="non-negative"):
        optimizer.risk_parity(risk_budgets=[0.5, 0.5, 0.5, -0.5])


def test_risk_parity_rejects_risk_budgets_not_summing_to_one():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(mu, sigma)
    with pytest.raises(ValueError, match="sum to 1"):
        optimizer.risk_parity(risk_budgets=[0.1, 0.1, 0.1, 0.1])


def test_risk_parity_rejects_nan_risk_budgets():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(mu, sigma)
    with pytest.raises(ValueError, match="NaN or infinite"):
        optimizer.risk_parity(risk_budgets=[0.25, 0.25, 0.25, float("nan")])


# ---------------------------------------------------------------------------
# PortfolioOptimizer.evaluate (arbitrary-weights evaluation against mu/Sigma)
# ---------------------------------------------------------------------------


def test_evaluate_matches_manual_metrics_calculation():
    mu = pd.Series({"A": 0.08, "B": 0.10})
    sigma = pd.DataFrame([[0.01, 0.0], [0.0, 0.04]], index=["A", "B"], columns=["A", "B"])
    optimizer = PortfolioOptimizer(mu, sigma, max_weight=1.0)
    weights = pd.Series({"A": 2 / 3, "B": 1 / 3})

    result = optimizer.evaluate(weights, risk_free_rate=0.02)

    expected_return = metrics.portfolio_return(weights, mu)
    expected_vol = metrics.portfolio_volatility(weights, sigma)
    expected_sharpe = metrics.sharpe_ratio(weights, mu, sigma, risk_free_rate=0.02)
    assert result.expected_return == pytest.approx(expected_return)
    assert result.volatility == pytest.approx(expected_vol)
    assert result.sharpe_ratio == pytest.approx(expected_sharpe)
    assert result.success is True


def test_evaluate_does_not_require_weights_to_be_optimal():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(mu, sigma, max_weight=1.0)
    arbitrary_weights = [0.1, 0.2, 0.3, 0.4]
    result = optimizer.evaluate(arbitrary_weights)
    assert result.weights.sum() == pytest.approx(1.0)


def test_evaluate_rejects_weights_not_summing_to_one():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(mu, sigma)
    with pytest.raises(ValueError, match="sum to 1"):
        optimizer.evaluate([0.1, 0.1, 0.1, 0.1])


def test_evaluate_rejects_invalid_risk_free_rate():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(mu, sigma)
    with pytest.raises(ValueError, match="risk_free_rate"):
        optimizer.evaluate(equal_weight_portfolio(4), risk_free_rate=float("nan"))


def test_evaluate_preserves_labels():
    mu, sigma = _four_asset_fixture()
    optimizer = PortfolioOptimizer(mu, sigma)
    result = optimizer.evaluate(equal_weight_portfolio(4))
    assert list(result.weights.index) == list(mu.index)
