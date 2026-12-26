"""Tests for portfolio.risk — Historical/Gaussian VaR & CVaR, Monte Carlo simulation.

Independent-reasoning tests (section 39) hand-compute expected values
using scipy.stats.norm primitives directly rather than invoking the
production gaussian_var/gaussian_cvar formulas. No network access.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from portfolio.risk import (
    MIN_SIMULATED_ASSET_RETURN,
    MIN_SIMULATIONS,
    MonteCarloResult,
    gaussian_cvar,
    gaussian_var,
    historical_cvar,
    historical_var,
    simulate_portfolio_paths,
)

# ---------------------------------------------------------------------------
# Section 37 — Historical VaR
# ---------------------------------------------------------------------------


def test_historical_var_manual_deterministic_series():
    # 20 observations, sorted: -0.10, -0.09, ..., 0.09 (step 0.01), so the
    # 5th percentile (alpha=0.05) via linear interpolation on 20 points:
    # numpy's linear quantile at alpha=0.05 for n=20 sorted ascending
    # values v[0..19] = -0.10..0.09 step 0.01 is computed independently below.
    values = [round(-0.10 + 0.01 * i, 2) for i in range(20)]
    returns = pd.Series(values)
    expected_q = float(np.quantile(np.array(values), 0.05))
    expected_var = max(0.0, -expected_q)
    assert historical_var(returns, confidence_level=0.95) == pytest.approx(expected_var)


def test_historical_var_simple_hand_quantile():
    # 4 observations: easy to hand-verify the linear-interpolation quantile.
    returns = pd.Series([-0.04, -0.02, 0.01, 0.03])
    # alpha=0.10 -> position = alpha*(n-1) = 0.1*3 = 0.3 -> interpolate
    # between sorted[0]=-0.04 and sorted[1]=-0.02: -0.04 + 0.3*(0.02) = -0.034
    expected_q = -0.034
    assert historical_var(returns, confidence_level=0.90) == pytest.approx(-expected_q, abs=1e-9)


@pytest.mark.parametrize("confidence_level", [0.90, 0.95, 0.99])
def test_historical_var_multiple_confidence_levels(confidence_level):
    rng = np.random.default_rng(1)
    returns = pd.Series(rng.normal(0.0005, 0.02, size=500))
    alpha = 1.0 - confidence_level
    expected = max(0.0, -float(np.quantile(returns.to_numpy(), alpha)))
    assert historical_var(returns, confidence_level=confidence_level) == pytest.approx(expected)


def test_historical_var_is_never_negative_even_with_all_positive_returns():
    returns = pd.Series([0.01, 0.02, 0.03, 0.015, 0.025])
    assert historical_var(returns, confidence_level=0.95) == pytest.approx(0.0)


def test_historical_var_rejects_empty_returns():
    with pytest.raises(ValueError, match="empty"):
        historical_var(pd.Series([], dtype=float))


def test_historical_var_rejects_nan_and_infinite():
    with pytest.raises(ValueError, match="NaN or infinite"):
        historical_var(pd.Series([0.01, np.nan, 0.02]))
    with pytest.raises(ValueError, match="NaN or infinite"):
        historical_var(pd.Series([0.01, np.inf, 0.02]))


@pytest.mark.parametrize("bad_confidence", [0.0, 1.0, -0.1, 1.1, float("nan"), float("inf")])
def test_historical_var_rejects_invalid_confidence_level(bad_confidence):
    returns = pd.Series([0.01, -0.02, 0.03])
    with pytest.raises(ValueError):
        historical_var(returns, confidence_level=bad_confidence)


# ---------------------------------------------------------------------------
# Section 38 — Historical CVaR
# ---------------------------------------------------------------------------


def test_historical_cvar_manual_known_tail():
    # 10 observations; alpha=0.20 -> quantile position = 0.2*9=1.8 ->
    # interpolate sorted[1] and sorted[2].
    values = [-0.10, -0.08, -0.05, -0.02, -0.01, 0.0, 0.01, 0.02, 0.04, 0.06]
    returns = pd.Series(values)
    sorted_vals = sorted(values)
    expected_q = sorted_vals[1] + 0.8 * (sorted_vals[2] - sorted_vals[1])
    tail = [v for v in values if v <= expected_q]
    expected_cvar = max(0.0, -(sum(tail) / len(tail)))
    assert historical_cvar(returns, confidence_level=0.80) == pytest.approx(expected_cvar)


def test_historical_cvar_at_least_var_for_random_fixture():
    rng = np.random.default_rng(3)
    returns = pd.Series(rng.normal(0.0002, 0.025, size=300))
    for confidence_level in (0.90, 0.95, 0.99):
        var = historical_var(returns, confidence_level=confidence_level)
        cvar = historical_cvar(returns, confidence_level=confidence_level)
        assert cvar >= var - 1e-12


def test_historical_cvar_tail_includes_the_threshold_itself():
    # Construct a series with several observations exactly at the quantile
    # value by using a repeated minimum so the inclusion rule is visible.
    returns = pd.Series([-0.05, -0.05, -0.05, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07])
    alpha = 0.3
    q = float(np.quantile(returns.to_numpy(), alpha))
    tail = returns.to_numpy()[returns.to_numpy() <= q]
    expected = max(0.0, -float(tail.mean()))
    assert historical_cvar(returns, confidence_level=0.70) == pytest.approx(expected)


def test_historical_cvar_rejects_empty_and_invalid_confidence():
    with pytest.raises(ValueError):
        historical_cvar(pd.Series([], dtype=float))
    with pytest.raises(ValueError):
        historical_cvar(pd.Series([0.01, 0.02]), confidence_level=1.5)


# ---------------------------------------------------------------------------
# Section 39 — Gaussian VaR/CVaR: independent hand-computation (not calling
# the production function's own formula blindly)
# ---------------------------------------------------------------------------


def test_gaussian_var_matches_independent_normal_quantile_calculation():
    mu, sigma, confidence = 0.0008, 0.015, 0.95
    alpha = 1.0 - confidence
    z = norm.ppf(alpha)  # independent primitive, not gaussian_var's internals
    q_independent = mu + z * sigma
    expected_var = max(0.0, -q_independent)
    assert gaussian_var(mu, sigma, confidence_level=confidence) == pytest.approx(expected_var)


def test_gaussian_cvar_matches_independent_expected_shortfall_formula():
    mu, sigma, confidence = 0.0005, 0.02, 0.99
    alpha = 1.0 - confidence
    z = norm.ppf(alpha)
    # Standard Normal expected-shortfall identity, derived independently:
    # E[R | R <= mu + z*sigma] = mu - sigma * phi(z) / alpha
    expected_shortfall = mu - sigma * norm.pdf(z) / alpha
    expected_cvar = max(0.0, -expected_shortfall)
    assert gaussian_cvar(mu, sigma, confidence_level=confidence) == pytest.approx(expected_cvar)


@pytest.mark.parametrize("confidence_level", [0.90, 0.95, 0.99])
def test_gaussian_cvar_strictly_exceeds_var_for_positive_volatility(confidence_level):
    var = gaussian_var(0.0003, 0.018, confidence_level=confidence_level)
    cvar = gaussian_cvar(0.0003, 0.018, confidence_level=confidence_level)
    assert cvar > var


def test_gaussian_var_and_cvar_equal_at_zero_volatility():
    var = gaussian_var(0.001, 0.0, confidence_level=0.95)
    cvar = gaussian_cvar(0.001, 0.0, confidence_level=0.95)
    assert var == pytest.approx(cvar)
    assert var == pytest.approx(max(0.0, -0.001))


def test_gaussian_var_horizon_scaling_matches_manual_scaling():
    mu, sigma, confidence, horizon = 0.0004, 0.012, 0.95, 21
    one_period_mu_h = mu * horizon
    one_period_sigma_h = sigma * np.sqrt(horizon)
    z = norm.ppf(1.0 - confidence)
    expected = max(0.0, -(one_period_mu_h + z * one_period_sigma_h))
    assert gaussian_var(mu, sigma, confidence_level=confidence, horizon_periods=horizon) == pytest.approx(expected)


def test_gaussian_var_rejects_negative_sigma():
    with pytest.raises(ValueError, match="sigma_periodic"):
        gaussian_var(0.001, -0.01)


def test_gaussian_var_rejects_invalid_horizon():
    with pytest.raises(ValueError, match="horizon_periods"):
        gaussian_var(0.001, 0.01, horizon_periods=0)
    with pytest.raises(ValueError, match="horizon_periods"):
        gaussian_var(0.001, 0.01, horizon_periods=2.5)
    with pytest.raises(ValueError, match="horizon_periods"):
        gaussian_var(0.001, 0.01, horizon_periods=-5)


# ---------------------------------------------------------------------------
# Monte Carlo fixtures
# ---------------------------------------------------------------------------


def _two_asset_inputs():
    mu = pd.Series({"A": 0.08, "B": 0.10})
    sigma = pd.DataFrame([[0.04, 0.02], [0.02, 0.05]], index=["A", "B"], columns=["A", "B"])
    weights = pd.Series({"A": 0.5, "B": 0.5})
    return mu, sigma, weights


# ---------------------------------------------------------------------------
# Section 40 — Simulation reproducibility
# ---------------------------------------------------------------------------


def test_same_seed_gives_identical_terminal_values():
    mu, sigma, weights = _two_asset_inputs()
    result_a = simulate_portfolio_paths(mu, sigma, weights, n_simulations=500, horizon_days=63, random_seed=7)
    result_b = simulate_portfolio_paths(mu, sigma, weights, n_simulations=500, horizon_days=63, random_seed=7)
    np.testing.assert_array_equal(result_a.terminal_values, result_b.terminal_values)


def test_different_seeds_give_different_terminal_values():
    mu, sigma, weights = _two_asset_inputs()
    result_a = simulate_portfolio_paths(mu, sigma, weights, n_simulations=500, horizon_days=63, random_seed=1)
    result_b = simulate_portfolio_paths(mu, sigma, weights, n_simulations=500, horizon_days=63, random_seed=2)
    assert not np.array_equal(result_a.terminal_values, result_b.terminal_values)


# ---------------------------------------------------------------------------
# Section 41 — Zero-volatility Monte Carlo
# ---------------------------------------------------------------------------


def test_zero_volatility_collapses_to_deterministic_terminal_value():
    mu = pd.Series({"A": 0.10, "B": 0.10})
    sigma = pd.DataFrame(np.zeros((2, 2)), index=["A", "B"], columns=["A", "B"])
    weights = pd.Series({"A": 0.5, "B": 0.5})
    horizon_days = 252
    result = simulate_portfolio_paths(
        mu, sigma, weights, horizon_days=horizon_days, n_simulations=200, initial_value=1.0, random_seed=0
    )
    daily_return = 0.10 / 252
    expected_terminal = (1.0 + daily_return) ** horizon_days
    assert result.terminal_values == pytest.approx(np.full(200, expected_terminal))
    assert result.median_terminal_value == pytest.approx(expected_terminal)
    assert result.probability_of_loss == pytest.approx(0.0)
    assert result.var == pytest.approx(0.0)
    assert result.cvar == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Section 42 — Correlation
# ---------------------------------------------------------------------------


def test_simulated_correlation_matches_requested_correlation():
    rho = 0.8
    sigma_a, sigma_b = 0.02, 0.03
    cov_ab = rho * sigma_a * sigma_b
    mu = pd.Series({"A": 0.08, "B": 0.08})
    sigma = pd.DataFrame(
        [[sigma_a**2, cov_ab], [cov_ab, sigma_b**2]], index=["A", "B"], columns=["A", "B"]
    ) * 252  # annualize (simulate_portfolio_paths divides by periods_per_year internally)
    weights = pd.Series({"A": 0.5, "B": 0.5})

    result = simulate_portfolio_paths(
        mu, sigma, weights, horizon_days=1, n_simulations=200_000, initial_value=1.0,
        random_seed=123, store_paths=False,
    )
    # Reconstruct the raw simulated asset returns independently using the
    # same seed/model to check correlation (not exposed on MonteCarloResult
    # by design -- paths store wealth, not per-asset returns).
    rng = np.random.default_rng(123)
    asset_returns = rng.multivariate_normal(
        mu.to_numpy() / 252, sigma.to_numpy() / 252, size=(200_000, 1)
    )
    empirical_corr = np.corrcoef(asset_returns[:, 0, 0], asset_returns[:, 0, 1])[0, 1]
    assert empirical_corr == pytest.approx(rho, abs=0.02)
    # Ties the reconstruction above to what the function actually simulated.
    np.testing.assert_allclose(result.terminal_values, 1.0 + asset_returns[:, 0] @ weights.to_numpy())


# ---------------------------------------------------------------------------
# Section 43 — Scale invariance
# ---------------------------------------------------------------------------


def test_scale_invariance_of_terminal_value_quantiles_and_risk_percentages():
    mu, sigma, weights = _two_asset_inputs()
    result_100 = simulate_portfolio_paths(
        mu, sigma, weights, n_simulations=2000, horizon_days=63, initial_value=100.0, random_seed=55
    )
    result_1000 = simulate_portfolio_paths(
        mu, sigma, weights, n_simulations=2000, horizon_days=63, initial_value=1000.0, random_seed=55
    )

    np.testing.assert_allclose(result_1000.terminal_values, result_100.terminal_values * 10.0)
    assert result_1000.median_terminal_value == pytest.approx(result_100.median_terminal_value * 10.0)
    assert result_1000.percentile_5 == pytest.approx(result_100.percentile_5 * 10.0)
    assert result_1000.percentile_95 == pytest.approx(result_100.percentile_95 * 10.0)
    assert result_1000.probability_of_loss == pytest.approx(result_100.probability_of_loss)
    assert result_1000.var == pytest.approx(result_100.var)
    assert result_1000.cvar == pytest.approx(result_100.cvar)


# ---------------------------------------------------------------------------
# Section 44 — Probability of loss
# ---------------------------------------------------------------------------


def test_probability_of_loss_is_near_zero_for_strongly_positive_deterministic_drift():
    mu = pd.Series({"A": 0.30, "B": 0.30})
    sigma = pd.DataFrame(np.zeros((2, 2)), index=["A", "B"], columns=["A", "B"])
    weights = pd.Series({"A": 0.5, "B": 0.5})
    result = simulate_portfolio_paths(mu, sigma, weights, horizon_days=252, n_simulations=200, random_seed=0)
    assert result.probability_of_loss == pytest.approx(0.0)


def test_probability_of_loss_is_near_one_for_strongly_negative_deterministic_drift():
    mu = pd.Series({"A": -0.30, "B": -0.30})
    sigma = pd.DataFrame(np.zeros((2, 2)), index=["A", "B"], columns=["A", "B"])
    weights = pd.Series({"A": 0.5, "B": 0.5})
    result = simulate_portfolio_paths(mu, sigma, weights, horizon_days=252, n_simulations=200, random_seed=0)
    assert result.probability_of_loss == pytest.approx(1.0)


def test_probability_of_loss_near_half_for_zero_drift_with_volatility():
    mu = pd.Series({"A": 0.0, "B": 0.0})
    sigma = pd.DataFrame([[0.04, 0.0], [0.0, 0.04]], index=["A", "B"], columns=["A", "B"])
    weights = pd.Series({"A": 0.5, "B": 0.5})
    result = simulate_portfolio_paths(
        mu, sigma, weights, horizon_days=21, n_simulations=20_000, random_seed=99
    )
    assert result.probability_of_loss == pytest.approx(0.5, abs=0.05)


# ---------------------------------------------------------------------------
# Section 45 — Estimator integration (Historical Mean+Sample vs EWMA+Ledoit-Wolf)
# ---------------------------------------------------------------------------


def test_monte_carlo_runs_successfully_with_both_estimator_configurations():
    from portfolio.estimators import (
        COVARIANCE_ESTIMATOR_LEDOIT_WOLF,
        RETURN_ESTIMATOR_EWMA,
        estimate_parameters,
    )

    rng = np.random.default_rng(13)
    n_days, n_assets = 300, 3
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    tickers = [f"A{i}" for i in range(n_assets)]
    returns = pd.DataFrame({t: rng.normal(0.0004, 0.015, size=n_days) for t in tickers}, index=dates)
    max_weight = 0.6

    from portfolio.optimizer import PortfolioOptimizer

    baseline = estimate_parameters(returns, periods_per_year=252)
    alternative = estimate_parameters(
        returns, return_method=RETURN_ESTIMATOR_EWMA, covariance_method=COVARIANCE_ESTIMATOR_LEDOIT_WOLF,
        periods_per_year=252, ewma_span=30,
    )

    weights_baseline = PortfolioOptimizer(
        baseline.expected_returns, baseline.covariance_matrix, max_weight=max_weight
    ).max_sharpe(risk_free_rate=0.02).weights
    weights_alt = PortfolioOptimizer(
        alternative.expected_returns, alternative.covariance_matrix, max_weight=max_weight
    ).max_sharpe(risk_free_rate=0.02).weights

    result_baseline = simulate_portfolio_paths(
        baseline.expected_returns, baseline.covariance_matrix, weights_baseline,
        n_simulations=500, horizon_days=63, random_seed=5,
    )
    result_alt = simulate_portfolio_paths(
        alternative.expected_returns, alternative.covariance_matrix, weights_alt,
        n_simulations=500, horizon_days=63, random_seed=5,
    )

    for result, weights in ((result_baseline, weights_baseline), (result_alt, weights_alt)):
        assert isinstance(result, MonteCarloResult)
        assert weights.sum() == pytest.approx(1.0, abs=1e-6)
        assert (weights <= max_weight + 1e-6).all()
        assert len(result.terminal_values) == 500


def test_monte_carlo_works_unchanged_with_risk_parity_weights():
    # Phase 14 section 26: Risk Parity weights + existing mu/Sigma ->
    # Monte Carlo works, with NO Risk-Parity-specific code in risk.py
    # (confirmed structurally in test_estimators.py's equivalent BL
    # check; here we confirm the actual numerical integration).
    from portfolio.optimizer import PortfolioOptimizer

    mu = pd.Series({"A": 0.08, "B": 0.10, "C": 0.07})
    sigma = pd.DataFrame(
        [[0.04, 0.01, 0.0], [0.01, 0.09, 0.015], [0.0, 0.015, 0.0625]],
        index=["A", "B", "C"], columns=["A", "B", "C"],
    )
    risk_parity_weights = PortfolioOptimizer(mu, sigma, max_weight=0.6).risk_parity().weights

    result = simulate_portfolio_paths(
        mu, sigma, risk_parity_weights, horizon_days=126, n_simulations=1000, random_seed=11
    )
    assert isinstance(result, MonteCarloResult)
    assert np.all(np.isfinite(result.terminal_values))
    assert len(result.terminal_values) == 1000


# ---------------------------------------------------------------------------
# Monte Carlo validation
# ---------------------------------------------------------------------------


def test_simulate_portfolio_paths_rejects_too_few_simulations():
    mu, sigma, weights = _two_asset_inputs()
    with pytest.raises(ValueError, match="n_simulations"):
        simulate_portfolio_paths(mu, sigma, weights, n_simulations=MIN_SIMULATIONS - 1)


def test_simulate_portfolio_paths_rejects_non_positive_horizon():
    mu, sigma, weights = _two_asset_inputs()
    with pytest.raises(ValueError, match="horizon_days"):
        simulate_portfolio_paths(mu, sigma, weights, horizon_days=0)


def test_simulate_portfolio_paths_rejects_non_positive_initial_value():
    mu, sigma, weights = _two_asset_inputs()
    with pytest.raises(ValueError, match="initial_value"):
        simulate_portfolio_paths(mu, sigma, weights, initial_value=0.0)


def test_simulate_portfolio_paths_rejects_asymmetric_covariance():
    mu, _, weights = _two_asset_inputs()
    asymmetric = pd.DataFrame([[0.04, 0.02], [0.03, 0.05]], index=["A", "B"], columns=["A", "B"])
    with pytest.raises(ValueError, match="symmetric"):
        simulate_portfolio_paths(mu, asymmetric, weights)


def test_simulate_portfolio_paths_rejects_mismatched_dimensions():
    mu = pd.Series({"A": 0.08, "B": 0.10, "C": 0.05})
    sigma = pd.DataFrame([[0.04, 0.02], [0.02, 0.05]], index=["A", "B"], columns=["A", "B"])
    weights = pd.Series({"A": 0.5, "B": 0.5})
    with pytest.raises(ValueError, match="dimensions must match"):
        simulate_portfolio_paths(mu, sigma, weights)


def test_simulate_portfolio_paths_rejects_weights_not_summing_to_one():
    mu, sigma, _ = _two_asset_inputs()
    bad_weights = pd.Series({"A": 0.5, "B": 0.6})
    with pytest.raises(ValueError, match="sum to 1"):
        simulate_portfolio_paths(mu, sigma, bad_weights)


def test_simulate_portfolio_paths_store_paths_false_gives_none():
    mu, sigma, weights = _two_asset_inputs()
    result = simulate_portfolio_paths(
        mu, sigma, weights, n_simulations=200, horizon_days=10, store_paths=False
    )
    assert result.paths is None


def test_simulate_portfolio_paths_caps_stored_paths_independent_of_n_simulations():
    mu, sigma, weights = _two_asset_inputs()
    result = simulate_portfolio_paths(
        mu, sigma, weights, n_simulations=1000, horizon_days=10, store_paths=True, max_stored_paths=25
    )
    assert result.paths.shape == (25, 11)  # horizon_days + 1 (day 0 included)
    assert len(result.terminal_values) == 1000  # NOT capped


def test_extreme_volatility_triggers_asset_return_floor():
    # Pathologically large volatility -- the clipping floor must prevent
    # any simulated day's portfolio multiplier (1 + portfolio_return)
    # from going to zero or negative, which would otherwise be possible
    # with an unclipped extreme Normal draw.
    mu = pd.Series({"A": 0.0, "B": 0.0})
    huge_vol = 50.0  # 5000% annual vol -- deliberately absurd to force extreme draws
    sigma = pd.DataFrame(
        [[huge_vol**2, 0.0], [0.0, huge_vol**2]], index=["A", "B"], columns=["A", "B"]
    )
    weights = pd.Series({"A": 1.0, "B": 0.0})
    result = simulate_portfolio_paths(
        mu, sigma, weights, horizon_days=5, n_simulations=5000, random_seed=0, store_paths=False
    )
    assert np.all(np.isfinite(result.terminal_values))
    assert np.all(result.terminal_values > 0.0)


def test_realistic_volatility_floor_is_a_no_op():
    # For realistic daily volatility the clipping floor should never
    # actually trigger -- confirms it's a last-resort guard, not an
    # active distortion of ordinary scenarios.
    mu = pd.Series({"A": 0.08, "B": 0.10})
    sigma = pd.DataFrame([[0.04, 0.0], [0.0, 0.05]], index=["A", "B"], columns=["A", "B"])
    rng = np.random.default_rng(42)
    mu_daily = mu.to_numpy() / 252
    sigma_daily = sigma.to_numpy() / 252
    raw_draws = rng.multivariate_normal(mu_daily, sigma_daily, size=(10_000, 252))
    assert raw_draws.min() > MIN_SIMULATED_ASSET_RETURN


def test_simulate_portfolio_paths_rejects_nan_expected_returns():
    mu = pd.Series({"A": np.nan, "B": 0.10})
    sigma = pd.DataFrame([[0.04, 0.02], [0.02, 0.05]], index=["A", "B"], columns=["A", "B"])
    weights = pd.Series({"A": 0.5, "B": 0.5})
    with pytest.raises(ValueError, match="NaN or infinite"):
        simulate_portfolio_paths(mu, sigma, weights)
