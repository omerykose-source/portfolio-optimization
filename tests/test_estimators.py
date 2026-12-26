"""Tests for portfolio.estimators — the parameter-estimation layer.

Covers: historical-mean/sample-covariance exact equivalence with
portfolio.metrics (no subtle ddof change), EWMA recency sensitivity and
parameter validation, Ledoit-Wolf shape/symmetry/labels/annotation/PSD
and conditioning improvement on a deliberately collinear fixture, the
unified estimate_parameters orchestration API, and missing-data
rejection. No network access.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio import metrics
from portfolio.black_litterman import AbsoluteView, black_litterman_posterior_returns
from portfolio.estimators import (
    COVARIANCE_ESTIMATOR_LEDOIT_WOLF,
    COVARIANCE_ESTIMATOR_SAMPLE,
    COVARIANCE_ESTIMATORS,
    RETURN_ESTIMATOR_BLACK_LITTERMAN,
    RETURN_ESTIMATOR_EWMA,
    RETURN_ESTIMATOR_HISTORICAL_MEAN,
    RETURN_ESTIMATORS,
    EstimatedParameters,
    estimate_parameters,
    ewma_returns,
    historical_mean_returns,
    ledoit_wolf_covariance,
    sample_covariance,
)


def _make_returns(n_days: int = 300, n_assets: int = 4, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    tickers = [f"A{i}" for i in range(n_assets)]
    data = {t: rng.normal(0.0005, 0.015, size=n_days) for t in tickers}
    return pd.DataFrame(data, index=dates)


# ---------------------------------------------------------------------------
# Section 15 — Historical mean reuses portfolio.metrics exactly (no ddof change)
# ---------------------------------------------------------------------------


def test_historical_mean_returns_matches_metrics_annualized_return_exactly():
    returns = _make_returns()
    expected = metrics.annualized_return(returns, periods_per_year=252)
    actual = historical_mean_returns(returns, periods_per_year=252)
    pd.testing.assert_series_equal(actual, expected)


def test_sample_covariance_matches_metrics_covariance_matrix_exactly():
    returns = _make_returns()
    expected = metrics.covariance_matrix(returns, periods_per_year=252)
    actual = sample_covariance(returns, periods_per_year=252)
    pd.testing.assert_frame_equal(actual, expected)


def test_historical_mean_and_sample_covariance_reject_empty_returns():
    empty = pd.DataFrame(columns=["A", "B"], dtype=float)
    with pytest.raises(ValueError):
        historical_mean_returns(empty)
    with pytest.raises(ValueError):
        sample_covariance(empty)


def test_historical_mean_and_sample_covariance_reject_nan():
    returns = _make_returns()
    returns.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        historical_mean_returns(returns)
    with pytest.raises(ValueError, match="NaN or infinite"):
        sample_covariance(returns)


def test_historical_mean_and_sample_covariance_reject_infinite():
    returns = _make_returns()
    returns.iloc[0, 0] = np.inf
    with pytest.raises(ValueError, match="NaN or infinite"):
        historical_mean_returns(returns)
    with pytest.raises(ValueError, match="NaN or infinite"):
        sample_covariance(returns)


# ---------------------------------------------------------------------------
# Section 18 — EWMA recency sensitivity (independent reasoning, not a
# comparison against the same pandas call the implementation itself uses)
# ---------------------------------------------------------------------------


def test_ewma_exceeds_historical_mean_for_deliberately_skewed_recency_fixture():
    # Old observations mostly low/negative, recent observations strongly
    # positive -- a real distributional shift, not noise. The historical
    # mean treats every observation equally; EWMA must weight the recent,
    # positive regime more heavily and therefore report a HIGHER mean.
    n_old, n_recent = 200, 20
    old = np.full(n_old, -0.001)
    recent = np.full(n_recent, 0.02)
    periodic = np.concatenate([old, recent])
    dates = pd.bdate_range("2021-01-04", periods=len(periodic))
    returns = pd.DataFrame({"A": periodic}, index=dates)

    historical = historical_mean_returns(returns, periods_per_year=252)["A"]
    ewma = ewma_returns(returns, span=10, periods_per_year=252)["A"]

    assert ewma > historical


def test_ewma_manual_three_point_matches_hand_computed_formula():
    # Independent, hand-computed check of the exact pandas adjust=True
    # EWMA formula for a short series, not merely re-invoking the same
    # pandas call the implementation uses with the same arguments blindly:
    #   weight_i (most recent=i=0) = (1-alpha)^i,  alpha = 2/(span+1)
    #   ewma = sum(weight_i * x_i) / sum(weight_i)
    span = 2.0
    alpha = 2.0 / (span + 1.0)
    x0, x1, x2 = 0.01, -0.02, 0.03  # chronological: oldest -> newest
    dates = pd.bdate_range("2022-01-03", periods=3)
    returns = pd.DataFrame({"A": [x0, x1, x2]}, index=dates)

    w0, w1, w2 = (1 - alpha) ** 2, (1 - alpha) ** 1, (1 - alpha) ** 0  # oldest->newest weights
    expected_periodic = (w0 * x0 + w1 * x1 + w2 * x2) / (w0 + w1 + w2)
    expected_annualized = expected_periodic * 252

    actual = ewma_returns(returns, span=span, periods_per_year=252)["A"]
    assert actual == pytest.approx(expected_annualized)


# ---------------------------------------------------------------------------
# Section 19 — EWMA parameter validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_span", [0.0, -5.0, 1.0, float("nan"), float("inf")])
def test_ewma_rejects_invalid_span(bad_span):
    returns = _make_returns()
    with pytest.raises(ValueError):
        ewma_returns(returns, span=bad_span)


def test_ewma_rejects_empty_and_nan_and_infinite_returns():
    empty = pd.DataFrame(columns=["A"], dtype=float)
    with pytest.raises(ValueError):
        ewma_returns(empty)

    returns = _make_returns()
    returns.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        ewma_returns(returns)

    returns = _make_returns()
    returns.iloc[0, 0] = np.inf
    with pytest.raises(ValueError, match="NaN or infinite"):
        ewma_returns(returns)


# ---------------------------------------------------------------------------
# Section 16 — Ledoit-Wolf: shape, finiteness, symmetry, labels, annualization, PSD
# ---------------------------------------------------------------------------


def test_ledoit_wolf_output_shape_and_labels():
    returns = _make_returns(n_assets=4)
    sigma = ledoit_wolf_covariance(returns, periods_per_year=252)
    assert sigma.shape == (4, 4)
    assert list(sigma.index) == list(returns.columns)
    assert list(sigma.columns) == list(returns.columns)


def test_ledoit_wolf_values_are_finite():
    returns = _make_returns()
    sigma = ledoit_wolf_covariance(returns)
    assert np.isfinite(sigma.to_numpy()).all()


def test_ledoit_wolf_is_symmetric():
    returns = _make_returns()
    sigma = ledoit_wolf_covariance(returns)
    np.testing.assert_allclose(sigma.to_numpy(), sigma.to_numpy().T)


def test_ledoit_wolf_annualization_applied_exactly_once():
    returns = _make_returns()
    periodic_only = ledoit_wolf_covariance(returns, periods_per_year=1)
    annualized = ledoit_wolf_covariance(returns, periods_per_year=252)
    np.testing.assert_allclose(annualized.to_numpy(), periodic_only.to_numpy() * 252)


def test_ledoit_wolf_is_positive_semidefinite_within_tolerance():
    # Eigendecomposition-based PSD check -- appropriate in TEST code only
    # (see portfolio.metrics.portfolio_variance's docstring for why this
    # is deliberately NOT done in production code on every call).
    returns = _make_returns(n_assets=6, seed=3)
    sigma = ledoit_wolf_covariance(returns)
    eigenvalues = np.linalg.eigvalsh(sigma.to_numpy())
    assert eigenvalues.min() >= -1e-10


def test_ledoit_wolf_rejects_empty_and_nan_and_infinite_returns():
    empty = pd.DataFrame(columns=["A", "B"], dtype=float)
    with pytest.raises(ValueError):
        ledoit_wolf_covariance(empty)

    returns = _make_returns()
    returns.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        ledoit_wolf_covariance(returns)

    returns = _make_returns()
    returns.iloc[0, 0] = np.inf
    with pytest.raises(ValueError, match="NaN or infinite"):
        ledoit_wolf_covariance(returns)


# ---------------------------------------------------------------------------
# Section 17 — Conditioning: Ledoit-Wolf on a deliberately near-collinear fixture
# ---------------------------------------------------------------------------


def test_ledoit_wolf_improves_conditioning_on_near_collinear_fixture():
    # Construct 5 highly correlated/near-collinear assets from one
    # common factor plus tiny idiosyncratic noise, over a short window --
    # exactly the regime the module docstring describes as producing a
    # noisy/poorly conditioned sample covariance. This is a claim about
    # THIS fixture only, not a universal guarantee (see module docstring).
    rng = np.random.default_rng(11)
    n_days, n_assets = 40, 5  # short window, deliberately << n_assets * 10
    common_factor = rng.normal(0.0, 0.015, size=n_days)
    data = {}
    for i in range(n_assets):
        idiosyncratic = rng.normal(0.0, 0.0005, size=n_days)
        data[f"A{i}"] = common_factor + idiosyncratic
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    returns = pd.DataFrame(data, index=dates)

    sample_sigma = sample_covariance(returns, periods_per_year=1)
    lw_sigma = ledoit_wolf_covariance(returns, periods_per_year=1)

    sample_cond = np.linalg.cond(sample_sigma.to_numpy())
    lw_cond = np.linalg.cond(lw_sigma.to_numpy())

    assert np.isfinite(lw_cond)
    assert lw_cond < sample_cond


# ---------------------------------------------------------------------------
# Unified estimate_parameters orchestration API
# ---------------------------------------------------------------------------


def test_estimate_parameters_default_matches_historical_mean_and_sample():
    returns = _make_returns()
    result = estimate_parameters(returns, periods_per_year=252)
    assert isinstance(result, EstimatedParameters)
    pd.testing.assert_series_equal(result.expected_returns, historical_mean_returns(returns, periods_per_year=252))
    pd.testing.assert_frame_equal(result.covariance_matrix, sample_covariance(returns, periods_per_year=252))
    assert result.metadata["return_method"] == RETURN_ESTIMATOR_HISTORICAL_MEAN
    assert result.metadata["covariance_method"] == COVARIANCE_ESTIMATOR_SAMPLE
    assert "ewma_span" not in result.metadata


def test_estimate_parameters_ewma_and_ledoit_wolf():
    returns = _make_returns()
    result = estimate_parameters(
        returns,
        return_method=RETURN_ESTIMATOR_EWMA,
        covariance_method=COVARIANCE_ESTIMATOR_LEDOIT_WOLF,
        periods_per_year=252,
        ewma_span=30,
    )
    pd.testing.assert_series_equal(result.expected_returns, ewma_returns(returns, span=30, periods_per_year=252))
    pd.testing.assert_frame_equal(result.covariance_matrix, ledoit_wolf_covariance(returns, periods_per_year=252))
    assert result.metadata["return_method"] == RETURN_ESTIMATOR_EWMA
    assert result.metadata["covariance_method"] == COVARIANCE_ESTIMATOR_LEDOIT_WOLF
    assert result.metadata["ewma_span"] == 30


def test_estimate_parameters_rejects_unknown_return_method():
    returns = _make_returns()
    with pytest.raises(ValueError, match="Unknown return_method"):
        estimate_parameters(returns, return_method="made_up")


def test_estimate_parameters_rejects_unknown_covariance_method():
    returns = _make_returns()
    with pytest.raises(ValueError, match="Unknown covariance_method"):
        estimate_parameters(returns, covariance_method="made_up")


def test_estimate_parameters_does_not_retain_raw_returns():
    returns = _make_returns()
    result = estimate_parameters(returns)
    assert "returns" not in result.metadata
    assert not any(isinstance(v, pd.DataFrame) and v.equals(returns) for v in result.metadata.values())


@pytest.mark.parametrize("method", RETURN_ESTIMATORS)
def test_all_return_methods_are_wired_through_estimate_parameters(method):
    returns = _make_returns()
    result = estimate_parameters(returns, return_method=method)
    assert len(result.expected_returns) == returns.shape[1]


@pytest.mark.parametrize("method", COVARIANCE_ESTIMATORS)
def test_all_covariance_methods_are_wired_through_estimate_parameters(method):
    returns = _make_returns()
    result = estimate_parameters(returns, covariance_method=method)
    assert result.covariance_matrix.shape == (returns.shape[1], returns.shape[1])


# ---------------------------------------------------------------------------
# Section 25 — Comparison experiment: Historical Mean + Sample vs EWMA + Ledoit-Wolf
# ---------------------------------------------------------------------------


def test_comparison_experiment_both_estimator_configs_produce_valid_portfolios():
    from portfolio.optimizer import PortfolioOptimizer

    returns = _make_returns(n_assets=4, seed=21)
    max_weight = 0.45

    baseline = estimate_parameters(
        returns, return_method=RETURN_ESTIMATOR_HISTORICAL_MEAN, covariance_method=COVARIANCE_ESTIMATOR_SAMPLE
    )
    alternative = estimate_parameters(
        returns,
        return_method=RETURN_ESTIMATOR_EWMA,
        covariance_method=COVARIANCE_ESTIMATOR_LEDOIT_WOLF,
        ewma_span=20,
    )

    optimizer_a = PortfolioOptimizer(baseline.expected_returns, baseline.covariance_matrix, max_weight=max_weight)
    optimizer_b = PortfolioOptimizer(
        alternative.expected_returns, alternative.covariance_matrix, max_weight=max_weight
    )

    result_a = optimizer_a.max_sharpe(risk_free_rate=0.02)
    result_b = optimizer_b.max_sharpe(risk_free_rate=0.02)

    # Both valid: weights sum to 1, respect max_weight, are long-only.
    for result in (result_a, result_b):
        assert result.weights.sum() == pytest.approx(1.0, abs=1e-6)
        assert (result.weights >= -1e-9).all()
        assert (result.weights <= max_weight + 1e-6).all()

    # Weights MAY differ -- not asserted to be different (would be a
    # flaky, fixture-dependent claim), just that both are independently
    # valid. No claim that either has higher return or Sharpe.
    from portfolio.efficient_frontier import generate_efficient_frontier

    frontier_a = generate_efficient_frontier(optimizer_a, n_points=5, risk_free_rate=0.02)
    frontier_b = generate_efficient_frontier(optimizer_b, n_points=5, risk_free_rate=0.02)
    assert len(frontier_a) == 5
    assert len(frontier_b) == 5


# ---------------------------------------------------------------------------
# Phase 13 — Black-Litterman integration into the unified estimator API
# ---------------------------------------------------------------------------


def test_estimate_parameters_black_litterman_no_views_matches_equilibrium_prior():
    returns = _make_returns()
    result = estimate_parameters(returns, return_method=RETURN_ESTIMATOR_BLACK_LITTERMAN, covariance_method=COVARIANCE_ESTIMATOR_SAMPLE)
    sigma = sample_covariance(returns, periods_per_year=252)
    bl = black_litterman_posterior_returns(sigma)
    pd.testing.assert_series_equal(result.expected_returns, bl.posterior_returns, check_names=False)
    pd.testing.assert_frame_equal(result.covariance_matrix, sigma)


def test_estimate_parameters_black_litterman_uses_the_same_sigma_it_returns():
    # Section 15: BL must not compute a second, unrelated covariance
    # matrix -- the Sigma used for the prior/Omega must be IDENTICAL to
    # EstimatedParameters.covariance_matrix.
    returns = _make_returns()
    views = [AbsoluteView(asset="A0", expected_return=0.15, confidence=0.6)]
    result = estimate_parameters(
        returns, return_method=RETURN_ESTIMATOR_BLACK_LITTERMAN, covariance_method=COVARIANCE_ESTIMATOR_LEDOIT_WOLF,
        views=views,
    )
    lw_sigma = ledoit_wolf_covariance(returns, periods_per_year=252)
    pd.testing.assert_frame_equal(result.covariance_matrix, lw_sigma)
    bl_direct = black_litterman_posterior_returns(lw_sigma, views=views)
    pd.testing.assert_series_equal(result.expected_returns, bl_direct.posterior_returns, check_names=False)


def test_estimate_parameters_black_litterman_with_views_differs_from_no_views():
    returns = _make_returns()
    no_view_result = estimate_parameters(returns, return_method=RETURN_ESTIMATOR_BLACK_LITTERMAN)
    view_result = estimate_parameters(
        returns, return_method=RETURN_ESTIMATOR_BLACK_LITTERMAN,
        views=[AbsoluteView(asset="A0", expected_return=0.30, confidence=0.8)],
    )
    assert not np.allclose(no_view_result.expected_returns.to_numpy(), view_result.expected_returns.to_numpy())


def test_estimate_parameters_black_litterman_metadata_contains_bl_fields():
    returns = _make_returns()
    result = estimate_parameters(
        returns, return_method=RETURN_ESTIMATOR_BLACK_LITTERMAN, risk_aversion=3.0, tau=0.1,
        views=[AbsoluteView(asset="A0", expected_return=0.1, confidence=0.5)],
    )
    assert result.metadata["return_method"] == RETURN_ESTIMATOR_BLACK_LITTERMAN
    assert result.metadata["risk_aversion"] == 3.0
    assert result.metadata["tau"] == 0.1
    assert result.metadata["n_views"] == 1
    assert "prior_method" in result.metadata


def test_estimate_parameters_rejects_black_litterman_with_invalid_view():
    returns = _make_returns()
    with pytest.raises(ValueError, match="Unknown asset"):
        estimate_parameters(
            returns, return_method=RETURN_ESTIMATOR_BLACK_LITTERMAN,
            views=[AbsoluteView(asset="NOT_AN_ASSET", expected_return=0.1, confidence=0.5)],
        )


# ---------------------------------------------------------------------------
# Section 17 — Minimum Variance invariant: changing only the return method
# must never change Minimum Variance weights (it never consults mu).
# ---------------------------------------------------------------------------


def test_minimum_variance_weights_unaffected_by_return_method_choice():
    from portfolio.optimizer import PortfolioOptimizer

    returns = _make_returns(n_assets=4, seed=31)
    sigma = sample_covariance(returns, periods_per_year=252)
    max_weight = 0.5

    historical = estimate_parameters(returns, return_method=RETURN_ESTIMATOR_HISTORICAL_MEAN)
    bl_no_view = estimate_parameters(returns, return_method=RETURN_ESTIMATOR_BLACK_LITTERMAN)
    bl_with_view = estimate_parameters(
        returns, return_method=RETURN_ESTIMATOR_BLACK_LITTERMAN,
        views=[AbsoluteView(asset="A0", expected_return=0.5, confidence=0.9)],
    )

    weights_historical = PortfolioOptimizer(
        historical.expected_returns, sigma, max_weight=max_weight
    ).min_variance().weights
    weights_bl_no_view = PortfolioOptimizer(
        bl_no_view.expected_returns, sigma, max_weight=max_weight
    ).min_variance().weights
    weights_bl_with_view = PortfolioOptimizer(
        bl_with_view.expected_returns, sigma, max_weight=max_weight
    ).min_variance().weights

    np.testing.assert_allclose(weights_historical.to_numpy(), weights_bl_no_view.to_numpy())
    np.testing.assert_allclose(weights_historical.to_numpy(), weights_bl_with_view.to_numpy())


# ---------------------------------------------------------------------------
# Section 18/19 — Maximum Sharpe / Target Return integration with BL posterior
# ---------------------------------------------------------------------------


def test_max_sharpe_uses_black_litterman_posterior_like_any_other_mu():
    from portfolio.optimizer import PortfolioOptimizer

    returns = _make_returns(n_assets=4, seed=41)
    max_weight = 0.5
    estimated = estimate_parameters(
        returns, return_method=RETURN_ESTIMATOR_BLACK_LITTERMAN, covariance_method=COVARIANCE_ESTIMATOR_SAMPLE,
        views=[AbsoluteView(asset="A1", expected_return=0.25, confidence=0.7)],
    )
    optimizer = PortfolioOptimizer(estimated.expected_returns, estimated.covariance_matrix, max_weight=max_weight)
    result = optimizer.max_sharpe(risk_free_rate=0.02)
    assert result.weights.sum() == pytest.approx(1.0, abs=1e-6)
    assert (result.weights <= max_weight + 1e-6).all()
    assert (result.weights >= -1e-9).all()


def test_target_return_uses_black_litterman_posterior():
    from portfolio.optimizer import PortfolioOptimizer

    returns = _make_returns(n_assets=4, seed=51)
    max_weight = 0.6
    estimated = estimate_parameters(
        returns, return_method=RETURN_ESTIMATOR_BLACK_LITTERMAN,
        views=[AbsoluteView(asset="A2", expected_return=0.2, confidence=0.6)],
    )
    optimizer = PortfolioOptimizer(estimated.expected_returns, estimated.covariance_matrix, max_weight=max_weight)
    min_return, max_return = optimizer.feasible_return_range()
    target = (min_return + max_return) / 2
    result = optimizer.target_return(target_return=target)
    assert result.expected_return == pytest.approx(target, abs=1e-4)
    assert (result.weights <= max_weight + 1e-6).all()


# ---------------------------------------------------------------------------
# Section 20 — Efficient Frontier consumes the SAME BL posterior/covariance
# ---------------------------------------------------------------------------


def test_efficient_frontier_uses_same_black_litterman_posterior_as_optimizer():
    from portfolio.efficient_frontier import generate_efficient_frontier
    from portfolio.optimizer import PortfolioOptimizer

    returns = _make_returns(n_assets=4, seed=61)
    max_weight = 0.5
    estimated = estimate_parameters(
        returns, return_method=RETURN_ESTIMATOR_BLACK_LITTERMAN,
        views=[AbsoluteView(asset="A0", expected_return=0.18, confidence=0.6)],
    )
    optimizer = PortfolioOptimizer(estimated.expected_returns, estimated.covariance_matrix, max_weight=max_weight)
    frontier = generate_efficient_frontier(optimizer, n_points=6, risk_free_rate=0.02)
    assert len(frontier) == 6
    assert np.all(np.isfinite(frontier["expected_return"].to_numpy()))


# ---------------------------------------------------------------------------
# Section 21 — In-sample strategy comparison with BL posterior
# ---------------------------------------------------------------------------


def test_strategy_comparison_uses_black_litterman_posterior_consistently():
    from portfolio.comparison import compare_strategies
    from portfolio.optimizer import PortfolioOptimizer

    returns = _make_returns(n_assets=4, seed=71)
    max_weight = 0.5
    estimated = estimate_parameters(
        returns, return_method=RETURN_ESTIMATOR_BLACK_LITTERMAN,
        views=[AbsoluteView(asset="A3", expected_return=0.22, confidence=0.6)],
    )
    optimizer = PortfolioOptimizer(estimated.expected_returns, estimated.covariance_matrix, max_weight=max_weight)
    summary, weights = compare_strategies(optimizer, risk_free_rate=0.02)

    # Equal Weight's reported expected return still comes from evaluating
    # 1/n weights against the SAME posterior mu (not a different mu).
    equal_weight_vector = np.full(4, 0.25)
    expected_equal_weight_return = float(equal_weight_vector @ estimated.expected_returns.to_numpy())
    assert summary.loc["Equal Weight", "Expected Return"] == pytest.approx(expected_equal_weight_return)


# ---------------------------------------------------------------------------
# Section 22 — Monte Carlo integration (BL posterior + Ledoit-Wolf covariance)
# ---------------------------------------------------------------------------


def test_monte_carlo_consumes_black_litterman_posterior_without_bl_imports_in_risk_module():
    import inspect

    from portfolio import risk as risk_module
    from portfolio.optimizer import PortfolioOptimizer
    from portfolio.risk import simulate_portfolio_paths

    source = inspect.getsource(risk_module)
    assert "black_litterman" not in source

    returns = _make_returns(n_assets=4, seed=81)
    max_weight = 0.5
    estimated = estimate_parameters(
        returns, return_method=RETURN_ESTIMATOR_BLACK_LITTERMAN, covariance_method=COVARIANCE_ESTIMATOR_LEDOIT_WOLF,
        views=[AbsoluteView(asset="A1", expected_return=0.2, confidence=0.6)],
    )
    optimizer = PortfolioOptimizer(estimated.expected_returns, estimated.covariance_matrix, max_weight=max_weight)
    result = optimizer.max_sharpe(risk_free_rate=0.02)

    mc_result = simulate_portfolio_paths(
        estimated.expected_returns, estimated.covariance_matrix, result.weights,
        horizon_days=63, n_simulations=500, random_seed=3,
    )
    assert np.all(np.isfinite(mc_result.terminal_values))
    assert len(mc_result.terminal_values) == 500
