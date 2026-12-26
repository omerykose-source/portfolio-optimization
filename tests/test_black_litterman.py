"""Tests for portfolio.black_litterman.

Covers: equilibrium prior (hand-computed), equal-weight fallback,
explicit market weights (incl. label alignment), no-view identity,
absolute/relative view behavior, confidence monotonicity, multiple
views, invalid-input rejection, delta/tau validation, and covariance
(Sample vs Ledoit-Wolf) compatibility. No network access.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio.black_litterman import (
    DEFAULT_RISK_AVERSION,
    DEFAULT_TAU,
    MAX_VIEW_CONFIDENCE,
    MIN_VIEW_CONFIDENCE,
    PRIOR_WEIGHT_METHOD_EQUAL_WEIGHT,
    PRIOR_WEIGHT_METHOD_EXPLICIT,
    AbsoluteView,
    BlackLittermanResult,
    RelativeView,
    black_litterman_posterior_returns,
    equilibrium_prior_returns,
)
from portfolio.optimizer import PortfolioOptimizer


def _sigma_3asset() -> pd.DataFrame:
    return pd.DataFrame(
        [[0.04, 0.01, 0.0], [0.01, 0.05, 0.01], [0.0, 0.01, 0.03]],
        index=["A", "B", "C"],
        columns=["A", "B", "C"],
    )


# ---------------------------------------------------------------------------
# Section 32 — Equilibrium prior (hand-computable)
# ---------------------------------------------------------------------------


def test_equilibrium_prior_matches_manual_matrix_multiplication():
    sigma = _sigma_3asset()
    w = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})
    delta = 2.5
    pi = equilibrium_prior_returns(sigma, market_weights=w, risk_aversion=delta)

    sigma_arr = sigma.to_numpy()
    w_arr = w.reindex(sigma.index).to_numpy()
    expected = delta * (sigma_arr @ w_arr)
    np.testing.assert_allclose(pi.to_numpy(), expected)
    assert list(pi.index) == list(sigma.index)


def test_equilibrium_prior_simple_hand_calculation():
    # Diagonal covariance, trivial to hand-verify: pi_i = delta * sigma_ii * w_i
    sigma = pd.DataFrame(np.diag([0.04, 0.09]), index=["X", "Y"], columns=["X", "Y"])
    w = pd.Series({"X": 0.6, "Y": 0.4})
    pi = equilibrium_prior_returns(sigma, market_weights=w, risk_aversion=3.0)
    assert pi["X"] == pytest.approx(3.0 * 0.04 * 0.6)
    assert pi["Y"] == pytest.approx(3.0 * 0.09 * 0.4)


# ---------------------------------------------------------------------------
# Section 3 — Equal-weight prior fallback
# ---------------------------------------------------------------------------


def test_equal_weight_prior_used_when_no_market_weights_given():
    sigma = _sigma_3asset()
    pi = equilibrium_prior_returns(sigma, market_weights=None, risk_aversion=2.5)
    expected = 2.5 * (sigma.to_numpy() @ np.full(3, 1 / 3))
    np.testing.assert_allclose(pi.to_numpy(), expected)


def test_black_litterman_result_labels_prior_method_equal_weight():
    sigma = _sigma_3asset()
    result = black_litterman_posterior_returns(sigma)
    assert result.metadata["prior_method"] == PRIOR_WEIGHT_METHOD_EQUAL_WEIGHT
    np.testing.assert_allclose(result.prior_weights.to_numpy(), np.full(3, 1 / 3))


# ---------------------------------------------------------------------------
# Section 4 — Explicit market weights validation
# ---------------------------------------------------------------------------


def test_explicit_market_weights_used_and_labeled_explicit():
    sigma = _sigma_3asset()
    w = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})
    result = black_litterman_posterior_returns(sigma, market_weights=w)
    assert result.metadata["prior_method"] == PRIOR_WEIGHT_METHOD_EXPLICIT
    np.testing.assert_allclose(result.prior_weights.to_numpy(), [0.5, 0.3, 0.2])


def test_market_weights_reordered_labels_align_by_name_not_position():
    sigma = _sigma_3asset()
    w_reordered = pd.Series({"C": 0.2, "A": 0.5, "B": 0.3})
    result = black_litterman_posterior_returns(sigma, market_weights=w_reordered)
    # prior_weights must come back in SIGMA's label order (A, B, C), with
    # the correct VALUE for each label regardless of input order.
    assert list(result.prior_weights.index) == ["A", "B", "C"]
    assert result.prior_weights["A"] == pytest.approx(0.5)
    assert result.prior_weights["B"] == pytest.approx(0.3)
    assert result.prior_weights["C"] == pytest.approx(0.2)


def test_market_weights_rejects_wrong_sum():
    sigma = _sigma_3asset()
    w = pd.Series({"A": 0.5, "B": 0.5, "C": 0.5})
    with pytest.raises(ValueError, match="sum to"):
        black_litterman_posterior_returns(sigma, market_weights=w)


def test_market_weights_rejects_negative():
    sigma = _sigma_3asset()
    w = pd.Series({"A": 1.2, "B": -0.1, "C": -0.1})
    with pytest.raises(ValueError, match="non-negative"):
        black_litterman_posterior_returns(sigma, market_weights=w)


def test_market_weights_rejects_nan():
    sigma = _sigma_3asset()
    w = pd.Series({"A": np.nan, "B": 0.5, "C": 0.5})
    with pytest.raises(ValueError, match="NaN or infinite"):
        black_litterman_posterior_returns(sigma, market_weights=w)


def test_market_weights_rejects_unknown_asset():
    sigma = _sigma_3asset()
    w = pd.Series({"A": 0.5, "B": 0.3, "D": 0.2})
    with pytest.raises(ValueError, match="do not match"):
        black_litterman_posterior_returns(sigma, market_weights=w)


def test_market_weights_rejects_missing_asset():
    sigma = _sigma_3asset()
    w = pd.Series({"A": 0.6, "B": 0.4})
    with pytest.raises(ValueError, match="do not match"):
        black_litterman_posterior_returns(sigma, market_weights=w)


def test_market_weights_rejects_all_zero():
    sigma = _sigma_3asset()
    w = pd.Series({"A": 0.0, "B": 0.0, "C": 0.0})
    with pytest.raises(ValueError, match="sum to"):
        black_litterman_posterior_returns(sigma, market_weights=w)


def test_market_weights_rejects_non_series():
    sigma = _sigma_3asset()
    with pytest.raises(ValueError, match="pd.Series"):
        black_litterman_posterior_returns(sigma, market_weights=[0.5, 0.3, 0.2])


# ---------------------------------------------------------------------------
# Section 40 — delta / tau validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_delta", [0.0, -1.0, float("nan"), float("inf")])
def test_rejects_invalid_risk_aversion(bad_delta):
    sigma = _sigma_3asset()
    with pytest.raises(ValueError, match="risk_aversion"):
        black_litterman_posterior_returns(sigma, risk_aversion=bad_delta)


@pytest.mark.parametrize("bad_tau", [0.0, -0.1, 1.5, float("nan"), float("inf")])
def test_rejects_invalid_tau(bad_tau):
    sigma = _sigma_3asset()
    with pytest.raises(ValueError, match="tau"):
        black_litterman_posterior_returns(sigma, tau=bad_tau)


def test_tau_boundary_one_is_valid():
    sigma = _sigma_3asset()
    result = black_litterman_posterior_returns(sigma, tau=1.0)
    assert np.all(np.isfinite(result.posterior_returns.to_numpy()))


# ---------------------------------------------------------------------------
# Section 33 — No views -> posterior == prior
# ---------------------------------------------------------------------------


def test_no_views_posterior_equals_prior_exactly_within_tolerance():
    sigma = _sigma_3asset()
    result = black_litterman_posterior_returns(sigma, risk_aversion=2.5, tau=0.05, views=None)
    np.testing.assert_allclose(result.posterior_returns.to_numpy(), result.prior_returns.to_numpy())
    assert result.metadata["n_views"] == 0


def test_no_views_empty_list_same_as_none():
    sigma = _sigma_3asset()
    result_none = black_litterman_posterior_returns(sigma, views=None)
    result_empty = black_litterman_posterior_returns(sigma, views=[])
    np.testing.assert_allclose(result_none.posterior_returns.to_numpy(), result_empty.posterior_returns.to_numpy())


def test_no_views_P_Q_omega_are_empty_shapes():
    sigma = _sigma_3asset()
    result = black_litterman_posterior_returns(sigma, views=[])
    assert result.P.shape == (0, 3)
    assert result.Q.shape == (0,)
    assert result.omega.shape == (0, 0)


# ---------------------------------------------------------------------------
# Section 34 — Absolute view moves posterior toward the view
# ---------------------------------------------------------------------------


def test_absolute_view_moves_target_asset_posterior_toward_view():
    sigma = _sigma_3asset()
    prior = equilibrium_prior_returns(sigma, risk_aversion=2.5)
    view = AbsoluteView(asset="A", expected_return=0.20, confidence=0.7)
    result = black_litterman_posterior_returns(sigma, risk_aversion=2.5, tau=0.05, views=[view])

    assert result.posterior_returns["A"] > prior["A"]
    assert result.posterior_returns["A"] < 0.20 + 1e-9  # pulled toward, not necessarily all the way

    # Other assets are permitted (not required) to shift due to the
    # covariance structure -- B and C are correlated with A in this
    # fixture, so verify at least one actually does move.
    other_shift = abs(result.posterior_returns["B"] - prior["B"]) + abs(result.posterior_returns["C"] - prior["C"])
    assert other_shift > 0


def test_absolute_view_with_negative_expected_return_pulls_posterior_down():
    sigma = _sigma_3asset()
    prior = equilibrium_prior_returns(sigma, risk_aversion=2.5)
    view = AbsoluteView(asset="A", expected_return=-0.10, confidence=0.7)
    result = black_litterman_posterior_returns(sigma, risk_aversion=2.5, tau=0.05, views=[view])
    assert result.posterior_returns["A"] < prior["A"]


# ---------------------------------------------------------------------------
# Section 35 — Confidence monotonicity
# ---------------------------------------------------------------------------


def test_higher_confidence_posterior_closer_to_view_than_lower_confidence():
    sigma = _sigma_3asset()
    target = 0.25
    low_conf = black_litterman_posterior_returns(
        sigma, risk_aversion=2.5, tau=0.05, views=[AbsoluteView("A", target, confidence=0.05)]
    )
    high_conf = black_litterman_posterior_returns(
        sigma, risk_aversion=2.5, tau=0.05, views=[AbsoluteView("A", target, confidence=0.95)]
    )
    distance_low = abs(low_conf.posterior_returns["A"] - target)
    distance_high = abs(high_conf.posterior_returns["A"] - target)
    assert distance_high < distance_low


def test_confidence_approaching_bounds_still_produces_finite_result():
    sigma = _sigma_3asset()
    result_min = black_litterman_posterior_returns(
        sigma, views=[AbsoluteView("A", 0.2, confidence=MIN_VIEW_CONFIDENCE)]
    )
    result_max = black_litterman_posterior_returns(
        sigma, views=[AbsoluteView("A", 0.2, confidence=MAX_VIEW_CONFIDENCE)]
    )
    assert np.all(np.isfinite(result_min.posterior_returns.to_numpy()))
    assert np.all(np.isfinite(result_max.posterior_returns.to_numpy()))


@pytest.mark.parametrize("bad_confidence", [0.0, 1.0, -0.1, 1.1, float("nan"), float("inf")])
def test_rejects_out_of_range_confidence(bad_confidence):
    sigma = _sigma_3asset()
    with pytest.raises(ValueError, match="confidence"):
        black_litterman_posterior_returns(sigma, views=[AbsoluteView("A", 0.1, confidence=bad_confidence)])


# ---------------------------------------------------------------------------
# Section 36 — Relative view
# ---------------------------------------------------------------------------


def test_relative_view_moves_spread_toward_expected_difference():
    sigma = _sigma_3asset()
    prior = equilibrium_prior_returns(sigma, risk_aversion=2.5)
    prior_spread = prior["B"] - prior["C"]

    view = RelativeView(outperforming_asset="B", underperforming_asset="C", expected_difference=0.10, confidence=0.7)
    result = black_litterman_posterior_returns(sigma, risk_aversion=2.5, tau=0.05, views=[view])
    posterior_spread = result.posterior_returns["B"] - result.posterior_returns["C"]

    assert posterior_spread > prior_spread  # moved in the positive direction toward the view


def test_relative_view_rejects_same_asset_both_sides():
    sigma = _sigma_3asset()
    view = RelativeView(outperforming_asset="A", underperforming_asset="A", expected_difference=0.03, confidence=0.5)
    with pytest.raises(ValueError, match="must differ"):
        black_litterman_posterior_returns(sigma, views=[view])


# ---------------------------------------------------------------------------
# Section 37 — Multiple views
# ---------------------------------------------------------------------------


def test_two_absolute_views_produce_valid_finite_posterior_with_correct_shapes():
    sigma = _sigma_3asset()
    views = [AbsoluteView("A", 0.15, confidence=0.6), AbsoluteView("B", 0.05, confidence=0.4)]
    result = black_litterman_posterior_returns(sigma, views=views)
    assert result.P.shape == (2, 3)
    assert result.Q.shape == (2,)
    assert result.omega.shape == (2, 2)
    assert np.all(np.isfinite(result.posterior_returns.to_numpy()))
    assert list(result.P.index) == ["view_0", "view_1"]
    assert list(result.P.columns) == list(sigma.index)


def test_absolute_plus_relative_view_deterministic_ordering_and_labels():
    sigma = _sigma_3asset()
    views = [
        AbsoluteView("A", 0.15, confidence=0.6),
        RelativeView("B", "C", 0.03, confidence=0.5),
    ]
    result = black_litterman_posterior_returns(sigma, views=views)
    assert result.P.loc["view_0"].to_dict() == {"A": 1.0, "B": 0.0, "C": 0.0}
    assert result.P.loc["view_1"].to_dict() == {"A": 0.0, "B": 1.0, "C": -1.0}
    assert result.Q.loc["view_0"] == pytest.approx(0.15)
    assert result.Q.loc["view_1"] == pytest.approx(0.03)
    assert not result.posterior_returns.isna().any()
    assert list(result.posterior_returns.index) == list(sigma.index)  # no label loss


# ---------------------------------------------------------------------------
# Section 38 — Invalid views
# ---------------------------------------------------------------------------


def test_rejects_unknown_asset_in_absolute_view():
    sigma = _sigma_3asset()
    with pytest.raises(ValueError, match="Unknown asset"):
        black_litterman_posterior_returns(sigma, views=[AbsoluteView("ZZZ", 0.1, confidence=0.5)])


def test_rejects_unknown_asset_in_relative_view():
    sigma = _sigma_3asset()
    with pytest.raises(ValueError, match="Unknown asset"):
        black_litterman_posterior_returns(sigma, views=[RelativeView("A", "ZZZ", 0.03, confidence=0.5)])


def test_rejects_nan_expected_return_in_absolute_view():
    sigma = _sigma_3asset()
    with pytest.raises(ValueError, match="finite"):
        black_litterman_posterior_returns(sigma, views=[AbsoluteView("A", float("nan"), confidence=0.5)])


def test_rejects_infinite_expected_difference_in_relative_view():
    sigma = _sigma_3asset()
    with pytest.raises(ValueError, match="finite"):
        black_litterman_posterior_returns(sigma, views=[RelativeView("A", "B", float("inf"), confidence=0.5)])


def test_rejects_unknown_view_type():
    sigma = _sigma_3asset()
    with pytest.raises(ValueError, match="Unknown view type"):
        black_litterman_posterior_returns(sigma, views=[("not", "a", "view")])


# ---------------------------------------------------------------------------
# Section 39 — Label alignment (covariance in a different order)
# ---------------------------------------------------------------------------


def test_posterior_consistent_regardless_of_covariance_label_order():
    sigma_abc = _sigma_3asset()
    sigma_cba = sigma_abc.loc[["C", "B", "A"], ["C", "B", "A"]]

    views = [AbsoluteView("A", 0.15, confidence=0.6)]
    result_abc = black_litterman_posterior_returns(sigma_abc, views=views)
    result_cba = black_litterman_posterior_returns(sigma_cba, views=views)

    assert result_abc.posterior_returns["A"] == pytest.approx(result_cba.posterior_returns["A"])
    assert result_abc.posterior_returns["B"] == pytest.approx(result_cba.posterior_returns["B"])
    assert result_abc.posterior_returns["C"] == pytest.approx(result_cba.posterior_returns["C"])


def test_covariance_must_be_labeled_dataframe_not_bare_array():
    sigma_array = _sigma_3asset().to_numpy()
    with pytest.raises(ValueError, match="pd.DataFrame"):
        black_litterman_posterior_returns(sigma_array)


def test_covariance_index_columns_mismatch_rejected():
    sigma = _sigma_3asset()
    mismatched = sigma.copy()
    mismatched.columns = ["A", "B", "Z"]
    with pytest.raises(ValueError, match="index and columns do not match"):
        black_litterman_posterior_returns(mismatched)


def test_covariance_asymmetric_rejected():
    asymmetric = pd.DataFrame(
        [[0.04, 0.02, 0.0], [0.01, 0.05, 0.01], [0.0, 0.01, 0.03]], index=["A", "B", "C"], columns=["A", "B", "C"]
    )
    with pytest.raises(ValueError, match="symmetric"):
        black_litterman_posterior_returns(asymmetric)


def test_covariance_nan_rejected():
    sigma = _sigma_3asset()
    sigma.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        black_litterman_posterior_returns(sigma)


# ---------------------------------------------------------------------------
# Section 42 — Covariance compatibility (Sample vs Ledoit-Wolf)
# ---------------------------------------------------------------------------


def test_works_with_both_sample_and_ledoit_wolf_covariance():
    from portfolio.estimators import ledoit_wolf_covariance, sample_covariance

    rng = np.random.default_rng(5)
    n_days, n_assets = 300, 4
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    tickers = [f"A{i}" for i in range(n_assets)]
    returns = pd.DataFrame({t: rng.normal(0.0004, 0.015, size=n_days) for t in tickers}, index=dates)

    sample_sigma = sample_covariance(returns, periods_per_year=252)
    lw_sigma = ledoit_wolf_covariance(returns, periods_per_year=252)
    views = [AbsoluteView("A0", 0.15, confidence=0.6)]

    result_sample = black_litterman_posterior_returns(sample_sigma, views=views)
    result_lw = black_litterman_posterior_returns(lw_sigma, views=views)

    assert np.all(np.isfinite(result_sample.posterior_returns.to_numpy()))
    assert np.all(np.isfinite(result_lw.posterior_returns.to_numpy()))
    # Not asserting which is "better" -- just that both are valid.


# ---------------------------------------------------------------------------
# Omega floor / numerical robustness
# ---------------------------------------------------------------------------


def test_omega_floor_prevents_singular_system_for_zero_variance_view():
    # Pathological covariance with a zero-variance asset: a naive
    # base_variance=0 would make omega_i=0 (a hard constraint), risking a
    # singular system for certain P/Q combinations. The floor prevents it.
    sigma = pd.DataFrame(np.diag([0.0, 0.04, 0.03]), index=["Z", "B", "C"], columns=["Z", "B", "C"])
    result = black_litterman_posterior_returns(
        sigma, views=[AbsoluteView("Z", 0.1, confidence=0.9)]
    )
    assert np.all(np.isfinite(result.posterior_returns.to_numpy()))


def test_result_is_black_litterman_result_instance():
    sigma = _sigma_3asset()
    result = black_litterman_posterior_returns(sigma)
    assert isinstance(result, BlackLittermanResult)


def test_default_risk_aversion_and_tau_constants_are_well_formed():
    assert DEFAULT_RISK_AVERSION > 0
    assert 0 < DEFAULT_TAU <= 1


# ---------------------------------------------------------------------------
# Risk-free rate: the prior is a TOTAL return
# ---------------------------------------------------------------------------


def _risk_free_test_sigma() -> pd.DataFrame:
    labels = ["A", "B", "C"]
    return pd.DataFrame(
        [[0.04, 0.01, 0.00], [0.01, 0.09, 0.02], [0.00, 0.02, 0.16]], index=labels, columns=labels
    )


def test_risk_free_rate_shifts_prior_and_no_view_posterior():
    sigma = _risk_free_test_sigma()
    excess = black_litterman_posterior_returns(sigma)
    total = black_litterman_posterior_returns(sigma, risk_free_rate=0.03)
    pd.testing.assert_series_equal(total.prior_returns, excess.prior_returns + 0.03)
    pd.testing.assert_series_equal(total.posterior_returns, excess.posterior_returns + 0.03)
    pd.testing.assert_series_equal(
        equilibrium_prior_returns(sigma, risk_free_rate=0.03), total.prior_returns
    )


def test_absolute_view_equal_to_total_prior_changes_nothing():
    # Views are total returns, so agreeing with the total prior is no news.
    sigma = _risk_free_test_sigma()
    prior = equilibrium_prior_returns(sigma, risk_free_rate=0.03)
    view = AbsoluteView(asset="A", expected_return=float(prior["A"]), confidence=0.9)
    result = black_litterman_posterior_returns(sigma, views=[view], risk_free_rate=0.03)
    np.testing.assert_allclose(result.posterior_returns, prior)


def test_max_sharpe_recovers_market_weights_for_any_risk_free_rate():
    # Defining property of the equilibrium prior: with no views, the market
    # (here equal-weight) portfolio is the maximum-Sharpe portfolio, and its
    # Sharpe ratio is delta * market volatility.
    sigma = _risk_free_test_sigma()
    for risk_free_rate in (0.0, 0.03, 0.10):
        mu = black_litterman_posterior_returns(
            sigma, risk_aversion=2.5, risk_free_rate=risk_free_rate
        ).posterior_returns
        result = PortfolioOptimizer(mu, sigma).max_sharpe(risk_free_rate=risk_free_rate)
        np.testing.assert_allclose(result.weights, 1 / 3, atol=1e-4)
        assert result.sharpe_ratio == pytest.approx(2.5 * result.volatility, rel=1e-6)


@pytest.mark.parametrize("bad_rate", [np.nan, np.inf])
def test_non_finite_risk_free_rate_rejected(bad_rate):
    sigma = _risk_free_test_sigma()
    with pytest.raises(ValueError, match="risk_free_rate"):
        black_litterman_posterior_returns(sigma, risk_free_rate=bad_rate)
    with pytest.raises(ValueError, match="risk_free_rate"):
        equilibrium_prior_returns(sigma, risk_free_rate=bad_rate)
