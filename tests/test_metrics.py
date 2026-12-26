"""Tests for portfolio.metrics.

Expected values are computed by hand (documented inline) rather than by
re-invoking the module's own formulas, so a bug in the implementation
cannot silently pass by agreeing with itself.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio import metrics


# ---------------------------------------------------------------------------
# Returns: 100 -> 110 -> 121
# ---------------------------------------------------------------------------


def _price_series_100_110_121() -> pd.DataFrame:
    dates = pd.date_range("2023-01-01", periods=3, freq="D")
    return pd.DataFrame({"A": [100.0, 110.0, 121.0]}, index=dates)


def test_simple_returns_100_110_121():
    prices = _price_series_100_110_121()

    result = metrics.simple_returns(prices)

    assert list(result.columns) == ["A"]
    assert len(result) == 2
    assert result["A"].iloc[0] == pytest.approx(0.10)
    assert result["A"].iloc[1] == pytest.approx(0.10)
    # first (unavailable) row is dropped, not NaN-filled
    assert result.index[0] == prices.index[1]


def test_log_returns_100_110_121():
    prices = _price_series_100_110_121()

    result = metrics.log_returns(prices)

    assert result["A"].iloc[0] == pytest.approx(np.log(1.1))
    assert result["A"].iloc[1] == pytest.approx(np.log(1.1))


def test_log_returns_rejects_non_positive_prices():
    dates = pd.date_range("2023-01-01", periods=3, freq="D")
    prices = pd.DataFrame({"A": [100.0, 0.0, 90.0]}, index=dates)

    with pytest.raises(ValueError, match="non-positive"):
        metrics.log_returns(prices)


def test_simple_returns_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        metrics.simple_returns(pd.DataFrame())


def test_simple_returns_single_row_raises():
    prices = pd.DataFrame({"A": [100.0]}, index=pd.date_range("2023-01-01", periods=1))
    with pytest.raises(ValueError, match="at least 2 rows"):
        metrics.simple_returns(prices)


def test_simple_returns_does_not_forward_fill_internal_missing_price():
    # prices: 100 -> 110 -> NaN -> 130. Without fill_method=None, a naive
    # pct_change() could silently forward-fill the gap with 110, producing
    # a fabricated 0% return at the gap and a fabricated ~18.18% return
    # jumping over it. Neither must appear — both surrounding returns must
    # be NaN since the true price at that date is unknown.
    dates = pd.date_range("2023-01-01", periods=4, freq="D")
    prices = pd.DataFrame({"A": [100.0, 110.0, np.nan, 130.0]}, index=dates)

    result = metrics.simple_returns(prices)

    assert result["A"].iloc[0] == pytest.approx(0.10)
    assert pd.isna(result["A"].iloc[1])
    assert pd.isna(result["A"].iloc[2])
    assert result["A"].iloc[2] != pytest.approx(130.0 / 110.0 - 1.0)


def test_log_returns_does_not_forward_fill_internal_missing_price():
    dates = pd.date_range("2023-01-01", periods=4, freq="D")
    prices = pd.DataFrame({"A": [100.0, 110.0, np.nan, 130.0]}, index=dates)

    result = metrics.log_returns(prices)

    assert result["A"].iloc[0] == pytest.approx(np.log(1.1))
    assert pd.isna(result["A"].iloc[1])
    assert pd.isna(result["A"].iloc[2])


# ---------------------------------------------------------------------------
# Annualized return / volatility / covariance / correlation
#
# Fixture: A = [0.01, 0.02, 0.03], B = [0.02, 0.04, 0.06] = 2 * A
# Hand-computed (ddof=1, periods_per_year=4):
#   mean_A=0.02, mean_B=0.04
#   var_A=0.0001, var_B=0.0004, cov_AB=0.0002
#   std_A=0.01,   std_B=0.02
#   annualized_return: A=0.08, B=0.16
#   annualized_volatility: A=0.02, B=0.04
#   annualized_covariance: AA=0.0004, AB=0.0008, BB=0.0016
#   correlation: AA=1.0, AB=1.0 (B is an exact positive multiple of A)
# ---------------------------------------------------------------------------


def _returns_fixture() -> pd.DataFrame:
    dates = pd.date_range("2023-01-01", periods=3, freq="D")
    return pd.DataFrame({"A": [0.01, 0.02, 0.03], "B": [0.02, 0.04, 0.06]}, index=dates)


def test_annualized_return():
    result = metrics.annualized_return(_returns_fixture(), periods_per_year=4)

    assert result["A"] == pytest.approx(0.08)
    assert result["B"] == pytest.approx(0.16)


def test_annualized_volatility():
    result = metrics.annualized_volatility(_returns_fixture(), periods_per_year=4)

    assert result["A"] == pytest.approx(0.02)
    assert result["B"] == pytest.approx(0.04)


def test_sample_covariance_matrix():
    result = metrics.sample_covariance_matrix(_returns_fixture())

    assert result.loc["A", "A"] == pytest.approx(0.0001)
    assert result.loc["A", "B"] == pytest.approx(0.0002)
    assert result.loc["B", "B"] == pytest.approx(0.0004)


def test_annualized_covariance_matrix():
    result = metrics.covariance_matrix(_returns_fixture(), periods_per_year=4)

    assert result.loc["A", "A"] == pytest.approx(0.0004)
    assert result.loc["A", "B"] == pytest.approx(0.0008)
    assert result.loc["B", "B"] == pytest.approx(0.0016)
    assert list(result.index) == list(result.columns) == ["A", "B"]


def test_correlation_matrix():
    result = metrics.correlation_matrix(_returns_fixture())

    assert result.loc["A", "A"] == pytest.approx(1.0)
    assert result.loc["A", "B"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "func",
    [
        metrics.annualized_return,
        metrics.annualized_volatility,
        metrics.sample_covariance_matrix,
        metrics.correlation_matrix,
    ],
)
def test_returns_based_functions_reject_empty(func):
    with pytest.raises(ValueError, match="empty"):
        func(pd.DataFrame())


@pytest.mark.parametrize("periods_per_year", [0, -1])
def test_invalid_periods_per_year_rejected(periods_per_year):
    returns = _returns_fixture()
    with pytest.raises(ValueError, match="periods_per_year"):
        metrics.annualized_return(returns, periods_per_year=periods_per_year)
    with pytest.raises(ValueError, match="periods_per_year"):
        metrics.annualized_volatility(returns, periods_per_year=periods_per_year)
    with pytest.raises(ValueError, match="periods_per_year"):
        metrics.covariance_matrix(returns, periods_per_year=periods_per_year)


def test_annualization_consistency_end_to_end():
    # Same fixture as above (A = [0.01, 0.02, 0.03], B = 2*A), periods_per_year=4.
    # Hand-computed from the already-verified annualized mu/sigma:
    #   mu = [0.08, 0.16], Sigma = [[0.0004, 0.0008], [0.0008, 0.0016]]
    #   weights = [0.5, 0.5]
    #   portfolio_return = 0.5*0.08 + 0.5*0.16 = 0.12
    #   Sigma @ w = [0.0006, 0.0012]; w.T @ (Sigma @ w) = 0.0009
    #   portfolio_volatility = sqrt(0.0009) = 0.03
    #   sharpe (rf=0.02) = (0.12 - 0.02) / 0.03 = 10/3
    #
    # This exercises the full annual-basis chain (annualized_return ->
    # covariance_matrix -> portfolio_return/variance/volatility ->
    # sharpe_ratio) end to end, guarding against any function in the
    # chain silently reverting to a periodic (non-annualized) quantity.
    returns = _returns_fixture()
    periods_per_year = 4

    mu = metrics.annualized_return(returns, periods_per_year)
    sigma = metrics.covariance_matrix(returns, periods_per_year)
    weights = [0.5, 0.5]

    assert metrics.portfolio_return(weights, mu) == pytest.approx(0.12)
    assert metrics.portfolio_variance(weights, sigma) == pytest.approx(0.0009)
    assert metrics.portfolio_volatility(weights, sigma) == pytest.approx(0.03)
    assert metrics.sharpe_ratio(weights, mu, sigma, risk_free_rate=0.02) == pytest.approx(10 / 3)


# ---------------------------------------------------------------------------
# Weight validation
# ---------------------------------------------------------------------------


def test_validate_weights_valid():
    result = metrics.validate_weights([0.5, 0.5], n_assets=2)

    assert isinstance(result, np.ndarray)
    assert result.tolist() == [0.5, 0.5]


def test_validate_weights_not_summing_to_one():
    with pytest.raises(ValueError, match="sum to 1"):
        metrics.validate_weights([0.5, 0.6], n_assets=2)


def test_validate_weights_dimensional_mismatch():
    with pytest.raises(ValueError, match="expected"):
        metrics.validate_weights([0.5, 0.5], n_assets=3)


def test_validate_weights_nan_rejected():
    with pytest.raises(ValueError, match="NaN|infinite"):
        metrics.validate_weights([float("nan"), 1.0], n_assets=2)


def test_validate_weights_not_one_dimensional():
    with pytest.raises(ValueError, match="one-dimensional"):
        metrics.validate_weights([[0.5, 0.5]], n_assets=2)


def test_validate_weights_does_not_reject_short_positions():
    # Long-only is an optimizer concern, not a generic metrics concern.
    result = metrics.validate_weights([1.5, -0.5], n_assets=2)
    assert result.tolist() == [1.5, -0.5]


# ---------------------------------------------------------------------------
# Portfolio return / variance / volatility
# ---------------------------------------------------------------------------


def test_portfolio_return_matches_hand_calculation():
    # weights=[0.5, 0.5], mu=[0.10, 0.20] -> 0.5*0.10 + 0.5*0.20 = 0.15
    result = metrics.portfolio_return([0.5, 0.5], [0.10, 0.20])
    assert result == pytest.approx(0.15)


def test_portfolio_return_with_labeled_series():
    mu = pd.Series({"A": 0.10, "B": 0.20})
    result = metrics.portfolio_return([0.5, 0.5], mu)
    assert result == pytest.approx(0.15)


def test_portfolio_variance_matches_hand_calculation():
    # Sigma = [[0.04, 0.01], [0.01, 0.09]], weights=[0.5, 0.5]
    # Sigma @ w = [0.025, 0.05]; w.T @ (Sigma @ w) = 0.5*0.025 + 0.5*0.05 = 0.0375
    sigma = [[0.04, 0.01], [0.01, 0.09]]
    result = metrics.portfolio_variance([0.5, 0.5], sigma)
    assert result == pytest.approx(0.0375)


def test_portfolio_volatility_is_sqrt_of_variance():
    sigma = [[0.04, 0.01], [0.01, 0.09]]
    result = metrics.portfolio_volatility([0.5, 0.5], sigma)
    assert result == pytest.approx(np.sqrt(0.0375))


# ---------------------------------------------------------------------------
# Risk contribution (marginal_risk_contributions / risk_contributions /
# normalized_risk_contributions) -- Phase 14
# ---------------------------------------------------------------------------


def test_risk_contributions_sum_to_portfolio_volatility():
    # Section 3: core correctness invariant, correlated covariance.
    sigma = pd.DataFrame([[0.04, 0.01, 0.005], [0.01, 0.09, 0.02], [0.005, 0.02, 0.0625]],
                         index=["A", "B", "C"], columns=["A", "B", "C"])
    weights = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})
    rc = metrics.risk_contributions(weights, sigma)
    sigma_p = metrics.portfolio_volatility(weights, sigma)
    assert rc.sum() == pytest.approx(sigma_p)


def test_normalized_risk_contributions_sum_to_one():
    sigma = pd.DataFrame([[0.04, 0.01], [0.01, 0.09]], index=["A", "B"], columns=["A", "B"])
    weights = pd.Series({"A": 0.4, "B": 0.6})
    nrc = metrics.normalized_risk_contributions(weights, sigma)
    assert nrc.sum() == pytest.approx(1.0)


def test_marginal_risk_contributions_hand_calculation():
    # Sigma = [[0.04, 0.0], [0.0, 0.09]], weights=[0.5, 0.5] (diagonal, hand-computable)
    # Sigma @ w = [0.02, 0.045]; sigma_p = sqrt(0.5^2*0.04 + 0.5^2*0.09) = sqrt(0.0325)
    sigma = pd.DataFrame([[0.04, 0.0], [0.0, 0.09]], index=["A", "B"], columns=["A", "B"])
    weights = pd.Series({"A": 0.5, "B": 0.5})
    sigma_p = np.sqrt(0.0325)
    mrc = metrics.marginal_risk_contributions(weights, sigma)
    assert mrc["A"] == pytest.approx(0.02 / sigma_p)
    assert mrc["B"] == pytest.approx(0.045 / sigma_p)


def test_diagonal_inverse_volatility_weights_give_equal_normalized_risk_contribution():
    # Independent sanity check matching the Risk Parity spec's own
    # example: vol=[0.10, 0.20] -> inverse-vol weights [2/3, 1/3] should
    # produce exactly equal (50/50) normalized risk contributions.
    sigma = pd.DataFrame(np.diag([0.01, 0.04]), index=["A", "B"], columns=["A", "B"])
    weights = pd.Series({"A": 2 / 3, "B": 1 / 3})
    nrc = metrics.normalized_risk_contributions(weights, sigma)
    assert nrc["A"] == pytest.approx(0.5, abs=1e-9)
    assert nrc["B"] == pytest.approx(0.5, abs=1e-9)


def test_risk_contributions_preserve_labels_and_reordered_labels_align_correctly():
    sigma_ab = pd.DataFrame([[0.04, 0.01], [0.01, 0.09]], index=["A", "B"], columns=["A", "B"])
    sigma_ba = sigma_ab.loc[["B", "A"], ["B", "A"]]
    weights_ab = [0.4, 0.6]
    weights_ba = [0.6, 0.4]  # same portfolio, reordered to match sigma_ba's label order

    rc_ab = metrics.risk_contributions(weights_ab, sigma_ab)
    rc_ba = metrics.risk_contributions(weights_ba, sigma_ba)

    assert list(rc_ab.index) == ["A", "B"]
    assert list(rc_ba.index) == ["B", "A"]
    assert rc_ab["A"] == pytest.approx(rc_ba["A"])
    assert rc_ab["B"] == pytest.approx(rc_ba["B"])


def test_risk_contributions_returns_plain_array_for_unlabeled_sigma():
    sigma = np.array([[0.04, 0.0], [0.0, 0.09]])
    rc = metrics.risk_contributions([0.5, 0.5], sigma)
    assert isinstance(rc, np.ndarray)
    nrc = metrics.normalized_risk_contributions([0.5, 0.5], sigma)
    assert isinstance(nrc, np.ndarray)


def test_risk_contributions_rejects_zero_volatility_portfolio():
    sigma = pd.DataFrame(np.zeros((2, 2)), index=["A", "B"], columns=["A", "B"])
    with pytest.raises(ValueError, match="at or near zero"):
        metrics.risk_contributions([0.5, 0.5], sigma)
    with pytest.raises(ValueError, match="at or near zero"):
        metrics.marginal_risk_contributions([0.5, 0.5], sigma)
    with pytest.raises(ValueError, match="at or near zero"):
        metrics.normalized_risk_contributions([0.5, 0.5], sigma)


def test_risk_contributions_rejects_mismatched_sigma_labels():
    sigma = pd.DataFrame([[0.04, 0.01], [0.01, 0.09]], index=["A", "B"], columns=["A", "Z"])
    with pytest.raises(ValueError):
        metrics.risk_contributions([0.5, 0.5], sigma)


# ---------------------------------------------------------------------------
# historical_portfolio_returns (fixed-weight historical return series)
# ---------------------------------------------------------------------------


def test_historical_portfolio_returns_matches_hand_calculation():
    dates = pd.bdate_range("2024-01-02", periods=3)
    returns = pd.DataFrame({"A": [0.01, -0.02, 0.03], "B": [0.02, 0.01, -0.01]}, index=dates)
    weights = pd.Series({"A": 0.5, "B": 0.5})
    result = metrics.historical_portfolio_returns(returns, weights)
    expected = pd.Series([0.015, -0.005, 0.01], index=dates, name="portfolio_return")
    pd.testing.assert_series_equal(result, expected)


def test_historical_portfolio_returns_preserves_index():
    dates = pd.bdate_range("2024-01-02", periods=5)
    returns = pd.DataFrame({"A": np.linspace(0.01, 0.05, 5), "B": np.linspace(-0.02, 0.02, 5)}, index=dates)
    weights = pd.Series({"A": 0.3, "B": 0.7})
    result = metrics.historical_portfolio_returns(returns, weights)
    assert list(result.index) == list(dates)


def test_historical_portfolio_returns_reindexes_mismatched_weight_order():
    dates = pd.bdate_range("2024-01-02", periods=2)
    returns = pd.DataFrame({"A": [0.01, 0.02], "B": [0.03, 0.04]}, index=dates)
    weights_reversed_order = pd.Series({"B": 0.5, "A": 0.5})
    result = metrics.historical_portfolio_returns(returns, weights_reversed_order)
    expected = pd.Series([0.02, 0.03], index=dates, name="portfolio_return")
    pd.testing.assert_series_equal(result, expected)


def test_historical_portfolio_returns_accepts_plain_array_weights():
    dates = pd.bdate_range("2024-01-02", periods=2)
    returns = pd.DataFrame({"A": [0.01, 0.02], "B": [0.03, 0.04]}, index=dates)
    result = metrics.historical_portfolio_returns(returns, [0.5, 0.5])
    expected = pd.Series([0.02, 0.03], index=dates, name="portfolio_return")
    pd.testing.assert_series_equal(result, expected)


def test_historical_portfolio_returns_rejects_empty_returns():
    empty = pd.DataFrame(columns=["A", "B"], dtype=float)
    with pytest.raises(ValueError, match="empty"):
        metrics.historical_portfolio_returns(empty, pd.Series({"A": 0.5, "B": 0.5}))


def test_historical_portfolio_returns_rejects_mismatched_weight_labels():
    dates = pd.bdate_range("2024-01-02", periods=2)
    returns = pd.DataFrame({"A": [0.01, 0.02], "B": [0.03, 0.04]}, index=dates)
    weights = pd.Series({"A": 0.5, "C": 0.5})
    with pytest.raises(ValueError, match="does not match"):
        metrics.historical_portfolio_returns(returns, weights)


def test_historical_portfolio_returns_rejects_weights_not_summing_to_one():
    dates = pd.bdate_range("2024-01-02", periods=2)
    returns = pd.DataFrame({"A": [0.01, 0.02], "B": [0.03, 0.04]}, index=dates)
    weights = pd.Series({"A": 0.5, "B": 0.6})
    with pytest.raises(ValueError, match="sum to 1"):
        metrics.historical_portfolio_returns(returns, weights)


def test_portfolio_variance_mismatched_sigma_labels_raises():
    sigma = pd.DataFrame([[0.04, 0.01], [0.01, 0.09]], index=["A", "B"], columns=["B", "A"])
    with pytest.raises(ValueError, match="index and columns"):
        metrics.portfolio_variance([0.5, 0.5], sigma)


def test_portfolio_variance_rejects_non_square_sigma():
    with pytest.raises(ValueError, match="square"):
        metrics.portfolio_variance([0.5, 0.5], [[0.04, 0.01, 0.0], [0.01, 0.09, 0.0]])


def test_portfolio_variance_rejects_asymmetric_sigma():
    # A valid covariance matrix always satisfies Sigma == Sigma.T; this
    # one does not (0.01 vs 0.02 off-diagonal), signalling upstream
    # corruption that must not reach the optimizer silently.
    sigma = [[0.04, 0.01], [0.02, 0.09]]
    with pytest.raises(ValueError, match="symmetric"):
        metrics.portfolio_variance([0.5, 0.5], sigma)


# ---------------------------------------------------------------------------
# Sharpe ratio
# ---------------------------------------------------------------------------


def test_sharpe_ratio_matches_hand_calculation():
    # weights=[1.0], mu=[0.10], sigma=[[0.04]] -> vol=0.2, rf=0.02
    # Sharpe = (0.10 - 0.02) / 0.2 = 0.4
    result = metrics.sharpe_ratio([1.0], [0.10], [[0.04]], risk_free_rate=0.02)
    assert result == pytest.approx(0.4)


def test_sharpe_ratio_zero_volatility_raises():
    with pytest.raises(ValueError, match="undefined"):
        metrics.sharpe_ratio([1.0], [0.05], [[0.0]], risk_free_rate=0.0)


# ---------------------------------------------------------------------------
# realized_sharpe_ratio (Phase 9: Sharpe of an already-realized return series)
# ---------------------------------------------------------------------------


def test_realized_sharpe_ratio_matches_independent_calculation():
    r = pd.Series([0.01, -0.02, 0.03, -0.01, 0.02])
    rf = 0.02

    expected_ann_return = r.mean() * 252
    expected_ann_vol = r.std(ddof=1) * np.sqrt(252)
    expected = (expected_ann_return - rf) / expected_ann_vol

    result = metrics.realized_sharpe_ratio(r, risk_free_rate=rf, periods_per_year=252)
    assert result == pytest.approx(expected)


def test_realized_sharpe_ratio_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        metrics.realized_sharpe_ratio(pd.Series(dtype=float))


def test_realized_sharpe_ratio_zero_volatility_raises():
    r = pd.Series([0.01, 0.01, 0.01])  # constant -> zero sample std
    with pytest.raises(ValueError, match="undefined"):
        metrics.realized_sharpe_ratio(r)


def test_realized_sharpe_ratio_invalid_periods_per_year_raises():
    r = pd.Series([0.01, -0.01])
    with pytest.raises(ValueError, match="periods_per_year"):
        metrics.realized_sharpe_ratio(r, periods_per_year=0)


# ---------------------------------------------------------------------------
# cagr
# ---------------------------------------------------------------------------


def test_cagr_matches_hand_calculation_one_year_ten_percent():
    # A constant daily rate such that compounding over exactly one
    # trading year (252 periods) yields ending wealth of exactly 1.10 ->
    # CAGR must be exactly 10%.
    daily_rate = 1.10 ** (1 / 252) - 1
    returns = pd.Series([daily_rate] * 252)

    result = metrics.cagr(returns, periods_per_year=252)

    assert result == pytest.approx(0.10, rel=1e-9)


def test_cagr_differs_from_arithmetic_annualized_return_when_returns_vary():
    r = pd.Series([0.10, -0.10, 0.10, -0.10])
    geometric = metrics.cagr(r, periods_per_year=252)
    arithmetic = float(r.mean() * 252)
    # Jensen's inequality: CAGR <= arithmetic mean whenever returns vary.
    assert geometric < arithmetic


def test_cagr_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        metrics.cagr(pd.Series(dtype=float))


def test_cagr_zero_ending_wealth_raises():
    r = pd.Series([-1.0, 0.05])  # a -100% period wipes the portfolio out
    with pytest.raises(ValueError, match="not positive"):
        metrics.cagr(r)


def test_cagr_invalid_periods_per_year_raises():
    r = pd.Series([0.01, -0.01])
    with pytest.raises(ValueError, match="periods_per_year"):
        metrics.cagr(r, periods_per_year=-1)


# ---------------------------------------------------------------------------
# Downside deviation and Sortino ratio
#
# Fixture: portfolio_returns = [0.01, -0.02, 0.03, -0.01, 0.02], target=0.0
# Hand-computed:
#   mean = 0.006  -> annualized_return (periods_per_year=252) = 1.512
#   downside terms: 0, -0.02, 0, -0.01, 0 -> squares: 0, 0.0004, 0, 0.0001, 0
#   mean squared = 0.0001 -> downside_deviation = sqrt(0.0001) = 0.01 (exact)
#   annualized_downside_deviation = 0.01 * sqrt(252) ~= 0.158745
#   annualized_target = 0.0 * 252 = 0.0
#   Sortino = (1.512 - 0.0) / 0.158745 ~= 9.5247
# ---------------------------------------------------------------------------


def _sortino_fixture() -> pd.Series:
    return pd.Series([0.01, -0.02, 0.03, -0.01, 0.02])


def test_downside_deviation_matches_hand_calculation():
    result = metrics.downside_deviation(_sortino_fixture())
    assert result == pytest.approx(0.01)


def test_annualized_downside_deviation_matches_hand_calculation():
    result = metrics.annualized_downside_deviation(_sortino_fixture(), periods_per_year=252)
    assert result == pytest.approx(0.01 * np.sqrt(252))


def test_sortino_ratio_matches_hand_calculation():
    result = metrics.sortino_ratio(_sortino_fixture(), periods_per_year=252)
    assert result == pytest.approx(9.5247, rel=1e-3)


def test_sortino_ratio_zero_downside_deviation_raises():
    all_gains = pd.Series([0.01, 0.02, 0.03])
    with pytest.raises(ValueError, match="undefined"):
        metrics.sortino_ratio(all_gains, periods_per_year=252)


def test_downside_deviation_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        metrics.downside_deviation(pd.Series(dtype=float))


def test_sortino_ratio_uses_same_target_in_numerator_and_denominator():
    # Regression for the Phase 3 flaw: an earlier version subtracted an
    # unrelated annual risk_free_rate in the numerator while computing
    # downside deviation against a separate per-period target — a bug
    # invisible whenever both happened to be 0.0 (the defaults). Here the
    # target is deliberately nonzero and the expected value is computed
    # independently (not by calling annualized_downside_deviation), so a
    # reintroduced mismatch between numerator and denominator would fail.
    returns = _sortino_fixture()
    target = 0.005
    periods_per_year = 252

    downside = np.minimum(returns.to_numpy(dtype=float) - target, 0.0)
    expected_dd_annualized = np.sqrt(np.mean(downside**2)) * np.sqrt(periods_per_year)
    expected = (
        returns.mean() * periods_per_year - target * periods_per_year
    ) / expected_dd_annualized

    result = metrics.sortino_ratio(
        returns, target_return_per_period=target, periods_per_year=periods_per_year
    )

    assert result == pytest.approx(expected)


def test_sortino_ratio_has_no_risk_free_rate_parameter():
    # The redesigned API intentionally has no risk_free_rate — passing one
    # must fail loudly (TypeError) rather than being silently accepted
    # and ignored.
    with pytest.raises(TypeError):
        metrics.sortino_ratio(_sortino_fixture(), risk_free_rate=0.02)


# ---------------------------------------------------------------------------
# Cumulative returns
# ---------------------------------------------------------------------------


def test_cumulative_returns_plus_ten_minus_ten_is_not_zero():
    # 1.10 * 0.90 - 1 = -0.01, NOT 0 (rules out a naive cumulative sum)
    result = metrics.cumulative_returns(pd.Series([0.10, -0.10]))

    assert result.iloc[-1] == pytest.approx(-0.01)
    assert result.iloc[-1] != 0.0


def test_cumulative_returns_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        metrics.cumulative_returns(pd.Series(dtype=float))


# ---------------------------------------------------------------------------
# Drawdown
#
# Fixture: returns = [0.10, -0.20, 0.05, 0.10, -0.05]
# Hand-computed wealth: 1.10, 0.88, 0.924, 1.0164, 0.96558
# Running peak stays at 1.10 from t=1 onward (never re-exceeded).
# Drawdowns: 0, -0.20, -0.16, -0.076, -0.1222 -> max drawdown = -0.20 at t=1
# ---------------------------------------------------------------------------


def test_max_drawdown_matches_hand_calculation():
    returns = pd.Series([0.10, -0.20, 0.05, 0.10, -0.05])

    result = metrics.max_drawdown(returns)

    assert result == pytest.approx(-0.20)


def test_drawdown_series_never_positive():
    returns = pd.Series([0.10, -0.20, 0.05, 0.10, -0.05])

    result = metrics.drawdown_series(returns)

    assert (result <= 1e-12).all()


def test_max_drawdown_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        metrics.max_drawdown(pd.Series(dtype=float))


def test_max_drawdown_first_period_loss_is_not_masked():
    # Regression: the running peak must include the initial wealth of 1.0
    # from before the first return, not just observed wealth values.
    # wealth = [0.90]; without a 1.0 anchor the first observed wealth
    # value would itself become the "peak", giving a drawdown of 0.
    returns = pd.Series([-0.10])

    assert metrics.drawdown_series(returns).iloc[0] == pytest.approx(-0.10)
    assert metrics.max_drawdown(returns) == pytest.approx(-0.10)


def test_max_drawdown_known_peak_to_trough_path():
    # wealth: 1.00 -> 1.10 -> 0.88; drawdown from the peak (1.10):
    # 0.88 / 1.10 - 1 = -0.20
    returns = pd.Series([0.10, -0.20])

    result = metrics.drawdown_series(returns)

    assert result.iloc[0] == pytest.approx(0.0)
    assert result.iloc[1] == pytest.approx(-0.20)
    assert metrics.max_drawdown(returns) == pytest.approx(-0.20)


def test_wealth_index_first_period_loss():
    # wealth_index itself is unaffected by the drawdown fix — it has no
    # peak concept — but pin its value down since drawdown depends on it.
    result = metrics.wealth_index(pd.Series([-0.10]))
    assert result.iloc[0] == pytest.approx(0.90)
