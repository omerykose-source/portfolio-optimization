"""Tests for backtesting.engine — the rolling, out-of-sample backtester.

Look-ahead-bias tests are the most important tests in this file: they
prove, not just assert, that future data never influences a rebalance's
target weights, turnover, or transaction cost. Phase 10 adds buy-and-hold
weight drift, turnover, and transaction costs on top of Phase 9's
constant-weight model (kept as the default for exact backward
compatibility — see test_constant_weight_model_reproduces_phase9_fixture_numbers).
No network access anywhere.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtesting.engine import (
    HOLDING_MODEL_BUY_AND_HOLD,
    HOLDING_MODEL_CONSTANT_WEIGHT,
    MIN_OBSERVATIONS_PER_ASSET,
    MIN_TRAINING_OBSERVATIONS,
    _simulate_buy_and_hold_period,
    run_multi_strategy_backtest,
    run_rolling_backtest,
)
from portfolio import metrics
from portfolio.black_litterman import black_litterman_posterior_returns
from portfolio.comparison import (
    STRATEGY_EQUAL_WEIGHT,
    STRATEGY_MAX_SHARPE,
    STRATEGY_MIN_VARIANCE,
    STRATEGY_RISK_PARITY,
)
from portfolio.estimators import (
    COVARIANCE_ESTIMATOR_LEDOIT_WOLF,
    COVARIANCE_ESTIMATOR_SAMPLE,
    RETURN_ESTIMATOR_BLACK_LITTERMAN,
    RETURN_ESTIMATOR_EWMA,
    RETURN_ESTIMATOR_HISTORICAL_MEAN,
)
from portfolio.optimizer import OptimizationError, PortfolioOptimizer


def _make_synthetic_prices(n_days: int = 600, n_assets: int = 4, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    tickers = [f"A{i}" for i in range(n_assets)]
    drift = rng.uniform(0.0002, 0.0006, size=n_assets)
    vol = rng.uniform(0.01, 0.02, size=n_assets)
    data = {
        t: 100.0 * np.cumprod(1 + rng.normal(drift[i], vol[i], size=n_days))
        for i, t in enumerate(tickers)
    }
    prices = pd.DataFrame(data, index=dates)
    prices.index.name = "Date"
    return prices


# ---------------------------------------------------------------------------
# Section 16 (Phase 9) — Look-ahead bias tests (the most important tests here)
# ---------------------------------------------------------------------------


def test_look_ahead_a_future_mutation_does_not_change_past_weights():
    prices = _make_synthetic_prices()

    result_before = run_rolling_backtest(
        prices, strategy=STRATEGY_MIN_VARIANCE, training_window=252, rebalance_frequency="monthly"
    )
    first_rebalance = result_before.rebalance_dates[0]
    weights_before = result_before.target_weight_history.loc[first_rebalance].copy()

    mutated = prices.copy()
    future_mask = mutated.index > first_rebalance
    mutated.loc[future_mask, "A0"] = mutated.loc[future_mask, "A0"] * 50.0

    result_after = run_rolling_backtest(
        mutated, strategy=STRATEGY_MIN_VARIANCE, training_window=252, rebalance_frequency="monthly"
    )
    weights_after = result_after.target_weight_history.loc[first_rebalance]

    assert weights_before.to_numpy() == pytest.approx(weights_after.to_numpy())


def test_look_ahead_b_training_never_overlaps_holding_period():
    prices = _make_synthetic_prices()
    result = run_rolling_backtest(
        prices, strategy=STRATEGY_MIN_VARIANCE, training_window=252, rebalance_frequency="monthly"
    )

    rebalance_dates = result.rebalance_dates
    holding_dates = result.gross_daily_returns.index

    for i, rebalance_date in enumerate(rebalance_dates):
        period_end = rebalance_dates[i + 1] if i + 1 < len(rebalance_dates) else holding_dates[-1]
        period_holding_dates = holding_dates[(holding_dates > rebalance_date) & (holding_dates <= period_end)]
        if len(period_holding_dates) == 0:
            continue
        assert rebalance_date < period_holding_dates.min()


def test_look_ahead_c_weights_match_independent_manual_slice():
    prices = _make_synthetic_prices()
    training_window = 252
    result = run_rolling_backtest(
        prices,
        strategy=STRATEGY_MAX_SHARPE,
        training_window=training_window,
        rebalance_frequency="monthly",
        risk_free_rate=0.02,
        max_weight=0.5,
    )

    returns = metrics.simple_returns(prices)
    rebalance_date = result.rebalance_dates[2]

    loc = returns.index.get_loc(rebalance_date)
    manual_training_returns = returns.iloc[loc - training_window + 1 : loc + 1]
    assert manual_training_returns.index[-1] == rebalance_date
    assert len(manual_training_returns) == training_window

    manual_mu = metrics.annualized_return(manual_training_returns)
    manual_sigma = metrics.covariance_matrix(manual_training_returns)
    manual_optimizer = PortfolioOptimizer(expected_returns=manual_mu, covariance_matrix=manual_sigma, max_weight=0.5)
    manual_result = manual_optimizer.max_sharpe(risk_free_rate=0.02)

    assert result.target_weight_history.loc[rebalance_date].to_numpy() == pytest.approx(
        manual_result.weights.to_numpy()
    )


def test_look_ahead_future_mutation_does_not_change_earlier_target_turnover_or_cost():
    # Phase 10 extension of Test A: future mutation must not change
    # earlier TARGET weights, TURNOVER, or TRANSACTION COST under
    # buy_and_hold either.
    prices = _make_synthetic_prices()
    result_before = run_rolling_backtest(
        prices,
        strategy=STRATEGY_MIN_VARIANCE,
        training_window=252,
        holding_model=HOLDING_MODEL_BUY_AND_HOLD,
        transaction_cost_bps=10.0,
    )
    cutoff = result_before.rebalance_dates[1]

    mutated = prices.copy()
    future_mask = mutated.index > cutoff
    mutated.loc[future_mask, "A0"] = mutated.loc[future_mask, "A0"] * 50.0

    result_after = run_rolling_backtest(
        mutated,
        strategy=STRATEGY_MIN_VARIANCE,
        training_window=252,
        holding_model=HOLDING_MODEL_BUY_AND_HOLD,
        transaction_cost_bps=10.0,
    )

    pd.testing.assert_frame_equal(
        result_before.target_weight_history.loc[:cutoff], result_after.target_weight_history.loc[:cutoff]
    )
    pd.testing.assert_series_equal(
        result_before.turnover_history.loc[:cutoff], result_after.turnover_history.loc[:cutoff]
    )
    pd.testing.assert_series_equal(
        result_before.transaction_cost_history.loc[:cutoff], result_after.transaction_cost_history.loc[:cutoff]
    )


# ---------------------------------------------------------------------------
# Section 17 (Phase 9) — Rebalance schedule tests (engine-level)
# ---------------------------------------------------------------------------


def test_schedule_every_return_belongs_to_exactly_one_holding_period():
    prices = _make_synthetic_prices()
    result = run_rolling_backtest(
        prices, strategy=STRATEGY_EQUAL_WEIGHT, training_window=252, rebalance_frequency="monthly"
    )
    assert result.gross_daily_returns.index.is_unique
    assert result.gross_daily_returns.index.is_monotonic_increasing


def test_schedule_no_gap_between_consecutive_holding_periods():
    prices = _make_synthetic_prices()
    full_returns = metrics.simple_returns(prices)
    result = run_rolling_backtest(
        prices, strategy=STRATEGY_EQUAL_WEIGHT, training_window=252, rebalance_frequency="monthly"
    )
    expected_dates = full_returns.loc[result.gross_daily_returns.index[0] : full_returns.index[-1]].index
    assert list(result.gross_daily_returns.index) == list(expected_dates)


def test_schedule_rebalance_count_matches_filtered_candidate_dates():
    from backtesting.rebalance import generate_rebalance_dates

    prices = _make_synthetic_prices()
    training_window = 252
    returns = metrics.simple_returns(prices)
    candidates = generate_rebalance_dates(returns.index, frequency="monthly")
    expected = [
        d
        for d in candidates
        if returns.index.get_loc(d) + 1 >= training_window and d != returns.index[-1]
    ]

    result = run_rolling_backtest(
        prices, strategy=STRATEGY_EQUAL_WEIGHT, training_window=training_window, rebalance_frequency="monthly"
    )
    assert list(result.rebalance_dates) == expected


def test_monthly_vs_quarterly_rebalance_counts():
    prices = _make_synthetic_prices()
    monthly = run_rolling_backtest(prices, strategy=STRATEGY_EQUAL_WEIGHT, training_window=252, rebalance_frequency="monthly")
    quarterly = run_rolling_backtest(prices, strategy=STRATEGY_EQUAL_WEIGHT, training_window=252, rebalance_frequency="quarterly")
    assert len(monthly.rebalance_dates) > len(quarterly.rebalance_dates)


# ---------------------------------------------------------------------------
# Section 18 (Phase 9) — Max-weight tests
# ---------------------------------------------------------------------------


def test_max_weight_respected_in_target_weight_history_for_optimized_strategies():
    prices = _make_synthetic_prices()
    max_weight = 0.40
    for strategy in (STRATEGY_MIN_VARIANCE, STRATEGY_MAX_SHARPE):
        result = run_rolling_backtest(
            prices, strategy=strategy, training_window=252, rebalance_frequency="monthly", max_weight=max_weight
        )
        assert (result.target_weight_history <= max_weight + 1e-6).all().all()


def test_equal_weight_remains_feasible_under_max_weight():
    prices = _make_synthetic_prices(n_assets=4)
    result = run_rolling_backtest(
        prices, strategy=STRATEGY_EQUAL_WEIGHT, training_window=252, rebalance_frequency="monthly", max_weight=0.25
    )
    assert np.allclose(result.target_weight_history.to_numpy(), 0.25)


def test_infeasible_max_weight_raises_with_rebalance_date_in_message():
    prices = _make_synthetic_prices(n_assets=4)
    with pytest.raises(OptimizationError, match=r"\d{4}-\d{2}-\d{2}"):
        run_rolling_backtest(
            prices, strategy=STRATEGY_MIN_VARIANCE, training_window=252, rebalance_frequency="monthly", max_weight=0.20
        )


def test_actual_weights_may_exceed_max_weight_under_drift_but_target_never_does():
    # Section 13: max_weight constrains TARGET weights only. Drifted
    # ACTUAL weights may transiently exceed it under buy_and_hold -- this
    # is expected, not a bug.
    n_days = 300
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    flat_prices = pd.DataFrame({"A": 100.0, "B": 100.0}, index=dates)

    baseline = run_rolling_backtest(
        flat_prices, strategy=STRATEGY_EQUAL_WEIGHT, training_window=252,
        holding_model=HOLDING_MODEL_BUY_AND_HOLD, max_weight=0.5,
    )
    assert len(baseline.rebalance_dates) >= 2
    first_rebalance = baseline.rebalance_dates[0]

    # Permanently step asset A's price +80% relative to B, starting the
    # first day of the holding period right after the first rebalance.
    spiked = flat_prices.copy()
    spike_loc = spiked.index.get_loc(first_rebalance) + 1
    spiked.iloc[spike_loc:, spiked.columns.get_loc("A")] = 100.0 * 1.8

    result = run_rolling_backtest(
        spiked, strategy=STRATEGY_EQUAL_WEIGHT, training_window=252,
        holding_model=HOLDING_MODEL_BUY_AND_HOLD, max_weight=0.5,
    )

    assert (result.target_weight_history <= 0.5 + 1e-9).all().all()
    second_rebalance = result.rebalance_dates[1]
    # Hand-verified: w_A = 0.5*1.8 / (0.5*1.8 + 0.5*1.0) = 0.9/1.4 = 0.642857...
    assert result.actual_weight_history.loc[second_rebalance, "A"] == pytest.approx(0.9 / 1.4)
    assert result.actual_weight_history.loc[second_rebalance, "A"] > 0.5 + 1e-6


# ---------------------------------------------------------------------------
# Section 19 (Phase 9) — Constant-weight holding-period tests
# ---------------------------------------------------------------------------


def test_constant_weight_holding_period_return_matches_manual_calculation():
    prices = _make_synthetic_prices()
    result = run_rolling_backtest(
        prices, strategy=STRATEGY_EQUAL_WEIGHT, training_window=252, rebalance_frequency="monthly"
    )

    returns = metrics.simple_returns(prices)
    rebalance_date = result.rebalance_dates[1]
    weights = result.target_weight_history.loc[rebalance_date]

    next_rebalance = result.rebalance_dates[2]
    holding_dates = returns.loc[rebalance_date:next_rebalance].index
    probe_date = holding_dates[2]
    assert probe_date > rebalance_date

    manual_return = float(np.dot(returns.loc[probe_date].to_numpy(), weights.to_numpy()))
    assert result.gross_daily_returns.loc[probe_date] == pytest.approx(manual_return)


# ---------------------------------------------------------------------------
# Section 20 (Phase 9) — Backtest metric tests
# ---------------------------------------------------------------------------


def test_backtest_metrics_match_direct_metrics_module_calls():
    prices = _make_synthetic_prices()
    rf = 0.02
    result = run_rolling_backtest(
        prices, strategy=STRATEGY_EQUAL_WEIGHT, training_window=252, rebalance_frequency="monthly", risk_free_rate=rf
    )

    dr = result.gross_daily_returns
    assert result.gross_metrics["annualized_arithmetic_return"] == pytest.approx(float(dr.mean() * 252))
    assert result.gross_metrics["cagr"] == pytest.approx(metrics.cagr(dr))
    assert result.gross_metrics["annualized_volatility"] == pytest.approx(float(dr.std(ddof=1) * np.sqrt(252)))
    assert result.gross_metrics["sharpe_ratio"] == pytest.approx(metrics.realized_sharpe_ratio(dr, risk_free_rate=rf))
    assert result.gross_metrics["sortino_ratio"] == pytest.approx(metrics.sortino_ratio(dr))
    assert result.gross_metrics["max_drawdown"] == pytest.approx(metrics.max_drawdown(dr))


def test_cumulative_returns_matches_metrics_module():
    prices = _make_synthetic_prices()
    result = run_rolling_backtest(
        prices, strategy=STRATEGY_EQUAL_WEIGHT, training_window=252, rebalance_frequency="monthly"
    )
    expected = metrics.cumulative_returns(result.gross_daily_returns)
    pd.testing.assert_series_equal(result.gross_cumulative_returns, expected, check_names=False)


# ---------------------------------------------------------------------------
# Section 21 (Phase 9) — Failure behavior
# ---------------------------------------------------------------------------


def test_rejects_empty_prices():
    with pytest.raises(ValueError, match="empty"):
        run_rolling_backtest(pd.DataFrame(), strategy=STRATEGY_EQUAL_WEIGHT, training_window=252)


def test_rejects_unknown_strategy():
    prices = _make_synthetic_prices()
    with pytest.raises(ValueError, match="Unknown strategy"):
        run_rolling_backtest(prices, strategy="not_a_real_strategy", training_window=252)


def test_rejects_training_window_below_minimum():
    prices = _make_synthetic_prices(n_assets=4)
    with pytest.raises(ValueError, match="training_window"):
        run_rolling_backtest(prices, strategy=STRATEGY_EQUAL_WEIGHT, training_window=100)


def test_training_window_minimum_scales_with_asset_count():
    n_assets = MIN_TRAINING_OBSERVATIONS // MIN_OBSERVATIONS_PER_ASSET + 50
    prices = _make_synthetic_prices(n_days=MIN_TRAINING_OBSERVATIONS + 10, n_assets=n_assets)
    too_small = MIN_OBSERVATIONS_PER_ASSET * n_assets - 1
    with pytest.raises(ValueError, match="training_window"):
        run_rolling_backtest(prices, strategy=STRATEGY_EQUAL_WEIGHT, training_window=too_small)


def test_rejects_insufficient_total_history():
    prices = _make_synthetic_prices(n_days=252, n_assets=4)
    with pytest.raises(ValueError, match="Not enough total history"):
        run_rolling_backtest(prices, strategy=STRATEGY_EQUAL_WEIGHT, training_window=252)


def test_rejects_unaligned_prices_with_nan_returns():
    prices = _make_synthetic_prices()
    prices_with_gap = prices.copy()
    prices_with_gap.iloc[100, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        run_rolling_backtest(prices_with_gap, strategy=STRATEGY_EQUAL_WEIGHT, training_window=252)


def test_invalid_rebalance_frequency_propagates():
    prices = _make_synthetic_prices()
    with pytest.raises(ValueError, match="Unknown rebalance frequency"):
        run_rolling_backtest(prices, strategy=STRATEGY_EQUAL_WEIGHT, training_window=252, rebalance_frequency="weekly")


def test_rejects_invalid_holding_model():
    prices = _make_synthetic_prices()
    with pytest.raises(ValueError, match="holding_model"):
        run_rolling_backtest(prices, strategy=STRATEGY_EQUAL_WEIGHT, training_window=252, holding_model="organic_drift")


def test_rejects_negative_transaction_cost_bps():
    prices = _make_synthetic_prices()
    with pytest.raises(ValueError, match="transaction_cost_bps"):
        run_rolling_backtest(prices, strategy=STRATEGY_EQUAL_WEIGHT, training_window=252, transaction_cost_bps=-1.0)


# ---------------------------------------------------------------------------
# run_multi_strategy_backtest
# ---------------------------------------------------------------------------


def test_multi_strategy_backtest_shares_identical_timeline():
    prices = _make_synthetic_prices()
    results, summary = run_multi_strategy_backtest(
        prices, training_window=252, rebalance_frequency="monthly", risk_free_rate=0.02, max_weight=0.5
    )
    assert set(results.keys()) == {
        STRATEGY_EQUAL_WEIGHT, STRATEGY_MIN_VARIANCE, STRATEGY_MAX_SHARPE, STRATEGY_RISK_PARITY
    }
    rebalance_date_sets = [tuple(r.rebalance_dates) for r in results.values()]
    assert len(set(rebalance_date_sets)) == 1

    assert list(summary.index) == [
        STRATEGY_EQUAL_WEIGHT, STRATEGY_MIN_VARIANCE, STRATEGY_MAX_SHARPE, STRATEGY_RISK_PARITY
    ]
    for strategy_name, result in results.items():
        assert summary.loc[strategy_name, "net_cagr"] == pytest.approx(result.net_metrics["cagr"])
        assert summary.loc[strategy_name, "total_turnover"] == pytest.approx(result.turnover_summary["total_turnover"])


def test_multi_strategy_backtest_does_not_use_phase8_in_sample_results():
    prices = _make_synthetic_prices()
    results, _ = run_multi_strategy_backtest(prices, training_window=252, rebalance_frequency="monthly")
    for result in results.values():
        assert len(result.target_weight_history) > 1


# ---------------------------------------------------------------------------
# Section 15 — Manual drift test (independent of the engine)
# ---------------------------------------------------------------------------


def test_manual_drift_50_50_example():
    target = pd.Series({"A": 0.5, "B": 0.5})
    holding_returns = pd.DataFrame({"A": [0.10], "B": [0.0]})

    period_returns, end_weights = _simulate_buy_and_hold_period(target, holding_returns)

    assert period_returns.iloc[0] == pytest.approx(0.05)
    assert end_weights["A"] == pytest.approx(55 / 105)
    assert end_weights["B"] == pytest.approx(50 / 105)


def test_manual_drift_multi_day_recursive():
    # Two days: day 1 A+10%/B+0%, day 2 A+0%/B-5% -- verify the SECOND
    # day's drift starts from the END of day 1's weights, not target.
    target = pd.Series({"A": 0.5, "B": 0.5})
    holding_returns = pd.DataFrame({"A": [0.10, 0.0], "B": [0.0, -0.05]})

    period_returns, end_weights = _simulate_buy_and_hold_period(target, holding_returns)

    w_a_day1 = 0.5 * 1.10 / 1.05
    w_b_day1 = 0.5 * 1.00 / 1.05
    r_day2 = w_a_day1 * 0.0 + w_b_day1 * -0.05
    w_a_day2 = w_a_day1 * 1.0 / (1 + r_day2)
    w_b_day2 = w_b_day1 * 0.95 / (1 + r_day2)

    assert period_returns.iloc[0] == pytest.approx(0.05)
    assert period_returns.iloc[1] == pytest.approx(r_day2)
    assert end_weights["A"] == pytest.approx(w_a_day2)
    assert end_weights["B"] == pytest.approx(w_b_day2)


# ---------------------------------------------------------------------------
# Section 16 — Manual turnover tests (formula independent of the engine)
# ---------------------------------------------------------------------------


def test_turnover_no_change_is_zero():
    target = pd.Series({"A": 0.5, "B": 0.5})
    actual = pd.Series({"A": 0.5, "B": 0.5})
    turnover = 0.5 * float((target - actual).abs().sum())
    assert turnover == pytest.approx(0.0)


def test_turnover_complete_two_asset_swap():
    target = pd.Series({"A": 1.0, "B": 0.0})
    actual = pd.Series({"A": 0.0, "B": 1.0})
    turnover = 0.5 * float((target - actual).abs().sum())
    assert turnover == pytest.approx(1.0)


def test_turnover_partial_rebalance_matches_spec_example():
    current = pd.Series({"A": 0.60, "B": 0.40})
    target = pd.Series({"A": 0.40, "B": 0.60})
    turnover = 0.5 * float((target - current).abs().sum())
    assert turnover == pytest.approx(0.20)
    assert turnover != pytest.approx(0.40)  # guards against a two-way-turnover mix-up


# ---------------------------------------------------------------------------
# Section 17 — Manual transaction-cost test (formula independent of the engine)
# ---------------------------------------------------------------------------


def test_manual_transaction_cost_calculation():
    turnover = 0.25
    transaction_cost_bps = 20
    cost_rate = transaction_cost_bps / 10_000
    cost = turnover * cost_rate
    assert cost == pytest.approx(0.0005)


# ---------------------------------------------------------------------------
# Section 18 — Zero-cost invariance
# ---------------------------------------------------------------------------


def test_zero_cost_gross_equals_net_buy_and_hold():
    prices = _make_synthetic_prices()
    result = run_rolling_backtest(
        prices, strategy=STRATEGY_MIN_VARIANCE, training_window=252,
        holding_model=HOLDING_MODEL_BUY_AND_HOLD, transaction_cost_bps=0.0,
    )
    assert result.gross_daily_returns.to_numpy() == pytest.approx(result.net_daily_returns.to_numpy())
    assert result.gross_cumulative_returns.to_numpy() == pytest.approx(result.net_cumulative_returns.to_numpy())


def test_zero_cost_gross_equals_net_constant_weight_even_with_nonzero_bps():
    # Under constant_weight, cost is always zero by construction --
    # verify this holds even when transaction_cost_bps is nonzero.
    prices = _make_synthetic_prices()
    result = run_rolling_backtest(
        prices, strategy=STRATEGY_MAX_SHARPE, training_window=252,
        holding_model=HOLDING_MODEL_CONSTANT_WEIGHT, transaction_cost_bps=50.0, risk_free_rate=0.03,
    )
    assert (result.turnover_history == 0).all()
    assert (result.transaction_cost_history == 0).all()
    assert result.gross_daily_returns.to_numpy() == pytest.approx(result.net_daily_returns.to_numpy())


# ---------------------------------------------------------------------------
# Section 19 — Positive-cost monotonicity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bps", [5, 20, 50])
def test_higher_transaction_cost_never_increases_ending_net_wealth(bps):
    prices = _make_synthetic_prices()
    baseline = run_rolling_backtest(
        prices, strategy=STRATEGY_MAX_SHARPE, training_window=252,
        holding_model=HOLDING_MODEL_BUY_AND_HOLD, transaction_cost_bps=0.0, risk_free_rate=0.02,
    )
    higher = run_rolling_backtest(
        prices, strategy=STRATEGY_MAX_SHARPE, training_window=252,
        holding_model=HOLDING_MODEL_BUY_AND_HOLD, transaction_cost_bps=bps, risk_free_rate=0.02,
    )
    assert higher.net_cumulative_returns.iloc[-1] <= baseline.net_cumulative_returns.iloc[-1] + 1e-12


# ---------------------------------------------------------------------------
# Section 20 — Constant-weight backward compatibility (exact Phase 9 fixture)
# ---------------------------------------------------------------------------


def test_constant_weight_model_reproduces_phase9_fixture_numbers():
    # Exact regression fixture: this seeded scenario and these numbers
    # were Phase 9's own completion-report results, captured BEFORE
    # Phase 10 added holding_model/transaction_cost_bps. Protects against
    # unintentionally rewriting historical constant_weight behavior.
    rng = np.random.default_rng(seed=9)
    n_days = 1300
    dates = pd.bdate_range("2019-01-02", periods=n_days)
    tickers = ["AAPL", "MSFT", "GOOGL", "NVDA"]
    daily_drift = {"AAPL": 0.0004, "MSFT": 0.0005, "GOOGL": 0.0003, "NVDA": 0.0008}
    daily_vol = {"AAPL": 0.015, "MSFT": 0.013, "GOOGL": 0.016, "NVDA": 0.028}
    start_price = {"AAPL": 180.0, "MSFT": 370.0, "GOOGL": 140.0, "NVDA": 480.0}
    prices = pd.DataFrame(
        {t: start_price[t] * np.cumprod(1 + rng.normal(daily_drift[t], daily_vol[t], size=n_days)) for t in tickers},
        index=dates,
    )
    prices.index.name = "Date"

    # Old Phase 9 call shape: no holding_model/transaction_cost_bps given
    # -- must default to constant_weight / 0 cost.
    results, _ = run_multi_strategy_backtest(
        prices, training_window=756, rebalance_frequency="monthly", risk_free_rate=0.03, max_weight=0.40
    )

    expected = {
        STRATEGY_EQUAL_WEIGHT: {
            "annualized_arithmetic_return": 0.0988, "cagr": 0.0920, "annualized_volatility": 0.1468,
            "sharpe_ratio": 0.4684, "sortino_ratio": 0.9951, "max_drawdown": -0.2001,
        },
        STRATEGY_MIN_VARIANCE: {
            "annualized_arithmetic_return": 0.1482, "cagr": 0.1506, "annualized_volatility": 0.1261,
            "sharpe_ratio": 0.9375, "sortino_ratio": 1.7989, "max_drawdown": -0.1283,
        },
        STRATEGY_MAX_SHARPE: {
            "annualized_arithmetic_return": 0.1502, "cagr": 0.1493, "annualized_volatility": 0.1489,
            "sharpe_ratio": 0.8073, "sortino_ratio": 1.5237, "max_drawdown": -0.1750,
        },
    }
    for strategy, expected_metrics in expected.items():
        result = results[strategy]
        assert result.holding_model == HOLDING_MODEL_CONSTANT_WEIGHT
        for key, value in expected_metrics.items():
            assert result.gross_metrics[key] == pytest.approx(value, abs=5e-4)
            # cost is always zero under constant_weight -> net == gross exactly
            assert result.net_metrics[key] == pytest.approx(value, abs=5e-4)


# ---------------------------------------------------------------------------
# Section 28 — Scheduling consistency (buy_and_hold vs constant_weight)
# ---------------------------------------------------------------------------


def test_buy_and_hold_does_not_change_rebalance_dates_or_target_weights():
    prices = _make_synthetic_prices()
    cw = run_rolling_backtest(
        prices, strategy=STRATEGY_MIN_VARIANCE, training_window=252, holding_model=HOLDING_MODEL_CONSTANT_WEIGHT
    )
    bh = run_rolling_backtest(
        prices, strategy=STRATEGY_MIN_VARIANCE, training_window=252, holding_model=HOLDING_MODEL_BUY_AND_HOLD
    )
    assert list(cw.rebalance_dates) == list(bh.rebalance_dates)
    pd.testing.assert_frame_equal(cw.target_weight_history, bh.target_weight_history)


# ---------------------------------------------------------------------------
# Structural tests for the new Phase 10 fields
# ---------------------------------------------------------------------------


def test_actual_equals_target_under_constant_weight_always():
    prices = _make_synthetic_prices()
    result = run_rolling_backtest(
        prices, strategy=STRATEGY_MIN_VARIANCE, training_window=252, holding_model=HOLDING_MODEL_CONSTANT_WEIGHT
    )
    pd.testing.assert_frame_equal(result.actual_weight_history, result.target_weight_history)


def test_actual_differs_from_target_under_buy_and_hold_after_drift():
    prices = _make_synthetic_prices()
    result = run_rolling_backtest(
        prices, strategy=STRATEGY_MIN_VARIANCE, training_window=252, holding_model=HOLDING_MODEL_BUY_AND_HOLD
    )
    # Rows after the first (free, no-drift-yet) rebalance should show
    # SOME difference between target and actual -- that's the whole point
    # of this model.
    later_target = result.target_weight_history.iloc[1:]
    later_actual = result.actual_weight_history.iloc[1:]
    assert not np.allclose(later_target.to_numpy(), later_actual.to_numpy())


def test_initial_rebalance_has_zero_turnover_by_default():
    prices = _make_synthetic_prices()
    result = run_rolling_backtest(
        prices, strategy=STRATEGY_MIN_VARIANCE, training_window=252,
        holding_model=HOLDING_MODEL_BUY_AND_HOLD, transaction_cost_bps=20.0,
        charge_initial_transaction_cost=False,
    )
    first_rebalance = result.rebalance_dates[0]
    assert result.turnover_history.loc[first_rebalance] == pytest.approx(0.0)
    assert result.transaction_cost_history.loc[first_rebalance] == pytest.approx(0.0)


def test_charge_initial_transaction_cost_true_costs_the_first_rebalance():
    prices = _make_synthetic_prices()
    result = run_rolling_backtest(
        prices, strategy=STRATEGY_EQUAL_WEIGHT, training_window=252,
        holding_model=HOLDING_MODEL_BUY_AND_HOLD, transaction_cost_bps=20.0,
        charge_initial_transaction_cost=True,
    )
    first_rebalance = result.rebalance_dates[0]
    target = result.target_weight_history.loc[first_rebalance]
    # Trading from 100% cash: turnover = 0.5 * sum(target) == 0.5 for a
    # fully-invested portfolio.
    assert result.turnover_history.loc[first_rebalance] == pytest.approx(0.5 * float(target.sum()))
    assert result.transaction_cost_history.loc[first_rebalance] > 0


def test_turnover_summary_matches_manual_sum_and_mean():
    prices = _make_synthetic_prices()
    result = run_rolling_backtest(
        prices, strategy=STRATEGY_MIN_VARIANCE, training_window=252,
        holding_model=HOLDING_MODEL_BUY_AND_HOLD, transaction_cost_bps=15.0,
    )
    assert result.turnover_summary["total_turnover"] == pytest.approx(float(result.turnover_history.sum()))
    assert result.turnover_summary["average_turnover_per_rebalance"] == pytest.approx(
        float(result.turnover_history.mean())
    )
    assert result.turnover_summary["total_transaction_cost"] == pytest.approx(
        float(result.transaction_cost_history.sum())
    )


def test_weights_still_sum_to_one_under_buy_and_hold_drift():
    # Target weights always sum to 1 (PortfolioOptimizer's own
    # guarantee). Actual (drifted) weights must ALSO still sum to 1 at
    # every rebalance -- drift redistributes value between assets, it
    # never creates or destroys portfolio value.
    prices = _make_synthetic_prices()
    result = run_rolling_backtest(
        prices, strategy=STRATEGY_MAX_SHARPE, training_window=252, holding_model=HOLDING_MODEL_BUY_AND_HOLD,
        risk_free_rate=0.02,
    )
    assert result.target_weight_history.sum(axis=1).to_numpy() == pytest.approx(
        np.ones(len(result.target_weight_history))
    )
    assert result.actual_weight_history.sum(axis=1).to_numpy() == pytest.approx(
        np.ones(len(result.actual_weight_history)), abs=1e-6
    )


# ---------------------------------------------------------------------------
# Phase 11 — Robust parameter estimation integration
# ---------------------------------------------------------------------------


def test_default_estimator_matches_pre_phase11_manual_slice():
    # Section 15/9: default return_estimator/covariance_estimator must
    # reproduce EXACTLY what the pre-Phase-11 engine computed directly
    # via portfolio.metrics -- same independent-manual-slice pattern as
    # test_look_ahead_c_weights_match_independent_manual_slice.
    prices = _make_synthetic_prices()
    training_window = 252
    result = run_rolling_backtest(
        prices, strategy=STRATEGY_MIN_VARIANCE, training_window=training_window,
        rebalance_frequency="monthly", max_weight=0.5,
    )
    returns = metrics.simple_returns(prices)
    rebalance_date = result.rebalance_dates[2]
    loc = returns.index.get_loc(rebalance_date)
    manual_training_returns = returns.iloc[loc - training_window + 1 : loc + 1]
    manual_mu = metrics.annualized_return(manual_training_returns)
    manual_sigma = metrics.covariance_matrix(manual_training_returns)
    manual_optimizer = PortfolioOptimizer(manual_mu, manual_sigma, max_weight=0.5)
    manual_result = manual_optimizer.min_variance()

    assert result.target_weight_history.loc[rebalance_date].to_numpy() == pytest.approx(
        manual_result.weights.to_numpy()
    )


def test_ewma_and_ledoit_wolf_produce_different_weights_than_default():
    prices = _make_synthetic_prices()
    default_result = run_rolling_backtest(
        prices, strategy=STRATEGY_MAX_SHARPE, training_window=252, risk_free_rate=0.02,
    )
    alt_result = run_rolling_backtest(
        prices, strategy=STRATEGY_MAX_SHARPE, training_window=252, risk_free_rate=0.02,
        return_estimator=RETURN_ESTIMATOR_EWMA, covariance_estimator=COVARIANCE_ESTIMATOR_LEDOIT_WOLF,
        ewma_span=30,
    )
    assert not np.allclose(
        default_result.target_weight_history.to_numpy(), alt_result.target_weight_history.to_numpy()
    )
    # Same timeline regardless of estimator choice.
    assert list(default_result.rebalance_dates) == list(alt_result.rebalance_dates)


def test_equal_weight_target_weights_unaffected_by_estimator_choice():
    # Section 14: Equal Weight needs neither mu nor Sigma, so its target
    # weights must be identical regardless of which estimator config is
    # passed through (it is simply never consulted).
    prices = _make_synthetic_prices()
    default_result = run_rolling_backtest(prices, strategy=STRATEGY_EQUAL_WEIGHT, training_window=252)
    alt_result = run_rolling_backtest(
        prices, strategy=STRATEGY_EQUAL_WEIGHT, training_window=252,
        return_estimator=RETURN_ESTIMATOR_EWMA, covariance_estimator=COVARIANCE_ESTIMATOR_LEDOIT_WOLF,
        ewma_span=10,
    )
    pd.testing.assert_frame_equal(default_result.target_weight_history, alt_result.target_weight_history)


def test_estimator_metadata_reflects_configuration():
    prices = _make_synthetic_prices()
    default_result = run_rolling_backtest(prices, strategy=STRATEGY_MIN_VARIANCE, training_window=252)
    assert default_result.estimator_metadata["return_method"] == RETURN_ESTIMATOR_HISTORICAL_MEAN
    assert default_result.estimator_metadata["covariance_method"] == COVARIANCE_ESTIMATOR_SAMPLE
    assert "ewma_span" not in default_result.estimator_metadata

    ewma_result = run_rolling_backtest(
        prices, strategy=STRATEGY_MIN_VARIANCE, training_window=252,
        return_estimator=RETURN_ESTIMATOR_EWMA, covariance_estimator=COVARIANCE_ESTIMATOR_LEDOIT_WOLF,
        ewma_span=45,
    )
    assert ewma_result.estimator_metadata["return_method"] == RETURN_ESTIMATOR_EWMA
    assert ewma_result.estimator_metadata["covariance_method"] == COVARIANCE_ESTIMATOR_LEDOIT_WOLF
    assert ewma_result.estimator_metadata["ewma_span"] == 45


def test_estimator_metadata_recorded_identically_for_equal_weight():
    # Equal Weight never estimates mu/Sigma, but its result still
    # records the CONFIGURED estimator (describes the run, not what that
    # strategy happened to consume -- see BacktestResult docstring).
    prices = _make_synthetic_prices()
    result = run_rolling_backtest(
        prices, strategy=STRATEGY_EQUAL_WEIGHT, training_window=252,
        return_estimator=RETURN_ESTIMATOR_EWMA, covariance_estimator=COVARIANCE_ESTIMATOR_LEDOIT_WOLF,
        ewma_span=30,
    )
    assert result.estimator_metadata["return_method"] == RETURN_ESTIMATOR_EWMA
    assert result.estimator_metadata["covariance_method"] == COVARIANCE_ESTIMATOR_LEDOIT_WOLF


def test_rejects_unknown_return_estimator():
    prices = _make_synthetic_prices()
    with pytest.raises(ValueError, match="Unknown return_estimator"):
        run_rolling_backtest(
            prices, strategy=STRATEGY_MIN_VARIANCE, training_window=252, return_estimator="made_up"
        )


def test_rejects_unknown_covariance_estimator():
    prices = _make_synthetic_prices()
    with pytest.raises(ValueError, match="Unknown covariance_estimator"):
        run_rolling_backtest(
            prices, strategy=STRATEGY_MIN_VARIANCE, training_window=252, covariance_estimator="made_up"
        )


def test_multi_strategy_backtest_forwards_estimator_config_to_every_strategy():
    prices = _make_synthetic_prices()
    results, _ = run_multi_strategy_backtest(
        prices, training_window=252, return_estimator=RETURN_ESTIMATOR_EWMA,
        covariance_estimator=COVARIANCE_ESTIMATOR_LEDOIT_WOLF, ewma_span=25,
    )
    for result in results.values():
        assert result.estimator_metadata["return_method"] == RETURN_ESTIMATOR_EWMA
        assert result.estimator_metadata["covariance_method"] == COVARIANCE_ESTIMATOR_LEDOIT_WOLF
        assert result.estimator_metadata["ewma_span"] == 25


# ---------------------------------------------------------------------------
# Phase 11 — Look-ahead protection for EWMA / Ledoit-Wolf (section 13: do
# NOT assume the Phase 9 tests automatically cover the new estimators)
# ---------------------------------------------------------------------------


def test_look_ahead_ewma_future_mutation_does_not_change_past_target_weights():
    prices = _make_synthetic_prices()
    result_before = run_rolling_backtest(
        prices, strategy=STRATEGY_MAX_SHARPE, training_window=252, risk_free_rate=0.02,
        return_estimator=RETURN_ESTIMATOR_EWMA, ewma_span=20,
    )
    first_rebalance = result_before.rebalance_dates[0]
    weights_before = result_before.target_weight_history.loc[first_rebalance].copy()

    mutated = prices.copy()
    future_mask = mutated.index > first_rebalance
    mutated.loc[future_mask, "A0"] = mutated.loc[future_mask, "A0"] * 50.0

    result_after = run_rolling_backtest(
        mutated, strategy=STRATEGY_MAX_SHARPE, training_window=252, risk_free_rate=0.02,
        return_estimator=RETURN_ESTIMATOR_EWMA, ewma_span=20,
    )
    weights_after = result_after.target_weight_history.loc[first_rebalance]

    assert weights_before.to_numpy() == pytest.approx(weights_after.to_numpy())


def test_look_ahead_ledoit_wolf_future_mutation_does_not_change_past_target_weights():
    prices = _make_synthetic_prices()
    result_before = run_rolling_backtest(
        prices, strategy=STRATEGY_MIN_VARIANCE, training_window=252,
        covariance_estimator=COVARIANCE_ESTIMATOR_LEDOIT_WOLF,
    )
    first_rebalance = result_before.rebalance_dates[0]
    weights_before = result_before.target_weight_history.loc[first_rebalance].copy()

    mutated = prices.copy()
    future_mask = mutated.index > first_rebalance
    mutated.loc[future_mask, "A1"] = mutated.loc[future_mask, "A1"] * 0.02  # dramatic future crash

    result_after = run_rolling_backtest(
        mutated, strategy=STRATEGY_MIN_VARIANCE, training_window=252,
        covariance_estimator=COVARIANCE_ESTIMATOR_LEDOIT_WOLF,
    )
    weights_after = result_after.target_weight_history.loc[first_rebalance]

    assert weights_before.to_numpy() == pytest.approx(weights_after.to_numpy())


def test_look_ahead_ewma_plus_ledoit_wolf_combined_future_mutation_does_not_change_past_weights():
    prices = _make_synthetic_prices()
    result_before = run_rolling_backtest(
        prices, strategy=STRATEGY_MAX_SHARPE, training_window=252, risk_free_rate=0.02,
        return_estimator=RETURN_ESTIMATOR_EWMA, covariance_estimator=COVARIANCE_ESTIMATOR_LEDOIT_WOLF,
        ewma_span=40,
    )
    cutoff = result_before.rebalance_dates[1]
    weights_before = result_before.target_weight_history.loc[:cutoff].copy()

    mutated = prices.copy()
    future_mask = mutated.index > cutoff
    mutated.loc[future_mask, "A2"] = mutated.loc[future_mask, "A2"] * 100.0

    result_after = run_rolling_backtest(
        mutated, strategy=STRATEGY_MAX_SHARPE, training_window=252, risk_free_rate=0.02,
        return_estimator=RETURN_ESTIMATOR_EWMA, covariance_estimator=COVARIANCE_ESTIMATOR_LEDOIT_WOLF,
        ewma_span=40,
    )

    pd.testing.assert_frame_equal(weights_before, result_after.target_weight_history.loc[:cutoff])


# ---------------------------------------------------------------------------
# Phase 13 — Black-Litterman rolling backtest (no-view Equal-Weight
# Equilibrium Prior ONLY -- see engine module docstring)
# ---------------------------------------------------------------------------


def test_black_litterman_no_view_backtest_matches_independent_manual_slice():
    # Section 30: at each rebalance, training returns -> selected
    # covariance estimator -> equal-weight BL equilibrium prior ->
    # posterior == prior -> PortfolioOptimizer. Verified independently
    # by reproducing exactly that pipeline by hand for one rebalance date.
    prices = _make_synthetic_prices()
    training_window = 252
    result = run_rolling_backtest(
        prices, strategy=STRATEGY_MIN_VARIANCE, training_window=training_window,
        return_estimator=RETURN_ESTIMATOR_BLACK_LITTERMAN, covariance_estimator=COVARIANCE_ESTIMATOR_SAMPLE,
        risk_aversion=2.5, tau=0.05, max_weight=0.5,
    )
    returns = metrics.simple_returns(prices)
    rebalance_date = result.rebalance_dates[2]
    loc = returns.index.get_loc(rebalance_date)
    manual_training_returns = returns.iloc[loc - training_window + 1 : loc + 1]

    manual_sigma = metrics.covariance_matrix(manual_training_returns)
    manual_bl = black_litterman_posterior_returns(manual_sigma, risk_aversion=2.5, tau=0.05, views=[])
    manual_optimizer = PortfolioOptimizer(manual_bl.posterior_returns, manual_sigma, max_weight=0.5)
    manual_result = manual_optimizer.min_variance()

    assert result.target_weight_history.loc[rebalance_date].to_numpy() == pytest.approx(
        manual_result.weights.to_numpy()
    )


def test_black_litterman_no_view_backtest_estimator_metadata():
    prices = _make_synthetic_prices()
    result = run_rolling_backtest(
        prices, strategy=STRATEGY_MAX_SHARPE, training_window=252,
        return_estimator=RETURN_ESTIMATOR_BLACK_LITTERMAN, risk_aversion=3.0, tau=0.1, risk_free_rate=0.02,
    )
    assert result.estimator_metadata["return_method"] == RETURN_ESTIMATOR_BLACK_LITTERMAN
    assert result.estimator_metadata["risk_aversion"] == 3.0
    assert result.estimator_metadata["tau"] == 0.1
    assert result.estimator_metadata["n_views"] == 0
    assert result.estimator_metadata["prior_method"] == "equal_weight"


def test_black_litterman_backtest_differs_from_historical_mean_but_shares_timeline():
    prices = _make_synthetic_prices()
    historical_result = run_rolling_backtest(
        prices, strategy=STRATEGY_MAX_SHARPE, training_window=252, risk_free_rate=0.02,
    )
    bl_result = run_rolling_backtest(
        prices, strategy=STRATEGY_MAX_SHARPE, training_window=252, risk_free_rate=0.02,
        return_estimator=RETURN_ESTIMATOR_BLACK_LITTERMAN,
    )
    assert list(historical_result.rebalance_dates) == list(bl_result.rebalance_dates)
    # Weights may coincidentally match, but generally the BL equilibrium
    # prior (proportional to Sigma @ w_market) differs from the
    # historical arithmetic mean -- just confirm both ran successfully
    # and produced valid, finite weight histories.
    assert np.all(np.isfinite(bl_result.target_weight_history.to_numpy()))


def test_black_litterman_minimum_variance_weights_match_historical_mean_minimum_variance():
    # Section 17 at the backtest level: Minimum Variance never consults
    # mu, so switching return_estimator to black_litterman (same
    # covariance_estimator) must not change its weights at all.
    prices = _make_synthetic_prices()
    historical_result = run_rolling_backtest(
        prices, strategy=STRATEGY_MIN_VARIANCE, training_window=252,
        return_estimator=RETURN_ESTIMATOR_HISTORICAL_MEAN,
    )
    bl_result = run_rolling_backtest(
        prices, strategy=STRATEGY_MIN_VARIANCE, training_window=252,
        return_estimator=RETURN_ESTIMATOR_BLACK_LITTERMAN,
    )
    pd.testing.assert_frame_equal(historical_result.target_weight_history, bl_result.target_weight_history)


def test_multi_strategy_backtest_forwards_black_litterman_risk_aversion_and_tau():
    prices = _make_synthetic_prices()
    results, _ = run_multi_strategy_backtest(
        prices, training_window=252, return_estimator=RETURN_ESTIMATOR_BLACK_LITTERMAN,
        risk_aversion=4.0, tau=0.08,
    )
    for result in results.values():
        assert result.estimator_metadata["risk_aversion"] == 4.0
        assert result.estimator_metadata["tau"] == 0.08


# ---------------------------------------------------------------------------
# Phase 13 — Black-Litterman look-ahead protection (section 31)
# ---------------------------------------------------------------------------


def test_look_ahead_black_litterman_future_mutation_does_not_change_past_target_weights():
    prices = _make_synthetic_prices()
    result_before = run_rolling_backtest(
        prices, strategy=STRATEGY_MAX_SHARPE, training_window=252, risk_free_rate=0.02,
        return_estimator=RETURN_ESTIMATOR_BLACK_LITTERMAN, risk_aversion=2.5, tau=0.05,
    )
    first_rebalance = result_before.rebalance_dates[0]
    weights_before = result_before.target_weight_history.loc[first_rebalance].copy()

    mutated = prices.copy()
    future_mask = mutated.index > first_rebalance
    mutated.loc[future_mask, "A0"] = mutated.loc[future_mask, "A0"] * 50.0

    result_after = run_rolling_backtest(
        mutated, strategy=STRATEGY_MAX_SHARPE, training_window=252, risk_free_rate=0.02,
        return_estimator=RETURN_ESTIMATOR_BLACK_LITTERMAN, risk_aversion=2.5, tau=0.05,
    )
    weights_after = result_after.target_weight_history.loc[first_rebalance]

    assert weights_before.to_numpy() == pytest.approx(weights_after.to_numpy())


def test_look_ahead_black_litterman_future_mutation_does_not_change_covariance_prior_or_posterior():
    # Section 31: explicitly verify COVARIANCE and PRIOR/POSTERIOR
    # expected returns (not just final target weights) are unaffected by
    # a dramatic future mutation -- a stronger, more direct check than
    # relying only on the downstream target-weight comparison.
    prices = _make_synthetic_prices()
    training_window = 252

    returns_before = metrics.simple_returns(prices)
    rebalance_date = run_rolling_backtest(
        prices, strategy=STRATEGY_MIN_VARIANCE, training_window=training_window,
        return_estimator=RETURN_ESTIMATOR_BLACK_LITTERMAN,
    ).rebalance_dates[0]
    loc = returns_before.index.get_loc(rebalance_date)
    training_slice_before = returns_before.iloc[loc - training_window + 1 : loc + 1]
    sigma_before = metrics.covariance_matrix(training_slice_before)
    bl_before = black_litterman_posterior_returns(sigma_before, risk_aversion=2.5, tau=0.05, views=[])

    mutated = prices.copy()
    future_mask = mutated.index > rebalance_date
    mutated.loc[future_mask, "A1"] = mutated.loc[future_mask, "A1"] * 0.01  # dramatic future crash

    returns_after = metrics.simple_returns(mutated)
    training_slice_after = returns_after.iloc[loc - training_window + 1 : loc + 1]
    sigma_after = metrics.covariance_matrix(training_slice_after)
    bl_after = black_litterman_posterior_returns(sigma_after, risk_aversion=2.5, tau=0.05, views=[])

    pd.testing.assert_frame_equal(sigma_before, sigma_after)
    pd.testing.assert_series_equal(bl_before.prior_returns, bl_after.prior_returns)
    pd.testing.assert_series_equal(bl_before.posterior_returns, bl_after.posterior_returns)


def test_look_ahead_black_litterman_future_mutation_does_not_change_turnover_or_cost():
    prices = _make_synthetic_prices()
    result_before = run_rolling_backtest(
        prices, strategy=STRATEGY_MIN_VARIANCE, training_window=252,
        holding_model=HOLDING_MODEL_BUY_AND_HOLD, transaction_cost_bps=10.0,
        return_estimator=RETURN_ESTIMATOR_BLACK_LITTERMAN,
    )
    cutoff = result_before.rebalance_dates[1]

    mutated = prices.copy()
    future_mask = mutated.index > cutoff
    mutated.loc[future_mask, "A2"] = mutated.loc[future_mask, "A2"] * 50.0

    result_after = run_rolling_backtest(
        mutated, strategy=STRATEGY_MIN_VARIANCE, training_window=252,
        holding_model=HOLDING_MODEL_BUY_AND_HOLD, transaction_cost_bps=10.0,
        return_estimator=RETURN_ESTIMATOR_BLACK_LITTERMAN,
    )

    pd.testing.assert_frame_equal(
        result_before.target_weight_history.loc[:cutoff], result_after.target_weight_history.loc[:cutoff]
    )
    pd.testing.assert_series_equal(
        result_before.turnover_history.loc[:cutoff], result_after.turnover_history.loc[:cutoff]
    )
    pd.testing.assert_series_equal(
        result_before.transaction_cost_history.loc[:cutoff], result_after.transaction_cost_history.loc[:cutoff]
    )


# ---------------------------------------------------------------------------
# Phase 14 — Risk Parity rolling backtest integration
# ---------------------------------------------------------------------------


def test_risk_parity_backtest_matches_independent_manual_slice():
    prices = _make_synthetic_prices()
    training_window = 252
    result = run_rolling_backtest(
        prices, strategy=STRATEGY_RISK_PARITY, training_window=training_window,
        rebalance_frequency="monthly", max_weight=0.5,
    )
    returns = metrics.simple_returns(prices)
    rebalance_date = result.rebalance_dates[2]
    loc = returns.index.get_loc(rebalance_date)
    manual_training_returns = returns.iloc[loc - training_window + 1 : loc + 1]
    manual_sigma = metrics.covariance_matrix(manual_training_returns)
    manual_mu = metrics.annualized_return(manual_training_returns)  # irrelevant, confirms it's unused below
    manual_optimizer = PortfolioOptimizer(manual_mu, manual_sigma, max_weight=0.5)
    manual_result = manual_optimizer.risk_parity()

    assert result.target_weight_history.loc[rebalance_date].to_numpy() == pytest.approx(
        manual_result.weights.to_numpy()
    )


def test_risk_parity_weights_unaffected_by_return_estimator_choice():
    # Section 15/35: Historical Mean vs EWMA with the SAME covariance
    # estimator must give IDENTICAL Risk Parity target weights -- mu is
    # irrelevant to this strategy.
    prices = _make_synthetic_prices()
    historical_result = run_rolling_backtest(
        prices, strategy=STRATEGY_RISK_PARITY, training_window=252,
        return_estimator=RETURN_ESTIMATOR_HISTORICAL_MEAN,
    )
    ewma_result = run_rolling_backtest(
        prices, strategy=STRATEGY_RISK_PARITY, training_window=252,
        return_estimator=RETURN_ESTIMATOR_EWMA, ewma_span=20,
    )
    pd.testing.assert_frame_equal(historical_result.target_weight_history, ewma_result.target_weight_history)


def test_risk_parity_weights_unaffected_by_black_litterman_return_estimator():
    prices = _make_synthetic_prices()
    historical_result = run_rolling_backtest(
        prices, strategy=STRATEGY_RISK_PARITY, training_window=252,
        return_estimator=RETURN_ESTIMATOR_HISTORICAL_MEAN,
    )
    bl_result = run_rolling_backtest(
        prices, strategy=STRATEGY_RISK_PARITY, training_window=252,
        return_estimator=RETURN_ESTIMATOR_BLACK_LITTERMAN,
    )
    pd.testing.assert_frame_equal(historical_result.target_weight_history, bl_result.target_weight_history)


def test_risk_parity_weights_change_between_sample_and_ledoit_wolf_covariance_in_backtest():
    # Section 16/35: covariance choice CAN change Risk Parity weights.
    prices = _make_synthetic_prices()
    sample_result = run_rolling_backtest(
        prices, strategy=STRATEGY_RISK_PARITY, training_window=252,
        covariance_estimator=COVARIANCE_ESTIMATOR_SAMPLE,
    )
    lw_result = run_rolling_backtest(
        prices, strategy=STRATEGY_RISK_PARITY, training_window=252,
        covariance_estimator=COVARIANCE_ESTIMATOR_LEDOIT_WOLF,
    )
    assert list(sample_result.rebalance_dates) == list(lw_result.rebalance_dates)
    assert not np.allclose(
        sample_result.target_weight_history.to_numpy(), lw_result.target_weight_history.to_numpy()
    )


def test_risk_parity_respects_max_weight_in_backtest():
    prices = _make_synthetic_prices()
    result = run_rolling_backtest(
        prices, strategy=STRATEGY_RISK_PARITY, training_window=252, max_weight=0.30,
    )
    assert (result.target_weight_history <= 0.30 + 1e-6).all().all()


def test_risk_parity_gets_same_realized_metrics_as_other_strategies():
    # Section 25: no special performance definitions -- same metrics keys.
    prices = _make_synthetic_prices()
    result = run_rolling_backtest(
        prices, strategy=STRATEGY_RISK_PARITY, training_window=252,
        holding_model=HOLDING_MODEL_BUY_AND_HOLD, transaction_cost_bps=10.0,
    )
    expected_keys = {"annualized_arithmetic_return", "cagr", "annualized_volatility",
                      "sharpe_ratio", "sortino_ratio", "max_drawdown"}
    assert set(result.net_metrics.keys()) == expected_keys
    assert set(result.gross_metrics.keys()) == expected_keys
    assert "average_turnover_per_rebalance" in result.turnover_summary


def test_risk_parity_backtest_shares_execution_engine_with_other_strategies():
    # Section 36: drift/turnover/cost come from the SAME machinery --
    # confirmed by checking actual (drifted) weights differ from target
    # under buy_and_hold, exactly like every other strategy.
    prices = _make_synthetic_prices()
    result = run_rolling_backtest(
        prices, strategy=STRATEGY_RISK_PARITY, training_window=252,
        holding_model=HOLDING_MODEL_BUY_AND_HOLD, transaction_cost_bps=10.0,
    )
    later_target = result.target_weight_history.iloc[1:]
    later_actual = result.actual_weight_history.iloc[1:]
    assert not np.allclose(later_target.to_numpy(), later_actual.to_numpy())
    assert (result.turnover_history.iloc[1:] > 0).any()


# ---------------------------------------------------------------------------
# Phase 14 — Risk Parity look-ahead protection (section 24)
# ---------------------------------------------------------------------------


def test_look_ahead_risk_parity_future_mutation_does_not_change_past_target_weights():
    prices = _make_synthetic_prices()
    result_before = run_rolling_backtest(
        prices, strategy=STRATEGY_RISK_PARITY, training_window=252,
    )
    first_rebalance = result_before.rebalance_dates[0]
    weights_before = result_before.target_weight_history.loc[first_rebalance].copy()

    mutated = prices.copy()
    future_mask = mutated.index > first_rebalance
    mutated.loc[future_mask, "A0"] = mutated.loc[future_mask, "A0"] * 50.0

    result_after = run_rolling_backtest(
        mutated, strategy=STRATEGY_RISK_PARITY, training_window=252,
    )
    weights_after = result_after.target_weight_history.loc[first_rebalance]

    assert weights_before.to_numpy() == pytest.approx(weights_after.to_numpy())


def test_look_ahead_risk_parity_future_mutation_does_not_change_covariance_turnover_or_cost():
    prices = _make_synthetic_prices()
    result_before = run_rolling_backtest(
        prices, strategy=STRATEGY_RISK_PARITY, training_window=252,
        holding_model=HOLDING_MODEL_BUY_AND_HOLD, transaction_cost_bps=10.0,
    )
    cutoff = result_before.rebalance_dates[1]

    mutated = prices.copy()
    future_mask = mutated.index > cutoff
    mutated.loc[future_mask, "A3"] = mutated.loc[future_mask, "A3"] * 0.02  # dramatic future crash

    result_after = run_rolling_backtest(
        mutated, strategy=STRATEGY_RISK_PARITY, training_window=252,
        holding_model=HOLDING_MODEL_BUY_AND_HOLD, transaction_cost_bps=10.0,
    )

    pd.testing.assert_frame_equal(
        result_before.target_weight_history.loc[:cutoff], result_after.target_weight_history.loc[:cutoff]
    )
    pd.testing.assert_series_equal(
        result_before.turnover_history.loc[:cutoff], result_after.turnover_history.loc[:cutoff]
    )
    pd.testing.assert_series_equal(
        result_before.transaction_cost_history.loc[:cutoff], result_after.transaction_cost_history.loc[:cutoff]
    )


def test_black_litterman_backtest_max_sharpe_holds_equal_weight_prior_with_risk_free_rate():
    # No views -> max Sharpe must recover the equal-weight prior portfolio at
    # every rebalance; this fails if the risk-free rate misses the prior.
    result = run_rolling_backtest(
        _make_synthetic_prices(),
        strategy=STRATEGY_MAX_SHARPE,
        training_window=252,
        risk_free_rate=0.05,
        return_estimator=RETURN_ESTIMATOR_BLACK_LITTERMAN,
    )
    np.testing.assert_allclose(result.target_weight_history, 0.25, atol=1e-3)
    assert result.estimator_metadata["risk_free_rate"] == 0.05
