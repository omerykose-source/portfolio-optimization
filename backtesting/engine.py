"""Rolling, out-of-sample, look-ahead-safe backtesting engine.

This is the first module in the project that evaluates strategies on
periods NOT used to estimate their weights. The loop structure:

    training window (observation-based, trailing N returns)
        -> estimate mu / covariance via the selected estimator
           configuration (portfolio.estimators; not used by Equal
           Weight, and mu specifically is never used by Risk Parity or
           Minimum Variance either -- see Parameter estimation below)
        -> construct PortfolioOptimizer, get TARGET weights
        -> compare target weights against the portfolio's DRIFTED
           pre-trade weights, compute turnover and transaction cost
        -> apply the resulting weights to the NEXT holding period
        -> move forward to the next rebalance date
        -> repeat

No look-ahead, by construction:
    - ``portfolio.metrics.simple_returns`` is computed ONCE, up front,
      over the whole price history. This is safe (not a shortcut that
      leaks information): R_t = P_t/P_(t-1) - 1 depends only on prices
      at or before t, so slicing the resulting returns DataFrame by date
      afterwards is mathematically identical to recomputing returns from
      a price slice — just without the repeated wasted computation.
    - At rebalance date ``d``, the training slice is the ``training_window``
      returns ending AT AND INCLUDING ``d``. The resulting TARGET weights
      are applied starting at the FIRST return STRICTLY AFTER ``d`` —
      never to ``d``'s own return (that return was already realized and
      is only used for estimation, not as an out-of-sample outcome).
      Turnover/transaction cost at ``d`` depend only on the target
      weights just computed and the ALREADY-REALIZED drifted weights
      carried in from the previous holding period — never on anything
      after ``d``.
    - The holding period for those weights runs from the day after ``d``
      through (and including) the NEXT rebalance date, so every
      out-of-sample return belongs to exactly one holding period and no
      training window ever overlaps the holding period whose weights it
      produced.

Two holding (execution) models — see ``HOLDING_MODELS``:
    - ``"constant_weight"`` (Phase 9's original model, kept as the
      function DEFAULT for exact backward compatibility): weights are
      treated as a fixed daily exposure, reset to target every day —
      conceptually frictionless continuous rebalancing. Because the
      model never tracks any drift away from target, pre-trade
      ("actual") weights are always IDENTICAL to target weights, so
      turnover and transaction cost are always exactly zero regardless
      of ``transaction_cost_bps`` — there is nothing to trade back from.
    - ``"buy_and_hold"``: weights drift naturally between rebalances as
      each asset realizes its own return (section 2's recursive
      mechanism — see ``_simulate_buy_and_hold_period``), and at each
      rebalance the engine measures the turnover needed to trade the
      drifted ("actual"/pre-trade) weights back to the newly-computed
      target weights, charging a proportional transaction cost.

Transaction-cost accounting:
    - ``transaction_cost_bps`` is a simplified PROPORTIONAL cost (not a
      specific broker's fee schedule, spread, or market-impact model):
      ``cost_rate = transaction_cost_bps / 10_000``, charged as
      ``turnover * cost_rate`` of portfolio wealth, exactly once per
      rebalance — never daily, and never for passive drift alone.
    - Turnover is the standard ONE-WAY definition:
      ``0.5 * sum(abs(target_weights - pre_trade_weights))``.
    - The cost is a MULTIPLICATIVE wealth deduction, applied to the
      first realized return of the new holding period:
      ``net_return = (1 - cost) * (1 + gross_return) - 1``. This keeps
      ``net_wealth = cumprod(1 + net_daily_returns)`` exactly consistent
      with "wealth reduced by cost at the rebalance, then grows by that
      day's return" — never an arbitrary subtraction from an annualized
      metric.
    - The very first rebalance has no prior drifted position. Per
      ``charge_initial_transaction_cost`` (default ``False``): if
      ``False``, the initial allocation is free (pre-trade weights equal
      the first target, so turnover/cost are zero there); if ``True``,
      the initial allocation is treated as a trade FROM 100% cash
      (pre-trade weights of all zeros), so turnover there is
      ``0.5 * sum(target_weights) == 0.5`` for a fully-invested portfolio.

Parameter estimation (see ``portfolio.estimators``):
    - At every rebalance, ``expected_returns``/``covariance_matrix`` are
      produced by ``portfolio.estimators.estimate_parameters`` from
      ONLY that rebalance's ``training_returns`` slice — never from the
      full return history — so EWMA/Ledoit-Wolf carry exactly the same
      no-look-ahead guarantee as the original historical-mean/sample
      estimators (see look-ahead tests).
    - ``return_estimator``/``covariance_estimator``/``ewma_span`` default
      to ``"historical_mean"``/``"sample"``/``DEFAULT_EWMA_SPAN`` — the
      exact pre-Phase-11 behavior — so any existing caller is unaffected.
    - Equal Weight never estimates mu/Sigma at all (it needs neither);
      the configured estimator is still recorded in
      ``BacktestResult.estimator_metadata`` for every strategy, purely
      as a description of the run's configuration.
    - Black-Litterman (``return_estimator="black_litterman"``) is
      supported ONLY WITH ZERO INVESTOR VIEWS here — this function has
      no ``views``/``market_weights`` parameter at all, so there is no
      way to pass views into a rolling backtest. This is deliberate: a
      manually entered view represents information known TODAY, and
      injecting it into a historical rebalance date would leak
      present-day information into the past even though the PRICE data
      itself stays leak-free. Each rebalance therefore uses the
      Equal-Weight Equilibrium Prior as its posterior (no views ->
      posterior == prior, see ``portfolio.black_litterman``), estimated
      fresh from ONLY that rebalance's training window, with the same
      no-look-ahead guarantee as every other estimator.

Max-weight note: ``max_weight`` constrains TARGET weights only (enforced
by ``PortfolioOptimizer`` at every rebalance, exactly as before). Under
``"buy_and_hold"``, naturally drifted actual weights MAY temporarily
exceed ``max_weight`` between scheduled rebalances as relative asset
performance changes — this is expected and not capped daily; at the next
rebalance, target weights again respect the constraint.

Current scope and limitations (see also README):
    - Fixed asset universe for the whole backtest — no dynamic
      membership, IPO/fund-launch entry, or delisting. ``prices`` must
      already be aligned (e.g. via ``data.preprocessing.align_to_common_dates``)
      before calling this module; it will not silently do that for you.
    - No taxes, bid/ask spread modeling, slippage, or market impact —
      ``transaction_cost_bps`` is a single simplified proportional rate.
    - Equal Weight / Minimum Variance / Maximum Sharpe / Risk Parity only
      — Target Return is deliberately excluded (see module-level STRATEGIES).
    - This is a historical simulation under stated assumptions, not a
      prediction of future performance.

Risk Parity (``STRATEGY_RISK_PARITY``): target weights come from
``PortfolioOptimizer.risk_parity()``, which NEVER reads expected returns
— only the selected covariance estimator affects its weights. The
engine still computes ``estimated.expected_returns`` via whichever
``return_estimator`` was configured (same as every other strategy's call
to ``estimate_parameters``), but Risk Parity simply never consults it;
see the look-ahead and expected-return-independence tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtesting.rebalance import REBALANCE_FREQUENCY_MONTHLY, generate_rebalance_dates
from portfolio.comparison import (
    STRATEGY_EQUAL_WEIGHT,
    STRATEGY_MAX_SHARPE,
    STRATEGY_MIN_VARIANCE,
    STRATEGY_RISK_PARITY,
)
from portfolio.black_litterman import DEFAULT_RISK_AVERSION, DEFAULT_TAU, PRIOR_WEIGHT_METHOD_EQUAL_WEIGHT
from portfolio.estimators import (
    COVARIANCE_ESTIMATOR_SAMPLE,
    COVARIANCE_ESTIMATORS,
    DEFAULT_EWMA_SPAN,
    RETURN_ESTIMATOR_BLACK_LITTERMAN,
    RETURN_ESTIMATOR_EWMA,
    RETURN_ESTIMATOR_HISTORICAL_MEAN,
    RETURN_ESTIMATORS,
    estimate_parameters,
)
from portfolio.metrics import (
    cagr,
    cumulative_returns,
    max_drawdown,
    realized_sharpe_ratio,
    simple_returns,
    sortino_ratio,
)
from portfolio.optimizer import OptimizationError, PortfolioOptimizer, equal_weight_portfolio

STRATEGIES = (STRATEGY_EQUAL_WEIGHT, STRATEGY_MIN_VARIANCE, STRATEGY_MAX_SHARPE, STRATEGY_RISK_PARITY)

HOLDING_MODEL_CONSTANT_WEIGHT = "constant_weight"
HOLDING_MODEL_BUY_AND_HOLD = "buy_and_hold"
HOLDING_MODELS = (HOLDING_MODEL_CONSTANT_WEIGHT, HOLDING_MODEL_BUY_AND_HOLD)

PERIODS_PER_YEAR = 252

# Observation-based (not calendar-based) minimum: whichever is larger of
# a flat one-trading-year floor, or twice the asset count (a covariance
# matrix estimated from fewer observations than assets is guaranteed
# rank-deficient; 2x is a loose but concrete safety margin beyond that
# bare minimum). This is a pragmatic floor, not a rigorous statistical
# rule -- see Phase 9 docs.
MIN_TRAINING_OBSERVATIONS = 252
MIN_OBSERVATIONS_PER_ASSET = 2


@dataclass(frozen=True)
class BacktestResult:
    """Result of a single rolling out-of-sample backtest run.

    Attributes:
        holding_model: Which execution model produced this result (one
            of ``HOLDING_MODELS``) — included so a result is
            self-describing.
        gross_daily_returns: Realized out-of-sample portfolio returns
            BEFORE transaction costs, one value per holding-period
            observation, sorted chronologically.
        net_daily_returns: The same, AFTER transaction costs. Identical
            to ``gross_daily_returns`` whenever ``transaction_cost_bps``
            was 0, or under ``holding_model="constant_weight"``
            regardless of ``transaction_cost_bps`` (that model never
            incurs a cost — see module docstring).
        gross_cumulative_returns / net_cumulative_returns:
            ``portfolio.metrics.cumulative_returns`` of the respective
            series above.
        target_weight_history: DataFrame indexed by rebalance date — the
            weights CHOSEN at each rebalance (by the optimizer, or 1/n
            for Equal Weight). Always respects ``max_weight``.
        actual_weight_history: DataFrame indexed by rebalance date — the
            portfolio's DRIFTED weights immediately BEFORE that
            rebalance's trade (what the trade moves FROM). Under
            ``"constant_weight"`` this always equals
            ``target_weight_history`` (no drift is ever tracked in that
            model). Under ``"buy_and_hold"`` it reflects actual asset
            performance since the previous rebalance, and MAY exceed
            ``max_weight`` for an asset that outperformed (expected; see
            module docstring) — except at the very first rebalance,
            which follows ``charge_initial_transaction_cost``.
        turnover_history: ``pd.Series`` indexed by rebalance date —
            one-way turnover at each rebalance:
            ``0.5 * sum(abs(target - actual))``.
        transaction_cost_history: ``pd.Series`` indexed by rebalance
            date — the wealth fraction charged at each rebalance:
            ``turnover * (transaction_cost_bps / 10_000)``.
        rebalance_dates: The dates weights were (re)computed, as a
            ``DatetimeIndex`` (same as every ``*_history``'s index).
        gross_metrics / net_metrics: Summary dicts (see
            ``_compute_backtest_metrics``) computed from
            ``gross_daily_returns`` / ``net_daily_returns`` respectively.
            Keys: "annualized_arithmetic_return", "cagr",
            "annualized_volatility", "sharpe_ratio", "sortino_ratio",
            "max_drawdown". "sharpe_ratio"/"sortino_ratio" are ``None``
            (not an error) when realized volatility/downside-deviation
            is at or near zero.
        turnover_summary: Dict with "average_turnover_per_rebalance",
            "total_turnover", "total_transaction_cost" — plain SUMS of
            the per-rebalance values (e.g. total_turnover=4.2 means
            cumulative one-way turnover of 420% of portfolio value
            across all rebalances). These are summary statistics, NOT a
            compounded wealth impact — compare
            ``gross_cumulative_returns`` vs ``net_cumulative_returns``
            for the actual (multiplicative) wealth effect of costs.
        estimator_metadata: Dict describing the estimator configuration
            this run was CONFIGURED with — same shape as
            ``portfolio.estimators.EstimatedParameters.metadata`` (keys
            "return_method", "covariance_method", "periods_per_year", and
            "ewma_span" when applicable) — e.g. enough to tell later that
            a result used EWMA + Ledoit-Wolf rather than Historical Mean
            + Sample Covariance. Recorded identically for every strategy
            (including Equal Weight, which never actually estimates
            mu/Sigma) — it describes the run's configuration, not
            necessarily what that specific strategy consumed.
    """

    holding_model: str
    gross_daily_returns: pd.Series
    net_daily_returns: pd.Series
    gross_cumulative_returns: pd.Series
    net_cumulative_returns: pd.Series
    target_weight_history: pd.DataFrame
    actual_weight_history: pd.DataFrame
    turnover_history: pd.Series
    transaction_cost_history: pd.Series
    rebalance_dates: pd.DatetimeIndex
    gross_metrics: dict[str, float | None]
    net_metrics: dict[str, float | None]
    turnover_summary: dict[str, float]
    estimator_metadata: dict[str, object]


def run_rolling_backtest(
    prices: pd.DataFrame,
    strategy: str,
    training_window: int,
    rebalance_frequency: str = REBALANCE_FREQUENCY_MONTHLY,
    risk_free_rate: float = 0.0,
    max_weight: float = 1.0,
    holding_model: str = HOLDING_MODEL_CONSTANT_WEIGHT,
    transaction_cost_bps: float = 0.0,
    charge_initial_transaction_cost: bool = False,
    return_estimator: str = RETURN_ESTIMATOR_HISTORICAL_MEAN,
    covariance_estimator: str = COVARIANCE_ESTIMATOR_SAMPLE,
    ewma_span: float = DEFAULT_EWMA_SPAN,
    risk_aversion: float = DEFAULT_RISK_AVERSION,
    tau: float = DEFAULT_TAU,
) -> BacktestResult:
    """Run a rolling, out-of-sample backtest for a single strategy.

    Public contract is a canonical PRICE DataFrame (not returns) — the
    same object every other data source in this project already produces
    (Yahoo/CSV/TEFAS), so this slots into the existing pipeline without
    the caller pre-computing returns, and ``simple_returns`` is called
    exactly once internally (see module docstring for why that's safe).

    ``holding_model`` DEFAULTS to ``"constant_weight"`` — Phase 9's
    original behavior — so any existing caller that doesn't pass this
    argument gets numerically identical results to before Phase 10
    (verified by ``test_constant_weight_model_reproduces_phase9_fixture``).
    Pass ``holding_model="buy_and_hold"`` for the more realistic model
    with weight drift, turnover, and transaction costs — see module
    docstring for both models' exact mechanics.

    Args:
        prices: Canonical price DataFrame — ``DatetimeIndex``, one column
            per asset, already aligned to a common set of dates (e.g. via
            ``data.preprocessing.align_to_common_dates``). This function
            does not align or fill gaps for you.
        strategy: One of ``STRATEGIES`` (``portfolio.comparison``'s
            ``STRATEGY_EQUAL_WEIGHT`` / ``STRATEGY_MIN_VARIANCE`` /
            ``STRATEGY_MAX_SHARPE`` string constants). Target Return is
            deliberately not supported in the rolling backtest.
        training_window: Number of trailing return OBSERVATIONS (not
            calendar time) used to estimate mu/Sigma at each rebalance.
            Must be at least ``max(MIN_TRAINING_OBSERVATIONS,
            MIN_OBSERVATIONS_PER_ASSET * n_assets)``.
        rebalance_frequency: One of
            ``backtesting.rebalance.REBALANCE_FREQUENCIES``.
        risk_free_rate: Annual decimal risk-free rate, used only for the
            reported Sharpe ratio (and, for Maximum Sharpe, also as part
            of that strategy's optimization objective at each rebalance —
            same convention as ``PortfolioOptimizer``). With
            Black-Litterman it is also added to the equilibrium prior.
        max_weight: Maximum per-asset TARGET weight, forwarded unchanged
            to every rebalance's ``PortfolioOptimizer`` (see module
            docstring re: drifted actual weights under buy-and-hold).
        holding_model: One of ``HOLDING_MODELS``.
        transaction_cost_bps: Proportional transaction cost in basis
            points of turnover (e.g. ``10`` = 0.10% = 0.001 per unit of
            turnover). Must be >= 0. Has no effect under
            ``holding_model="constant_weight"`` (see module docstring).
        charge_initial_transaction_cost: Whether the very first
            allocation is costed as a trade from 100% cash (``True``) or
            free (``False``, default — see module docstring).
        return_estimator: One of ``portfolio.estimators.RETURN_ESTIMATORS``.
            Defaults to ``"historical_mean"`` — the pre-Phase-11
            behavior. Unused for Equal Weight.
        covariance_estimator: One of
            ``portfolio.estimators.COVARIANCE_ESTIMATORS``. Defaults to
            ``"sample"`` — the pre-Phase-11 behavior. Unused for Equal
            Weight.
        ewma_span: EWMA span, only used when
            ``return_estimator == "ewma"`` (see
            ``portfolio.estimators.ewma_returns``).
        risk_aversion: Black-Litterman risk-aversion (delta), only used
            when ``return_estimator == "black_litterman"``. See module
            docstring: views are never supported here, only the
            Equal-Weight Equilibrium Prior (no views -> posterior ==
            prior).
        tau: Black-Litterman tau, only used when
            ``return_estimator == "black_litterman"``.

    Returns:
        A ``BacktestResult``.

    Raises:
        ValueError: If ``strategy``/``rebalance_frequency``/``holding_model``/
            ``return_estimator``/``covariance_estimator`` is invalid,
            ``transaction_cost_bps`` is negative or not finite,
            ``prices`` is empty, ``training_window`` is below the
            required minimum, there isn't enough total history for even
            one training window plus one out-of-sample observation, the
            resulting returns contain NaN/infinite values (unaligned
            input), or no rebalance date has both sufficient training
            history and at least one subsequent out-of-sample return.
        OptimizationError: If the optimizer fails at a specific rebalance
            date — the error message names that date explicitly; no
            rebalance is ever silently skipped.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}; expected one of {STRATEGIES}.")
    if holding_model not in HOLDING_MODELS:
        raise ValueError(f"Unknown holding_model {holding_model!r}; expected one of {HOLDING_MODELS}.")
    if return_estimator not in RETURN_ESTIMATORS:
        raise ValueError(f"Unknown return_estimator {return_estimator!r}; expected one of {RETURN_ESTIMATORS}.")
    if covariance_estimator not in COVARIANCE_ESTIMATORS:
        raise ValueError(
            f"Unknown covariance_estimator {covariance_estimator!r}; expected one of {COVARIANCE_ESTIMATORS}."
        )
    if not np.isfinite(transaction_cost_bps) or transaction_cost_bps < 0:
        raise ValueError(f"transaction_cost_bps must be finite and >= 0, got {transaction_cost_bps}.")
    if prices.empty:
        raise ValueError("prices is empty.")

    n_assets = prices.shape[1]
    min_required = max(MIN_TRAINING_OBSERVATIONS, MIN_OBSERVATIONS_PER_ASSET * n_assets)
    if training_window < min_required:
        raise ValueError(
            f"training_window ({training_window}) is below the minimum of {min_required} "
            f"observations required for a meaningful covariance estimate with {n_assets} "
            f"asset(s) (max({MIN_TRAINING_OBSERVATIONS}, {MIN_OBSERVATIONS_PER_ASSET} x "
            f"{n_assets}))."
        )

    returns = simple_returns(prices)
    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError(
            "returns contain NaN or infinite values after simple_returns(); align/clean "
            "prices (e.g. data.preprocessing.align_to_common_dates) before backtesting."
        )
    if len(returns) <= training_window:
        raise ValueError(
            f"Not enough total history: {len(returns)} return observation(s) available, "
            f"but training_window={training_window} leaves no observation to evaluate "
            "out-of-sample."
        )

    candidate_dates = generate_rebalance_dates(returns.index, frequency=rebalance_frequency)
    last_return_date = returns.index[-1]
    usable_dates = [
        d
        for d in candidate_dates
        if returns.index.get_loc(d) + 1 >= training_window and d != last_return_date
    ]
    if not usable_dates:
        raise ValueError(
            "No usable rebalance date: no date has both a full training_window of prior "
            "history and at least one subsequent out-of-sample observation."
        )

    cost_rate = transaction_cost_bps / 10_000.0

    target_rows: dict[pd.Timestamp, pd.Series] = {}
    actual_rows: dict[pd.Timestamp, pd.Series] = {}
    turnover_rows: dict[pd.Timestamp, float] = {}
    cost_rows: dict[pd.Timestamp, float] = {}
    gross_segments: list[pd.Series] = []
    net_segments: list[pd.Series] = []

    carried_weights: pd.Series | None = None  # drifted weights entering this rebalance

    for i, rebalance_date in enumerate(usable_dates):
        loc = returns.index.get_loc(rebalance_date)
        training_returns = returns.iloc[loc - training_window + 1 : loc + 1]

        target_weights = _compute_weights(
            strategy,
            training_returns,
            prices.columns,
            risk_free_rate,
            max_weight,
            rebalance_date,
            return_estimator,
            covariance_estimator,
            ewma_span,
            risk_aversion,
            tau,
        )
        target_rows[rebalance_date] = target_weights

        if holding_model == HOLDING_MODEL_CONSTANT_WEIGHT:
            # This model never tracks drift away from target -- there is
            # nothing to trade back from, by definition.
            actual_weights = target_weights.copy()
        elif i == 0:
            actual_weights = (
                pd.Series(0.0, index=target_weights.index)
                if charge_initial_transaction_cost
                else target_weights.copy()
            )
        else:
            actual_weights = carried_weights
        actual_rows[rebalance_date] = actual_weights

        turnover = 0.5 * float((target_weights - actual_weights).abs().sum())
        cost = turnover * cost_rate
        turnover_rows[rebalance_date] = turnover
        cost_rows[rebalance_date] = cost

        holding_start_loc = loc + 1
        holding_end_loc = (
            returns.index.get_loc(usable_dates[i + 1]) if i + 1 < len(usable_dates) else len(returns) - 1
        )
        holding_slice = returns.iloc[holding_start_loc : holding_end_loc + 1]
        if holding_slice.empty:
            continue

        if holding_model == HOLDING_MODEL_CONSTANT_WEIGHT:
            period_gross = pd.Series(
                holding_slice.to_numpy() @ target_weights.reindex(holding_slice.columns).to_numpy(),
                index=holding_slice.index,
            )
        else:
            period_gross, carried_weights = _simulate_buy_and_hold_period(target_weights, holding_slice)

        gross_segments.append(period_gross)

        period_net = period_gross.copy()
        if cost > 0:
            period_net.iloc[0] = (1.0 - cost) * (1.0 + period_net.iloc[0]) - 1.0
        net_segments.append(period_net)

    gross_daily_returns = pd.concat(gross_segments).sort_index()
    gross_daily_returns.name = "gross_portfolio_return"
    net_daily_returns = pd.concat(net_segments).sort_index()
    net_daily_returns.name = "net_portfolio_return"

    target_weight_history = pd.DataFrame(target_rows).T
    target_weight_history.index.name = "Date"
    actual_weight_history = pd.DataFrame(actual_rows).T
    actual_weight_history.index.name = "Date"

    rebalance_index = pd.DatetimeIndex(usable_dates, name="Date")
    turnover_history = pd.Series(turnover_rows, name="turnover").reindex(rebalance_index)
    transaction_cost_history = pd.Series(cost_rows, name="transaction_cost").reindex(rebalance_index)

    estimator_metadata: dict[str, object] = {
        "return_method": return_estimator,
        "covariance_method": covariance_estimator,
        "periods_per_year": PERIODS_PER_YEAR,
    }
    if return_estimator == RETURN_ESTIMATOR_EWMA:
        estimator_metadata["ewma_span"] = ewma_span
    elif return_estimator == RETURN_ESTIMATOR_BLACK_LITTERMAN:
        estimator_metadata["risk_aversion"] = risk_aversion
        estimator_metadata["tau"] = tau
        estimator_metadata["risk_free_rate"] = risk_free_rate
        # Always the no-view Equal-Weight Equilibrium Prior at this layer
        # -- see module docstring; there is no views/market_weights
        # parameter here at all.
        estimator_metadata["prior_method"] = PRIOR_WEIGHT_METHOD_EQUAL_WEIGHT
        estimator_metadata["n_views"] = 0

    return BacktestResult(
        holding_model=holding_model,
        gross_daily_returns=gross_daily_returns,
        net_daily_returns=net_daily_returns,
        gross_cumulative_returns=cumulative_returns(gross_daily_returns),
        net_cumulative_returns=cumulative_returns(net_daily_returns),
        target_weight_history=target_weight_history,
        actual_weight_history=actual_weight_history,
        turnover_history=turnover_history,
        transaction_cost_history=transaction_cost_history,
        rebalance_dates=rebalance_index,
        gross_metrics=_compute_backtest_metrics(gross_daily_returns, risk_free_rate),
        net_metrics=_compute_backtest_metrics(net_daily_returns, risk_free_rate),
        turnover_summary={
            "average_turnover_per_rebalance": float(turnover_history.mean()),
            "total_turnover": float(turnover_history.sum()),
            "total_transaction_cost": float(transaction_cost_history.sum()),
        },
        estimator_metadata=estimator_metadata,
    )


def _simulate_buy_and_hold_period(
    target_weights: pd.Series, holding_returns: pd.DataFrame
) -> tuple[pd.Series, pd.Series]:
    """Simulate buy-and-hold weight drift through one holding period.

    Starting from ``target_weights`` (just traded to), applies each
    day's asset returns so weights drift naturally — section 2's
    recursive mechanism, with NO reset to target between days:

        R_p,t = sum_i weight_i,t-1 * r_i,t
        weight_i,t = weight_i,t-1 * (1 + r_i,t) / (1 + R_p,t)

    Args:
        target_weights: Weights at the start of the period (just traded to).
        holding_returns: Asset returns for each day in the holding period,
            in chronological order.

    Returns:
        ``(period_gross_returns, end_of_period_weights)`` — the realized
        portfolio return for each day, and the drifted weights
        immediately after the LAST day (the pre-trade weights for the
        NEXT rebalance).
    """
    weights = target_weights.reindex(holding_returns.columns).to_numpy()
    asset_returns = holding_returns.to_numpy()
    period_returns = np.empty(len(holding_returns))

    for t in range(len(holding_returns)):
        r_t = asset_returns[t]
        portfolio_return_t = float(np.dot(weights, r_t))
        period_returns[t] = portfolio_return_t
        # Division by (1 + portfolio_return_t) is undefined only for a
        # pathological -100%-in-one-day total wipeout, not a case this
        # phase guards against further -- see module docstring scope.
        weights = weights * (1.0 + r_t) / (1.0 + portfolio_return_t)

    return (
        pd.Series(period_returns, index=holding_returns.index),
        pd.Series(weights, index=holding_returns.columns),
    )


def _compute_weights(
    strategy: str,
    training_returns: pd.DataFrame,
    asset_columns: pd.Index,
    risk_free_rate: float,
    max_weight: float,
    rebalance_date: pd.Timestamp,
    return_estimator: str,
    covariance_estimator: str,
    ewma_span: float,
    risk_aversion: float,
    tau: float,
) -> pd.Series:
    """Compute TARGET weights for one rebalance date, dispatching on strategy.

    Equal Weight deliberately skips estimating mu/Sigma entirely (it
    needs neither) rather than constructing a PortfolioOptimizer just to
    call its .equal_weight() -- there's nothing to validate that
    PortfolioOptimizer's shared construction path would add here, and it
    would needlessly run EWMA/Ledoit-Wolf/Black-Litterman for a strategy
    that can't use the result.

    ``estimate_parameters`` is called on ONLY ``training_returns`` (the
    slice ending at this rebalance date) -- never on the full return
    history -- so EWMA/Ledoit-Wolf/Black-Litterman inherit the same
    no-look-ahead guarantee as the original historical-mean/sample
    estimators. ``market_weights``/``views`` are never passed here (no
    parameter even exists for them at this layer) -- Black-Litterman
    rolling backtesting is therefore always the no-view Equal-Weight
    Equilibrium Prior, by construction (see module docstring).
    """
    if strategy == STRATEGY_EQUAL_WEIGHT:
        return pd.Series(equal_weight_portfolio(len(asset_columns)), index=asset_columns)

    estimated = estimate_parameters(
        training_returns,
        return_method=return_estimator,
        covariance_method=covariance_estimator,
        periods_per_year=PERIODS_PER_YEAR,
        ewma_span=ewma_span,
        risk_aversion=risk_aversion,
        tau=tau,
        risk_free_rate=risk_free_rate,
    )
    try:
        optimizer = PortfolioOptimizer(
            expected_returns=estimated.expected_returns,
            covariance_matrix=estimated.covariance_matrix,
            max_weight=max_weight,
        )
        if strategy == STRATEGY_MIN_VARIANCE:
            result = optimizer.min_variance(risk_free_rate=risk_free_rate)
        elif strategy == STRATEGY_RISK_PARITY:
            result = optimizer.risk_parity()
        else:
            result = optimizer.max_sharpe(risk_free_rate=risk_free_rate)
    except (ValueError, OptimizationError) as exc:
        raise OptimizationError(
            f"Could not compute {strategy!r} weights at rebalance date "
            f"{rebalance_date.date()}: {exc}"
        ) from exc
    return result.weights


def _compute_backtest_metrics(
    daily_returns: pd.Series, risk_free_rate: float
) -> dict[str, float | None]:
    """Summarize a realized backtest return series (gross OR net — caller's choice).

    "annualized_arithmetic_return" uses the same simple/arithmetic
    scaling convention as ``portfolio.metrics.annualized_return`` (mean *
    periods_per_year) — a description of the realized sample's average
    return, not a forecast. "cagr" is the GEOMETRIC annualized growth
    rate of the same realized path (see ``portfolio.metrics.cagr``); the
    two are never conflated. "sharpe_ratio"/"sortino_ratio" are ``None``
    (not an error) when realized volatility/downside-deviation is at or
    near zero — undefined, not computed as a misleadingly large number.
    """
    try:
        sharpe = realized_sharpe_ratio(daily_returns, risk_free_rate=risk_free_rate, periods_per_year=PERIODS_PER_YEAR)
    except ValueError:
        sharpe = None
    try:
        sortino = sortino_ratio(daily_returns, periods_per_year=PERIODS_PER_YEAR)
    except ValueError:
        sortino = None

    return {
        "annualized_arithmetic_return": float(daily_returns.mean() * PERIODS_PER_YEAR),
        "cagr": cagr(daily_returns, periods_per_year=PERIODS_PER_YEAR),
        "annualized_volatility": float(daily_returns.std(ddof=1) * np.sqrt(PERIODS_PER_YEAR)),
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_drawdown(daily_returns),
    }


def run_multi_strategy_backtest(
    prices: pd.DataFrame,
    training_window: int,
    rebalance_frequency: str = REBALANCE_FREQUENCY_MONTHLY,
    risk_free_rate: float = 0.0,
    max_weight: float = 1.0,
    holding_model: str = HOLDING_MODEL_CONSTANT_WEIGHT,
    transaction_cost_bps: float = 0.0,
    charge_initial_transaction_cost: bool = False,
    return_estimator: str = RETURN_ESTIMATOR_HISTORICAL_MEAN,
    covariance_estimator: str = COVARIANCE_ESTIMATOR_SAMPLE,
    ewma_span: float = DEFAULT_EWMA_SPAN,
    risk_aversion: float = DEFAULT_RISK_AVERSION,
    tau: float = DEFAULT_TAU,
) -> tuple[dict[str, BacktestResult], pd.DataFrame]:
    """Run Equal Weight / Minimum Variance / Maximum Sharpe on the SAME timeline.

    This is a true OUT-OF-SAMPLE historical backtest comparison — unlike
    ``portfolio.comparison.compare_strategies``'s Phase 8 IN-SAMPLE
    comparison (which evaluates every strategy on the exact data used to
    optimize it), every number here comes from applying weights to
    returns that were never used to compute them. The two share no code
    path and must never be confused in UI or reporting.

    Every strategy is run via a separate call to ``run_rolling_backtest``
    with IDENTICAL arguments — since rebalance-date generation and
    training-window slicing depend only on those (never on the
    strategy), this guarantees all three strategies share exactly the
    same timeline, asset universe, and rebalance dates (their DRIFTED
    weights and turnover will still differ, since those depend on each
    strategy's own target weights).

    Args:
        prices, training_window, rebalance_frequency, risk_free_rate,
        max_weight, holding_model, transaction_cost_bps,
        charge_initial_transaction_cost, return_estimator,
        covariance_estimator, ewma_span, risk_aversion, tau: Forwarded
            identically to every strategy — see ``run_rolling_backtest``.

    Returns:
        ``(results, summary)``:
            - ``results``: dict mapping strategy name -> ``BacktestResult``.
            - ``summary``: DataFrame indexed by strategy name (in
              ``STRATEGIES`` order), columns are the ``net_metrics`` keys
              prefixed with ``"net_"`` plus ``"average_turnover_per_rebalance"``,
              ``"total_turnover"``, and ``"total_transaction_cost"`` from
              ``turnover_summary``. Gross figures remain inspectable via
              ``results[strategy].gross_metrics``.

    Raises:
        ValueError, OptimizationError: See ``run_rolling_backtest``.
    """
    results = {
        strategy: run_rolling_backtest(
            prices,
            strategy=strategy,
            training_window=training_window,
            rebalance_frequency=rebalance_frequency,
            risk_free_rate=risk_free_rate,
            max_weight=max_weight,
            holding_model=holding_model,
            transaction_cost_bps=transaction_cost_bps,
            charge_initial_transaction_cost=charge_initial_transaction_cost,
            return_estimator=return_estimator,
            covariance_estimator=covariance_estimator,
            ewma_span=ewma_span,
            risk_aversion=risk_aversion,
            tau=tau,
        )
        for strategy in STRATEGIES
    }

    summary_rows = {}
    for name, result in results.items():
        row = {f"net_{key}": value for key, value in result.net_metrics.items()}
        row.update(result.turnover_summary)
        summary_rows[name] = row
    summary = pd.DataFrame(summary_rows).T
    summary = summary.loc[list(STRATEGIES)]
    summary.index.name = "Strategy"
    return results, summary
