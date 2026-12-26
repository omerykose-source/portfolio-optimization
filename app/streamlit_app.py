"""Streamlit entrypoint for the portfolio optimization app.

Run with: streamlit run app/streamlit_app.py

This module is intentionally thin: it orchestrates the existing
``data``/``portfolio`` packages and never duplicates financial
calculations. The pipeline is:

    data source (Yahoo Finance / CSV Upload / TEFAS CSV)
        -> canonical prices DataFrame      <-- ONLY place that branches on source
        -> data.preprocessing (align_to_common_dates)
        -> portfolio.metrics (simple_returns)
        -> portfolio.estimators (estimate_parameters -> mu, Sigma)
        -> portfolio.optimizer (PortfolioOptimizer)
        -> portfolio.efficient_frontier
        -> render results

``load_prices_for_source`` is the single dispatch point for the three
data sources; every function downstream of its return value (and every
other module in this project) is completely source-agnostic — it sees
the same canonical ``pd.DataFrame`` contract (``DatetimeIndex`` named
"Date", one numeric column per asset/instrument) whether the data came
from yfinance, a generic canonical CSV, or a TEFAS-style fund-history
CSV. No source-specific branching happens anywhere past that point.

All pure, non-Streamlit helper functions (ticker parsing, percent/decimal
conversion, strategy mapping, source dispatch, display-only transforms,
validation) live at module level with no Streamlit dependency, so
they're directly testable — see tests/test_streamlit_app.py. All
Streamlit widget/layout calls live inside ``main()`` (or functions called
from it), which is only invoked under ``if __name__ == "__main__"``, so
importing this module for tests never renders anything.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

# ``streamlit run app/streamlit_app.py`` puts app/ on sys.path, not the project
# root, so the sibling packages below would not be importable without this.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import pandas as pd
import streamlit as st

from backtesting.engine import (
    HOLDING_MODEL_BUY_AND_HOLD,
    HOLDING_MODEL_CONSTANT_WEIGHT,
    MIN_TRAINING_OBSERVATIONS,
    BacktestResult,
    run_multi_strategy_backtest,
)
from backtesting.rebalance import REBALANCE_FREQUENCY_MONTHLY, REBALANCE_FREQUENCY_QUARTERLY
from data.loader import CSVSource, load_prices_from_csv, load_prices_from_yfinance
from data.preprocessing import align_to_common_dates
from data.tefas import is_tefas_export, load_and_merge_tefas_csvs, load_tefas_csv
from portfolio.black_litterman import (
    DEFAULT_RISK_AVERSION,
    DEFAULT_TAU,
    PRIOR_WEIGHT_METHOD_EQUAL_WEIGHT,
    AbsoluteView,
    BlackLittermanResult,
    black_litterman_posterior_returns,
)
from portfolio.comparison import compare_strategies
from portfolio.efficient_frontier import generate_efficient_frontier
from portfolio.estimators import (
    COVARIANCE_ESTIMATOR_LEDOIT_WOLF,
    COVARIANCE_ESTIMATOR_SAMPLE,
    DEFAULT_EWMA_SPAN,
    RETURN_ESTIMATOR_BLACK_LITTERMAN,
    RETURN_ESTIMATOR_EWMA,
    RETURN_ESTIMATOR_HISTORICAL_MEAN,
    EstimatedParameters,
    estimate_parameters,
)
from portfolio.metrics import historical_portfolio_returns, simple_returns
from portfolio.optimizer import OptimizationError, OptimizationResult, PortfolioOptimizer, RiskParityResult
from portfolio.risk import (
    DEFAULT_HORIZON_DAYS,
    DEFAULT_N_SIMULATIONS,
    MIN_SIMULATIONS,
    MonteCarloResult,
    gaussian_cvar,
    gaussian_var,
    historical_cvar,
    historical_var,
    simulate_portfolio_paths,
)
from visualization.plots import (
    plot_backtest_performance,
    plot_efficient_frontier,
    plot_sample_wealth_paths,
    plot_strategy_comparison,
    plot_terminal_value_distribution,
)

APP_TITLE = "Modern Portfolio Optimizer"
APP_SUBTITLE = "Modern Portfolio Theory based portfolio optimization using historical market data."

DEFAULT_TICKERS = "AAPL, MSFT, GOOGL, NVDA"
MIN_ASSETS = 2
PERIODS_PER_YEAR = 252
DEFAULT_MAX_WEIGHT_PCT = 100.0

# 30-50 points is enough to render a smooth curve without noticeably
# slowing down the post-click pipeline (each point is one SLSQP solve).
FRONTIER_POINTS = 40

# Pragmatic MVP floor, not a rigorous statistical test: ~3 trading months.
# Short enough not to reject a normal use of this app, long enough that
# the covariance matrix isn't estimated from a handful of noisy points
# and that one short volatility cluster doesn't dominate the whole sample.
MIN_RETURN_OBSERVATIONS = 60

STRATEGY_MAX_SHARPE = "Maximum Sharpe"
STRATEGY_MIN_VARIANCE = "Minimum Variance"
STRATEGY_RISK_PARITY = "Risk Parity"
STRATEGY_TARGET_RETURN = "Target Return"
STRATEGIES = (STRATEGY_MAX_SHARPE, STRATEGY_MIN_VARIANCE, STRATEGY_RISK_PARITY, STRATEGY_TARGET_RETURN)

DATA_SOURCE_YAHOO = "Yahoo Finance"
DATA_SOURCE_CSV = "CSV Upload"
DATA_SOURCE_TEFAS = "TEFAS CSV"
DATA_SOURCES = (DATA_SOURCE_YAHOO, DATA_SOURCE_CSV, DATA_SOURCE_TEFAS)

# Phase 9: rolling OUT-OF-SAMPLE backtest — distinct from the Phase 8
# in-sample Strategy Comparison above. UI shows Title Case labels;
# backtesting.rebalance uses lowercase string constants.
BACKTEST_FREQUENCY_MONTHLY = "Monthly"
BACKTEST_FREQUENCY_QUARTERLY = "Quarterly"
BACKTEST_FREQUENCY_LABELS = (BACKTEST_FREQUENCY_MONTHLY, BACKTEST_FREQUENCY_QUARTERLY)
DEFAULT_BACKTEST_TRAINING_WINDOW = 756  # ~3 trading years

# Phase 10: execution model. UI shows descriptive labels; backtesting.engine
# uses the short HOLDING_MODEL_* string constants.
HOLDING_MODEL_LABEL_BUY_AND_HOLD = "Buy and Hold Between Rebalances"
HOLDING_MODEL_LABEL_CONSTANT_WEIGHT = "Constant Weight Exposure"
HOLDING_MODEL_LABELS = (HOLDING_MODEL_LABEL_BUY_AND_HOLD, HOLDING_MODEL_LABEL_CONSTANT_WEIGHT)
DEFAULT_TRANSACTION_COST_BPS = 0.0

# Phase 11: parameter estimation. UI shows descriptive labels; portfolio.estimators
# uses the short RETURN_ESTIMATOR_*/COVARIANCE_ESTIMATOR_* string constants.
# Defaults (Historical Mean + Sample Covariance) reproduce pre-Phase-11 behavior.
RETURN_ESTIMATOR_LABEL_HISTORICAL_MEAN = "Historical Mean"
RETURN_ESTIMATOR_LABEL_EWMA = "Exponentially Weighted Mean"
RETURN_ESTIMATOR_LABEL_BLACK_LITTERMAN = "Black-Litterman"
RETURN_ESTIMATOR_LABELS = (
    RETURN_ESTIMATOR_LABEL_HISTORICAL_MEAN,
    RETURN_ESTIMATOR_LABEL_EWMA,
    RETURN_ESTIMATOR_LABEL_BLACK_LITTERMAN,
)

COVARIANCE_ESTIMATOR_LABEL_SAMPLE = "Sample Covariance"
COVARIANCE_ESTIMATOR_LABEL_LEDOIT_WOLF = "Ledoit-Wolf Shrinkage"
COVARIANCE_ESTIMATOR_LABELS = (COVARIANCE_ESTIMATOR_LABEL_SAMPLE, COVARIANCE_ESTIMATOR_LABEL_LEDOIT_WOLF)

# Phase 13: Black-Litterman. Prior Weight Method is currently
# Equal-Weight ONLY (no reliable market-cap data source for arbitrary
# Yahoo/CSV/TEFAS assets) -- displayed as informational text, not a
# selectbox implying more choices exist. Relative-view support is
# backend-only in this phase (see portfolio.black_litterman); the UI
# exposes a small fixed number of optional ABSOLUTE view slots so it
# works uniformly across all three data sources without needing to know
# the asset universe in advance.
MAX_UI_ABSOLUTE_VIEWS = 3

# Phase 12: risk analytics (Historical/Parametric VaR & CVaR, Monte Carlo).
# Confidence level reuses percent_to_decimal (e.g. 95.0 -> 0.95) rather than
# a separate label->decimal mapping.
CONFIDENCE_LEVEL_PCT_OPTIONS = (90.0, 95.0, 99.0)
DEFAULT_CONFIDENCE_LEVEL_PCT = 95.0

MC_HORIZON_LABEL_1M = "1 Month (~21 Trading Days)"
MC_HORIZON_LABEL_3M = "3 Months (~63 Trading Days)"
MC_HORIZON_LABEL_6M = "6 Months (~126 Trading Days)"
MC_HORIZON_LABEL_1Y = "1 Year (~252 Trading Days)"
MC_HORIZON_LABELS = (MC_HORIZON_LABEL_1M, MC_HORIZON_LABEL_3M, MC_HORIZON_LABEL_6M, MC_HORIZON_LABEL_1Y)
DEFAULT_MC_HORIZON_LABEL = MC_HORIZON_LABEL_1Y

DEFAULT_MC_INITIAL_VALUE = 100_000.0
DEFAULT_MC_N_SIMULATIONS = DEFAULT_N_SIMULATIONS


# ---------------------------------------------------------------------------
# Pure helpers (no Streamlit dependency — see tests/test_streamlit_app.py)
# ---------------------------------------------------------------------------


def parse_tickers(raw_input: str) -> list[str]:
    """Parse a comma-separated ticker string into a cleaned list.

    Strips whitespace, uppercases, and drops empty entries. Does NOT
    deduplicate: a duplicate ticker is a data-layer validation error
    (``data.loader.load_prices_from_yfinance`` already rejects it
    explicitly), so it is surfaced as a clear UI error there rather than
    being silently hidden here.

    Args:
        raw_input: Comma-separated ticker string, e.g. "aapl, msft, ".

    Returns:
        Cleaned ticker list, e.g. ["AAPL", "MSFT"].
    """
    return [ticker.strip().upper() for ticker in raw_input.split(",") if ticker.strip()]


def validate_minimum_assets(assets: list, minimum: int = MIN_ASSETS) -> None:
    """Require at least ``minimum`` assets/instruments for the interactive MVP workflow.

    The optimizer itself supports a single asset (see
    ``portfolio.optimizer``), but an interactive portfolio tool is only
    meaningful with at least two to actually allocate between. Applies
    uniformly regardless of data source: called with the parsed ticker
    list for Yahoo Finance (before any network call), and with the
    loaded price columns for CSV/TEFAS sources (where the count isn't
    known until after parsing).

    Raises:
        ValueError: If fewer than ``minimum`` assets are given.
    """
    if len(assets) < minimum:
        raise ValueError(f"Enter at least {minimum} assets to build a portfolio.")


def validate_date_range(start_date: date, end_date: date) -> None:
    """Require ``start_date`` to be strictly before ``end_date``.

    Raises:
        ValueError: If ``start_date >= end_date``.
    """
    if start_date >= end_date:
        raise ValueError("Start date must be earlier than end date.")


def validate_max_weight_feasible(n_assets: int, max_weight: float) -> None:
    """Fail fast if max_weight can't fully invest n_assets.

    Mirrors ``portfolio.constraints.long_only_bounds``'s own feasibility
    check (``n_assets * max_weight >= 1``) so the UI can reject an
    obviously broken configuration immediately, rather than only at
    optimizer construction. This is a fast-fail UX convenience only:
    ``PortfolioOptimizer`` still validates the same condition
    independently at construction, and that remains the authority — this
    check never replaces it.

    Args:
        n_assets: Number of assets/instruments.
        max_weight: Maximum per-asset weight, as a decimal (e.g. 0.30).

    Raises:
        ValueError: If ``max_weight < 1 / n_assets``.
    """
    if max_weight < 1.0 / n_assets:
        raise ValueError(
            f"Maximum weight {decimal_to_percent(max_weight):.0f}% is too low for "
            f"{n_assets} assets: a fully invested portfolio needs at least "
            f"{decimal_to_percent(1.0 / n_assets):.1f}% available per asset "
            f"({n_assets} x {decimal_to_percent(max_weight):.0f}% < 100%)."
        )


def validate_sufficient_observations(
    n_observations: int, minimum: int = MIN_RETURN_OBSERVATIONS, data_source: str | None = None
) -> None:
    """Reject obviously insufficient historical data before optimizing.

    Args:
        n_observations: Number of periodic return observations available.
        minimum: Minimum required observations (see ``MIN_RETURN_OBSERVATIONS``).
        data_source: If ``DATA_SOURCE_TEFAS``, the message explains how to
            get more history (TEFAS exports cover only ~1 month each). The
            threshold itself is the same for every source.

    Raises:
        ValueError: If ``n_observations < minimum``.
    """
    if n_observations < minimum:
        if data_source == DATA_SOURCE_TEFAS:
            raise ValueError(
                f"Only {n_observations} usable return observations are available. "
                f"At least {minimum} are required. TEFAS exports are limited to short date "
                "ranges, so upload additional monthly export files to build a longer history."
            )
        raise ValueError(
            "Not enough historical observations to perform a reliable optimization: "
            f"got {n_observations}, need at least {minimum}."
        )


def percent_to_decimal(percent: float) -> float:
    """Convert a UI percentage value (e.g. 3.0) to a decimal rate (0.03)."""
    return percent / 100.0


def decimal_to_percent(decimal: float) -> float:
    """Convert a decimal rate (0.03) to a percentage value (3.0), for display only."""
    return decimal * 100.0


def peek_csv_columns(file_or_buffer: CSVSource, separator: str = ",") -> list[str]:
    """Read just the header row of a CSV to discover its column names.

    Used by the TEFAS CSV upload flow to populate date/price/fund-code
    column selectors before the file is actually parsed in full. For a
    seekable file-like buffer (e.g. a Streamlit ``UploadedFile``), the
    position is reset to 0 afterwards so the same buffer can be read
    again in full later in the same run.

    Args:
        file_or_buffer: Path or file-like/buffer object.
        separator: CSV field separator used to split the header row.

    Returns:
        List of column names, in file order.
    """
    columns = list(
        pd.read_csv(file_or_buffer, sep=separator, nrows=0, encoding="utf-8-sig").columns
    )
    if hasattr(file_or_buffer, "seek"):
        file_or_buffer.seek(0)
    return columns


def load_prices_for_source(
    data_source: str,
    *,
    tickers: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    csv_buffer: CSVSource | None = None,
    tefas_buffer: CSVSource | list[CSVSource] | None = None,
    tefas_date_column: str | None = None,
    tefas_price_column: str | None = None,
    tefas_fund_code_column: str | None = None,
    tefas_fund_code: str | None = None,
    tefas_separator: str = ",",
    tefas_decimal: str = ".",
    tefas_dayfirst: bool = False,
    tefas_fund_codes: list[str] | None = None,
) -> pd.DataFrame:
    """Dispatch to the right loader for the selected data source.

    This is the ONLY place in the app that branches on ``data_source``.
    Its return value is always the same canonical-prices contract
    regardless of source, so every caller downstream of it — alignment,
    returns, the optimizer, the efficient frontier, results rendering —
    is completely source-agnostic (see module docstring).

    Args:
        data_source: One of ``DATA_SOURCES``.
        tickers, start_date, end_date: Required for ``DATA_SOURCE_YAHOO``
            (dates as "YYYY-MM-DD" strings).
        csv_buffer: Required for ``DATA_SOURCE_CSV`` — a path or
            file-like object in the canonical wide-CSV format.
        tefas_buffer, tefas_*: Required for ``DATA_SOURCE_TEFAS`` — see
            ``data.tefas.load_tefas_csv`` for what each parameter means.
            ``tefas_buffer`` may be a list of files (e.g. monthly
            exports), which are merged via
            ``data.tefas.load_and_merge_tefas_csvs``; ``tefas_fund_codes``
            optionally restricts the result to those funds.

    Returns:
        Canonical prices DataFrame.

    Raises:
        ValueError: If a required argument for the selected source is
            missing, ``data_source`` is unrecognized, or the underlying
            loader raises (bad tickers/dates, malformed CSV, ...).
        FileNotFoundError: If a path-based source doesn't exist.
    """
    if data_source == DATA_SOURCE_YAHOO:
        if not tickers or start_date is None or end_date is None:
            raise ValueError("Yahoo Finance source requires tickers, start_date, and end_date.")
        return _load_yahoo_prices_cached(tuple(tickers), start_date, end_date)

    if data_source == DATA_SOURCE_CSV:
        if csv_buffer is None:
            raise ValueError("CSV Upload source requires csv_buffer (an uploaded file or path).")
        return load_prices_from_csv(csv_buffer)

    if data_source == DATA_SOURCE_TEFAS:
        if tefas_buffer is None or (isinstance(tefas_buffer, list) and not tefas_buffer):
            raise ValueError("TEFAS CSV source requires tefas_buffer (an uploaded file or path).")
        load_kwargs = dict(
            date_column=tefas_date_column,
            price_column=tefas_price_column,
            fund_code_column=tefas_fund_code_column,
            fund_code=tefas_fund_code,
            separator=tefas_separator,
            decimal=tefas_decimal,
            dayfirst=tefas_dayfirst,
        )
        if isinstance(tefas_buffer, list) or tefas_fund_codes:
            files = tefas_buffer if isinstance(tefas_buffer, list) else [tefas_buffer]
            return load_and_merge_tefas_csvs(files, fund_codes=tefas_fund_codes or None, **load_kwargs)
        return load_tefas_csv(tefas_buffer, **load_kwargs)

    raise ValueError(f"Unknown data source: {data_source!r}")


def run_strategy(
    optimizer: PortfolioOptimizer,
    strategy: str,
    risk_free_rate: float,
    target_return: float | None = None,
) -> OptimizationResult:
    """Map a UI strategy label onto the matching ``PortfolioOptimizer`` method.

    Kept free of Streamlit so it is directly testable against a real
    ``PortfolioOptimizer`` instance. ``risk_free_rate`` is passed
    identically to every strategy (reporting-only for Minimum Variance /
    Target Return / Risk Parity, objective *and* reporting for Maximum
    Sharpe) so results stay comparable across strategies.

    Always returns an ``OptimizationResult`` for a uniform downstream
    contract — including for Risk Parity, whose own native result type
    (``RiskParityResult``) has no ``expected_return``/``sharpe_ratio``
    (its objective never uses ``mu`` at all). For Risk Parity, those two
    figures are EVALUATION METRICS ONLY, computed via
    ``PortfolioOptimizer.evaluate`` against the optimizer's own ``mu``
    — they never influenced the Risk Parity weights themselves. The raw
    ``RiskParityResult`` (with its risk contributions) is fetched
    separately — see ``compute_risk_parity_contributions`` — only when
    needed for the "Risk Contributions" display.

    Args:
        optimizer: A constructed ``PortfolioOptimizer``.
        strategy: One of ``STRATEGIES``.
        risk_free_rate: Annual decimal risk-free rate.
        target_return: Required when ``strategy == STRATEGY_TARGET_RETURN``.

    Returns:
        The resulting ``OptimizationResult``.

    Raises:
        ValueError: If ``strategy`` is unrecognized, ``target_return`` is
            missing for the target-return strategy, or the underlying
            optimizer call raises (e.g. infeasible target).
        OptimizationError: If the underlying solver fails.
    """
    if strategy == STRATEGY_MAX_SHARPE:
        return optimizer.max_sharpe(risk_free_rate=risk_free_rate)
    if strategy == STRATEGY_MIN_VARIANCE:
        return optimizer.min_variance(risk_free_rate=risk_free_rate)
    if strategy == STRATEGY_RISK_PARITY:
        risk_parity_result = optimizer.risk_parity()
        return optimizer.evaluate(risk_parity_result.weights, risk_free_rate=risk_free_rate)
    if strategy == STRATEGY_TARGET_RETURN:
        if target_return is None:
            raise ValueError("target_return is required for the Target Return strategy.")
        return optimizer.target_return(target_return=target_return, risk_free_rate=risk_free_rate)
    raise ValueError(f"Unknown strategy: {strategy!r}")


def compute_risk_parity_contributions(optimizer: PortfolioOptimizer) -> RiskParityResult:
    """Fetch the full ``RiskParityResult`` (weights + risk contributions) for display.

    ``run_strategy`` returns an ``OptimizationResult``-shaped evaluation
    for EVERY strategy (including Risk Parity) so downstream code has
    one uniform type to work with; this separate call is the only place
    the UI reaches the raw ``RiskParityResult`` — only needed when Risk
    Parity is the selected strategy, for the "Risk Contributions"
    section (see ``_render_results``).

    Args:
        optimizer: The SAME constructed ``PortfolioOptimizer`` used for
            the main optimization.

    Returns:
        A ``RiskParityResult``.

    Raises:
        OptimizationError: If the solver fails to converge.
    """
    return optimizer.risk_parity()


def compute_frontier_reference_points(
    optimizer: PortfolioOptimizer,
    risk_free_rate: float,
    n_points: int = FRONTIER_POINTS,
) -> tuple[OptimizationResult, OptimizationResult, pd.DataFrame]:
    """Compute Min Variance, Max Sharpe, and the efficient frontier together.

    Pure orchestration, no Streamlit dependency, directly testable: all
    three come from the SAME ``optimizer`` instance (so the same
    ``max_weight``) and the SAME ``risk_free_rate`` — these are exactly
    the reference points shown alongside the user's selected strategy on
    the Efficient Frontier chart, and they must be mutually consistent
    with it.

    Args:
        optimizer: A constructed ``PortfolioOptimizer``.
        risk_free_rate: Annual decimal risk-free rate, applied
            identically to every result returned here.
        n_points: Number of frontier points (see ``FRONTIER_POINTS``).

    Returns:
        ``(min_variance_result, max_sharpe_result, frontier)``.

    Raises:
        ValueError: If any underlying call raises (e.g. a pathological
            frontier grid point).
        OptimizationError: If any underlying solve fails.
    """
    min_variance_result = optimizer.min_variance(risk_free_rate=risk_free_rate)
    max_sharpe_result = optimizer.max_sharpe(risk_free_rate=risk_free_rate)
    frontier = generate_efficient_frontier(optimizer, n_points=n_points, risk_free_rate=risk_free_rate)
    return min_variance_result, max_sharpe_result, frontier


def build_strategy_comparison(
    optimizer: PortfolioOptimizer,
    risk_free_rate: float,
    strategy: str,
    target_return: float | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Thin wrapper deciding whether the comparison should include Target Return.

    Target Return is included only when the user's selected primary
    ``strategy`` IS Target Return — never invented just to populate the
    table (see Phase 8 spec). When reached from ``main()``, ``target_return``
    has already succeeded as the main optimization, so re-running it here
    (deterministically, same inputs) cannot newly fail for infeasibility.

    Pure orchestration, no Streamlit dependency, directly testable.

    Args:
        optimizer: A constructed ``PortfolioOptimizer``.
        risk_free_rate: Annual decimal risk-free rate, forwarded
            identically to every strategy (see ``compare_strategies``).
        strategy: The user's selected primary strategy, one of ``STRATEGIES``.
        target_return: The user's selected target return (decimal), or
            ``None`` if not using the Target Return strategy.

    Returns:
        ``(summary, weights)`` — see ``portfolio.comparison.compare_strategies``.
    """
    include_target = target_return if strategy == STRATEGY_TARGET_RETURN else None
    return compare_strategies(optimizer, risk_free_rate, target_return=include_target)


def resolve_backtest_frequency(label: str) -> str:
    """Map a UI rebalance-frequency label to ``backtesting.rebalance``'s lowercase argument.

    Args:
        label: One of ``BACKTEST_FREQUENCY_LABELS`` ("Monthly"/"Quarterly").

    Returns:
        The matching ``backtesting.rebalance.REBALANCE_FREQUENCY_*`` value.

    Raises:
        ValueError: If ``label`` is not recognized.
    """
    mapping = {
        BACKTEST_FREQUENCY_MONTHLY: REBALANCE_FREQUENCY_MONTHLY,
        BACKTEST_FREQUENCY_QUARTERLY: REBALANCE_FREQUENCY_QUARTERLY,
    }
    if label not in mapping:
        raise ValueError(f"Unknown rebalance frequency label: {label!r}")
    return mapping[label]


def resolve_holding_model(label: str) -> str:
    """Map a UI holding-model label to ``backtesting.engine``'s string constant.

    Args:
        label: One of ``HOLDING_MODEL_LABELS``.

    Returns:
        The matching ``backtesting.engine.HOLDING_MODEL_*`` value.

    Raises:
        ValueError: If ``label`` is not recognized.
    """
    mapping = {
        HOLDING_MODEL_LABEL_BUY_AND_HOLD: HOLDING_MODEL_BUY_AND_HOLD,
        HOLDING_MODEL_LABEL_CONSTANT_WEIGHT: HOLDING_MODEL_CONSTANT_WEIGHT,
    }
    if label not in mapping:
        raise ValueError(f"Unknown holding model label: {label!r}")
    return mapping[label]


def resolve_return_estimator(label: str) -> str:
    """Map a UI expected-return-estimator label to ``portfolio.estimators``'s string constant.

    Args:
        label: One of ``RETURN_ESTIMATOR_LABELS``.

    Returns:
        The matching ``portfolio.estimators.RETURN_ESTIMATOR_*`` value.

    Raises:
        ValueError: If ``label`` is not recognized.
    """
    mapping = {
        RETURN_ESTIMATOR_LABEL_HISTORICAL_MEAN: RETURN_ESTIMATOR_HISTORICAL_MEAN,
        RETURN_ESTIMATOR_LABEL_EWMA: RETURN_ESTIMATOR_EWMA,
        RETURN_ESTIMATOR_LABEL_BLACK_LITTERMAN: RETURN_ESTIMATOR_BLACK_LITTERMAN,
    }
    if label not in mapping:
        raise ValueError(f"Unknown return estimator label: {label!r}")
    return mapping[label]


def build_absolute_views_from_ui(view_rows: list[dict[str, object]]) -> list[AbsoluteView]:
    """Build ``AbsoluteView`` objects from raw Streamlit view-slot inputs.

    Each row is a dict with keys "asset" (str), "expected_return_pct"
    (float), "confidence_pct" (float). A row becomes a view ONLY when
    "asset" is a non-empty, non-whitespace string — an empty slot means
    no view, never a default/placeholder view ("no view should mean no
    view" — Phase 13 spec).

    Args:
        view_rows: Raw per-slot UI inputs, in slot order.

    Returns:
        List of ``AbsoluteView``, one per non-empty slot, in slot order
        (deterministic).
    """
    views: list[AbsoluteView] = []
    for row in view_rows:
        asset = str(row.get("asset", "")).strip()
        if not asset:
            continue
        views.append(
            AbsoluteView(
                asset=asset,
                expected_return=percent_to_decimal(row["expected_return_pct"]),
                confidence=percent_to_decimal(row["confidence_pct"]),
            )
        )
    return views


def resolve_covariance_estimator(label: str) -> str:
    """Map a UI covariance-estimator label to ``portfolio.estimators``'s string constant.

    Args:
        label: One of ``COVARIANCE_ESTIMATOR_LABELS``.

    Returns:
        The matching ``portfolio.estimators.COVARIANCE_ESTIMATOR_*`` value.

    Raises:
        ValueError: If ``label`` is not recognized.
    """
    mapping = {
        COVARIANCE_ESTIMATOR_LABEL_SAMPLE: COVARIANCE_ESTIMATOR_SAMPLE,
        COVARIANCE_ESTIMATOR_LABEL_LEDOIT_WOLF: COVARIANCE_ESTIMATOR_LEDOIT_WOLF,
    }
    if label not in mapping:
        raise ValueError(f"Unknown covariance estimator label: {label!r}")
    return mapping[label]


def estimate_portfolio_parameters(
    returns: pd.DataFrame,
    return_estimator_label: str = RETURN_ESTIMATOR_LABEL_HISTORICAL_MEAN,
    covariance_estimator_label: str = COVARIANCE_ESTIMATOR_LABEL_SAMPLE,
    ewma_span: float = DEFAULT_EWMA_SPAN,
    periods_per_year: int = PERIODS_PER_YEAR,
    risk_aversion: float = DEFAULT_RISK_AVERSION,
    tau: float = DEFAULT_TAU,
    views: list[AbsoluteView] | None = None,
    risk_free_rate: float = 0.0,
) -> EstimatedParameters:
    """Resolve the UI's estimator labels and delegate to ``portfolio.estimators``.

    This is the ONLY bridge between the Streamlit "Estimation Settings"
    controls and ``portfolio.estimators.estimate_parameters`` — the sole
    place in this module that turns ``returns`` into ``(mu, Sigma)``, used
    identically by the main optimization, the efficient frontier, and the
    in-sample strategy comparison (all three consume the SAME
    ``EstimatedParameters`` via the one ``PortfolioOptimizer`` built from
    it — see ``main()``).

    Args:
        returns: Periodic simple returns, one column per asset.
        return_estimator_label: One of ``RETURN_ESTIMATOR_LABELS``.
        covariance_estimator_label: One of ``COVARIANCE_ESTIMATOR_LABELS``.
        ewma_span: EWMA span, only used when EWMA is selected.
        periods_per_year: Return periods per year.
        risk_aversion: Black-Litterman risk-aversion (delta), only used
            when Black-Litterman is selected.
        tau: Black-Litterman tau, only used when Black-Litterman is
            selected.
        views: Black-Litterman investor views, only used when
            Black-Litterman is selected. ``None``/``[]`` means no views
            (posterior equals the equal-weight equilibrium prior).
        risk_free_rate: Annual decimal risk-free rate added to the
            Black-Litterman equilibrium prior, only used when
            Black-Litterman is selected.

    Returns:
        ``EstimatedParameters`` (mu, Sigma, metadata).

    Raises:
        ValueError: If either label is unrecognized, or the underlying
            estimator call raises (see ``estimate_parameters``).
    """
    return_method = resolve_return_estimator(return_estimator_label)
    covariance_method = resolve_covariance_estimator(covariance_estimator_label)
    return estimate_parameters(
        returns,
        return_method=return_method,
        covariance_method=covariance_method,
        periods_per_year=periods_per_year,
        ewma_span=ewma_span,
        risk_aversion=risk_aversion,
        tau=tau,
        views=views,
        risk_free_rate=risk_free_rate,
    )


def format_estimator_summary(metadata: dict[str, object]) -> str:
    """Render ``EstimatedParameters.metadata`` as one compact, human-readable line.

    Pure display formatting, no Streamlit dependency — directly testable.

    Args:
        metadata: An ``EstimatedParameters.metadata`` dict (or a
            ``BacktestResult.estimator_metadata`` dict — same keys).

    Returns:
        E.g. ``"Exponentially Weighted Mean (span=60) + Ledoit-Wolf Shrinkage"``,
        or, for Black-Litterman, e.g.
        ``"Black-Litterman (Prior: Equal Weight, Views: 2) + Ledoit-Wolf Shrinkage"``.
    """
    return_labels = {
        RETURN_ESTIMATOR_HISTORICAL_MEAN: RETURN_ESTIMATOR_LABEL_HISTORICAL_MEAN,
        RETURN_ESTIMATOR_EWMA: RETURN_ESTIMATOR_LABEL_EWMA,
    }
    covariance_labels = {
        COVARIANCE_ESTIMATOR_SAMPLE: COVARIANCE_ESTIMATOR_LABEL_SAMPLE,
        COVARIANCE_ESTIMATOR_LEDOIT_WOLF: COVARIANCE_ESTIMATOR_LABEL_LEDOIT_WOLF,
    }
    return_method = metadata["return_method"]
    covariance_method = metadata["covariance_method"]
    covariance_label = covariance_labels.get(covariance_method, str(covariance_method))

    if return_method == RETURN_ESTIMATOR_BLACK_LITTERMAN:
        prior_label = (
            "Equal Weight" if metadata.get("prior_method") == PRIOR_WEIGHT_METHOD_EQUAL_WEIGHT else "Explicit"
        )
        n_views = metadata.get("n_views", 0)
        return f"{RETURN_ESTIMATOR_LABEL_BLACK_LITTERMAN} (Prior: {prior_label}, Views: {n_views}) + {covariance_label}"

    return_label = return_labels.get(return_method, str(return_method))
    if return_method == RETURN_ESTIMATOR_EWMA and "ewma_span" in metadata:
        return_label = f"{return_label} (span={metadata['ewma_span']:g})"
    return f"{return_label} + {covariance_label}"


def resolve_mc_horizon(label: str) -> int:
    """Map a UI Monte Carlo horizon label to a trading-day count.

    Args:
        label: One of ``MC_HORIZON_LABELS``.

    Returns:
        Trading-day horizon (e.g. 252 for "1 Year").

    Raises:
        ValueError: If ``label`` is not recognized.
    """
    mapping = {
        MC_HORIZON_LABEL_1M: 21,
        MC_HORIZON_LABEL_3M: 63,
        MC_HORIZON_LABEL_6M: 126,
        MC_HORIZON_LABEL_1Y: 252,
    }
    if label not in mapping:
        raise ValueError(f"Unknown Monte Carlo horizon label: {label!r}")
    return mapping[label]


def build_historical_and_parametric_risk(
    portfolio_returns: pd.Series,
    annual_expected_return: float,
    annual_volatility: float,
    confidence_level: float = percent_to_decimal(DEFAULT_CONFIDENCE_LEVEL_PCT),
    periods_per_year: int = PERIODS_PER_YEAR,
) -> dict[str, float]:
    """Compute 1-day Historical and Parametric (Gaussian) VaR/CVaR for the selected portfolio.

    Historical figures are computed directly from ``portfolio_returns``
    (a REALIZED fixed-weight historical return series — see
    ``portfolio.metrics.historical_portfolio_returns``). Parametric
    figures reuse the SAME annual ``(mu, sigma)`` the selected
    optimization actually used — whichever estimator was selected
    (Historical Mean/EWMA, Sample/Ledoit-Wolf) — scaled down to one
    trading day by the reverse of this project's usual annualization
    scaling (``mu_daily = mu_annual / periods_per_year``,
    ``sigma_daily = sigma_annual / sqrt(periods_per_year)``). Never
    recomputes a separate daily mean/std from ``portfolio_returns`` for
    the parametric side — doing so would blur the Historical/Parametric
    distinction this phase is required to keep separate (see
    ``portfolio.risk`` module docstring).

    Args:
        portfolio_returns: Realized daily fixed-weight portfolio returns
            for the selected portfolio (see
            ``portfolio.metrics.historical_portfolio_returns``).
        annual_expected_return: The selected portfolio's annual expected
            return (``OptimizationResult.expected_return``).
        annual_volatility: The selected portfolio's annual volatility
            (``OptimizationResult.volatility``).
        confidence_level: Strictly between 0 and 1 — the SAME confidence
            level used for every figure here (see Phase 12 spec: keep
            Historical/Parametric/Monte Carlo at one shared confidence
            level unless explicitly configured otherwise).
        periods_per_year: Trading periods per year.

    Returns:
        Dict with keys "historical_var", "historical_cvar",
        "gaussian_var", "gaussian_cvar" — all 1-day positive decimal loss
        magnitudes.

    Raises:
        ValueError: If any underlying ``portfolio.risk`` call raises
            (empty/invalid ``portfolio_returns``, invalid
            ``confidence_level``, negative volatility).
    """
    mu_daily = annual_expected_return / periods_per_year
    sigma_daily = annual_volatility / np.sqrt(periods_per_year)
    return {
        "historical_var": historical_var(portfolio_returns, confidence_level=confidence_level),
        "historical_cvar": historical_cvar(portfolio_returns, confidence_level=confidence_level),
        "gaussian_var": gaussian_var(mu_daily, sigma_daily, confidence_level=confidence_level),
        "gaussian_cvar": gaussian_cvar(mu_daily, sigma_daily, confidence_level=confidence_level),
    }


def run_monte_carlo_simulation(
    expected_returns: pd.Series,
    covariance_matrix: pd.DataFrame,
    weights: pd.Series,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    n_simulations: int = DEFAULT_N_SIMULATIONS,
    initial_value: float = DEFAULT_MC_INITIAL_VALUE,
    random_seed: int | None = None,
    confidence_level: float = percent_to_decimal(DEFAULT_CONFIDENCE_LEVEL_PCT),
) -> MonteCarloResult:
    """Thin, pure wrapper around ``portfolio.risk.simulate_portfolio_paths`` for the UI.

    Receives ``expected_returns``/``covariance_matrix`` straight from the
    SAME ``EstimatedParameters`` the main optimization used — this
    function never re-estimates anything, and deliberately takes plain
    numerical ``expected_returns``/``covariance_matrix`` (not an
    estimator name) so a future Black-Litterman posterior could be
    passed in exactly the same way without this function changing.

    Args:
        expected_returns, covariance_matrix: Same ``(mu, Sigma)`` passed
            to the ``PortfolioOptimizer`` that produced ``weights``.
        weights: The selected portfolio's weights.
        horizon_days, n_simulations, initial_value, random_seed,
        confidence_level: Forwarded unchanged — see
            ``simulate_portfolio_paths``.

    Returns:
        A ``MonteCarloResult``.

    Raises:
        ValueError: See ``simulate_portfolio_paths``.
    """
    return simulate_portfolio_paths(
        expected_returns,
        covariance_matrix,
        weights,
        horizon_days=horizon_days,
        n_simulations=n_simulations,
        initial_value=initial_value,
        random_seed=random_seed,
        confidence_level=confidence_level,
    )


def compute_backtest_risk_summary(
    backtest_results: dict[str, BacktestResult],
    confidence_level: float = percent_to_decimal(DEFAULT_CONFIDENCE_LEVEL_PCT),
) -> pd.DataFrame:
    """Historical VaR/CVaR of each strategy's realized NET out-of-sample daily returns.

    Applies ``portfolio.risk.historical_var``/``historical_cvar`` directly
    to ``BacktestResult.net_daily_returns`` — this is REALIZED backtest
    risk, computed independently for each strategy and never influenced
    by (or used to adjust) the forward-looking Monte Carlo simulation.

    Args:
        backtest_results: Mapping of strategy name -> ``BacktestResult``
            (e.g. from ``run_backtest_comparison``).
        confidence_level: Strictly between 0 and 1.

    Returns:
        DataFrame indexed by strategy name (same order as
        ``backtest_results``), columns "historical_var"/"historical_cvar"
        (1-day positive decimal loss magnitudes).

    Raises:
        ValueError: If any underlying ``historical_var``/
            ``historical_cvar`` call raises.
    """
    rows = {
        name: {
            "historical_var": historical_var(result.net_daily_returns, confidence_level=confidence_level),
            "historical_cvar": historical_cvar(result.net_daily_returns, confidence_level=confidence_level),
        }
        for name, result in backtest_results.items()
    }
    summary = pd.DataFrame(rows).T
    summary.index.name = "Strategy"
    return summary


def run_backtest_comparison(
    prices: pd.DataFrame,
    training_window: int,
    frequency_label: str,
    risk_free_rate: float,
    max_weight: float,
    holding_model_label: str = HOLDING_MODEL_LABEL_BUY_AND_HOLD,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    return_estimator_label: str = RETURN_ESTIMATOR_LABEL_HISTORICAL_MEAN,
    covariance_estimator_label: str = COVARIANCE_ESTIMATOR_LABEL_SAMPLE,
    ewma_span: float = DEFAULT_EWMA_SPAN,
    risk_aversion: float = DEFAULT_RISK_AVERSION,
    tau: float = DEFAULT_TAU,
) -> tuple[dict[str, BacktestResult], pd.DataFrame]:
    """Thin, pure wrapper around ``run_multi_strategy_backtest`` for the UI.

    NOTE: there is deliberately no ``views``/``market_weights`` parameter
    here — ``backtesting.engine`` itself has none, so rolling
    Black-Litterman backtesting can only ever use the no-view
    Equal-Weight Equilibrium Prior (see ``backtesting.engine``'s module
    docstring, and ``main()``'s explicit guard against running this with
    manually entered views).

    This is the ONLY bridge between the Streamlit backtest controls and
    ``backtesting.engine`` — it adds no logic beyond resolving the UI's
    frequency/holding-model/estimator labels, so testing it exercises
    exactly the wiring the UI uses: the same ``risk_free_rate``/
    ``max_weight``/``transaction_cost_bps``/estimator configuration reach
    every strategy, and ``training_window`` is forwarded unchanged.

    Args:
        prices: Canonical, already-aligned price DataFrame (the same
            ``prices`` used for the main optimization — NOT ``raw_prices``).
        training_window: Trailing return-observation count (see
            ``backtesting.engine.run_rolling_backtest``).
        frequency_label: One of ``BACKTEST_FREQUENCY_LABELS``.
        risk_free_rate: Annual decimal risk-free rate.
        max_weight: Maximum per-asset weight.
        holding_model_label: One of ``HOLDING_MODEL_LABELS``.
        transaction_cost_bps: Proportional transaction cost in basis
            points of turnover (see ``backtesting.engine.run_rolling_backtest``).
        return_estimator_label: One of ``RETURN_ESTIMATOR_LABELS`` — the
            SAME estimator configuration selected for the main
            optimization, applied consistently at every rebalance.
        covariance_estimator_label: One of ``COVARIANCE_ESTIMATOR_LABELS``.
        ewma_span: EWMA span, only used when EWMA is selected.
        risk_aversion: Black-Litterman risk-aversion (delta), only used
            when Black-Litterman is selected.
        tau: Black-Litterman tau, only used when Black-Litterman is
            selected.

    Returns:
        ``(results, summary)`` — see ``run_multi_strategy_backtest``.

    Raises:
        ValueError, OptimizationError: See ``run_multi_strategy_backtest``.
    """
    frequency = resolve_backtest_frequency(frequency_label)
    holding_model = resolve_holding_model(holding_model_label)
    return_estimator = resolve_return_estimator(return_estimator_label)
    covariance_estimator = resolve_covariance_estimator(covariance_estimator_label)
    return run_multi_strategy_backtest(
        prices,
        training_window=training_window,
        rebalance_frequency=frequency,
        risk_free_rate=risk_free_rate,
        max_weight=max_weight,
        holding_model=holding_model,
        transaction_cost_bps=transaction_cost_bps,
        return_estimator=return_estimator,
        covariance_estimator=covariance_estimator,
        ewma_span=ewma_span,
        risk_aversion=risk_aversion,
        tau=tau,
    )


def sort_weights_for_display(weights: pd.Series) -> pd.Series:
    """Return a NEW weights Series sorted by descending weight, for display only.

    Never mutates or reorders the original ``OptimizationResult.weights``.
    """
    return weights.sort_values(ascending=False)


def normalize_prices_for_chart(prices: pd.DataFrame) -> pd.DataFrame:
    """Normalize each asset's price series to start at 100, for charting only.

        normalized_price = price / first_price * 100

    This is a display transformation, not portfolio mathematics — it has
    no bearing on returns, covariance, or optimization, and must not be
    read as optimized portfolio performance.

    Args:
        prices: Price DataFrame, one column per asset.

    Returns:
        DataFrame of the same shape, each column starting at 100.0.
    """
    return prices / prices.iloc[0] * 100.0


def parse_fund_codes(raw_input: str) -> list[str]:
    """Parse an optional comma-separated fund-code filter; blank means all funds."""
    return [code.strip().upper() for code in raw_input.split(",") if code.strip()]


def build_tefas_import_summary(raw_prices: pd.DataFrame, n_files: int) -> dict[str, object]:
    """Summarize merged TEFAS data BEFORE any alignment/filling, for UI feedback.

    Args:
        raw_prices: Canonical price matrix straight from the TEFAS loader
            (may contain NaN where a fund has no observation on a date).
        n_files: Number of uploaded files that were merged.

    Returns:
        Dict with file/fund counts, first/last date, number of dates,
        number of non-missing price values, and per-fund missing counts
        (only funds with at least one missing date).
    """
    missing = raw_prices.isna().sum()
    return {
        "n_files": n_files,
        "n_funds": len(raw_prices.columns),
        "first_date": raw_prices.index.min(),
        "last_date": raw_prices.index.max(),
        "n_dates": len(raw_prices),
        "n_price_values": int(raw_prices.notna().sum().sum()),
        "missing_by_fund": {str(fund): int(n) for fund, n in missing.items() if n > 0},
    }


def build_data_summary(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    data_source: str | None = None,
    n_raw_observations: int | None = None,
) -> dict[str, object]:
    """Build a compact summary of the data actually used for optimization.

    Args:
        prices: Cleaned (common-date) price DataFrame.
        returns: Simple returns computed from ``prices``.
        data_source: One of ``DATA_SOURCES``, if known.
        n_raw_observations: Row count before alignment, if known —
            compared against ``len(prices)`` to show how many rows
            alignment removed.

    Returns:
        Dict with assets, instrument count, first/last date, and
        observation counts.
    """
    summary: dict[str, object] = {
        "assets": list(prices.columns),
        "n_instruments": len(prices.columns),
        "first_date": prices.index.min(),
        "last_date": prices.index.max(),
        "n_price_observations": len(prices),
        "n_return_observations": len(returns),
    }
    if data_source is not None:
        summary["data_source"] = data_source
    if n_raw_observations is not None:
        summary["n_raw_observations"] = n_raw_observations
    return summary


@st.cache_data(show_spinner=False)
def _load_yahoo_prices_cached(tickers: tuple[str, ...], start_date: str, end_date: str) -> pd.DataFrame:
    """Thin, deterministic cache wrapper around ``load_prices_from_yfinance``.

    Cached strictly on its own arguments (tickers, start_date, end_date) —
    the exact deterministic inputs that determine the output. No
    optimizer object, risk-free rate, or other mutable/derived state is
    ever cached here. CSV/TEFAS sources are deliberately NOT cached —
    parsing an uploaded file is cheap, and caching by a mutable
    file-object's identity would be fragile.
    """
    return load_prices_from_yfinance(list(tickers), start_date, end_date)


# ---------------------------------------------------------------------------
# Streamlit UI (not unit tested — see module docstring)
# ---------------------------------------------------------------------------


def main() -> None:
    """Render the Streamlit app."""
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.title(APP_TITLE)
    st.caption(APP_SUBTITLE)

    sidebar = _render_sidebar()
    submitted = st.sidebar.button("Optimize Portfolio", type="primary")

    if not submitted:
        st.info("Configure your portfolio in the sidebar and click **Optimize Portfolio** to begin.")
        return

    data_source = sidebar["data_source"]
    risk_free_rate = percent_to_decimal(sidebar["risk_free_pct"])
    max_weight = percent_to_decimal(sidebar["max_weight_pct"])
    strategy = sidebar["strategy"]
    target_return_pct = sidebar.get("target_return_pct")
    target_return = percent_to_decimal(target_return_pct) if target_return_pct is not None else None
    return_estimator_label = sidebar["return_estimator_label"]
    covariance_estimator_label = sidebar["covariance_estimator_label"]
    ewma_span = sidebar["ewma_span"]
    bl_risk_aversion = sidebar["bl_risk_aversion"]
    bl_tau = sidebar["bl_tau"]
    bl_views = build_absolute_views_from_ui(sidebar["bl_view_rows"])

    # --- stage 1: source-specific loading. The ONLY branch on data_source. ---
    try:
        if data_source == DATA_SOURCE_YAHOO:
            tickers = parse_tickers(sidebar["tickers_input"])
            validate_minimum_assets(tickers)
            validate_date_range(sidebar["start_date"], sidebar["end_date"])
            with st.spinner("Loading historical market data..."):
                raw_prices = load_prices_for_source(
                    data_source,
                    tickers=tickers,
                    start_date=sidebar["start_date"].isoformat(),
                    end_date=sidebar["end_date"].isoformat(),
                )
        elif data_source == DATA_SOURCE_CSV:
            if sidebar.get("csv_file") is None:
                raise ValueError("Upload a CSV file to continue.")
            raw_prices = load_prices_for_source(data_source, csv_buffer=sidebar["csv_file"])
        elif data_source == DATA_SOURCE_TEFAS:
            tefas_files = list(sidebar.get("tefas_files") or [])
            if not tefas_files:
                raise ValueError("Upload one or more TEFAS CSV files to continue.")
            raw_prices = load_prices_for_source(
                data_source,
                tefas_buffer=tefas_files,
                tefas_date_column=sidebar.get("tefas_date_column"),
                tefas_price_column=sidebar.get("tefas_price_column"),
                tefas_fund_code_column=sidebar.get("tefas_fund_code_column"),
                tefas_fund_code=sidebar.get("tefas_fund_code"),
                tefas_separator=sidebar.get("tefas_separator", ","),
                tefas_decimal=sidebar.get("tefas_decimal", "."),
                tefas_dayfirst=sidebar.get("tefas_dayfirst", False),
                tefas_fund_codes=sidebar.get("tefas_fund_codes") or None,
            )
            _render_tefas_import_summary(build_tefas_import_summary(raw_prices, len(tefas_files)))
        else:
            raise ValueError(f"Unknown data source: {data_source!r}")
    except (ValueError, FileNotFoundError) as exc:
        st.error(str(exc))
        return

    # --- everything below is identical regardless of data_source ---
    try:
        validate_minimum_assets(list(raw_prices.columns))
        validate_max_weight_feasible(len(raw_prices.columns), max_weight)
    except ValueError as exc:
        st.error(str(exc))
        return

    if data_source in (DATA_SOURCE_CSV, DATA_SOURCE_TEFAS):
        with st.expander("Preview parsed data"):
            st.dataframe(raw_prices.head(), width="stretch")

    try:
        n_raw_observations = len(raw_prices)
        prices = align_to_common_dates(raw_prices)
        n_dropped = n_raw_observations - len(prices)
        if n_dropped > 0:
            st.warning(
                f"{n_dropped} date(s) were removed: not every selected asset had a price on "
                "those dates (different listing/observation histories, holidays, or gaps)."
            )

        returns = simple_returns(prices)
        validate_sufficient_observations(len(returns), data_source=data_source)

        estimated_parameters = estimate_portfolio_parameters(
            returns,
            return_estimator_label=return_estimator_label,
            covariance_estimator_label=covariance_estimator_label,
            ewma_span=ewma_span,
            periods_per_year=PERIODS_PER_YEAR,
            risk_aversion=bl_risk_aversion,
            tau=bl_tau,
            views=bl_views,
            risk_free_rate=risk_free_rate,
        )
        mu = estimated_parameters.expected_returns
        sigma = estimated_parameters.covariance_matrix
    except ValueError as exc:
        st.error(str(exc))
        return

    bl_details: BlackLittermanResult | None = None
    if return_estimator_label == RETURN_ESTIMATOR_LABEL_BLACK_LITTERMAN:
        try:
            # Recomputed for DISPLAY purposes only (section 28's "Black-Litterman
            # Details" expander) -- a cheap, pure matrix recomputation on the
            # SAME already-estimated sigma/views/risk_aversion/tau as above,
            # mathematically guaranteed identical to what estimate_portfolio_parameters
            # used internally, never a second/different model.
            bl_details = black_litterman_posterior_returns(
                sigma,
                risk_aversion=bl_risk_aversion,
                tau=bl_tau,
                views=bl_views,
                risk_free_rate=risk_free_rate,
            )
        except ValueError as exc:
            st.warning(f"Could not compute Black-Litterman details: {exc}")

    try:
        optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=max_weight)
        result = run_strategy(optimizer, strategy, risk_free_rate, target_return)
    except (ValueError, OptimizationError) as exc:
        st.error(str(exc))
        return

    risk_parity_details: RiskParityResult | None = None
    if strategy == STRATEGY_RISK_PARITY:
        try:
            risk_parity_details = compute_risk_parity_contributions(optimizer)
        except OptimizationError as exc:
            st.warning(f"Could not compute risk contributions: {exc}")

    min_variance_result: OptimizationResult | None = None
    max_sharpe_result: OptimizationResult | None = None
    frontier: pd.DataFrame | None = None
    try:
        with st.spinner("Calculating efficient frontier..."):
            min_variance_result, max_sharpe_result, frontier = compute_frontier_reference_points(
                optimizer, risk_free_rate
            )
    except (ValueError, OptimizationError) as exc:
        st.warning(f"Could not generate the efficient frontier: {exc}")

    comparison_summary: pd.DataFrame | None = None
    comparison_weights: pd.DataFrame | None = None
    try:
        comparison_summary, comparison_weights = build_strategy_comparison(
            optimizer, risk_free_rate, strategy, target_return
        )
    except (ValueError, OptimizationError) as exc:
        st.warning(f"Could not build the strategy comparison: {exc}")

    _render_results(
        result,
        prices,
        returns,
        strategy,
        frontier,
        min_variance_result,
        max_sharpe_result,
        data_source,
        n_raw_observations,
        comparison_summary,
        comparison_weights,
        estimated_parameters,
        bl_details,
        risk_parity_details,
    )

    confidence_level = percent_to_decimal(sidebar["risk_confidence_pct"])
    risk_summary: dict[str, float] | None = None
    try:
        portfolio_returns_series = historical_portfolio_returns(returns, result.weights)
        risk_summary = build_historical_and_parametric_risk(
            portfolio_returns_series, result.expected_return, result.volatility, confidence_level=confidence_level
        )
    except ValueError as exc:
        st.warning(f"Could not compute Historical/Parametric risk: {exc}")

    monte_carlo_result: MonteCarloResult | None = None
    if sidebar.get("run_monte_carlo"):
        try:
            with st.spinner("Running Monte Carlo simulation..."):
                monte_carlo_result = run_monte_carlo_simulation(
                    mu,
                    sigma,
                    result.weights,
                    horizon_days=resolve_mc_horizon(sidebar["mc_horizon_label"]),
                    n_simulations=sidebar["mc_n_simulations"],
                    initial_value=sidebar["mc_initial_value"],
                    random_seed=sidebar["mc_random_seed"],
                    confidence_level=confidence_level,
                )
        except ValueError as exc:
            st.warning(f"Could not run the Monte Carlo simulation: {exc}")

    _render_risk_analysis_section(risk_summary, confidence_level, monte_carlo_result)

    if sidebar.get("run_backtest"):
        if return_estimator_label == RETURN_ESTIMATOR_LABEL_BLACK_LITTERMAN and bl_views:
            st.warning(
                "Rolling backtest with Black-Litterman is disabled while manually "
                "entered investor views are present: those views represent "
                "information known TODAY and are not historically timestamped, so "
                "applying them at every past rebalance date would leak present-day "
                "information into history (even though the price data itself stays "
                "leak-free). Remove the views, or switch Expected Return Estimator, "
                "to run this backtest -- it will then use the no-view Equal-Weight "
                "Equilibrium Prior at every rebalance."
            )
        else:
            backtest_results: dict[str, BacktestResult] | None = None
            backtest_summary: pd.DataFrame | None = None
            backtest_risk_summary: pd.DataFrame | None = None
            try:
                with st.spinner("Running historical backtest..."):
                    backtest_results, backtest_summary = run_backtest_comparison(
                        prices,
                        training_window=sidebar["backtest_training_window"],
                        frequency_label=sidebar["backtest_frequency_label"],
                        risk_free_rate=risk_free_rate,
                        max_weight=max_weight,
                        holding_model_label=sidebar["backtest_holding_model_label"],
                        transaction_cost_bps=sidebar["backtest_transaction_cost_bps"],
                        return_estimator_label=return_estimator_label,
                        covariance_estimator_label=covariance_estimator_label,
                        ewma_span=ewma_span,
                        risk_aversion=bl_risk_aversion,
                        tau=bl_tau,
                    )
                backtest_risk_summary = compute_backtest_risk_summary(
                    backtest_results, confidence_level=confidence_level
                )
            except (ValueError, OptimizationError) as exc:
                st.warning(f"Could not run the historical backtest: {exc}")
            _render_backtest_section(backtest_results, backtest_summary, backtest_risk_summary)


def _render_tefas_import_summary(summary: dict[str, object]) -> None:
    """Compact post-load feedback for TEFAS uploads; reports gaps, never fills them."""
    st.info(
        f"**TEFAS files loaded:** {summary['n_files']}  \n"
        f"**Funds:** {summary['n_funds']}  \n"
        f"**Date range:** {summary['first_date']:%d %b %Y} – {summary['last_date']:%d %b %Y}  \n"
        f"**Dates:** {summary['n_dates']}  \n"
        f"**Price observations:** {summary['n_price_values']}"
    )
    missing_by_fund = summary["missing_by_fund"]
    if missing_by_fund:
        details = ", ".join(f"{fund} ({n})" for fund, n in missing_by_fund.items())
        st.warning(
            "Some funds have no price on some dates after combining the files "
            f"(missing dates per fund: {details}). These are NOT filled; dates "
            "without a price for every fund are dropped during alignment."
        )


def _render_sidebar() -> dict[str, object]:
    """Render sidebar input widgets and return their current values.

    Returns a dict rather than a fixed-shape tuple: which inputs are
    relevant now depends on the selected data source, so a dict keeps
    call sites self-documenting as that set varies instead of a long
    positional tuple full of source-specific ``None`` placeholders.
    """
    config: dict[str, object] = {}
    with st.sidebar:
        st.header("Configuration")
        data_source = st.selectbox("Data Source", DATA_SOURCES)
        config["data_source"] = data_source

        if data_source == DATA_SOURCE_YAHOO:
            config["tickers_input"] = st.text_input(
                "Assets (comma-separated tickers)", value=DEFAULT_TICKERS
            )
            default_end = date.today()
            default_start = default_end - timedelta(days=5 * 365)
            config["start_date"] = st.date_input("Start date", value=default_start)
            config["end_date"] = st.date_input(
                "End date", value=default_end, help="Data up to (not including) this date."
            )

        elif data_source == DATA_SOURCE_CSV:
            st.caption(
                "Expected format: a 'Date' column plus one numeric price column per "
                "asset/instrument. The entire uploaded history is used."
            )
            config["csv_file"] = st.file_uploader("Upload historical price CSV", type=["csv"])

        elif data_source == DATA_SOURCE_TEFAS:
            st.caption(
                "TEFAS-compatible CSV import: parses fund-history exports you already "
                "have (e.g. downloaded from tefas.gov.tr). TEFAS limits each export to "
                "about one month, so upload several monthly files together — they are "
                "merged into one history. Not an official TEFAS API integration."
            )
            tefas_files = st.file_uploader(
                "Upload TEFAS fund-history CSV file(s)", type=["csv"], accept_multiple_files=True
            )
            config["tefas_files"] = tefas_files
            config["tefas_separator"] = st.selectbox("Column separator", [",", ";"], index=0)

            first_file = tefas_files[0] if tefas_files else None
            try:
                first_is_export = first_file is not None and is_tefas_export(
                    first_file, separator=config["tefas_separator"]
                )
            except ValueError as exc:
                first_is_export = False
                st.warning(f"Could not inspect the uploaded file: {exc}")

            if first_is_export:
                st.caption(
                    "Detected real TEFAS export format: metadata rows, Turkish column "
                    "names, decimal-comma prices and DD.MM.YYYY dates are handled "
                    "automatically."
                )
            else:
                config["tefas_decimal"] = st.selectbox("Decimal character", [".", ","], index=0)
                config["tefas_dayfirst"] = st.checkbox(
                    "Dates are day-first (e.g. 31.01.2025)", value=False
                )
            config["tefas_fund_codes"] = parse_fund_codes(
                st.text_input(
                    "Fund codes to include (optional, comma-separated)",
                    value="",
                    help="Leave blank to use every fund found in the uploaded files.",
                )
            )

            if first_file is not None and not first_is_export:
                if len(tefas_files) > 1:
                    st.caption("Column settings below are read from the first file and applied to all files.")
                try:
                    columns = peek_csv_columns(first_file, separator=config["tefas_separator"])
                except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
                    columns = []
                    st.warning(f"Could not preview columns yet: {exc}")

                if columns:
                    config["tefas_date_column"] = st.selectbox("Date column", columns)
                    config["tefas_price_column"] = st.selectbox("Price / NAV column", columns)
                    fund_col_options = ["(none — single fund)", *columns]
                    fund_choice = st.selectbox("Fund code column", fund_col_options)
                    if fund_choice == "(none — single fund)":
                        config["tefas_fund_code_column"] = None
                        config["tefas_fund_code"] = st.text_input("Fund Code")
                    else:
                        config["tefas_fund_code_column"] = fund_choice
                        config["tefas_fund_code"] = None

        st.divider()
        config["risk_free_pct"] = st.number_input(
            "Risk-free rate (%)", value=3.0, step=0.25, format="%.2f"
        )
        config["max_weight_pct"] = st.number_input(
            "Maximum weight per asset (%)",
            min_value=1.0,
            max_value=100.0,
            value=DEFAULT_MAX_WEIGHT_PCT,
            step=5.0,
            format="%.1f",
            help="Caps concentration in any single asset. 100% = long-only with no extra cap.",
        )
        config["strategy"] = st.selectbox("Optimization strategy", STRATEGIES)

        if config["strategy"] == STRATEGY_TARGET_RETURN:
            config["target_return_pct"] = st.number_input(
                "Target annual return (%)", value=10.0, step=0.5, format="%.2f"
            )

        with st.expander("Estimation Settings"):
            config["return_estimator_label"] = st.selectbox(
                "Expected Return Estimator",
                RETURN_ESTIMATOR_LABELS,
                help=(
                    "Historical Mean: equal weight on every observation in the window "
                    "(this app's original behavior). Exponentially Weighted Mean: "
                    "recent observations weighted more heavily than older ones. "
                    "Black-Litterman: combines a market-equilibrium prior with your "
                    "optional investor views."
                ),
            )
            config["covariance_estimator_label"] = st.selectbox(
                "Covariance Estimator",
                COVARIANCE_ESTIMATOR_LABELS,
                help=(
                    "Sample Covariance: this app's original behavior. Ledoit-Wolf "
                    "Shrinkage: shrinks the sample covariance toward a structured "
                    "target for improved estimation stability, especially with short "
                    "history, many assets, or highly correlated assets -- not a claim "
                    "of higher returns."
                ),
            )
            if config["return_estimator_label"] == RETURN_ESTIMATOR_LABEL_EWMA:
                config["ewma_span"] = st.number_input(
                    "EWMA Span",
                    min_value=2.0,
                    value=DEFAULT_EWMA_SPAN,
                    step=5.0,
                    help="Higher span = smoother, closer to the historical mean. "
                    "Lower span = more weight on recent observations.",
                )
            else:
                config["ewma_span"] = DEFAULT_EWMA_SPAN

            config["bl_risk_aversion"] = DEFAULT_RISK_AVERSION
            config["bl_tau"] = DEFAULT_TAU
            config["bl_view_rows"] = []
            if config["return_estimator_label"] == RETURN_ESTIMATOR_LABEL_BLACK_LITTERMAN:
                st.caption("**Black-Litterman Settings**")
                st.caption(
                    "Prior Weight Method: **Equal-Weight Equilibrium Prior** -- this "
                    "project has no reliable market-cap data for arbitrary assets, so "
                    "this is NOT a market-cap prior."
                )
                config["bl_risk_aversion"] = st.number_input(
                    "Risk Aversion (delta)",
                    min_value=0.01,
                    value=DEFAULT_RISK_AVERSION,
                    step=0.5,
                    help="A modeling parameter (default 2.5), not claimed to be "
                    "empirically optimal.",
                )
                config["bl_tau"] = st.number_input(
                    "Tau",
                    min_value=0.001,
                    max_value=1.0,
                    value=DEFAULT_TAU,
                    step=0.01,
                    help="Scales the uncertainty of the equilibrium prior itself "
                    "(default 0.05). Must be in (0, 1].",
                )
                st.caption(
                    "Absolute Views (optional) -- leave the asset field blank to skip "
                    "a slot; no view means no view. Relative views (e.g. 'A will "
                    "outperform B') are supported in the backend but not exposed here."
                )
                view_rows = []
                for i in range(MAX_UI_ABSOLUTE_VIEWS):
                    cols = st.columns([2, 1, 1])
                    asset = cols[0].text_input(
                        f"Asset #{i + 1}", value="", key=f"bl_view_asset_{i}"
                    )
                    expected_return_pct = cols[1].number_input(
                        "Return (%)", value=0.0, step=1.0, key=f"bl_view_return_{i}"
                    )
                    confidence_pct = cols[2].number_input(
                        "Confidence (%)", min_value=1.0, max_value=99.0, value=50.0, step=5.0,
                        key=f"bl_view_confidence_{i}",
                    )
                    view_rows.append(
                        {
                            "asset": asset,
                            "expected_return_pct": expected_return_pct,
                            "confidence_pct": confidence_pct,
                        }
                    )
                config["bl_view_rows"] = view_rows
                n_views = len(build_absolute_views_from_ui(view_rows))
                if n_views:
                    st.caption(f"{n_views} investor view(s) will be applied.")
                else:
                    st.caption(
                        "No investor views supplied; posterior equals the equal-weight "
                        "equilibrium prior."
                    )

        st.divider()
        st.subheader("Historical Backtest (optional)")
        config["run_backtest"] = st.checkbox("Run historical backtest", value=False)
        if config["run_backtest"]:
            config["backtest_training_window"] = st.number_input(
                "Training window (observations)",
                min_value=MIN_TRAINING_OBSERVATIONS,
                value=DEFAULT_BACKTEST_TRAINING_WINDOW,
                step=21,
                help="Trailing return observations used to estimate each rebalance "
                "(~3 trading years = 756).",
            )
            config["backtest_frequency_label"] = st.selectbox(
                "Rebalance frequency", BACKTEST_FREQUENCY_LABELS
            )
            config["backtest_holding_model_label"] = st.selectbox(
                "Holding model",
                HOLDING_MODEL_LABELS,
                help=(
                    "Buy and Hold: weights drift naturally with asset returns between "
                    "rebalances, then trade back to target (realistic, incurs turnover). "
                    "Constant Weight: weights are treated as a fixed daily exposure "
                    "(a simplified model; no turnover or cost, ever)."
                ),
            )
            config["backtest_transaction_cost_bps"] = st.number_input(
                "Transaction cost per 100% turnover (bps)",
                min_value=0.0,
                value=DEFAULT_TRANSACTION_COST_BPS,
                step=5.0,
                help=(
                    "A simplified proportional cost (10 bps = 0.10%), not a specific "
                    "broker's fee schedule. Example values: 5, 10, 20. Has no effect "
                    "under the Constant Weight model (which has no turnover)."
                ),
            )
            st.caption(
                "Strategies included: Equal Weight, Minimum Variance, Maximum Sharpe, Risk Parity. "
                "Each portfolio is estimated using only data available before its "
                "subsequent holding period, using the Estimation Settings selected above "
                "(Equal Weight does not use mu/Sigma and is unaffected by that choice)."
            )

        st.divider()
        st.subheader("Risk Analysis")
        config["risk_confidence_pct"] = st.selectbox(
            "Confidence Level",
            CONFIDENCE_LEVEL_PCT_OPTIONS,
            index=CONFIDENCE_LEVEL_PCT_OPTIONS.index(DEFAULT_CONFIDENCE_LEVEL_PCT),
            format_func=lambda v: f"{v:.0f}%",
            help="Shared across Historical, Parametric, and (if enabled) Monte Carlo "
            "VaR/CVaR below, so they stay directly comparable.",
        )
        config["run_monte_carlo"] = st.checkbox(
            "Run Monte Carlo Simulation",
            value=False,
            help="Not run automatically -- simulation uses the selected estimator's "
            "mu/Sigma to generate scenarios; it does not predict the future.",
        )
        if config["run_monte_carlo"]:
            with st.expander("Monte Carlo Settings"):
                config["mc_horizon_label"] = st.selectbox(
                    "Monte Carlo Horizon", MC_HORIZON_LABELS,
                    index=MC_HORIZON_LABELS.index(DEFAULT_MC_HORIZON_LABEL),
                )
                config["mc_initial_value"] = st.number_input(
                    "Initial Portfolio Value",
                    min_value=1.0,
                    value=DEFAULT_MC_INITIAL_VALUE,
                    step=1000.0,
                    help="Results scale proportionally -- percentage VaR/CVaR and "
                    "probability of loss are unaffected by this choice.",
                )
                config["mc_n_simulations"] = int(
                    st.number_input(
                        "Number of Simulations",
                        min_value=float(MIN_SIMULATIONS),
                        value=float(DEFAULT_MC_N_SIMULATIONS),
                        step=1000.0,
                    )
                )
                config["mc_use_fixed_seed"] = st.checkbox("Use a fixed random seed", value=False)
                if config["mc_use_fixed_seed"]:
                    config["mc_random_seed"] = int(
                        st.number_input("Random Seed", min_value=0, value=42, step=1)
                    )
                else:
                    config["mc_random_seed"] = None

    return config


def _render_results(
    result: OptimizationResult,
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    strategy: str,
    frontier: pd.DataFrame | None,
    min_variance_result: OptimizationResult | None,
    max_sharpe_result: OptimizationResult | None,
    data_source: str,
    n_raw_observations: int,
    comparison_summary: pd.DataFrame | None,
    comparison_weights: pd.DataFrame | None,
    estimated_parameters: EstimatedParameters,
    bl_details: BlackLittermanResult | None = None,
    risk_parity_details: RiskParityResult | None = None,
) -> None:
    """Render the optimization result: metrics, allocation, comparison, frontier, history, and data summary."""
    st.header("Portfolio Summary")
    st.caption(f"Estimator: {format_estimator_summary(estimated_parameters.metadata)}")
    col1, col2, col3 = st.columns(3)
    col1.metric("Expected Annual Return", f"{decimal_to_percent(result.expected_return):.1f}%")
    col2.metric("Annual Volatility", f"{decimal_to_percent(result.volatility):.1f}%")
    sharpe_display = f"{result.sharpe_ratio:.2f}" if result.sharpe_ratio is not None else "N/A"
    col3.metric("Sharpe Ratio", sharpe_display)

    st.header("Portfolio Allocation")
    display_weights = sort_weights_for_display(result.weights)
    col_table, col_chart = st.columns([1, 2])
    weights_table = (display_weights * 100).round(1).rename("Weight (%)").to_frame()
    col_table.dataframe(weights_table, width="stretch")
    col_chart.bar_chart(display_weights)

    if bl_details is not None:
        with st.expander("Black-Litterman Details"):
            st.caption(
                "Posterior expected returns are a MODEL OUTPUT under the stated "
                "assumptions -- not a prediction or guarantee."
            )
            detail_table = pd.DataFrame(
                {
                    "Prior (%)": (bl_details.prior_returns * 100).round(2),
                    "Posterior (%)": (bl_details.posterior_returns * 100).round(2),
                    "Difference (pp)": ((bl_details.posterior_returns - bl_details.prior_returns) * 100).round(2),
                }
            )
            st.dataframe(detail_table, width="stretch")
            if bl_details.metadata["n_views"] == 0:
                st.caption("No investor views supplied; posterior equals the equal-weight equilibrium prior.")

    if risk_parity_details is not None:
        st.header("Risk Contributions")
        st.caption(
            "Capital allocation is chosen so each asset contributes an approximately equal "
            "SHARE of total portfolio risk — not an equal capital weight. A binding maximum-"
            "weight constraint can prevent exact equality; the actual (possibly unequal) "
            "normalized risk contributions below are the real result, never assumed equal."
        )
        rc_table = pd.DataFrame(
            {
                "Weight (%)": (risk_parity_details.weights * 100).round(1),
                "Risk Contribution": risk_parity_details.risk_contributions.round(4),
                "Normalized Risk Contribution (%)": (
                    risk_parity_details.normalized_risk_contributions * 100
                ).round(1),
            }
        )
        col_rc_table, col_rc_chart = st.columns([1, 2])
        col_rc_table.dataframe(rc_table, width="stretch")
        col_rc_chart.bar_chart(risk_parity_details.normalized_risk_contributions)

    _render_strategy_comparison_section(comparison_summary, comparison_weights, strategy)

    _render_efficient_frontier_section(frontier, min_variance_result, max_sharpe_result, result, strategy)

    st.header("Historical Data")
    st.caption(
        "Normalized historical price (start = 100). This shows each asset's own price "
        "history — it is not optimized portfolio performance."
    )
    st.line_chart(normalize_prices_for_chart(prices))

    st.header("Data Summary")
    summary = build_data_summary(prices, returns, data_source=data_source, n_raw_observations=n_raw_observations)
    st.write(
        f"**Data source:** {summary['data_source']}  \n"
        f"**Instruments ({summary['n_instruments']}):** {', '.join(summary['assets'])}  \n"
        f"**Date range used:** {summary['first_date'].date()} to {summary['last_date'].date()}  \n"
        f"**Raw observations:** {summary['n_raw_observations']}  \n"
        f"**Aligned (common-date) observations:** {summary['n_price_observations']}  \n"
        f"**Return observations:** {summary['n_return_observations']}"
    )

    st.caption(
        "Optimized using historical data under the selected assumptions. "
        "Historical performance and model outputs do not guarantee future results."
    )


def _render_strategy_comparison_section(
    comparison_summary: pd.DataFrame | None,
    comparison_weights: pd.DataFrame | None,
    selected_strategy: str,
) -> None:
    """Render the Historical / In-Sample Strategy Comparison section.

    Explicitly NOT labeled a performance comparison, a winner, or a
    recommendation — see the module docstring in ``portfolio.comparison``.
    The user's own selected strategy is marked "Selected strategy" only;
    no strategy is ever called "best" or "recommended".
    """
    st.header("Strategy Comparison")
    st.caption(
        "Historical / in-sample strategy comparison: every value below is estimated from "
        "the same historical data used to optimize these portfolios. This is not a backtest "
        "and does not indicate future or out-of-sample performance."
    )

    if comparison_summary is None or comparison_weights is None:
        st.info("Strategy comparison unavailable for this configuration.")
        return

    display_summary = comparison_summary.copy()
    for column in ("Expected Return", "Volatility", "Max Asset Weight"):
        display_summary[column] = (display_summary[column] * 100).round(1)
    display_summary["Sharpe Ratio"] = display_summary["Sharpe Ratio"].apply(
        lambda value: round(value, 2) if pd.notna(value) else None
    )
    display_summary = display_summary.rename(
        columns={
            "Expected Return": "Expected Return (%)",
            "Volatility": "Volatility (%)",
            "Max Asset Weight": "Max Asset Weight (%)",
        }
    )
    display_summary.insert(
        0,
        "",
        ["Selected strategy" if name == selected_strategy else "" for name in display_summary.index],
    )
    st.dataframe(display_summary, width="stretch")

    st.plotly_chart(
        plot_strategy_comparison(comparison_summary, selected_strategy=selected_strategy),
        width="stretch",
    )

    with st.expander("Compare Portfolio Weights"):
        weights_pct = (comparison_weights * 100).round(1)
        st.dataframe(weights_pct.T, width="stretch")


def _render_efficient_frontier_section(
    frontier: pd.DataFrame | None,
    min_variance_result: OptimizationResult | None,
    max_sharpe_result: OptimizationResult | None,
    selected_result: OptimizationResult,
    strategy: str,
) -> None:
    """Render the Efficient Frontier chart, or a graceful fallback if it's unavailable."""
    st.header("Efficient Frontier")
    st.caption(
        "Feasible optimized risk/return combinations under the current assets and maximum-"
        "weight constraint. Changing the maximum weight changes this region. Minimum "
        "Variance and Maximum Sharpe are shown for reference; a Target Return portfolio "
        "lies approximately on the curve. Risk Parity, when selected, is shown only as a "
        "reference point — it is not a mean-variance optimization and generally does NOT "
        "lie on the frontier."
    )

    if frontier is None or min_variance_result is None or max_sharpe_result is None:
        st.info("Efficient frontier unavailable for this configuration.")
        return

    fig = plot_efficient_frontier(
        frontier,
        min_variance_point=(min_variance_result.volatility, min_variance_result.expected_return),
        max_sharpe_point=(max_sharpe_result.volatility, max_sharpe_result.expected_return),
        selected_point=(selected_result.volatility, selected_result.expected_return),
        selected_label=f"{strategy} Portfolio",
    )
    st.plotly_chart(fig, width="stretch")


def _render_backtest_section(
    backtest_results: dict[str, BacktestResult] | None,
    backtest_summary: pd.DataFrame | None,
    backtest_risk_summary: pd.DataFrame | None = None,
) -> None:
    """Render the Historical Backtest section: summary, chart, weights, turnover.

    This is a rolling OUT-OF-SAMPLE backtest — explicitly distinct from
    the Phase 8 in-sample Strategy Comparison section above it on the
    page. No ranking/"best" language; see module docstrings in
    ``backtesting.engine``/``portfolio.comparison`` for the distinction.
    Figures shown are NET of the configured transaction cost (gross
    figures remain available on each ``BacktestResult.gross_metrics``).
    """
    st.header("Historical Backtest")
    st.caption(
        "Rolling out-of-sample backtest: each portfolio is estimated using only data "
        "available before its subsequent holding period, then rebalanced back to target "
        "and re-estimated going forward. This is a historical simulation under the stated "
        "assumptions (fixed asset universe, a simplified proportional transaction-cost "
        "model) — not a guarantee or prediction of future performance."
    )

    if backtest_results is None or backtest_summary is None:
        st.info("Backtest unavailable for this configuration.")
        return

    any_result = next(iter(backtest_results.values()))
    st.caption(f"Estimator: {format_estimator_summary(any_result.estimator_metadata)}")

    display_summary = backtest_summary[
        [
            "net_cagr",
            "net_annualized_volatility",
            "net_sharpe_ratio",
            "net_sortino_ratio",
            "net_max_drawdown",
            "average_turnover_per_rebalance",
            "total_transaction_cost",
        ]
    ].copy()
    for column in (
        "net_cagr",
        "net_annualized_volatility",
        "net_max_drawdown",
        "average_turnover_per_rebalance",
        "total_transaction_cost",
    ):
        display_summary[column] = (display_summary[column] * 100).round(2)
    for column in ("net_sharpe_ratio", "net_sortino_ratio"):
        display_summary[column] = display_summary[column].apply(
            lambda value: round(value, 2) if pd.notna(value) else None
        )
    display_summary = display_summary.rename(
        columns={
            "net_cagr": "Net CAGR (%)",
            "net_annualized_volatility": "Net Volatility (%)",
            "net_sharpe_ratio": "Net Sharpe",
            "net_sortino_ratio": "Net Sortino",
            "net_max_drawdown": "Net Max Drawdown (%)",
            "average_turnover_per_rebalance": "Avg Turnover (%)",
            "total_transaction_cost": "Total Txn Cost (%)",
        }
    )
    st.dataframe(display_summary, width="stretch")

    st.caption("Net Out-of-Sample Performance (start = 1.0)")
    fig = plot_backtest_performance({name: r.net_cumulative_returns for name, r in backtest_results.items()})
    st.plotly_chart(fig, width="stretch")

    # Tabs, not a selectbox: a selectbox reruns the script, and results are only
    # rendered on the run triggered by the "Optimize Portfolio" click, so picking
    # a strategy would wipe the whole results page.
    with st.expander("Portfolio Weights Through Time"):
        st.caption("Target weights — chosen by the strategy at each rebalance.")
        for tab, result in zip(st.tabs(list(backtest_results)), backtest_results.values(), strict=True):
            with tab:
                st.dataframe((result.target_weight_history * 100).round(1), width="stretch")
                st.line_chart(result.target_weight_history)

    with st.expander("Rebalancing & Turnover"):
        for tab, result in zip(st.tabs(list(backtest_results)), backtest_results.values(), strict=True):
            with tab:
                turnover_table = pd.DataFrame(
                    {
                        "Turnover (%)": (result.turnover_history * 100).round(2),
                        "Transaction Cost (%)": (result.transaction_cost_history * 100).round(4),
                    }
                )
                st.dataframe(turnover_table, width="stretch")
                st.caption("Pre-trade (actual, drifted) weights entering each rebalance.")
                st.dataframe((result.actual_weight_history * 100).round(1), width="stretch")

    if backtest_risk_summary is not None:
        with st.expander("Backtest Risk (Historical VaR / CVaR on realized net returns)"):
            st.caption(
                "1-Day Historical VaR/CVaR applied directly to each strategy's realized "
                "NET out-of-sample daily returns -- a different, REALIZED-return-based "
                "risk measure from the forward-looking Monte Carlo simulation above; "
                "never used to adjust it."
            )
            display_risk = (backtest_risk_summary * 100).round(2)
            display_risk = display_risk.rename(
                columns={"historical_var": "Historical VaR (%)", "historical_cvar": "Historical CVaR (%)"}
            )
            st.dataframe(display_risk, width="stretch")


def _render_risk_analysis_section(
    risk_summary: dict[str, float] | None,
    confidence_level: float,
    monte_carlo_result: MonteCarloResult | None,
) -> None:
    """Render the Risk Analysis section: Historical, Parametric, and (optional) Monte Carlo risk.

    Keeps the three conceptually separate (never merged into one
    unexplained VaR number): Historical (realized empirical quantiles),
    Parametric (Normal-distribution assumption), and Monte Carlo
    (simulated scenarios) each get their own labeled subsection.
    """
    st.header("Risk Analysis")
    confidence_pct = decimal_to_percent(confidence_level)
    st.caption(
        "Analyzes the currently selected portfolio's historical fixed-weight return "
        "distribution -- not the same thing as the optional rolling out-of-sample backtest. "
        "VaR/CVaR are reported as positive loss magnitudes, not a worst-case guarantee."
    )

    if risk_summary is None:
        st.info("Risk analysis unavailable for this configuration.")
        return

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Historical Risk")
        st.metric(f"1-Day Historical VaR ({confidence_pct:.0f}%)", f"{risk_summary['historical_var'] * 100:.2f}%")
        st.metric(f"1-Day Historical CVaR ({confidence_pct:.0f}%)", f"{risk_summary['historical_cvar'] * 100:.2f}%")
        st.caption("Based on the historical fixed-weight return distribution of the selected portfolio.")
    with col2:
        st.subheader("Parametric Risk")
        st.metric(f"1-Day Gaussian VaR ({confidence_pct:.0f}%)", f"{risk_summary['gaussian_var'] * 100:.2f}%")
        st.metric(f"1-Day Gaussian CVaR ({confidence_pct:.0f}%)", f"{risk_summary['gaussian_cvar'] * 100:.2f}%")
        st.caption("Normal-distribution assumption -- not derived from realized historical returns.")

    if monte_carlo_result is None:
        return

    st.subheader("Monte Carlo Risk")
    metadata = monte_carlo_result.metadata
    st.caption(
        f"{metadata['n_simulations']:,} simulations over {metadata['horizon_days']} trading days, "
        "using the selected estimator's expected returns and covariance -- a model output under "
        "stated assumptions, not an objective probability."
    )
    mc_col1, mc_col2, mc_col3 = st.columns(3)
    mc_col1.metric("Median Terminal Value", f"{monte_carlo_result.median_terminal_value:,.2f}")
    mc_col2.metric("5th Percentile", f"{monte_carlo_result.percentile_5:,.2f}")
    mc_col3.metric("95th Percentile", f"{monte_carlo_result.percentile_95:,.2f}")

    mc_col4, mc_col5, mc_col6 = st.columns(3)
    mc_col4.metric(
        "Simulated Probability of Loss", f"{monte_carlo_result.probability_of_loss * 100:.1f}%",
        help="Simulated probability of ending below the initial value -- a model-based "
        "estimate under this simulation's assumptions, not a real-world probability.",
    )
    mc_col5.metric(f"Simulated VaR ({confidence_pct:.0f}%)", f"{monte_carlo_result.var * 100:.2f}%")
    mc_col6.metric(f"Simulated CVaR ({confidence_pct:.0f}%)", f"{monte_carlo_result.cvar * 100:.2f}%")

    st.caption("Terminal Portfolio Value Distribution")
    fig = plot_terminal_value_distribution(
        monte_carlo_result.terminal_values,
        metadata["initial_value"],
        monte_carlo_result.median_terminal_value,
        monte_carlo_result.percentile_5,
        monte_carlo_result.percentile_95,
    )
    st.plotly_chart(fig, width="stretch")

    if monte_carlo_result.paths is not None:
        with st.expander(f"Sample Simulated Paths (showing {monte_carlo_result.paths.shape[0]})"):
            fig_paths = plot_sample_wealth_paths(monte_carlo_result.paths, metadata["initial_value"])
            st.plotly_chart(fig_paths, width="stretch")


if __name__ == "__main__":
    main()
