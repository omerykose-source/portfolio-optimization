"""Parameter estimation layer: turns periodic returns into (mu, Sigma).

This module exists to separate ESTIMATION (how expected returns and
covariance are inferred from historical data) from OPTIMIZATION (what to
do with a given expected-return/covariance pair). ``portfolio.optimizer``
knows nothing about any of this — it only ever receives an already-built
``expected_returns``/``covariance_matrix`` pair:

    historical returns
           |
           v
    estimation layer (this module)
           |
           v
    mu + Sigma
           |
           v
    PortfolioOptimizer

Two independent choices are offered on each side:

    Expected returns:  "historical_mean"    (RETURN_ESTIMATOR_HISTORICAL_MEAN)
                        "ewma"               (RETURN_ESTIMATOR_EWMA)
                        "black_litterman"    (RETURN_ESTIMATOR_BLACK_LITTERMAN)

    Covariance:         "sample"           (COVARIANCE_ESTIMATOR_SAMPLE)
                         "ledoit_wolf"      (COVARIANCE_ESTIMATOR_LEDOIT_WOLF)

Black-Litterman (``portfolio.black_litterman``) is a THIRD expected-return
option, not a separate pipeline: it still produces a plain ``pd.Series``
of annualized expected returns, using whichever covariance
(Sample/Ledoit-Wolf) was selected — see ``estimate_parameters``'s
docstring for exactly how the two layers connect.

The defaults (``historical_mean`` + ``sample``) are, by construction,
numerically IDENTICAL to this project's pre-Phase-11 behavior: both
``historical_mean_returns`` and ``sample_covariance`` are thin wrappers
around ``portfolio.metrics.annualized_return``/``covariance_matrix`` —
never a numerically different duplicate implementation.

Why shrinkage exists: a sample covariance matrix estimated from a short
history, a relatively large number of assets, or highly correlated
assets can be noisy and poorly conditioned (eigenvalues close to zero,
estimation error amplified by the optimizer). Ledoit-Wolf shrinkage
pulls the sample covariance toward a structured target to reduce that
estimation error. This is a STABILITY property of the estimate, not a
claim that it produces better investment performance — see README.

Why EWMA exists: the historical arithmetic mean weights every
observation in the window equally, so a regime change late in the
window is diluted by everything before it. An exponentially weighted
mean weights recent observations more heavily, by design, at the cost
of being more sensitive to short-term noise.

Convention: all functions here operate on SIMPLE periodic returns (the
project's default convention, e.g. ``portfolio.metrics.simple_returns``)
and annualize by the same ARITHMETIC scaling used throughout
``portfolio.metrics`` (``periodic_value * periods_per_year``), never by
compounding. Passing log returns is not rejected (there is nothing
return-estimation-specific that would detect it), but doing so silently
changes what "simple scaling" means — don't mix the two.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from portfolio.black_litterman import (
    DEFAULT_RISK_AVERSION,
    DEFAULT_TAU,
    View,
    black_litterman_posterior_returns,
)
from portfolio.metrics import annualized_return, covariance_matrix

RETURN_ESTIMATOR_HISTORICAL_MEAN = "historical_mean"
RETURN_ESTIMATOR_EWMA = "ewma"
RETURN_ESTIMATOR_BLACK_LITTERMAN = "black_litterman"
RETURN_ESTIMATORS = (RETURN_ESTIMATOR_HISTORICAL_MEAN, RETURN_ESTIMATOR_EWMA, RETURN_ESTIMATOR_BLACK_LITTERMAN)

COVARIANCE_ESTIMATOR_SAMPLE = "sample"
COVARIANCE_ESTIMATOR_LEDOIT_WOLF = "ledoit_wolf"
COVARIANCE_ESTIMATORS = (COVARIANCE_ESTIMATOR_SAMPLE, COVARIANCE_ESTIMATOR_LEDOIT_WOLF)

# Primary public EWMA parameter: span (not halflife/com/alpha). Follows
# pandas' own convention (``DataFrame.ewm(span=...)``); 60 is a loose,
# pragmatic default (~3 trading months) with no claim of optimality.
DEFAULT_EWMA_SPAN = 60.0


def _validate_returns_input(returns: pd.DataFrame) -> None:
    """Reject empty/NaN/infinite returns. Never silently fills gaps."""
    if returns.empty:
        raise ValueError("returns is empty.")
    if not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError(
            "returns contains NaN or infinite values; estimators do not silently fill "
            "gaps -- clean/align prices upstream (e.g. data.preprocessing)."
        )


def _validate_periods_per_year(periods_per_year: float) -> None:
    if not np.isfinite(periods_per_year) or periods_per_year <= 0:
        raise ValueError(f"periods_per_year must be finite and positive, got {periods_per_year}.")


def _validate_span(span: float) -> None:
    if not np.isfinite(span):
        raise ValueError(f"span must be finite, got {span}.")
    if span <= 1:
        raise ValueError(f"span must be > 1, got {span}.")


# ---------------------------------------------------------------------------
# Expected-return estimators
# ---------------------------------------------------------------------------


def historical_mean_returns(returns: pd.DataFrame, periods_per_year: int = 252) -> pd.Series:
    """Historical arithmetic mean expected return: mean(periodic_return) * periods_per_year.

    This is the project's existing baseline estimator, reused exactly
    (not reimplemented) via ``portfolio.metrics.annualized_return`` — see
    module docstring. It describes the sample passed in; it is not a
    forecast.

    Args:
        returns: Periodic (e.g. daily) simple returns, one column per asset.
        periods_per_year: Return periods per year. Must be positive.

    Returns:
        Series of annualized expected returns, indexed by asset.

    Raises:
        ValueError: If ``returns`` is empty, contains NaN/infinite
            values, or ``periods_per_year`` is not positive.
    """
    _validate_returns_input(returns)
    _validate_periods_per_year(periods_per_year)
    return annualized_return(returns, periods_per_year=periods_per_year)


def ewma_returns(
    returns: pd.DataFrame, span: float = DEFAULT_EWMA_SPAN, periods_per_year: int = 252
) -> pd.Series:
    """Exponentially weighted expected return: EWMA(periodic_return) * periods_per_year.

    Recent observations receive more weight than older ones. Computed as
    ``returns.ewm(span=span, adjust=True).mean().iloc[-1]`` per asset,
    then annualized by the same simple/arithmetic scaling as every other
    estimator in this module (``periodic_mean * periods_per_year`` — NOT
    compounded).

    ``adjust=True`` (pandas' own default) is used explicitly: it
    normalizes by the sum of weights actually available so far, so the
    estimate at the end of a finite window isn't biased by the
    start-up/warm-up effect a naive exponential recursion would have.

    ``span`` is the single public tuning knob (pandas' ``span``
    convention: ``alpha = 2 / (span + 1)``), deliberately chosen over
    ``halflife``/``com``/``alpha`` to keep one explicit, documented
    parameter rather than four equivalent ones.

    This function assumes ``returns`` are SIMPLE periodic returns, the
    same convention as the rest of this module — it does not detect or
    convert from log returns.

    Args:
        returns: Periodic simple returns, one column per asset.
        span: EWMA span, must be > 1 (``span=1`` degenerates to using
            only the most recent observation).
        periods_per_year: Return periods per year. Must be positive.

    Returns:
        Series of annualized EWMA expected returns, indexed by asset.

    Raises:
        ValueError: If ``returns`` is empty or contains NaN/infinite
            values, ``span`` is not finite or <= 1, or
            ``periods_per_year`` is not positive.
    """
    _validate_returns_input(returns)
    _validate_span(span)
    _validate_periods_per_year(periods_per_year)
    periodic_ewma = returns.ewm(span=span, adjust=True).mean().iloc[-1]
    return periodic_ewma * periods_per_year


# ---------------------------------------------------------------------------
# Covariance estimators
# ---------------------------------------------------------------------------


def sample_covariance(returns: pd.DataFrame, periods_per_year: int = 252) -> pd.DataFrame:
    """Annualized sample covariance: this project's existing baseline estimator.

    A thin wrapper around ``portfolio.metrics.covariance_matrix`` (ddof=1)
    — reused exactly, never a numerically different duplicate. Verified
    identical to that function within tests (no subtle ddof change).

    Args:
        returns: Periodic simple returns, one column per asset.
        periods_per_year: Return periods per year. Must be positive.

    Returns:
        Annualized covariance matrix, assets x assets, with matching
        asset labels on both index and columns.

    Raises:
        ValueError: If ``returns`` is empty, contains NaN/infinite
            values, or ``periods_per_year`` is not positive.
    """
    _validate_returns_input(returns)
    _validate_periods_per_year(periods_per_year)
    return covariance_matrix(returns, periods_per_year=periods_per_year)


def ledoit_wolf_covariance(returns: pd.DataFrame, periods_per_year: int = 252) -> pd.DataFrame:
    """Ledoit-Wolf shrinkage covariance, annualized.

    Shrinks the sample covariance toward a structured target to reduce
    estimation error (see module docstring for why) using
    ``sklearn.covariance.LedoitWolf`` — the shrinkage estimator itself is
    not reimplemented here.

        annualized_covariance = LedoitWolf().fit(periodic_returns).covariance_ * periods_per_year

    Does not claim to always produce better investment performance than
    sample covariance — only improved estimation stability/conditioning
    in general, and specifically for the fixtures this project's test
    suite constructs.

    Args:
        returns: Periodic simple returns, one column per asset.
        periods_per_year: Return periods per year. Must be positive.

    Returns:
        Annualized covariance matrix, assets x assets, as a
        ``pd.DataFrame`` whose index and columns both exactly match
        ``returns.columns`` in the same order.

    Raises:
        ValueError: If ``returns`` is empty, contains NaN/infinite
            values, or ``periods_per_year`` is not positive.
    """
    _validate_returns_input(returns)
    _validate_periods_per_year(periods_per_year)
    estimator = LedoitWolf().fit(returns.to_numpy(dtype=float))
    annualized = estimator.covariance_ * periods_per_year
    return pd.DataFrame(annualized, index=returns.columns, columns=returns.columns)


# ---------------------------------------------------------------------------
# Unified orchestration API
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EstimatedParameters:
    """Result of ``estimate_parameters``: an (mu, Sigma) pair plus provenance.

    Attributes:
        expected_returns: Annualized expected returns, indexed by asset.
        covariance_matrix: Annualized covariance matrix, assets x assets.
        metadata: Small dict describing how these were produced — keys
            "return_method", "covariance_method", "periods_per_year",
            and "ewma_span" (only present when
            ``return_method == RETURN_ESTIMATOR_EWMA``). Deliberately
            does NOT retain the raw ``returns`` that produced it.
    """

    expected_returns: pd.Series
    covariance_matrix: pd.DataFrame
    metadata: dict[str, object] = field(default_factory=dict)


def estimate_parameters(
    returns: pd.DataFrame,
    return_method: str = RETURN_ESTIMATOR_HISTORICAL_MEAN,
    covariance_method: str = COVARIANCE_ESTIMATOR_SAMPLE,
    periods_per_year: int = 252,
    ewma_span: float = DEFAULT_EWMA_SPAN,
    risk_aversion: float = DEFAULT_RISK_AVERSION,
    tau: float = DEFAULT_TAU,
    market_weights: pd.Series | None = None,
    views: list[View] | None = None,
    risk_free_rate: float = 0.0,
) -> EstimatedParameters:
    """Estimate (mu, Sigma) from periodic returns using the selected estimators.

    The single entry point ``PortfolioOptimizer`` callers should use
    instead of calling ``portfolio.metrics.annualized_return``/
    ``covariance_matrix`` (or the estimator functions above) directly in
    three different places (current optimization, efficient frontier,
    strategy comparison, backtesting) — see README "Parameter Estimation".

    Defaults (``historical_mean`` + ``sample``) reproduce this project's
    pre-Phase-11 behavior exactly.

    When ``return_method == RETURN_ESTIMATOR_BLACK_LITTERMAN``, the
    COVARIANCE computed by ``covariance_method`` (Sample or Ledoit-Wolf)
    is used for BOTH the usual ``EstimatedParameters.covariance_matrix``
    AND as Black-Litterman's own ``covariance_matrix`` input (for the
    equilibrium prior and every view's uncertainty) — see
    ``portfolio.black_litterman``. No second, unrelated covariance
    matrix is ever computed inside Black-Litterman.

    Args:
        returns: Periodic simple returns, one column per asset.
        return_method: One of ``RETURN_ESTIMATORS``.
        covariance_method: One of ``COVARIANCE_ESTIMATORS``.
        periods_per_year: Return periods per year. Must be positive.
        ewma_span: EWMA span, only used when
            ``return_method == RETURN_ESTIMATOR_EWMA`` (see ``ewma_returns``).
        risk_aversion: Black-Litterman risk-aversion (delta), only used
            when ``return_method == RETURN_ESTIMATOR_BLACK_LITTERMAN``
            (see ``portfolio.black_litterman.black_litterman_posterior_returns``).
        tau: Black-Litterman tau, only used when
            ``return_method == RETURN_ESTIMATOR_BLACK_LITTERMAN``.
        market_weights: Black-Litterman equilibrium/market weights, or
            ``None`` for the Equal-Weight Equilibrium Prior. Only used
            when ``return_method == RETURN_ESTIMATOR_BLACK_LITTERMAN``.
        views: Black-Litterman investor views (``AbsoluteView``/
            ``RelativeView``), or ``None``/``[]`` for no views. Only
            used when ``return_method == RETURN_ESTIMATOR_BLACK_LITTERMAN``.
        risk_free_rate: Annual decimal risk-free rate added to the
            Black-Litterman equilibrium prior, so its returns are total
            returns like every other estimator's. Only used when
            ``return_method == RETURN_ESTIMATOR_BLACK_LITTERMAN``.

    Returns:
        ``EstimatedParameters``.

    Raises:
        ValueError: If ``return_method``/``covariance_method`` is not
            recognized, or any underlying estimator call raises (empty/
            NaN/infinite ``returns``, invalid ``ewma_span``/
            ``periods_per_year``, or — for Black-Litterman — invalid
            ``risk_aversion``/``tau``/``market_weights``/``views``).
    """
    if return_method not in RETURN_ESTIMATORS:
        raise ValueError(f"Unknown return_method {return_method!r}; expected one of {RETURN_ESTIMATORS}.")
    if covariance_method not in COVARIANCE_ESTIMATORS:
        raise ValueError(
            f"Unknown covariance_method {covariance_method!r}; expected one of {COVARIANCE_ESTIMATORS}."
        )

    if covariance_method == COVARIANCE_ESTIMATOR_SAMPLE:
        sigma = sample_covariance(returns, periods_per_year=periods_per_year)
    else:
        sigma = ledoit_wolf_covariance(returns, periods_per_year=periods_per_year)

    metadata: dict[str, object] = {
        "return_method": return_method,
        "covariance_method": covariance_method,
        "periods_per_year": periods_per_year,
    }

    if return_method == RETURN_ESTIMATOR_HISTORICAL_MEAN:
        mu = historical_mean_returns(returns, periods_per_year=periods_per_year)
    elif return_method == RETURN_ESTIMATOR_EWMA:
        mu = ewma_returns(returns, span=ewma_span, periods_per_year=periods_per_year)
        metadata["ewma_span"] = ewma_span
    else:
        bl_result = black_litterman_posterior_returns(
            sigma,
            market_weights=market_weights,
            risk_aversion=risk_aversion,
            tau=tau,
            views=views,
            risk_free_rate=risk_free_rate,
        )
        mu = bl_result.posterior_returns
        metadata.update(bl_result.metadata)

    return EstimatedParameters(expected_returns=mu, covariance_matrix=sigma, metadata=metadata)
