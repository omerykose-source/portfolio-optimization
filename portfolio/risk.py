"""Portfolio risk analytics: VaR, CVaR, and Monte Carlo scenario simulation.

This module answers questions like "what loss threshold could be
exceeded only 5% of the time historically?" — it is RISK ANALYSIS, not
forecasting certainty. Every number here describes a model's output
under stated assumptions, never a guarantee about the future.

Architecture (kept deliberately separate from optimization):

    historical / estimated portfolio inputs
        -> portfolio.risk (this module)
        -> structured risk results
        -> visualization / Streamlit

``PortfolioOptimizer`` and ``portfolio.estimators`` know nothing about
this module, and this module never duplicates their math — it only ever
receives already-computed inputs (a return series, or an
expected-returns/covariance pair) and never re-estimates or re-optimizes
anything itself. This is also why ``simulate_portfolio_paths`` accepts
raw numerical ``expected_returns``/``covariance_matrix`` rather than an
estimator name: a future Black-Litterman posterior (or any other
estimator) can be passed straight in without this module changing at
all.

Three conceptually DIFFERENT risk estimates are provided, and must never
be merged into one unexplained number (see each section and the
Streamlit UI):

    Historical VaR/CVaR   -- empirical quantiles of a REALIZED return
                             series. No distributional assumption, but
                             entirely backward-looking.
    Parametric (Gaussian)  -- assumes periodic returns are Normally
    VaR/CVaR                distributed around a given mu/sigma. Exact,
                             closed-form, but only as good as that
                             Normal assumption.
    Monte Carlo             -- simulates many future scenarios from a
                             multivariate Normal return model built on a
                             given (expected_returns, covariance_matrix)
                             pair, then looks at the simulated terminal
                             distribution. A model output, not an
                             objective probability.

Sign convention (read this before using any function here): VaR and
CVaR are both returned as POSITIVE LOSS MAGNITUDES. A 95% VaR of 0.025
means "a 2.5% one-period loss threshold, exceeded (i.e. a worse loss
realized) only 5% of the time" — never returned as -0.025. If the
estimated loss quantile is not actually a loss (e.g. even the bad-tail
historical return was positive), VaR/CVaR are reported as exactly 0.0,
not a negative number — there is no "negative loss" in this convention.

Historical VaR/CVaR tail-inclusion rule (one deterministic convention,
tested): the VaR quantile threshold is included IN the loss tail used to
compute CVaR (i.e. the tail is ``{r : r <= quantile}``, not ``{r <
quantile}``). With this convention ``CVaR >= VaR`` holds for any finite
sample, by construction — see ``historical_cvar``'s docstring for why.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.stats import norm

from portfolio.metrics import validate_weights

MIN_SIMULATIONS = 100
DEFAULT_N_SIMULATIONS = 10_000
DEFAULT_HORIZON_DAYS = 252
DEFAULT_MAX_STORED_PATHS = 50

# Simple-return price dynamics make a single-period return of exactly
# -100% (total wipeout) the absolute floor; anything at or below that is
# economically impossible (it would imply zero or negative wealth, which
# a "return" on existing wealth cannot produce). This floor is applied
# to simulated ASSET returns only as a last-resort guard against a
# pathological draw -- see module docstring's "Monte Carlo model" note
# and ``simulate_portfolio_paths``.
MIN_SIMULATED_ASSET_RETURN = -0.999999


def _validate_confidence_level(confidence_level: float) -> None:
    if not np.isfinite(confidence_level) or not (0.0 < confidence_level < 1.0):
        raise ValueError(
            f"confidence_level must be finite and strictly between 0 and 1, got {confidence_level}."
        )


def _validate_return_series(returns: pd.Series | npt.ArrayLike) -> npt.NDArray[np.float64]:
    arr = returns.to_numpy(dtype=float) if isinstance(returns, pd.Series) else np.asarray(returns, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"returns must be one-dimensional, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError("returns is empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("returns contains NaN or infinite values.")
    return arr


def _validate_horizon_periods(horizon_periods: float) -> None:
    if not np.isfinite(horizon_periods) or horizon_periods <= 0 or horizon_periods != int(horizon_periods):
        raise ValueError(f"horizon_periods must be a positive integer, got {horizon_periods}.")


# ---------------------------------------------------------------------------
# Historical VaR / CVaR
# ---------------------------------------------------------------------------


def historical_var(returns: pd.Series | npt.ArrayLike, confidence_level: float = 0.95) -> float:
    """Historical (empirical) Value at Risk, as a positive loss magnitude.

        alpha = 1 - confidence_level
        q = quantile(returns, alpha)       # linear interpolation (numpy/pandas default)
        VaR = max(0.0, -q)

    ``q`` is the lower-tail empirical quantile: the threshold below which
    only ``alpha`` of the historical observations fall. See module
    docstring for the sign convention (always >= 0) and the tail
    inclusion rule (shared with ``historical_cvar``).

    This is intentionally ONE-PERIOD only (same period as ``returns``,
    e.g. daily if ``returns`` is daily) — see module docstring re:
    horizon scaling, which this function deliberately does NOT do
    (repeating a single historical return to approximate multi-day
    returns would pretend returns are independent in a way this function
    does not claim).

    Args:
        returns: A one-dimensional realized periodic return series (a
            ``pd.Series`` or array-like) — e.g. a fixed-weight historical
            portfolio return series from
            ``portfolio.metrics.historical_portfolio_returns``, or a
            backtest's realized net daily returns.
        confidence_level: Strictly between 0 and 1, e.g. 0.95.

    Returns:
        VaR as a positive decimal loss magnitude (e.g. 0.025 = 2.5%).

    Raises:
        ValueError: If ``returns`` is empty, not one-dimensional, or
            contains NaN/infinite values, or ``confidence_level`` is not
            strictly between 0 and 1.
    """
    _validate_confidence_level(confidence_level)
    arr = _validate_return_series(returns)
    alpha = 1.0 - confidence_level
    q = float(np.quantile(arr, alpha))
    return max(0.0, -q)


def historical_cvar(returns: pd.Series | npt.ArrayLike, confidence_level: float = 0.95) -> float:
    """Historical CVaR / Expected Shortfall, as a positive loss magnitude.

        alpha = 1 - confidence_level
        q = quantile(returns, alpha)
        tail = { r in returns : r <= q }     # threshold INCLUDED in the tail
        CVaR = max(0.0, -mean(tail))

    Because every value in ``tail`` is, by construction, <= ``q``,
    ``mean(tail) <= q`` always holds, which means ``-mean(tail) >= -q``
    always holds — so ``CVaR >= VaR`` (``historical_var``'s result)
    before AND after the ``max(0.0, ...)`` clamp, for any finite sample.
    This is not a separate check bolted on; it falls out of the tail
    being defined as "at or below the VaR threshold."

    Args:
        returns: Same contract as ``historical_var``.
        confidence_level: Strictly between 0 and 1.

    Returns:
        CVaR as a positive decimal loss magnitude.

    Raises:
        ValueError: Same as ``historical_var``.
    """
    _validate_confidence_level(confidence_level)
    arr = _validate_return_series(returns)
    alpha = 1.0 - confidence_level
    q = float(np.quantile(arr, alpha))
    tail = arr[arr <= q]
    # arr's own alpha-quantile is always <= itself, so at least one
    # observation (the one(s) at/below q) is always in `tail`; it cannot
    # be empty for a non-empty `arr`.
    return max(0.0, -float(tail.mean()))


# ---------------------------------------------------------------------------
# Parametric (Gaussian) VaR / CVaR
# ---------------------------------------------------------------------------


def _scale_to_horizon(mu_periodic: float, sigma_periodic: float, horizon_periods: float) -> tuple[float, float]:
    """IID-Normal horizon scaling: mu_h = mu*h, sigma_h = sigma*sqrt(h).

    An approximation relying on returns being independent and
    identically distributed period-to-period — reasonable for a rough
    multi-period Normal approximation, but never applied to Historical
    VaR/CVaR (see module docstring) where it would misrepresent actual
    historical dependence/autocorrelation as if it were absent.
    """
    return mu_periodic * horizon_periods, sigma_periodic * np.sqrt(horizon_periods)


def gaussian_var(
    mu_periodic: float,
    sigma_periodic: float,
    confidence_level: float = 0.95,
    horizon_periods: float = 1,
) -> float:
    """Parametric (variance-covariance / Gaussian) VaR, as a positive loss magnitude.

    Assumes the (possibly horizon-scaled) periodic return is Normally
    distributed: ``R ~ N(mu_h, sigma_h^2)``. The lower ``alpha``-quantile
    of this distribution is:

        alpha = 1 - confidence_level
        z = norm.ppf(alpha)               # negative for confidence_level > 0.5
        q = mu_h + z * sigma_h
        VaR = max(0.0, -q)

    See ``_scale_to_horizon`` for ``mu_h``/``sigma_h`` and the IID-Normal
    assumption it relies on.

    Args:
        mu_periodic: Expected PERIODIC portfolio return (not annualized
            unless the period itself is a year), same period as
            ``sigma_periodic``.
        sigma_periodic: Periodic portfolio volatility (standard
            deviation). Must be finite and >= 0 (0 is valid: a
            deterministic/zero-volatility portfolio).
        confidence_level: Strictly between 0 and 1.
        horizon_periods: Number of periods to scale to (see module
            docstring, section on horizon scaling). Must be a positive
            integer. Defaults to 1 (no scaling).

    Returns:
        VaR as a positive decimal loss magnitude.

    Raises:
        ValueError: If ``sigma_periodic`` is not finite or negative,
            ``mu_periodic`` is not finite, ``confidence_level`` is not
            strictly between 0 and 1, or ``horizon_periods`` is not a
            positive integer.
    """
    _validate_confidence_level(confidence_level)
    _validate_horizon_periods(horizon_periods)
    if not np.isfinite(mu_periodic):
        raise ValueError(f"mu_periodic must be finite, got {mu_periodic}.")
    if not np.isfinite(sigma_periodic) or sigma_periodic < 0:
        raise ValueError(f"sigma_periodic must be finite and >= 0, got {sigma_periodic}.")

    mu_h, sigma_h = _scale_to_horizon(mu_periodic, sigma_periodic, horizon_periods)
    alpha = 1.0 - confidence_level
    z = norm.ppf(alpha)
    q = mu_h + z * sigma_h
    return max(0.0, -float(q))


def gaussian_cvar(
    mu_periodic: float,
    sigma_periodic: float,
    confidence_level: float = 0.95,
    horizon_periods: float = 1,
) -> float:
    """Parametric (Gaussian) CVaR / Expected Shortfall, as a positive loss magnitude.

    Uses the closed-form Normal expected-shortfall formula (not Monte
    Carlo), consistent with the same ``N(mu_h, sigma_h^2)`` model as
    ``gaussian_var``:

        alpha = 1 - confidence_level
        z = norm.ppf(alpha)
        expected_shortfall = mu_h - sigma_h * norm.pdf(z) / alpha   # E[R | R <= q]
        CVaR = max(0.0, -expected_shortfall)

    ``expected_shortfall`` is the mean of the outcomes at or below the
    VaR quantile ``q``, so ``expected_shortfall < q`` for any
    ``sigma_h > 0`` (equal when ``sigma_h == 0``, the deterministic
    case). Hence ``CVaR >= VaR``, strictly so whenever ``sigma_h > 0``
    and CVaR is not clamped to 0.

    Args:
        mu_periodic, sigma_periodic, confidence_level, horizon_periods:
            Same contract as ``gaussian_var``.

    Returns:
        CVaR as a positive decimal loss magnitude.

    Raises:
        ValueError: Same as ``gaussian_var``.
    """
    _validate_confidence_level(confidence_level)
    _validate_horizon_periods(horizon_periods)
    if not np.isfinite(mu_periodic):
        raise ValueError(f"mu_periodic must be finite, got {mu_periodic}.")
    if not np.isfinite(sigma_periodic) or sigma_periodic < 0:
        raise ValueError(f"sigma_periodic must be finite and >= 0, got {sigma_periodic}.")

    mu_h, sigma_h = _scale_to_horizon(mu_periodic, sigma_periodic, horizon_periods)
    alpha = 1.0 - confidence_level
    z = norm.ppf(alpha)
    expected_shortfall = mu_h - sigma_h * norm.pdf(z) / alpha
    return max(0.0, -float(expected_shortfall))


# ---------------------------------------------------------------------------
# Monte Carlo scenario simulation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MonteCarloResult:
    """Result of ``simulate_portfolio_paths``.

    Attributes:
        terminal_values: Array of shape ``(n_simulations,)`` — simulated
            portfolio value at the end of the horizon, for every
            simulation (not capped — always the full count).
        paths: Array of shape ``(min(n_simulations, max_stored_paths),
            horizon_days + 1)`` — a CAPPED sample of full wealth paths
            (including day 0 = ``initial_value``), for visualization
            only. ``None`` if ``store_paths=False``. Deliberately capped
            independently of ``n_simulations`` so a 10,000+ simulation
            run doesn't store a memory-heavy full path array by default.
        probability_of_loss: ``P(terminal_value < initial_value)``,
            estimated from ``terminal_values`` — a decimal in [0, 1].
            Describes this simulation's outcome distribution under its
            stated assumptions, not an objective future probability.
        median_terminal_value / percentile_5 / percentile_95: Terminal
            value distribution summary (same units as ``initial_value``).
        var / cvar: Simulated VaR/CVaR AT ``metadata["confidence_level"]``,
            computed from the TERMINAL RETURN distribution
            (``terminal_values / initial_value - 1``, via
            ``historical_var``/``historical_cvar`` — reused, not
            duplicated), as positive decimal loss magnitudes. This is a
            terminal-return-distribution VaR/CVaR, NOT a maximum-drawdown
            statistic — the two must not be conflated (see module
            docstring).
        metadata: Configuration used to produce this result — keys
            "horizon_days", "n_simulations", "initial_value",
            "random_seed", "confidence_level", "periods_per_year",
            "return_distribution", "min_simulated_asset_return".
    """

    terminal_values: npt.NDArray[np.float64]
    paths: npt.NDArray[np.float64] | None
    probability_of_loss: float
    median_terminal_value: float
    percentile_5: float
    percentile_95: float
    var: float
    cvar: float
    metadata: dict[str, object] = field(default_factory=dict)


def _validate_simulation_inputs(
    mu_arr: npt.NDArray[np.float64],
    sigma_arr: npt.NDArray[np.float64],
    n_simulations: int,
    horizon_days: int,
    initial_value: float,
) -> None:
    if mu_arr.ndim != 1:
        raise ValueError(f"expected_returns must be one-dimensional, got shape {mu_arr.shape}.")
    if not np.all(np.isfinite(mu_arr)):
        raise ValueError("expected_returns contains NaN or infinite values.")
    if sigma_arr.ndim != 2 or sigma_arr.shape[0] != sigma_arr.shape[1]:
        raise ValueError(f"covariance_matrix must be a square 2D matrix, got shape {sigma_arr.shape}.")
    if sigma_arr.shape[0] != mu_arr.shape[0]:
        raise ValueError(
            f"expected_returns has {mu_arr.shape[0]} asset(s) but covariance_matrix is "
            f"{sigma_arr.shape[0]}x{sigma_arr.shape[0]}; dimensions must match."
        )
    if not np.all(np.isfinite(sigma_arr)):
        raise ValueError("covariance_matrix contains NaN or infinite values.")
    if not np.allclose(sigma_arr, sigma_arr.T):
        raise ValueError("covariance_matrix must be symmetric.")
    if n_simulations < MIN_SIMULATIONS or n_simulations != int(n_simulations):
        raise ValueError(f"n_simulations must be an integer >= {MIN_SIMULATIONS}, got {n_simulations}.")
    if horizon_days <= 0 or horizon_days != int(horizon_days):
        raise ValueError(f"horizon_days must be a positive integer, got {horizon_days}.")
    if not np.isfinite(initial_value) or initial_value <= 0:
        raise ValueError(f"initial_value must be finite and positive, got {initial_value}.")


def simulate_portfolio_paths(
    expected_returns: pd.Series | npt.ArrayLike,
    covariance_matrix: pd.DataFrame | npt.ArrayLike,
    weights: pd.Series | npt.ArrayLike,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    n_simulations: int = DEFAULT_N_SIMULATIONS,
    initial_value: float = 1.0,
    random_seed: int | None = None,
    periods_per_year: int = 252,
    confidence_level: float = 0.95,
    store_paths: bool = True,
    max_stored_paths: int = DEFAULT_MAX_STORED_PATHS,
) -> MonteCarloResult:
    """Simulate correlated portfolio wealth paths — a SCENARIO GENERATOR, not a forecast.

    Model and trade-off (read before relying on this): simulated DAILY
    ASSET returns are drawn from a multivariate NORMAL distribution
    (simple returns, matching this project's convention everywhere
    else — ``portfolio.metrics``/``portfolio.estimators`` are all
    simple-return-based), using ``rng.multivariate_normal`` so
    correlations from ``covariance_matrix`` are honored (assets are
    NEVER simulated independently). The alternative — simulating LOG
    returns, which naturally keeps wealth positive without any clipping —
    was considered, but converting a full annual covariance MATRIX into
    exact lognormal parameters requires a correlation-structure
    conversion that is easy to get subtly wrong and adds real ambiguity
    for a multi-asset portfolio (the per-asset moment-matching formula
    does not simply extend to off-diagonal terms). Given this project's
    existing simple-return convention throughout, the simpler
    multivariate-Normal-simple-return model was chosen instead, with one
    explicit, documented, and TESTED guard: a simulated single-day asset
    return at or below ``MIN_SIMULATED_ASSET_RETURN`` (-99.9999%) is
    floored there before computing the portfolio return, since a simple
    return at or below -100% would otherwise imply zero/negative wealth
    (mathematically impossible for a return ON existing wealth). For
    realistic daily volatility inputs this floor is inert — see
    ``test_extreme_volatility_triggers_asset_return_floor``.

    Portfolio weights are a SIMULATION INPUT, not something optimized
    inside each scenario — this function never calls
    ``PortfolioOptimizer``. ``expected_returns``/``covariance_matrix``
    are likewise plain numerical inputs: this function has no idea which
    estimator (historical mean, EWMA, sample, Ledoit-Wolf, or, later, a
    Black-Litterman posterior) produced them, and never re-estimates
    anything itself.

    Mechanics:
        1. ``mu_daily = expected_returns / periods_per_year``,
           ``sigma_daily = covariance_matrix / periods_per_year`` (simple
           scaling, matching this project's existing annualization
           convention in reverse).
        2. Draw ``asset_returns`` of shape
           ``(n_simulations, horizon_days, n_assets)`` from
           ``rng.multivariate_normal(mu_daily, sigma_daily, size=(n_simulations, horizon_days))``
           — one call, fully vectorized (no Python loop over simulations
           or days).
        3. Floor at ``MIN_SIMULATED_ASSET_RETURN``, then
           ``portfolio_returns = asset_returns @ weights``, shape
           ``(n_simulations, horizon_days)``.
        4. ``wealth = initial_value * cumprod(1 + portfolio_returns, axis=1)``;
           ``terminal_values = wealth[:, -1]``.

    Reproducibility: uses ``np.random.default_rng(random_seed)`` (never
    global NumPy random state) — the same ``random_seed`` with the same
    inputs always reproduces identical ``terminal_values``.

    Args:
        expected_returns: ANNUAL expected returns, length n_assets (same
            basis ``PortfolioOptimizer`` uses).
        covariance_matrix: ANNUAL covariance matrix, n_assets x n_assets,
            symmetric.
        weights: Portfolio weights, length n_assets, summing to ~1,
            long-only in practice (not re-validated against
            ``max_weight`` here — that was already enforced when the
            weights were chosen).
        horizon_days: Simulation horizon in trading days. Positive
            integer. Default 252 (~1 year).
        n_simulations: Number of scenarios. Integer >= ``MIN_SIMULATIONS``
            (100). Default 10,000.
        initial_value: Starting portfolio value. Must be positive.
            Results scale proportionally with this value (see
            ``test_scale_invariance_of_terminal_value_quantiles``).
        random_seed: Seed for ``np.random.default_rng``. ``None`` means
            a fresh, non-reproducible seed.
        periods_per_year: Trading periods per year, for annual-to-daily
            scaling. Default 252.
        confidence_level: Strictly between 0 and 1, used for the
            reported simulated VaR/CVaR. Default 0.95.
        store_paths: If ``True`` (default), keep a capped sample of full
            wealth paths in the result for visualization. If ``False``,
            ``MonteCarloResult.paths`` is ``None``.
        max_stored_paths: Maximum number of full paths to retain when
            ``store_paths=True`` — independent of ``n_simulations``, so
            a 10,000-simulation run does not store a 10,000 x
            (horizon_days+1) array by default.

    Returns:
        A ``MonteCarloResult``.

    Raises:
        ValueError: If any input fails validation (see
            ``_validate_simulation_inputs`` and ``validate_weights``).
    """
    mu_arr = np.asarray(expected_returns, dtype=float)
    sigma_arr = np.asarray(covariance_matrix, dtype=float)
    _validate_simulation_inputs(mu_arr, sigma_arr, n_simulations, horizon_days, initial_value)
    _validate_confidence_level(confidence_level)
    w = validate_weights(weights, n_assets=mu_arr.shape[0])

    n_simulations = int(n_simulations)
    horizon_days = int(horizon_days)

    mu_daily = mu_arr / periods_per_year
    sigma_daily = sigma_arr / periods_per_year

    rng = np.random.default_rng(random_seed)
    asset_returns = rng.multivariate_normal(mu_daily, sigma_daily, size=(n_simulations, horizon_days))
    asset_returns = np.maximum(asset_returns, MIN_SIMULATED_ASSET_RETURN)

    portfolio_returns = asset_returns @ w  # shape (n_simulations, horizon_days)
    wealth = initial_value * np.cumprod(1.0 + portfolio_returns, axis=1)
    terminal_values = wealth[:, -1]

    terminal_returns = terminal_values / initial_value - 1.0
    var = historical_var(terminal_returns, confidence_level=confidence_level)
    cvar = historical_cvar(terminal_returns, confidence_level=confidence_level)

    percentile_5, median, percentile_95 = np.percentile(terminal_values, [5, 50, 95])

    paths: npt.NDArray[np.float64] | None = None
    if store_paths:
        n_stored = min(n_simulations, max_stored_paths)
        initial_column = np.full((n_stored, 1), initial_value)
        paths = np.concatenate([initial_column, wealth[:n_stored]], axis=1)

    metadata: dict[str, object] = {
        "horizon_days": horizon_days,
        "n_simulations": n_simulations,
        "initial_value": initial_value,
        "random_seed": random_seed,
        "confidence_level": confidence_level,
        "periods_per_year": periods_per_year,
        "return_distribution": "simple_return_multivariate_normal",
        "min_simulated_asset_return": MIN_SIMULATED_ASSET_RETURN,
    }

    return MonteCarloResult(
        terminal_values=terminal_values,
        paths=paths,
        probability_of_loss=float(np.mean(terminal_values < initial_value)),
        median_terminal_value=float(median),
        percentile_5=float(percentile_5),
        percentile_95=float(percentile_95),
        var=var,
        cvar=cvar,
        metadata=metadata,
    )
