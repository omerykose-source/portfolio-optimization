"""Return, risk, and portfolio-level metrics — implemented from first principles.

No high-level portfolio optimization library is used anywhere in this
module; portfolio-level formulas are explicit NumPy linear algebra:

    Portfolio expected return:  E(Rp) = w.T @ mu
    Portfolio variance:         Var(Rp) = w.T @ Sigma @ w
    Portfolio volatility:       sigma_p = sqrt(w.T @ Sigma @ w)
    Sharpe ratio:                (E(Rp) - risk_free_rate) / sigma_p
    Sortino ratio:                (annualized_return - annualized_target) / annualized_downside_deviation

Annualization convention (read this before combining functions):
    - Functions named ``simple_returns`` / ``log_returns`` operate on
      prices and return *periodic* returns (whatever period the input
      prices are sampled at — daily, weekly, ...).
    - Functions prefixed ``annualized_`` (and ``covariance_matrix``,
      which is annualized despite the name) take periodic returns in and
      scale them to an annual basis using ``periods_per_year`` — by
      simple/arithmetic scaling (``mean * N``, ``std * sqrt(N)``), never
      by compounding.
    - ``sample_covariance_matrix`` and ``correlation_matrix`` are NOT
      annualized — they describe the periodic return series as given.
    - ``risk_free_rate`` in ``sharpe_ratio`` is an annual decimal rate
      (e.g. 0.03 = 3%/year). ``sortino_ratio`` does NOT take a
      risk-free rate — it benchmarks both excess return and downside
      risk against the same ``target_return_per_period`` (a minimum
      acceptable return / MAR) instead. Mixing an annual risk-free rate
      into one side of a Sortino ratio while measuring downside risk
      against an unrelated per-period target would combine two different
      benchmark concepts; see ``sortino_ratio``'s docstring.
    - ``target_return_per_period`` in the downside-deviation functions is,
      as the name says, per period — NOT annualized. It must be expressed
      on the same period as the returns passed alongside it.
      ``sortino_ratio`` annualizes it internally via simple scaling
      (``target_return_per_period * periods_per_year``), consistent with
      how every other annualized quantity in this module is computed.
    - Callers are responsible for not mixing bases (e.g. periodic mu with
      annualized sigma). This module does not attempt to auto-detect or
      auto-annualize inconsistent inputs — see ``sharpe_ratio`` /
      ``portfolio_return`` / ``portfolio_variance`` docstrings.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

# ---------------------------------------------------------------------------
# Returns
# ---------------------------------------------------------------------------


def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute simple periodic returns: R_t = P_t / P_(t-1) - 1.

    Missing prices are never forward-filled before computing the change —
    a gap must surface as NaN in the output, not as a fabricated 0%
    return (from filling the gap with the prior price) or a return
    computed across the gap as if it were contiguous. Filling gaps is a
    ``data.preprocessing`` decision, made explicitly upstream, not
    something this function should do silently.

    Args:
        prices: Price DataFrame with a chronological DatetimeIndex and one
            numeric column per asset (as returned by ``data.loader`` /
            ``data.preprocessing``).

    Returns:
        DataFrame of simple returns, same columns as ``prices``, with the
        first (unavailable) row dropped.

    Raises:
        ValueError: If ``prices`` is empty or has fewer than 2 rows.
    """
    _validate_price_frame(prices)
    # fill_method=None is explicit here rather than relying on whatever a
    # given pandas version defaults to — older pandas defaulted
    # pct_change() to fill_method="pad", which silently forward-fills
    # gaps before computing the change.
    return prices.pct_change(fill_method=None).iloc[1:]


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute logarithmic periodic returns: r_t = ln(P_t / P_(t-1)).

    Log returns are undefined for zero or negative prices, so unlike
    ``simple_returns`` this function validates strict positivity rather
    than silently producing NaN/-inf.

    Args:
        prices: Price DataFrame with a chronological DatetimeIndex and one
            numeric column per asset. All values must be strictly
            positive.

    Returns:
        DataFrame of log returns, same columns as ``prices``, with the
        first (unavailable) row dropped.

    Raises:
        ValueError: If ``prices`` is empty, has fewer than 2 rows, or
            contains any value <= 0.
    """
    _validate_price_frame(prices)
    non_positive = prices.columns[(prices <= 0).any()].tolist()
    if non_positive:
        raise ValueError(
            f"log_returns requires strictly positive prices; found non-positive "
            f"values in column(s): {non_positive}."
        )
    return np.log(prices).diff().iloc[1:]


def _validate_price_frame(prices: pd.DataFrame) -> None:
    if prices.empty:
        raise ValueError("prices is empty; cannot compute returns.")
    if len(prices) < 2:
        raise ValueError("prices must have at least 2 rows to compute returns.")


# ---------------------------------------------------------------------------
# Annualized expected return and volatility
# ---------------------------------------------------------------------------


def annualized_return(returns: pd.DataFrame, periods_per_year: int = 252) -> pd.Series:
    """Compute annualized expected return per asset from periodic returns.

        annualized_mean = mean(periodic_return) * periods_per_year

    This is an **arithmetic historical mean estimator** describing the
    sample that was passed in — it is not a forecast of future returns.

    Args:
        returns: Periodic returns (e.g. from ``simple_returns``), one
            column per asset.
        periods_per_year: Number of return periods per year (252 for
            daily, 52 for weekly, 12 for monthly, ...). Must be positive.

    Returns:
        Series of annualized expected returns, indexed by asset.

    Raises:
        ValueError: If ``returns`` is empty or ``periods_per_year`` is not
            positive.
    """
    _validate_returns_frame(returns)
    _validate_periods_per_year(periods_per_year)
    return returns.mean() * periods_per_year


def annualized_volatility(returns: pd.DataFrame, periods_per_year: int = 252) -> pd.Series:
    """Compute annualized volatility per asset from periodic returns.

        annualized_volatility = std(periodic_return, ddof=1) * sqrt(periods_per_year)

    Uses the sample standard deviation (``ddof=1``, pandas' default) since
    this describes a historical sample rather than a known population.

    Args:
        returns: Periodic returns, one column per asset.
        periods_per_year: Number of return periods per year. Must be
            positive.

    Returns:
        Series of annualized volatilities, indexed by asset.

    Raises:
        ValueError: If ``returns`` is empty or ``periods_per_year`` is not
            positive.
    """
    _validate_returns_frame(returns)
    _validate_periods_per_year(periods_per_year)
    return returns.std(ddof=1) * np.sqrt(periods_per_year)


def _validate_returns_frame(returns: pd.DataFrame) -> None:
    if returns.empty:
        raise ValueError("returns is empty.")


def _validate_periods_per_year(periods_per_year: float) -> None:
    if periods_per_year <= 0:
        raise ValueError(f"periods_per_year must be positive, got {periods_per_year}.")


# ---------------------------------------------------------------------------
# Covariance and correlation
# ---------------------------------------------------------------------------


def sample_covariance_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Compute the sample covariance matrix of periodic returns (ddof=1).

    Not annualized — units match ``returns`` (e.g. daily-return variance
    if ``returns`` is daily). Use ``covariance_matrix`` for the annualized
    version.

    Args:
        returns: Periodic returns, one column per asset.

    Returns:
        Covariance matrix, assets x assets, with matching asset labels on
        both index and columns.

    Raises:
        ValueError: If ``returns`` is empty.
    """
    _validate_returns_frame(returns)
    return returns.cov(ddof=1)


def covariance_matrix(returns: pd.DataFrame, periods_per_year: int = 252) -> pd.DataFrame:
    """Compute the annualized covariance matrix of periodic returns.

        annualized_covariance = sample_covariance(ddof=1) * periods_per_year

    Args:
        returns: Periodic returns, one column per asset.
        periods_per_year: Number of return periods per year. Must be
            positive.

    Returns:
        Annualized covariance matrix (Sigma), assets x assets, with
        matching asset labels on both index and columns.

    Raises:
        ValueError: If ``returns`` is empty or ``periods_per_year`` is not
            positive.
    """
    _validate_periods_per_year(periods_per_year)
    return sample_covariance_matrix(returns) * periods_per_year


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Compute the correlation matrix of periodic returns.

    Args:
        returns: Periodic returns, one column per asset.

    Returns:
        Correlation matrix, assets x assets.

    Raises:
        ValueError: If ``returns`` is empty.
    """
    _validate_returns_frame(returns)
    return returns.corr()


# ---------------------------------------------------------------------------
# Weight validation
# ---------------------------------------------------------------------------


def validate_weights(
    weights: npt.ArrayLike,
    n_assets: int,
    tol: float = 1e-6,
) -> npt.NDArray[np.float64]:
    """Validate portfolio weights and return them as a 1D float array.

    Checks that weights are one-dimensional, have the expected number of
    entries, contain only finite values, and sum to approximately 1
    (within ``tol``, not exact float equality).

    Deliberately does NOT enforce long-only / non-negativity: that is a
    constraint specific to the (future) optimizer, not a general property
    of a "valid" portfolio. Keeping it out of this generic validator lets
    the metrics layer evaluate arbitrary portfolios, including short
    positions, later.

    Args:
        weights: Portfolio weights, any array-like of length ``n_assets``.
        n_assets: Expected number of assets.
        tol: Absolute tolerance used when checking that weights sum to 1.

    Returns:
        ``weights`` as a 1D ``float64`` NumPy array.

    Raises:
        ValueError: If ``weights`` is not one-dimensional, has the wrong
            length, contains NaN/infinite values, or does not sum to 1
            within ``tol``.
    """
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1:
        raise ValueError(f"weights must be one-dimensional, got shape {w.shape}.")
    if w.shape[0] != n_assets:
        raise ValueError(f"weights has {w.shape[0]} entries, expected {n_assets}.")
    if not np.all(np.isfinite(w)):
        raise ValueError("weights contains NaN or infinite values.")
    if not np.isclose(w.sum(), 1.0, atol=tol):
        raise ValueError(f"weights must sum to 1 (within tol={tol}), got sum={w.sum()}.")
    return w


# ---------------------------------------------------------------------------
# Portfolio-level calculations
# ---------------------------------------------------------------------------


def portfolio_return(weights: npt.ArrayLike, mu: pd.Series | npt.ArrayLike) -> float:
    """Compute portfolio expected return: E(Rp) = w.T @ mu.

    ``mu`` must already be on whatever annualization basis you intend the
    result to represent (typically annualized, from ``annualized_return``)
    — this function does not annualize or rescale its input.

    Args:
        weights: Portfolio weights, length n_assets, summing to ~1.
        mu: Expected returns, length n_assets. If a ``pd.Series``, its
            index is treated as the asset order for ``weights``.

    Returns:
        Portfolio expected return.

    Raises:
        ValueError: If ``weights`` fails validation or ``mu`` is not
            one-dimensional, has mismatched length, or contains
            NaN/infinite values.
    """
    mu_arr = _extract_1d_array(mu, "mu")
    w = validate_weights(weights, n_assets=mu_arr.shape[0])
    return float(w @ mu_arr)


def historical_portfolio_returns(
    returns: pd.DataFrame, weights: pd.Series | npt.ArrayLike
) -> pd.Series:
    """Compute a FIXED-weight historical portfolio return series: R_p,t = returns_t @ weights.

        portfolio_return_t = sum_i weights_i * returns_i,t

    Unlike ``portfolio_return`` (a single scalar E(Rp) computed from an
    already-annualized ``mu``), this returns a full PERIODIC SERIES,
    preserving ``returns``' index — the realized, fixed-weight historical
    return path of one specific portfolio. Weights are constant for
    every row: there is no drift and no rebalancing here. This is NOT
    the same thing as ``backtesting.engine``'s rolling out-of-sample
    simulation (which re-estimates weights at each rebalance and tracks
    drift) and must not be confused with it — see ``portfolio.risk``'s
    module docstring, the primary consumer of this function.

    Args:
        returns: Periodic returns, one column per asset, with a
            chronological index.
        weights: Portfolio weights, length n_assets, summing to ~1. If a
            ``pd.Series``, its index must contain exactly the same labels
            as ``returns.columns`` (any order) — weights are reindexed to
            ``returns.columns`` before multiplying, so asset order is
            never silently mismatched. If a plain array-like, it is
            assumed to already be in ``returns.columns`` order.

    Returns:
        ``pd.Series`` of periodic portfolio returns, indexed exactly like
        ``returns``.

    Raises:
        ValueError: If ``returns`` is empty, ``weights`` fails
            validation (wrong length, NaN/infinite, does not sum to ~1),
            or (when ``weights`` is a labeled ``pd.Series``) its index
            does not contain exactly ``returns.columns``.
    """
    _validate_returns_frame(returns)
    if isinstance(weights, pd.Series):
        if set(weights.index) != set(returns.columns):
            raise ValueError(
                f"weights index {list(weights.index)} does not match returns columns "
                f"{list(returns.columns)}."
            )
        weights = weights.reindex(returns.columns)
    w = validate_weights(weights, n_assets=returns.shape[1])
    portfolio_returns = returns.to_numpy(dtype=float) @ w
    return pd.Series(portfolio_returns, index=returns.index, name="portfolio_return")


def portfolio_variance(weights: npt.ArrayLike, sigma: pd.DataFrame | npt.ArrayLike) -> float:
    """Compute portfolio variance: Var(Rp) = w.T @ Sigma @ w.

    ``sigma`` must already be on whatever annualization basis you intend
    the result to represent (typically annualized, from
    ``covariance_matrix``) — this function does not annualize or rescale
    its input, and it must not be mixed with a ``mu`` on a different
    basis elsewhere in a calculation.

    Args:
        weights: Portfolio weights, length n_assets, summing to ~1.
        sigma: Covariance matrix, n_assets x n_assets. If a
            ``pd.DataFrame``, its index/columns are treated as the asset
            order for ``weights``.

    Returns:
        Portfolio variance. Tiny negative results caused by floating-point
        noise are clamped to 0.0.

    Raises:
        ValueError: If ``weights`` fails validation, ``sigma`` is not a
            square 2D matrix matching ``weights`` in size, ``sigma`` is
            not symmetric, ``sigma`` contains NaN/infinite values, or the
            computed variance is negative beyond floating-point noise
            (indicating ``sigma`` is not a valid positive semi-definite
            covariance matrix).
    """
    _check_sigma_label_alignment(sigma)
    sigma_arr = _extract_2d_square_array(sigma, "sigma")
    if not np.allclose(sigma_arr, sigma_arr.T):
        raise ValueError(
            "sigma must be symmetric (a valid covariance matrix satisfies "
            "Sigma == Sigma.T); got an asymmetric matrix."
        )
    w = validate_weights(weights, n_assets=sigma_arr.shape[0])
    variance = float(w @ sigma_arr @ w)
    # Full eigenvalue-based positive-semi-definite validation is deliberately
    # NOT done here: it's O(n^3), would reject legitimate singular/near-singular
    # matrices (e.g. two highly collinear assets) without a carefully chosen
    # tolerance, and a covariance matrix built by this module's own
    # covariance_matrix()/sample_covariance_matrix() is PSD by construction
    # (a sample covariance matrix is always a Gram-matrix-like product). The
    # symptom that would actually matter here — a non-PSD matrix producing a
    # nonsensical negative variance for the specific weights being evaluated —
    # is already caught below, at the point where it matters.
    if variance < -1e-10:
        raise ValueError(
            f"Computed portfolio variance is negative ({variance:.3e}); sigma is not a "
            "valid positive semi-definite covariance matrix."
        )
    return max(variance, 0.0)


def portfolio_volatility(weights: npt.ArrayLike, sigma: pd.DataFrame | npt.ArrayLike) -> float:
    """Compute portfolio volatility: sigma_p = sqrt(w.T @ Sigma @ w).

    See ``portfolio_variance`` for input/annualization requirements.

    Args:
        weights: Portfolio weights, length n_assets, summing to ~1.
        sigma: Covariance matrix, n_assets x n_assets.

    Returns:
        Portfolio volatility (standard deviation), on the same
        annualization basis as ``sigma``.

    Raises:
        ValueError: See ``portfolio_variance``.
    """
    return float(np.sqrt(portfolio_variance(weights, sigma)))


# ---------------------------------------------------------------------------
# Risk contribution (Equal Risk Contribution / Risk Parity building blocks)
# ---------------------------------------------------------------------------


def marginal_risk_contributions(
    weights: npt.ArrayLike, sigma: pd.DataFrame | npt.ArrayLike, min_volatility: float = 1e-8
) -> pd.Series | npt.NDArray[np.float64]:
    """Compute each asset's marginal contribution to portfolio risk: MRC_i = (Sigma @ w)_i / sigma_p.

    Reuses ``portfolio_volatility`` for ``sigma_p`` (and therefore its
    validation: shape, finiteness, symmetry, sigma label
    self-consistency) rather than recomputing it — see that function's
    docstring for the full input contract.

    Args:
        weights: Portfolio weights, length n_assets, summing to ~1.
        sigma: Covariance matrix, n_assets x n_assets. A labeled
            ``pd.DataFrame`` produces a labeled ``pd.Series`` result.
        min_volatility: Volatility threshold below which marginal risk
            contributions are undefined (division by ~zero) — same
            convention as ``sharpe_ratio``'s ``min_volatility``. Below
            this, raises rather than returning inf/nan.

    Returns:
        ``pd.Series`` (if ``sigma`` is a labeled ``pd.DataFrame``) or
        ``np.ndarray`` of marginal risk contributions, length n_assets.

    Raises:
        ValueError: If ``weights``/``sigma`` fail ``portfolio_volatility``'s
            validation, or portfolio volatility is at or below
            ``min_volatility``.
    """
    sigma_p = portfolio_volatility(weights, sigma)
    if sigma_p <= min_volatility:
        raise ValueError(
            f"portfolio_volatility ({sigma_p:.2e}) is at or near zero; risk contributions are "
            f"undefined (threshold min_volatility={min_volatility:.1e})."
        )
    sigma_arr = sigma.to_numpy(dtype=float) if isinstance(sigma, pd.DataFrame) else np.asarray(sigma, dtype=float)
    w = validate_weights(weights, n_assets=sigma_arr.shape[0])
    mrc = (sigma_arr @ w) / sigma_p
    if isinstance(sigma, pd.DataFrame):
        return pd.Series(mrc, index=sigma.index, name="marginal_risk_contribution")
    return mrc


def risk_contributions(
    weights: npt.ArrayLike, sigma: pd.DataFrame | npt.ArrayLike, min_volatility: float = 1e-8
) -> pd.Series | npt.NDArray[np.float64]:
    """Compute each asset's risk contribution: RC_i = w_i * MRC_i.

        sum(RC_i) == portfolio_volatility(weights, sigma)

    This is a core invariant (see tests) — total risk contribution
    always reconstructs total portfolio volatility exactly, for any
    valid positive-volatility long-only (or short) portfolio.

    Args:
        weights, sigma, min_volatility: Same contract as
            ``marginal_risk_contributions``.

    Returns:
        ``pd.Series`` or ``np.ndarray`` of risk contributions, length
        n_assets, summing to portfolio volatility.

    Raises:
        ValueError: Same as ``marginal_risk_contributions``.
    """
    mrc = marginal_risk_contributions(weights, sigma, min_volatility=min_volatility)
    mrc_arr = mrc.to_numpy() if isinstance(mrc, pd.Series) else mrc
    w = validate_weights(weights, n_assets=len(mrc_arr))
    rc = w * mrc_arr
    if isinstance(sigma, pd.DataFrame):
        return pd.Series(rc, index=sigma.index, name="risk_contribution")
    return rc


def normalized_risk_contributions(
    weights: npt.ArrayLike, sigma: pd.DataFrame | npt.ArrayLike, min_volatility: float = 1e-8
) -> pd.Series | npt.NDArray[np.float64]:
    """Compute each asset's SHARE of total portfolio risk: RC_i / portfolio_volatility.

        sum(normalized_RC_i) == 1.0

    Equal Risk Contribution (ERC) targets ``normalized_RC_i ~= 1 /
    n_assets`` for every asset — see
    ``portfolio.optimizer.PortfolioOptimizer.risk_parity``.

    Args:
        weights, sigma, min_volatility: Same contract as
            ``marginal_risk_contributions``.

    Returns:
        ``pd.Series`` or ``np.ndarray`` of normalized risk contributions
        (decimals, e.g. 0.25 = 25% of total risk), summing to 1.0.

    Raises:
        ValueError: Same as ``marginal_risk_contributions``.
    """
    sigma_p = portfolio_volatility(weights, sigma)
    rc = risk_contributions(weights, sigma, min_volatility=min_volatility)
    return rc / sigma_p


def _extract_1d_array(x: pd.Series | npt.ArrayLike, name: str) -> npt.NDArray[np.float64]:
    arr = x.to_numpy(dtype=float) if isinstance(x, pd.Series) else np.asarray(x, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    return arr


def _extract_2d_square_array(x: pd.DataFrame | npt.ArrayLike, name: str) -> npt.NDArray[np.float64]:
    arr = x.to_numpy(dtype=float) if isinstance(x, pd.DataFrame) else np.asarray(x, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name} must be a square 2D matrix, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    return arr


def _check_sigma_label_alignment(sigma: object) -> None:
    """Guard against a covariance matrix whose row/column labels disagree.

    A DataFrame with the same set of labels on index and columns but in a
    different order is still square and would pass shape checks, yet
    ``w.T @ Sigma @ w`` would silently pair the wrong weight with the
    wrong asset. Only fires when ``sigma`` is a labeled ``pd.DataFrame``.
    """
    if isinstance(sigma, pd.DataFrame) and not sigma.index.equals(sigma.columns):
        raise ValueError(
            f"sigma index and columns do not match: index={list(sigma.index)}, "
            f"columns={list(sigma.columns)}."
        )


# ---------------------------------------------------------------------------
# Sharpe ratio
# ---------------------------------------------------------------------------


def sharpe_ratio(
    weights: npt.ArrayLike,
    mu: pd.Series | npt.ArrayLike,
    sigma: pd.DataFrame | npt.ArrayLike,
    risk_free_rate: float = 0.0,
    min_volatility: float = 1e-8,
) -> float:
    """Compute the Sharpe ratio: (E(Rp) - risk_free_rate) / portfolio_volatility.

    ``mu``, ``sigma``, and ``risk_free_rate`` must all share the same
    annualization basis — typically all annual (``mu`` from
    ``annualized_return``, ``sigma`` from ``covariance_matrix``,
    ``risk_free_rate`` as an annual decimal rate, e.g. 0.03 = 3%/year).
    This function does not check or convert annualization basis; mixing
    periodic and annual inputs will silently produce a wrong ratio.

    If portfolio volatility is at or below ``min_volatility``, the ratio
    is undefined (division by ~0 would produce a misleadingly extreme
    value rather than a meaningful risk-adjusted return), so a
    ``ValueError`` is raised instead of returning ``inf`` or ``nan``.

    Args:
        weights: Portfolio weights, length n_assets, summing to ~1.
        mu: Annualized expected returns, length n_assets.
        sigma: Annualized covariance matrix, n_assets x n_assets.
        risk_free_rate: Annual decimal risk-free rate.
        min_volatility: Volatility threshold below which the ratio is
            treated as undefined.

    Returns:
        Sharpe ratio.

    Raises:
        ValueError: If any input fails validation, or portfolio
            volatility is at or below ``min_volatility``.
    """
    volatility = portfolio_volatility(weights, sigma)
    if volatility <= min_volatility:
        raise ValueError(
            f"portfolio_volatility ({volatility:.2e}) is at or near zero; Sharpe ratio is "
            f"undefined (threshold min_volatility={min_volatility:.1e})."
        )
    ret = portfolio_return(weights, mu)
    return (ret - risk_free_rate) / volatility


def realized_sharpe_ratio(
    portfolio_returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    min_volatility: float = 1e-8,
) -> float:
    """Compute the Sharpe ratio of an ALREADY-REALIZED portfolio return series.

    Unlike ``sharpe_ratio`` (which takes weights + mu + Sigma — a
    portfolio *construction*, not yet realized), this operates directly
    on a realized periodic return series, e.g. a backtest's out-of-sample
    daily portfolio returns, where weights have already been applied and
    there is no separate mu/Sigma to combine:

        Sharpe = (annualized_arithmetic_return - risk_free_rate) / annualized_volatility

    ``annualized_arithmetic_return``/``annualized_volatility`` here use
    this module's usual simple/arithmetic scaling convention (``mean *
    N`` / ``std * sqrt(N)``, matching ``annualized_return``/
    ``annualized_volatility``) — NOT CAGR. ``risk_free_rate`` is an
    annual decimal rate, same convention as ``sharpe_ratio``.

    Args:
        portfolio_returns: Realized periodic portfolio returns.
        risk_free_rate: Annual decimal risk-free rate.
        periods_per_year: Number of return periods per year. Must be
            positive.
        min_volatility: Volatility threshold below which the ratio is
            treated as undefined (see ``sharpe_ratio``).

    Returns:
        Sharpe ratio of the realized return series.

    Raises:
        ValueError: If ``portfolio_returns`` is empty, ``periods_per_year``
            is not positive, or annualized volatility is at or below
            ``min_volatility``.
    """
    if portfolio_returns.empty:
        raise ValueError("portfolio_returns is empty.")
    _validate_periods_per_year(periods_per_year)

    annualized_ret = float(portfolio_returns.mean() * periods_per_year)
    annualized_vol = float(portfolio_returns.std(ddof=1) * np.sqrt(periods_per_year))
    if annualized_vol <= min_volatility:
        raise ValueError(
            f"annualized volatility ({annualized_vol:.2e}) is at or near zero; Sharpe ratio "
            f"is undefined (threshold min_volatility={min_volatility:.1e})."
        )
    return (annualized_ret - risk_free_rate) / annualized_vol


# ---------------------------------------------------------------------------
# Downside deviation and Sortino ratio
# ---------------------------------------------------------------------------


def downside_deviation(returns: pd.Series, target_return_per_period: float = 0.0) -> float:
    """Compute the downside deviation of periodic returns (not annualized).

        downside_deviation = sqrt(mean(min(R_t - target, 0)^2))

    ``target_return_per_period`` is a minimum acceptable return (MAR)
    expressed **per period** — the same period as ``returns`` (e.g. a
    daily MAR for daily returns). It is intentionally not called
    ``target_return`` alone, and is NOT annualized, to avoid the common
    mistake of comparing daily returns against an annual target. Use
    ``annualized_downside_deviation`` to get an annualized result.

    Args:
        returns: Periodic returns.
        target_return_per_period: Minimum acceptable return, in the same
            period as ``returns``. Defaults to 0.0.

    Returns:
        Downside deviation, in the same (non-annualized) units as
        ``returns``.

    Raises:
        ValueError: If ``returns`` is empty.
    """
    if returns.empty:
        raise ValueError("returns is empty.")
    downside = np.minimum(returns.to_numpy(dtype=float) - target_return_per_period, 0.0)
    return float(np.sqrt(np.mean(np.square(downside))))


def annualized_downside_deviation(
    returns: pd.Series,
    target_return_per_period: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Annualize downside deviation: downside_deviation(...) * sqrt(periods_per_year).

    Args:
        returns: Periodic returns.
        target_return_per_period: Minimum acceptable return per period
            (not annualized) — see ``downside_deviation``.
        periods_per_year: Number of return periods per year. Must be
            positive.

    Returns:
        Annualized downside deviation.

    Raises:
        ValueError: If ``returns`` is empty or ``periods_per_year`` is not
            positive.
    """
    _validate_periods_per_year(periods_per_year)
    return downside_deviation(returns, target_return_per_period) * np.sqrt(periods_per_year)


def sortino_ratio(
    portfolio_returns: pd.Series,
    target_return_per_period: float = 0.0,
    periods_per_year: int = 252,
    min_downside_deviation: float = 1e-8,
) -> float:
    """Compute the annualized Sortino ratio against a minimum acceptable return (MAR).

        Sortino = (annualized_return - annualized_target)
                  / annualized_downside_deviation

    Both the numerator (excess return) and the denominator (downside
    risk) are measured against the *same* benchmark —
    ``target_return_per_period``, the minimum acceptable return (MAR).
    This is deliberate: the Sortino ratio is only financially coherent
    when "excess return" and "downside deviation" share one reference
    point. This function does NOT take a separate ``risk_free_rate`` —
    mixing an annual risk-free rate into the numerator while measuring
    downside deviation against an unrelated per-period target would
    combine two different benchmark concepts (risk-free rate vs. MAR)
    into one ratio. If you want a risk-free-rate-based Sortino ratio,
    pass your risk-free rate's per-period equivalent as
    ``target_return_per_period``.

    ``target_return_per_period`` must already be expressed per period —
    the same period as ``portfolio_returns`` (e.g. a daily MAR for daily
    returns). It is annualized here the same way the rest of this module
    annualizes periodic quantities: by simple/arithmetic scaling
    (``target_return_per_period * periods_per_year``), NOT by compounding
    (``(1 + target_return_per_period) ** periods_per_year - 1``). If you
    are converting an annual target down to a per-period value before
    calling this function, dividing by ``periods_per_year`` is only a
    linear approximation of the exact, compounding-consistent per-period
    rate (``(1 + annual_target) ** (1 / periods_per_year) - 1``) — this
    module leaves that conversion to the caller so the choice of
    approximation is visible in calling code, not hidden in here.

    If annualized downside deviation is at or below
    ``min_downside_deviation``, the ratio is undefined and a
    ``ValueError`` is raised (consistent with ``sharpe_ratio``'s handling
    of near-zero volatility).

    Args:
        portfolio_returns: Periodic portfolio returns.
        target_return_per_period: Minimum acceptable return (MAR), per
            period, used consistently for both the annualized excess
            return in the numerator and the downside deviation in the
            denominator. Defaults to 0.0.
        periods_per_year: Number of return periods per year. Must be
            positive.
        min_downside_deviation: Threshold below which the ratio is
            treated as undefined.

    Returns:
        Sortino ratio.

    Raises:
        ValueError: If ``portfolio_returns`` is empty, ``periods_per_year``
            is not positive, or annualized downside deviation is at or
            below ``min_downside_deviation``.
    """
    if portfolio_returns.empty:
        raise ValueError("portfolio_returns is empty.")
    _validate_periods_per_year(periods_per_year)

    annualized_ret = float(portfolio_returns.mean() * periods_per_year)
    annualized_target = target_return_per_period * periods_per_year
    annualized_dd = annualized_downside_deviation(
        portfolio_returns, target_return_per_period, periods_per_year
    )
    if annualized_dd <= min_downside_deviation:
        raise ValueError(
            f"annualized downside deviation ({annualized_dd:.2e}) is at or near zero; "
            f"Sortino ratio is undefined (threshold min_downside_deviation="
            f"{min_downside_deviation:.1e})."
        )
    return (annualized_ret - annualized_target) / annualized_dd


# ---------------------------------------------------------------------------
# Cumulative returns and drawdown
# ---------------------------------------------------------------------------


def cumulative_returns(returns: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Compute cumulative return from simple periodic returns.

        cumulative_t = product(1 + R_i) - 1

    Uses a compounding product rather than a cumulative sum, so results
    correctly reflect compounding — e.g. +10% then -10% compounds to
    -1%, not 0%.

    Args:
        returns: Simple periodic returns, as a ``pd.Series`` (single
            asset/portfolio) or ``pd.DataFrame`` (one column per asset).

    Returns:
        Cumulative return, same shape/type as ``returns``.

    Raises:
        ValueError: If ``returns`` is empty.
    """
    if returns.empty:
        raise ValueError("returns is empty.")
    return (1.0 + returns).cumprod() - 1.0


def wealth_index(returns: pd.Series) -> pd.Series:
    """Compute the wealth index from simple periodic returns: wealth_t = product(1 + R_i).

    Represents the growth of one unit of currency invested at the start
    of ``returns``.

    Args:
        returns: Simple periodic returns.

    Returns:
        Wealth index series, same index as ``returns``.

    Raises:
        ValueError: If ``returns`` is empty.
    """
    if returns.empty:
        raise ValueError("returns is empty.")
    return (1.0 + returns).cumprod()


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Compute the drawdown series from simple periodic returns.

        wealth_t = product(1 + R_i)
        running_peak_t = max(1.0, wealth_0, ..., wealth_t)
        drawdown_t = wealth_t / running_peak_t - 1

    The running peak includes the initial wealth of 1.0 from *before* the
    first observed return, not just the observed wealth values. Without
    this, a loss in the very first period would be invisible: the first
    observed wealth value would itself become the running peak, making
    drawdown_0 = wealth_0 / wealth_0 - 1 = 0.0 even though the portfolio
    is already down from where it started (e.g. returns=[-0.10] must
    report a -10% drawdown, not 0%).

    Args:
        returns: Simple periodic returns.

    Returns:
        Drawdown series (values <= 0), same index as ``returns``.

    Raises:
        ValueError: If ``returns`` is empty.
    """
    wealth = wealth_index(returns)
    running_peak = wealth.cummax().clip(lower=1.0)
    return wealth / running_peak - 1.0


def cagr(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Compute the Compound Annual Growth Rate (CAGR) of a realized return series.

        CAGR = ending_wealth ** (periods_per_year / N) - 1

    where ``ending_wealth = wealth_index(returns).iloc[-1]`` and ``N =
    len(returns)``. This is the GEOMETRIC annualized growth rate of a
    specific realized path — distinct from ``annualized_return``'s
    ARITHMETIC ``mean * periods_per_year`` convention, which estimates a
    sample's average return rather than describing actual compounded
    growth. The two will generally differ whenever returns vary at all
    (CAGR <= arithmetic mean, by Jensen's inequality) — never report one
    labeled as the other.

    Args:
        returns: Realized periodic returns (e.g. a backtest's realized
            portfolio returns).
        periods_per_year: Number of return periods per year. Must be
            positive.

    Returns:
        CAGR as a decimal (e.g. 0.08 = 8%/year).

    Raises:
        ValueError: If ``returns`` is empty, ``periods_per_year`` is not
            positive, or ending wealth is not positive (a total loss, for
            which a geometric annual rate is undefined — note that for a
            negative base and fractional exponent, Python's ``**`` would
            otherwise silently return a complex number rather than
            raising).
    """
    if returns.empty:
        raise ValueError("returns is empty.")
    _validate_periods_per_year(periods_per_year)

    ending_wealth = float(wealth_index(returns).iloc[-1])
    if ending_wealth <= 0:
        raise ValueError(
            f"ending wealth ({ending_wealth:.6f}) is not positive; CAGR is undefined "
            "(the portfolio lost its entire value)."
        )
    n_periods = len(returns)
    return ending_wealth ** (periods_per_year / n_periods) - 1.0


def max_drawdown(returns: pd.Series) -> float:
    """Compute the maximum drawdown from simple periodic returns.

    Returns the minimum value of ``drawdown_series(returns)``.

    Args:
        returns: Simple periodic returns (NOT a pre-computed cumulative
            return or drawdown series — this function builds the wealth
            index internally).

    Returns:
        Maximum drawdown as a negative decimal, e.g. -0.25 for a 25%
        maximum drawdown (0.0 if the series never dips below its running
        peak).

    Raises:
        ValueError: If ``returns`` is empty.
    """
    return float(drawdown_series(returns).min())
