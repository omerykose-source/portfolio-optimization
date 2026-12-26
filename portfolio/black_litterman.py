"""Black-Litterman expected-return model.

Produces an expected-return vector ("posterior") that combines a
market-equilibrium PRIOR with optional investor VIEWS — nothing more.
This module is part of the ESTIMATION layer (same role as
``portfolio.estimators``'s ``historical_mean_returns``/``ewma_returns``):
it hands downstream code a plain, already-annualized ``pd.Series`` of
expected returns. It never constructs or calls
``portfolio.optimizer.PortfolioOptimizer`` itself — there is no separate
"Black-Litterman optimizer". Conceptually:

    covariance estimate
        + equilibrium prior
        + optional investor views
    -> Black-Litterman posterior expected returns
        -> existing PortfolioOptimizer
        -> existing downstream pipeline (frontier, comparison, risk,
           Monte Carlo — all already estimator-agnostic)

Equilibrium prior (section 2):

    pi = risk_free_rate + delta * Sigma @ w_market

where ``delta`` is the risk-aversion coefficient and ``w_market`` is a
set of equilibrium/market weights. ``delta * Sigma @ w_market`` is the
implied EXCESS return; adding ``risk_free_rate`` turns it into a TOTAL
return, the basis used by every other estimator, by absolute views, and
by the Sharpe ratio (which subtracts the risk-free rate itself). This project has no reliable
market-cap data for arbitrary Yahoo tickers / CSV assets / TEFAS funds,
so the DEFAULT behavior uses an **Equal-Weight Equilibrium Prior**
(``w_market = [1/n, ..., 1/n]``) — explicitly NOT a market-cap prior,
and never labeled as one anywhere in this module, its tests, or the UI.
Explicit market/equilibrium weights can still be supplied (see
``market_weights``) for a caller that does have them.

Annualization convention: ``covariance_matrix`` is assumed ANNUALIZED
(the same basis ``PortfolioOptimizer``/``portfolio.estimators`` use
everywhere else), so ``pi``, every view's ``Q``, and the posterior
returned here are all ANNUAL decimal returns too (e.g. an absolute view
of ``0.12`` means a 12%/year expected return; a relative view of
``0.03`` means a 3-percentage-point/year expected outperformance).

Posterior formula (section 10) — the numerically preferred, inverse-free
equivalent of the textbook formula:

    textbook:     A = inv(tau*Sigma) + P.T @ inv(Omega) @ P
                  b = inv(tau*Sigma) @ pi + P.T @ inv(Omega) @ Q
                  mu_BL = solve(A, b)

    used here:    mu_BL = pi + (tau*Sigma) @ P.T @ solve(
                      P @ (tau*Sigma) @ P.T + Omega,  Q - P @ pi
                  )

These two are mathematically equivalent (via the Woodbury/Sherman-
Morrison identity), but the second only ever solves a ``k x k`` system
(``k`` = number of views, typically tiny) instead of inverting an
``n_assets x n_assets`` matrix twice — more numerically stable,
especially for a small ``tau``, and it makes the "no views" case
(``k == 0``) trivially ``mu_BL == pi`` with NO linear system solved at
all (see ``_posterior_returns``).

View uncertainty / Omega (section 9): a simple, transparent,
confidence-to-uncertainty rule — NOT a claim of rigorous probabilistic
calibration (full Idzorek calibration is explicitly out of scope):

    base_variance_i = tau * p_i @ Sigma @ p_i.T
    omega_i = base_variance_i * (1 - confidence_i) / confidence_i

Higher confidence -> smaller ``omega_i`` -> the view pulls the posterior
harder toward ``Q``. ``confidence`` is validated strictly within
``[MIN_VIEW_CONFIDENCE, MAX_VIEW_CONFIDENCE]`` (``0.01``..``0.99``) so
the formula never divides by exactly 0 or produces an exactly-zero
``omega_i`` (which would make the view's row effectively a hard
constraint and risk a singular system).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

PRIOR_WEIGHT_METHOD_EQUAL_WEIGHT = "equal_weight"
PRIOR_WEIGHT_METHOD_EXPLICIT = "explicit"
PRIOR_WEIGHT_METHODS = (PRIOR_WEIGHT_METHOD_EQUAL_WEIGHT, PRIOR_WEIGHT_METHOD_EXPLICIT)

# Documented modeling defaults -- NOT claimed to be empirically optimal.
DEFAULT_RISK_AVERSION = 2.5
DEFAULT_TAU = 0.05

MIN_VIEW_CONFIDENCE = 0.01
MAX_VIEW_CONFIDENCE = 0.99

# Floor applied to a view's base variance (tau * p @ Sigma @ p.T) before
# dividing by confidence -- guards against an exactly-zero Omega entry
# (e.g. a pathological Sigma with a zero diagonal) causing a singular
# view-uncertainty system. Effectively never binds for any real
# covariance matrix; see test_omega_floor_prevents_singular_system.
_MIN_VIEW_BASE_VARIANCE = 1e-12


class BlackLittermanError(RuntimeError):
    """Raised when a well-posed Black-Litterman system cannot be solved.

    Reserved for failures discovered AFTER input validation passes (a
    singular/unsolvable view-uncertainty linear system) — invalid inputs
    (bad covariance, malformed views, out-of-range confidence, asset
    label mismatches) raise ``ValueError`` instead, matching
    ``portfolio.optimizer.OptimizationError``'s split.
    """


@dataclass(frozen=True)
class AbsoluteView:
    """An investor view on a single asset's expected annual return.

    Example: "AAPL expected annual return = 12%" is
    ``AbsoluteView(asset="AAPL", expected_return=0.12, confidence=0.70)``.

    Attributes:
        asset: Asset label, must exist in the covariance matrix's labels.
        expected_return: Expected ANNUAL return (decimal, e.g. 0.12 = 12%/year).
        confidence: In ``[MIN_VIEW_CONFIDENCE, MAX_VIEW_CONFIDENCE]``.
    """

    asset: str
    expected_return: float
    confidence: float


@dataclass(frozen=True)
class RelativeView:
    """An investor view that one asset outperforms another by a fixed annual amount.

    Example: "AAPL expected to outperform MSFT by 3 percentage points
    annually" is ``RelativeView(outperforming_asset="AAPL",
    underperforming_asset="MSFT", expected_difference=0.03, confidence=0.60)``.

    Attributes:
        outperforming_asset / underperforming_asset: Asset labels, both
            must exist in the covariance matrix's labels and differ from
            each other.
        expected_difference: Expected ANNUAL return difference (decimal,
            e.g. 0.03 = 3 percentage points/year), added to the
            underperforming asset's prior to form the outperforming
            asset's implied view level.
        confidence: In ``[MIN_VIEW_CONFIDENCE, MAX_VIEW_CONFIDENCE]``.
    """

    outperforming_asset: str
    underperforming_asset: str
    expected_difference: float
    confidence: float


View = AbsoluteView | RelativeView


@dataclass(frozen=True)
class BlackLittermanResult:
    """Result of ``black_litterman_posterior_returns``.

    Attributes:
        prior_returns: Equilibrium prior expected returns (``pi``),
            annualized, indexed by asset.
        posterior_returns: Posterior expected returns, annualized,
            indexed by asset. Equals ``prior_returns`` exactly when no
            views were supplied.
        prior_weights: The equilibrium/market weights actually used
            (``w_market``), indexed by asset — either the caller's
            explicit ``market_weights`` or the equal-weight fallback.
        P: View "pick" matrix, shape ``(n_views, n_assets)``, as a
            ``pd.DataFrame`` (rows labeled "view_0", "view_1", ... in
            the exact order ``views`` was given; columns = asset labels).
        Q: View levels, shape ``(n_views,)``, as a ``pd.Series`` (same
            row labels as ``P``).
        omega: View uncertainty matrix, shape ``(n_views, n_views)``
            (diagonal), as a ``pd.DataFrame`` (same row/column labels as
            ``P``'s rows).
        metadata: Dict with keys "risk_aversion", "tau", "risk_free_rate", "prior_method"
            (one of ``PRIOR_WEIGHT_METHODS``), "n_views".
    """

    prior_returns: pd.Series
    posterior_returns: pd.Series
    prior_weights: pd.Series
    P: pd.DataFrame
    Q: pd.Series
    omega: pd.DataFrame
    metadata: dict[str, object] = field(default_factory=dict)


def _validate_risk_aversion(risk_aversion: float) -> None:
    if not np.isfinite(risk_aversion) or risk_aversion <= 0:
        raise ValueError(f"risk_aversion (delta) must be finite and positive, got {risk_aversion}.")


def _validate_risk_free_rate(risk_free_rate: float) -> None:
    if not np.isfinite(risk_free_rate):
        raise ValueError(f"risk_free_rate must be finite, got {risk_free_rate}.")


def _validate_tau(tau: float) -> None:
    if not np.isfinite(tau) or not (0.0 < tau <= 1.0):
        raise ValueError(f"tau must be finite and within (0, 1], got {tau}.")


def _validate_view_confidence(confidence: float) -> None:
    if not np.isfinite(confidence) or not (MIN_VIEW_CONFIDENCE <= confidence <= MAX_VIEW_CONFIDENCE):
        raise ValueError(
            f"confidence must be finite and within [{MIN_VIEW_CONFIDENCE}, {MAX_VIEW_CONFIDENCE}], "
            f"got {confidence}."
        )


def _extract_labeled_covariance(covariance_matrix: pd.DataFrame) -> tuple[np.ndarray, pd.Index]:
    """Require a labeled, square, symmetric, finite covariance matrix.

    Unlike ``portfolio.risk``'s more permissive array-like inputs,
    Black-Litterman REQUIRES asset labels: the covariance matrix,
    market/prior weights, and every view are all keyed by asset name and
    must be aligned by LABEL, never by raw position (section 39) — a
    silent positional mismatch here would misattribute an investor's
    view to the wrong asset, a financially critical bug class this
    module refuses to risk.
    """
    if not isinstance(covariance_matrix, pd.DataFrame):
        raise ValueError(
            "covariance_matrix must be a labeled pd.DataFrame (asset index/columns) for "
            "Black-Litterman -- alignment by asset label is required, not just shape."
        )
    if not covariance_matrix.index.equals(covariance_matrix.columns):
        raise ValueError(
            f"covariance_matrix index and columns do not match: index={list(covariance_matrix.index)}, "
            f"columns={list(covariance_matrix.columns)}."
        )
    arr = covariance_matrix.to_numpy(dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"covariance_matrix must be a square 2D matrix, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("covariance_matrix contains NaN or infinite values.")
    if not np.allclose(arr, arr.T):
        raise ValueError("covariance_matrix must be symmetric.")
    return arr, covariance_matrix.index


def _equal_weight_prior_array(n_assets: int) -> np.ndarray:
    return np.full(n_assets, 1.0 / n_assets)


def _validate_market_weights(market_weights: pd.Series, labels: pd.Index) -> np.ndarray:
    """Validate explicit market/equilibrium weights, aligned strictly by label.

    Deliberately NOT a reuse of ``portfolio.metrics.validate_weights``:
    that generic validator intentionally allows negative (short)
    weights, which is wrong here -- a market/equilibrium weight cannot
    be negative (no asset has negative market capitalization).
    """
    if not isinstance(market_weights, pd.Series):
        raise ValueError(
            "market_weights must be a labeled pd.Series aligned to covariance_matrix's asset labels."
        )
    if set(market_weights.index) != set(labels):
        raise ValueError(
            f"market_weights asset labels {list(market_weights.index)} do not match "
            f"covariance_matrix labels {list(labels)}."
        )
    aligned = market_weights.reindex(labels)
    arr = aligned.to_numpy(dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("market_weights contains NaN or infinite values.")
    if np.any(arr < -1e-9):
        raise ValueError("market_weights must be non-negative (no asset has negative market weight).")
    if not np.isclose(arr.sum(), 1.0, atol=1e-6):
        raise ValueError(f"market_weights must sum to ~1.0, got sum={arr.sum():.6f}.")
    if not np.any(arr > 1e-12):
        raise ValueError("market_weights must contain at least one positive weight.")
    return arr


def equilibrium_prior_returns(
    covariance_matrix: pd.DataFrame,
    market_weights: pd.Series | None = None,
    risk_aversion: float = DEFAULT_RISK_AVERSION,
    risk_free_rate: float = 0.0,
) -> pd.Series:
    """Compute the equilibrium total return: pi = risk_free_rate + delta * Sigma @ w_market.

    Args:
        covariance_matrix: Annualized covariance matrix, labeled
            (``pd.DataFrame``, index == columns == asset labels).
        market_weights: Equilibrium/market weights, labeled
            ``pd.Series`` aligned to ``covariance_matrix``'s labels, or
            ``None`` to use the Equal-Weight Equilibrium Prior
            (``[1/n, ..., 1/n]`` — NOT a market-cap prior; see module
            docstring).
        risk_aversion: Risk-aversion coefficient (delta). Must be positive.
        risk_free_rate: Annual decimal risk-free rate added to the
            implied excess return. The default 0.0 returns the excess
            return itself.

    Returns:
        ``pd.Series`` of annualized prior expected returns, indexed by asset.

    Raises:
        ValueError: If ``covariance_matrix`` is not a valid labeled
            covariance matrix, ``market_weights`` fails validation, or
            ``risk_aversion`` is not finite and positive, or
            ``risk_free_rate`` is not finite.
    """
    _validate_risk_aversion(risk_aversion)
    _validate_risk_free_rate(risk_free_rate)
    sigma_arr, labels = _extract_labeled_covariance(covariance_matrix)
    w = (
        _equal_weight_prior_array(len(labels))
        if market_weights is None
        else _validate_market_weights(market_weights, labels)
    )
    pi = risk_free_rate + risk_aversion * (sigma_arr @ w)
    return pd.Series(pi, index=labels, name="prior_expected_return")


def _build_view_matrices(
    views: list[View], labels: pd.Index, sigma_arr: np.ndarray, tau: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build P, Q, Omega from a list of AbsoluteView/RelativeView (section 8/9).

    Row order is exactly ``views``' order (deterministic, by construction).
    """
    label_pos = {label: i for i, label in enumerate(labels)}
    n_assets = len(labels)
    n_views = len(views)
    P = np.zeros((n_views, n_assets))
    Q = np.zeros(n_views)
    confidences = np.zeros(n_views)

    for row, view in enumerate(views):
        if isinstance(view, AbsoluteView):
            if view.asset not in label_pos:
                raise ValueError(f"Unknown asset in view: {view.asset!r}; expected one of {list(labels)}.")
            if not np.isfinite(view.expected_return):
                raise ValueError(f"AbsoluteView.expected_return must be finite, got {view.expected_return}.")
            _validate_view_confidence(view.confidence)
            P[row, label_pos[view.asset]] = 1.0
            Q[row] = view.expected_return
            confidences[row] = view.confidence
        elif isinstance(view, RelativeView):
            if view.outperforming_asset not in label_pos:
                raise ValueError(
                    f"Unknown asset in view: {view.outperforming_asset!r}; expected one of {list(labels)}."
                )
            if view.underperforming_asset not in label_pos:
                raise ValueError(
                    f"Unknown asset in view: {view.underperforming_asset!r}; expected one of {list(labels)}."
                )
            if view.outperforming_asset == view.underperforming_asset:
                raise ValueError(
                    "RelativeView.outperforming_asset and underperforming_asset must differ, both were "
                    f"{view.outperforming_asset!r}."
                )
            if not np.isfinite(view.expected_difference):
                raise ValueError(
                    f"RelativeView.expected_difference must be finite, got {view.expected_difference}."
                )
            _validate_view_confidence(view.confidence)
            P[row, label_pos[view.outperforming_asset]] = 1.0
            P[row, label_pos[view.underperforming_asset]] = -1.0
            Q[row] = view.expected_difference
            confidences[row] = view.confidence
        else:
            raise ValueError(f"Unknown view type: {type(view)!r}; expected AbsoluteView or RelativeView.")

    omega_diag = np.empty(n_views)
    for row in range(n_views):
        p_row = P[row]
        base_variance = tau * float(p_row @ sigma_arr @ p_row)
        base_variance = max(base_variance, _MIN_VIEW_BASE_VARIANCE)
        confidence = confidences[row]
        omega_diag[row] = base_variance * (1.0 - confidence) / confidence
    Omega = np.diag(omega_diag)

    return P, Q, Omega


def _posterior_returns(
    pi_arr: np.ndarray, tau_sigma: np.ndarray, P: np.ndarray, Q: np.ndarray, Omega: np.ndarray
) -> np.ndarray:
    """mu_BL = pi + tau*Sigma @ P.T @ solve(P @ tau*Sigma @ P.T + Omega, Q - P @ pi).

    See module docstring for why this (inverse-free, k x k solve) form is
    used instead of the textbook n_assets x n_assets inverse formula.
    With zero views (``P`` has 0 rows), returns ``pi`` directly — no
    linear system is built or solved (section 11).
    """
    if P.shape[0] == 0:
        return pi_arr.copy()

    middle = P @ tau_sigma @ P.T + Omega
    rhs = Q - P @ pi_arr
    try:
        solved = np.linalg.solve(middle, rhs)
    except np.linalg.LinAlgError as exc:
        raise BlackLittermanError(
            f"Could not solve the Black-Litterman view-uncertainty system (singular): {exc}"
        ) from exc
    return pi_arr + tau_sigma @ P.T @ solved


def black_litterman_posterior_returns(
    covariance_matrix: pd.DataFrame,
    market_weights: pd.Series | None = None,
    risk_aversion: float = DEFAULT_RISK_AVERSION,
    tau: float = DEFAULT_TAU,
    views: list[View] | None = None,
    risk_free_rate: float = 0.0,
) -> BlackLittermanResult:
    """Compute Black-Litterman posterior expected returns — see module docstring.

    Args:
        covariance_matrix: Annualized covariance matrix, labeled
            (index == columns == asset labels) — e.g. from
            ``portfolio.estimators.sample_covariance``/``ledoit_wolf_covariance``.
            The SAME matrix is used both for the equilibrium prior and
            for every view's uncertainty (``Omega``) — no second
            covariance is computed inside this function.
        market_weights: Equilibrium/market weights, or ``None`` for the
            Equal-Weight Equilibrium Prior (default; see
            ``equilibrium_prior_returns``).
        risk_aversion: Risk-aversion coefficient (delta). Must be
            finite and positive. Default 2.5 (a documented modeling
            parameter, not claimed to be empirically optimal).
        tau: Scales the uncertainty of the prior itself. Must be finite
            and within (0, 1]. Default 0.05.
        views: List of ``AbsoluteView``/``RelativeView``, or ``None``/``[]``
            for no views (posterior == prior exactly, no system solved).
            Absolute views are TOTAL annual returns.
        risk_free_rate: Annual decimal risk-free rate added to the
            equilibrium prior (see ``equilibrium_prior_returns``). Pass
            the same rate used for the Sharpe ratio.

    Returns:
        A ``BlackLittermanResult``.

    Raises:
        ValueError: If ``covariance_matrix``/``market_weights`` fail
            validation, ``risk_aversion``/``tau`` are out of range,
            ``risk_free_rate`` is not finite, or
            any view is malformed (unknown asset, same asset on both
            sides of a relative view, non-finite expected
            return/difference, or out-of-range confidence).
        BlackLittermanError: If the view-uncertainty linear system is
            singular (only possible with pathological inputs; input
            validation above already rules out the common causes).
    """
    _validate_risk_aversion(risk_aversion)
    _validate_tau(tau)
    _validate_risk_free_rate(risk_free_rate)
    sigma_arr, labels = _extract_labeled_covariance(covariance_matrix)

    if market_weights is None:
        prior_weights_arr = _equal_weight_prior_array(len(labels))
        prior_method = PRIOR_WEIGHT_METHOD_EQUAL_WEIGHT
    else:
        prior_weights_arr = _validate_market_weights(market_weights, labels)
        prior_method = PRIOR_WEIGHT_METHOD_EXPLICIT

    pi_arr = risk_free_rate + risk_aversion * (sigma_arr @ prior_weights_arr)

    view_list = list(views) if views else []
    P, Q, Omega = _build_view_matrices(view_list, labels, sigma_arr, tau)

    tau_sigma = tau * sigma_arr
    posterior_arr = _posterior_returns(pi_arr, tau_sigma, P, Q, Omega)

    view_index = pd.Index([f"view_{i}" for i in range(len(view_list))], name="View")

    return BlackLittermanResult(
        prior_returns=pd.Series(pi_arr, index=labels, name="prior_expected_return"),
        posterior_returns=pd.Series(posterior_arr, index=labels, name="posterior_expected_return"),
        prior_weights=pd.Series(prior_weights_arr, index=labels, name="prior_weight"),
        P=pd.DataFrame(P, index=view_index, columns=labels),
        Q=pd.Series(Q, index=view_index, name="Q"),
        omega=pd.DataFrame(Omega, index=view_index, columns=view_index),
        metadata={
            "risk_aversion": risk_aversion,
            "tau": tau,
            "risk_free_rate": risk_free_rate,
            "prior_method": prior_method,
            "n_views": len(view_list),
        },
    )
