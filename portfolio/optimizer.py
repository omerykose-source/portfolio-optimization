"""Portfolio optimization via explicit objective functions and scipy.optimize.minimize.

Four problems are implemented, all long-only and fully invested, with a
configurable per-asset maximum weight (default ``max_weight=1.0``, which
reproduces plain long-only with no extra cap):

    Minimum variance:    minimize   w.T @ Sigma @ w
                          subject to sum(w) = 1, 0 <= w_i <= max_weight

    Maximum Sharpe:       minimize  -(w.T @ mu - r_f) / sqrt(w.T @ Sigma @ w)
                          subject to sum(w) = 1, 0 <= w_i <= max_weight

    Target return:        minimize   w.T @ Sigma @ w
                          subject to sum(w) = 1, w.T @ mu = target_return,
                                     0 <= w_i <= max_weight

    Risk Parity / ERC:    minimize   sum((normalized_RC_i - risk_budget_i)^2)
                          subject to sum(w) = 1, 0 <= w_i <= max_weight
                          where normalized_RC_i = w_i * (Sigma @ w)_i / (w.T @ Sigma @ w)

No high-level portfolio optimization library is used — every objective is
explicit NumPy linear algebra, and ``scipy.optimize.minimize`` (SLSQP) is
the only solver dependency.

Risk Parity is architecturally a method on this SAME class, not a
separate class/module, even though it never reads ``mu``: every existing
call site (backtesting, Streamlit, strategy comparison) already builds a
full ``(mu, Sigma)`` ``EstimatedParameters`` pair before constructing a
``PortfolioOptimizer`` regardless of which strategy is ultimately run —
Equal Weight is the only strategy that skips constructing an optimizer at
all, by calling ``equal_weight_portfolio`` directly, and it does that
specifically to avoid validating/estimating mu it doesn't need, not
because of anything architectural about this class. Adding
``risk_parity()`` here costs nothing extra for any caller, and it reuses
this class's shared bounds/labels/validation machinery exactly like
``min_variance()`` already does (which also ignores ``mu``) — a small,
separate "covariance-only" optimizer class would have duplicated all of
that for no benefit. ``risk_parity()`` is documented, and tested, to
never read ``self._mu``.

Design notes:
    - ``PortfolioOptimizer`` holds ``mu``/``sigma`` once (validated at
      construction) so the four methods don't each re-validate and
      re-accept the same shared inputs — see the class docstring.
    - The objective functions passed to SciPy (``_variance_objective``,
      ``_negative_sharpe_objective``, ``_erc_objective``) are deliberately
      raw NumPy, NOT calls into ``portfolio.metrics``. SLSQP evaluates the
      objective many times per solve, including at intermediate, possibly
      transiently-infeasible iterates; ``metrics.sharpe_ratio`` raises on
      near-zero volatility and ``metrics.portfolio_variance`` re-validates
      shape/symmetry/finiteness on every call — running that at solver
      speed would be needlessly slow and could crash mid-solve on an
      intermediate point the solver would have stepped away from anyway.
      Once a solution is found, the *final* weights are run back through
      ``portfolio.metrics`` (the actual public API) to compute the
      reported statistics — see ``PortfolioOptimizer._build_result``/
      ``_build_risk_parity_result``.
    - This module knows nothing about dates, rolling windows, or
      rebalancing — it optimizes a single, already-computed ``mu``/
      ``sigma`` pair. That's the future backtesting layer's job.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.optimize import OptimizeResult, minimize

from portfolio import constraints, metrics

_SLSQP_OPTIONS = {"maxiter": 1000, "ftol": 1e-12}
_SUM_TOLERANCE = 1e-6
_BOUNDS_TOLERANCE = 1e-6
_TARGET_RETURN_TOLERANCE = 1e-4
_MIN_VOLATILITY_FOR_SHARPE = 1e-12


class OptimizationError(RuntimeError):
    """Raised when a well-posed optimization problem cannot be solved.

    Reserved for failures discovered *after* input validation passes —
    the solver didn't converge, or converged to something that isn't
    actually a valid portfolio (non-finite weights, weights that don't
    sum to 1, bounds violations, or a target-return constraint that
    wasn't actually met). Invalid inputs (bad mu/sigma, infeasible target
    before solving) raise ``ValueError`` instead — see each method's
    docstring.
    """


@dataclass(frozen=True)
class OptimizationResult:
    """Result of a single portfolio optimization run.

    Attributes:
        weights: Optimal weights. A ``pd.Series`` indexed by asset label
            when the optimizer was constructed with labeled
            (``pd.Series``/``pd.DataFrame``) inputs, otherwise indexed
            0..n_assets-1.
        expected_return: Portfolio expected return at ``weights``
            (``metrics.portfolio_return``), same basis as the
            optimizer's ``expected_returns``.
        volatility: Portfolio volatility at ``weights``
            (``metrics.portfolio_volatility``), same basis as the
            optimizer's ``covariance_matrix``.
        sharpe_ratio: Sharpe ratio at ``weights``
            (``metrics.sharpe_ratio``), or ``None`` if volatility is at
            or near zero, where the Sharpe ratio is undefined rather
            than a large/misleading number.
        success: Always ``True`` for a returned result — solver failures
            raise ``OptimizationError`` rather than producing a "failed"
            result object. Kept as an explicit field (rather than
            omitted) so callers/logging code have a status to display
            without special-casing "did this call raise."
        message: Human-readable solver status message.
    """

    weights: pd.Series
    expected_return: float
    volatility: float
    sharpe_ratio: float | None
    success: bool
    message: str


@dataclass(frozen=True)
class RiskParityResult:
    """Result of ``PortfolioOptimizer.risk_parity`` — see that method's docstring.

    Deliberately has NO ``expected_return``/``sharpe_ratio`` field,
    unlike ``OptimizationResult``: Risk Parity's objective never reads
    expected returns at all. When those statistics are wanted for
    display/comparison (see ``portfolio.comparison``), they are
    evaluated separately against a chosen ``mu`` via
    ``metrics.portfolio_return``/``sharpe_ratio`` — never baked into
    this result, so it stays impossible to mistake them for having
    influenced the Risk Parity weights.

    Attributes:
        weights: Risk Parity weights. Same labeling convention as
            ``OptimizationResult.weights``.
        volatility: Portfolio volatility at ``weights``
            (``metrics.portfolio_volatility``).
        risk_contributions: Per-asset risk contribution
            (``metrics.risk_contributions``) — sums to ``volatility``.
        normalized_risk_contributions: Per-asset SHARE of total
            portfolio risk (``metrics.normalized_risk_contributions``)
            — sums to 1.0. Approximately EQUAL across assets only when
            ``max_weight`` allows it; under a binding ``max_weight`` the
            shares are generally UNEQUAL — always inspect this field
            rather than assuming exact equal risk contribution was
            achieved (see ``risk_parity``'s docstring).
        success: Always ``True`` for a returned result (solver failures
            raise ``OptimizationError`` instead) — see
            ``OptimizationResult.success``.
        message: Human-readable solver status message.
    """

    weights: pd.Series
    volatility: float
    risk_contributions: pd.Series
    normalized_risk_contributions: pd.Series
    success: bool
    message: str


def equal_weight_portfolio(n_assets: int) -> npt.NDArray[np.float64]:
    """Build the equal-weight portfolio: w_i = 1 / n_assets for every asset.

    Used as the optimizer's deterministic initial guess (never random —
    this keeps optimization runs reproducible) and is also useful
    standalone as an equal-weight benchmark for comparison.

    Args:
        n_assets: Number of assets. Must be positive.

    Returns:
        Array of shape (n_assets,), each entry equal to 1/n_assets.

    Raises:
        ValueError: If ``n_assets`` is not positive.
    """
    if n_assets <= 0:
        raise ValueError(f"n_assets must be positive, got {n_assets}.")
    return np.full(n_assets, 1.0 / n_assets)


def _variance_objective(weights: npt.NDArray[np.float64], sigma: npt.NDArray[np.float64]) -> float:
    """w.T @ Sigma @ w, written explicitly for the solver's objective."""
    return float(weights @ sigma @ weights)


def _negative_sharpe_objective(
    weights: npt.NDArray[np.float64],
    mu: npt.NDArray[np.float64],
    sigma: npt.NDArray[np.float64],
    risk_free_rate: float,
) -> float:
    """-(w.T @ mu - risk_free_rate) / sqrt(w.T @ Sigma @ w).

    SciPy only minimizes, so maximizing Sharpe means minimizing its
    negative. Returns +inf (never selected by the solver) rather than
    dividing by ~0 at a degenerate zero-variance iterate.
    """
    portfolio_return = float(weights @ mu)
    portfolio_volatility = float(np.sqrt(weights @ sigma @ weights))
    if portfolio_volatility < _MIN_VOLATILITY_FOR_SHARPE:
        return float("inf")
    return -(portfolio_return - risk_free_rate) / portfolio_volatility


def _erc_objective(
    weights: npt.NDArray[np.float64],
    sigma: npt.NDArray[np.float64],
    risk_budgets: npt.NDArray[np.float64],
) -> float:
    """sum((normalized_risk_contribution_i - risk_budget_i)^2), for the solver's objective.

    Raw NumPy (not ``portfolio.metrics`` calls) for the same reason
    ``_variance_objective``/``_negative_sharpe_objective`` are — see
    module docstring. Returns +inf (never selected by the solver)
    rather than dividing by ~0 at a degenerate near-zero-volatility
    iterate.
    """
    portfolio_variance = float(weights @ sigma @ weights)
    sigma_p = np.sqrt(max(portfolio_variance, 0.0))
    if sigma_p < _MIN_VOLATILITY_FOR_SHARPE:
        return float("inf")
    marginal_contributions = (sigma @ weights) / sigma_p
    risk_contributions = weights * marginal_contributions
    normalized_contributions = risk_contributions / sigma_p
    return float(np.sum((normalized_contributions - risk_budgets) ** 2))


def _max_linear_combination(values: npt.NDArray[np.float64], max_weight: float) -> float:
    """Maximize w.T @ values subject to sum(w)=1, 0<=w_i<=max_weight — closed form.

    The feasible region {w : sum(w)=1, 0<=w_i<=max_weight} is a bounded
    transportation polytope and the objective is linear in w, so the
    optimum is attained by greedily allocating max_weight to the
    highest-value entries first (the standard fractional-knapsack
    argument) until the unit budget is exhausted. No SciPy call is
    needed for this simple linear sub-problem — see
    ``PortfolioOptimizer.feasible_return_range``, its only caller.
    """
    remaining = 1.0
    total = 0.0
    for value in np.sort(values)[::-1]:
        take = min(max_weight, remaining)
        total += take * value
        remaining -= take
        if remaining <= 0.0:
            break
    return float(total)


class PortfolioOptimizer:
    """Chooses portfolio weights for a fixed (expected_returns, covariance_matrix) pair.

    Validates and stores ``expected_returns``/``covariance_matrix`` once,
    so ``min_variance()``, ``max_sharpe()``, ``target_return()``, and
    ``equal_weight()`` can each be called without re-supplying or
    re-validating the shared inputs. A class was chosen over standalone
    functions specifically for this: all four share the same mu, Sigma,
    asset labels, bounds, and fully-invested constraint — a class lets
    that be validated and prepared exactly once, and lets every method
    return weights labeled with the same asset index. This is also what
    makes ``portfolio.comparison.compare_strategies`` able to compare
    them meaningfully: every strategy it reports comes from calling a
    different method on this SAME instance, so they are guaranteed to
    share one mu, one Sigma, and one max_weight.

    This class is purely mathematical: it has no knowledge of dates,
    price history, rolling windows, or rebalancing. It optimizes whatever
    ``expected_returns``/``covariance_matrix`` it was given.

    ``max_weight`` (default 1.0, i.e. plain long-only) is likewise stored
    once at construction and applied identically by every method —
    including the efficient frontier, which is built entirely from
    repeated calls to this same optimizer's ``target_return``.

    Example:
        >>> optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=0.3)
        >>> result = optimizer.max_sharpe(risk_free_rate=0.03)
        >>> result.weights
    """

    def __init__(
        self,
        expected_returns: pd.Series | npt.ArrayLike,
        covariance_matrix: pd.DataFrame | npt.ArrayLike,
        max_weight: float = 1.0,
    ) -> None:
        """Validate and store the shared optimization inputs.

        Args:
            expected_returns: Annualized expected returns, length
                n_assets. If a ``pd.Series``, its index becomes the
                asset labels used on every returned ``OptimizationResult.weights``.
            covariance_matrix: Annualized covariance matrix, n_assets x
                n_assets. If a ``pd.DataFrame``, its index/columns must
                match ``expected_returns.index`` when that is also
                labeled.
            max_weight: Maximum weight allowed for any single asset,
                applied identically by every method on this instance.
                Must be in ``(0, 1]`` and large enough that a fully
                invested portfolio remains reachable (``max_weight >=
                1 / n_assets``) — validated immediately via
                ``constraints.long_only_bounds``, so an infeasible setup
                (e.g. 4 assets at a 20% cap) fails here, before any
                SciPy call. Default 1.0 reproduces plain long-only
                exactly (no extra cap beyond ``>= 0``).

        Raises:
            ValueError: If ``expected_returns``/``covariance_matrix``
                have mismatched or invalid dimensions, contain
                NaN/infinite values, ``covariance_matrix`` is not square
                or not symmetric, labeled asset indices disagree, or
                ``max_weight`` is outside ``(0, 1]`` or too small for
                ``n_assets`` assets to be fully invested. (Finiteness,
                squareness, and symmetry are delegated to
                ``portfolio.metrics.portfolio_return``/``portfolio_variance``
                rather than re-implemented here.)
        """
        mu_arr = np.asarray(expected_returns, dtype=float)
        sigma_arr = np.asarray(covariance_matrix, dtype=float)

        if mu_arr.ndim != 1:
            raise ValueError(f"expected_returns must be one-dimensional, got shape {mu_arr.shape}.")
        if mu_arr.shape[0] == 0:
            raise ValueError("expected_returns must contain at least one asset.")
        if sigma_arr.ndim != 2 or sigma_arr.shape[0] != sigma_arr.shape[1]:
            raise ValueError(
                f"covariance_matrix must be a square 2D matrix, got shape {sigma_arr.shape}."
            )
        if sigma_arr.shape[0] != mu_arr.shape[0]:
            raise ValueError(
                f"expected_returns has {mu_arr.shape[0]} asset(s) but covariance_matrix is "
                f"{sigma_arr.shape[0]}x{sigma_arr.shape[0]}; dimensions must match."
            )

        n_assets = mu_arr.shape[0]
        # Validates 0 < max_weight <= 1 and max_weight >= 1/n_assets (a
        # fully invested portfolio must be reachable) before anything
        # touches SciPy — the single source of truth for bounds, reused
        # by every method below instead of each rebuilding its own.
        # Because this succeeds, 1/n_assets <= max_weight is now
        # guaranteed, which is exactly why equal_weight_portfolio stays a
        # valid initial guess for every method without further checking.
        bounds = constraints.long_only_bounds(n_assets, max_weight)

        probe_weights = equal_weight_portfolio(n_assets)
        # Reuse metrics.py's own validation (finiteness, symmetry, and
        # sigma's internal index/columns self-consistency) instead of
        # duplicating it — any defect in mu/sigma surfaces as a ValueError
        # from these two calls.
        metrics.portfolio_return(probe_weights, expected_returns)
        metrics.portfolio_variance(probe_weights, covariance_matrix)

        mu_labels = expected_returns.index if isinstance(expected_returns, pd.Series) else None
        sigma_labels = (
            covariance_matrix.index if isinstance(covariance_matrix, pd.DataFrame) else None
        )
        if mu_labels is not None and sigma_labels is not None and not mu_labels.equals(sigma_labels):
            raise ValueError(
                "expected_returns and covariance_matrix asset labels do not match: "
                f"expected_returns index={list(mu_labels)}, "
                f"covariance_matrix index={list(sigma_labels)}."
            )

        self._asset_labels = mu_labels if mu_labels is not None else sigma_labels
        self._mu = mu_arr
        self._sigma = sigma_arr
        self._n_assets = n_assets
        self._max_weight = max_weight
        self._bounds = bounds

    def min_variance(self, risk_free_rate: float = 0.0) -> OptimizationResult:
        """Solve the minimum-variance portfolio: minimize w.T @ Sigma @ w.

        Subject to sum(w) = 1 and 0 <= w_i <= max_weight (long-only,
        fully invested). For a single-asset universe, trivially returns
        weight=1.0 without invoking the solver.

        ``risk_free_rate`` plays no part in finding the weights — minimum
        variance is a risk-only objective — it is used solely to compute
        the *reported* ``OptimizationResult.sharpe_ratio``, on the same
        annual-decimal-rate convention as ``max_sharpe``/
        ``portfolio.metrics.sharpe_ratio``. Pass the same
        ``risk_free_rate`` you use elsewhere if you want Sharpe ratios
        that are comparable across ``min_variance``/``max_sharpe``/
        ``target_return`` results.

        Args:
            risk_free_rate: Annual decimal risk-free rate, used only for
                the reported ``sharpe_ratio``.

        Returns:
            The minimum-variance ``OptimizationResult``.

        Raises:
            ValueError: If ``risk_free_rate`` is not finite.
            OptimizationError: If the solver fails to converge or
                produces an invalid result.
        """
        self._validate_risk_free_rate(risk_free_rate)

        if self._n_assets == 1:
            return self._single_asset_result(risk_free_rate=risk_free_rate)

        solver_result = minimize(
            fun=_variance_objective,
            x0=equal_weight_portfolio(self._n_assets),
            args=(self._sigma,),
            method="SLSQP",
            bounds=self._bounds,
            constraints=[constraints.fully_invested_constraint()],
            options=_SLSQP_OPTIONS,
        )
        return self._build_result(solver_result, risk_free_rate=risk_free_rate)

    def max_sharpe(self, risk_free_rate: float = 0.0) -> OptimizationResult:
        """Solve the maximum-Sharpe portfolio: minimize -(w.T@mu - r_f) / sqrt(w.T@Sigma@w).

        Subject to sum(w) = 1 and 0 <= w_i <= max_weight. ``risk_free_rate``
        must be an annual decimal rate on the same basis as the
        ``expected_returns``/``covariance_matrix`` this optimizer was
        constructed with (matching ``portfolio.metrics.sharpe_ratio``'s
        convention). Unlike ``min_variance``/``target_return``, here
        ``risk_free_rate`` is not just a reporting parameter — it is part
        of the optimization objective itself, and the *same* value is
        then used to compute the reported ``sharpe_ratio``, so the
        weights found and the Sharpe ratio reported are always mutually
        consistent. For a single-asset universe, trivially returns
        weight=1.0 without invoking the solver.

        Args:
            risk_free_rate: Annual decimal risk-free rate.

        Returns:
            The maximum-Sharpe ``OptimizationResult``.

        Raises:
            ValueError: If ``risk_free_rate`` is not finite.
            OptimizationError: If the solver fails to converge or
                produces an invalid result.
        """
        self._validate_risk_free_rate(risk_free_rate)

        if self._n_assets == 1:
            return self._single_asset_result(risk_free_rate=risk_free_rate)

        solver_result = minimize(
            fun=_negative_sharpe_objective,
            x0=equal_weight_portfolio(self._n_assets),
            args=(self._mu, self._sigma, risk_free_rate),
            method="SLSQP",
            bounds=self._bounds,
            constraints=[constraints.fully_invested_constraint()],
            options=_SLSQP_OPTIONS,
        )
        return self._build_result(solver_result, risk_free_rate=risk_free_rate)

    def target_return(self, target_return: float, risk_free_rate: float = 0.0) -> OptimizationResult:
        """Solve the minimum-variance portfolio subject to a target expected return.

        Minimizes w.T @ Sigma @ w subject to sum(w) = 1, w.T @ mu =
        target_return, and 0 <= w_i <= max_weight. Feasibility is checked
        before the solver runs, via ``feasible_return_range()`` — a
        target outside that range is rejected immediately with a
        ``ValueError`` rather than handed to SciPy. See
        ``feasible_return_range`` for why this is NOT simply
        [min(mu), max(mu)] once ``max_weight < 1.0``.

        Args:
            target_return: Required portfolio expected return, same
                basis as ``expected_returns``.
            risk_free_rate: Annual decimal risk-free rate, used only for
                the reported ``sharpe_ratio`` (not part of the
                optimization objective) — same convention as
                ``min_variance``/``max_sharpe``.

        Returns:
            The target-return ``OptimizationResult``.

        Raises:
            ValueError: If ``target_return`` or ``risk_free_rate`` is not
                finite, or ``target_return`` is outside the achievable
                range.
            OptimizationError: If the solver fails to converge, produces
                an invalid result, or converges without actually meeting
                the target-return constraint within tolerance.
        """
        if not np.isfinite(target_return):
            raise ValueError(f"target_return must be finite, got {target_return}.")
        self._validate_risk_free_rate(risk_free_rate)
        self._validate_target_return_feasibility(target_return)

        if self._n_assets == 1:
            return self._single_asset_result(risk_free_rate=risk_free_rate)

        solver_result = minimize(
            fun=_variance_objective,
            x0=equal_weight_portfolio(self._n_assets),
            args=(self._sigma,),
            method="SLSQP",
            bounds=self._bounds,
            constraints=[
                constraints.fully_invested_constraint(),
                constraints.target_return_constraint(self._mu, target_return),
            ],
            options=_SLSQP_OPTIONS,
        )
        result = self._build_result(solver_result, risk_free_rate=risk_free_rate)

        if abs(result.expected_return - target_return) > _TARGET_RETURN_TOLERANCE:
            raise OptimizationError(
                f"Solver converged but achieved return ({result.expected_return:.6f}) does "
                f"not match target_return ({target_return:.6f}) within tolerance "
                f"({_TARGET_RETURN_TOLERANCE})."
            )
        return result

    def equal_weight(self, risk_free_rate: float = 0.0) -> OptimizationResult:
        """Evaluate the equal-weight portfolio (w_i = 1/n_assets) as a benchmark.

        No optimization is performed — equal weights are fixed by
        definition, so this only evaluates them through the existing
        metrics layer (``metrics.portfolio_return``/``portfolio_volatility``/
        ``sharpe_ratio``), exactly like ``_build_result`` does for the
        solved strategies. ``__init__`` already requires ``max_weight >=
        1 / n_assets`` for ANY valid configuration (otherwise
        construction itself raises), so equal weights are always
        feasible under this optimizer's own ``max_weight`` — there is
        nothing to solve or validate here beyond ``risk_free_rate``.

        Args:
            risk_free_rate: Annual decimal risk-free rate, used only for
                the reported ``sharpe_ratio`` — same convention as
                ``min_variance``/``target_return``.

        Returns:
            The equal-weight ``OptimizationResult``.

        Raises:
            ValueError: If ``risk_free_rate`` is not finite.
        """
        self._validate_risk_free_rate(risk_free_rate)
        weights = equal_weight_portfolio(self._n_assets)
        return OptimizationResult(
            weights=self._label_weights(weights),
            expected_return=metrics.portfolio_return(weights, self._mu),
            volatility=metrics.portfolio_volatility(weights, self._sigma),
            sharpe_ratio=self._safe_sharpe_ratio(weights, risk_free_rate),
            success=True,
            message="Equal-weight benchmark: w_i = 1/n_assets for every asset (not optimized).",
        )

    def risk_parity(self, risk_budgets: npt.ArrayLike | None = None) -> RiskParityResult:
        """Solve the Equal Risk Contribution (ERC) / Risk Parity portfolio.

        Allocates capital so each asset contributes an equal (or custom
        ``risk_budgets``) SHARE of total portfolio volatility — entirely
        independent of expected returns. This method NEVER reads
        ``self._mu``; changing the expected-return estimator while
        holding ``covariance_matrix`` fixed is guaranteed not to change
        this method's result (see tests — this is the whole point of
        Risk Parity, not an incidental property).

        Minimizes
        ``sum((normalized_risk_contribution_i - risk_budget_i)^2)``
        subject to ``sum(w) = 1``, ``0 <= w_i <= max_weight`` — the SAME
        centralized bounds every other method on this class uses (see
        ``__init__``). With a sufficiently tight ``max_weight``, exact
        equal risk contribution can be mathematically infeasible (e.g. a
        volatile asset capped below the weight equal risk contribution
        would require); this method then returns the BEST constrained
        solution found and reports its ACTUAL (possibly unequal) risk
        contributions via ``RiskParityResult.normalized_risk_contributions``
        — it never claims exact equality it did not achieve.

        For a single-asset universe, trivially returns weight=1.0 (100%
        of portfolio risk, by definition) without invoking the solver.

        Args:
            risk_budgets: Target risk-contribution shares, length
                n_assets, non-negative, finite, summing to ~1. ``None``
                (default) means equal risk budgets (``1 / n_assets``
                each).

        Returns:
            A ``RiskParityResult``.

        Raises:
            ValueError: If ``risk_budgets`` fails validation (wrong
                length, negative, non-finite, or does not sum to ~1).
            OptimizationError: If the solver fails to converge, produces
                an invalid result, or the solution's portfolio volatility
                is at or near zero (risk contributions undefined).
        """
        budgets = self._validate_risk_budgets(risk_budgets)

        if self._n_assets == 1:
            weights = np.array([1.0])
            volatility = metrics.portfolio_volatility(weights, self._sigma)
            return RiskParityResult(
                weights=self._label_weights(weights),
                volatility=volatility,
                risk_contributions=self._label_weights(np.array([volatility]), name="risk_contribution"),
                normalized_risk_contributions=self._label_weights(
                    np.array([1.0]), name="normalized_risk_contribution"
                ),
                success=True,
                message="Single-asset universe: the only long-only, fully invested portfolio is "
                "weight=1.0, trivially 100% of portfolio risk.",
            )

        solver_result = minimize(
            fun=_erc_objective,
            x0=equal_weight_portfolio(self._n_assets),
            args=(self._sigma, budgets),
            method="SLSQP",
            bounds=self._bounds,
            constraints=[constraints.fully_invested_constraint()],
            options=_SLSQP_OPTIONS,
        )
        return self._build_risk_parity_result(solver_result)

    def _validate_risk_budgets(self, risk_budgets: npt.ArrayLike | None) -> npt.NDArray[np.float64]:
        """``None`` means equal risk budgets; otherwise validate length/finiteness/sign/sum."""
        if risk_budgets is None:
            return np.full(self._n_assets, 1.0 / self._n_assets)
        arr = np.asarray(risk_budgets, dtype=float)
        if arr.ndim != 1 or arr.shape[0] != self._n_assets:
            raise ValueError(
                f"risk_budgets must be one-dimensional with length {self._n_assets}, got shape {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("risk_budgets contains NaN or infinite values.")
        if np.any(arr < 0):
            raise ValueError(f"risk_budgets must be non-negative, got {arr}.")
        if not np.isclose(arr.sum(), 1.0, atol=1e-6):
            raise ValueError(f"risk_budgets must sum to 1 (within tolerance), got sum={arr.sum():.6f}.")
        return arr

    def evaluate(self, weights: pd.Series | npt.ArrayLike, risk_free_rate: float = 0.0) -> OptimizationResult:
        """Evaluate an ARBITRARY weight vector against this optimizer's own mu/Sigma.

        No optimization happens here — ``weights`` is taken exactly as
        given (e.g. a ``RiskParityResult.weights``, which was NOT
        computed from ``mu`` at all) and run through the same
        ``metrics.portfolio_return``/``portfolio_volatility``/
        ``sharpe_ratio`` pipeline every other method's result uses, so
        the figures stay on the exact same basis and are directly
        comparable. This is the ONLY way ``portfolio.comparison``/the
        Streamlit UI attach expected-return statistics to a Risk Parity
        result: those statistics are evaluation metrics only and never
        feed back into the weights themselves.

        Args:
            weights: Weights to evaluate, length n_assets, summing to
                ~1 (not re-validated against ``max_weight`` — that was
                already enforced wherever these weights came from).
            risk_free_rate: Annual decimal risk-free rate, same
                convention as ``min_variance``/``max_sharpe``.

        Returns:
            An ``OptimizationResult`` with ``success=True`` (there is no
            solver here, so nothing to "fail" beyond input validation).

        Raises:
            ValueError: If ``risk_free_rate`` is not finite, or
                ``weights`` fails ``metrics.validate_weights`` (wrong
                length, NaN/infinite, does not sum to ~1).
        """
        self._validate_risk_free_rate(risk_free_rate)
        w = metrics.validate_weights(weights, n_assets=self._n_assets)
        return OptimizationResult(
            weights=self._label_weights(w),
            expected_return=metrics.portfolio_return(w, self._mu),
            volatility=metrics.portfolio_volatility(w, self._sigma),
            sharpe_ratio=self._safe_sharpe_ratio(w, risk_free_rate),
            success=True,
            message="Evaluation only: these weights were not produced by optimizing against mu.",
        )

    @staticmethod
    def _validate_risk_free_rate(risk_free_rate: float) -> None:
        """Shared finiteness check so all three methods validate identically."""
        if not np.isfinite(risk_free_rate):
            raise ValueError(f"risk_free_rate must be finite, got {risk_free_rate}.")

    def feasible_return_range(self) -> tuple[float, float]:
        """Compute the achievable portfolio expected-return range under max_weight.

        The feasible set is {w : sum(w) = 1, 0 <= w_i <= max_weight}.
        Expected return is linear in w, so the min/max achievable return
        over this set has a closed-form solution and needs no SciPy call:
        allocate max_weight to the lowest/highest-return assets first (in
        sorted order) until the unit budget is used up — see
        ``_max_linear_combination``.

        This is exactly [min(mu), max(mu)] when ``max_weight == 1.0``
        (one asset can absorb the whole budget), but shrinks once
        ``max_weight < 1.0`` — e.g. with 4 assets and a 20% cap, no
        portfolio can reach a single asset's full expected return no
        matter how good it is, since at most 20% can be allocated to it.

        Used both to validate ``target_return`` before solving, and by
        ``portfolio.efficient_frontier`` to size its target-return grid.

        Returns:
            ``(min_return, max_return)``: the minimum and maximum
            portfolio expected return achievable by any long-only, fully
            invested portfolio respecting ``max_weight``.
        """
        max_return = _max_linear_combination(self._mu, self._max_weight)
        min_return = -_max_linear_combination(-self._mu, self._max_weight)
        return min_return, max_return

    def _validate_target_return_feasibility(self, target_return: float) -> None:
        """Reject a target outside the constrained feasible return range before solving."""
        min_return, max_return = self.feasible_return_range()
        tol = 1e-9
        if target_return < min_return - tol or target_return > max_return + tol:
            raise ValueError(
                f"target_return ({target_return:.6f}) is infeasible for a long-only, fully "
                f"invested portfolio with max_weight={self._max_weight}: achievable expected "
                f"returns range from {min_return:.6f} to {max_return:.6f}."
            )

    def _single_asset_result(self, risk_free_rate: float) -> OptimizationResult:
        """The only long-only, fully invested single-asset portfolio: weight=1.0."""
        weights = np.array([1.0])
        return OptimizationResult(
            weights=self._label_weights(weights),
            expected_return=metrics.portfolio_return(weights, self._mu),
            volatility=metrics.portfolio_volatility(weights, self._sigma),
            sharpe_ratio=self._safe_sharpe_ratio(weights, risk_free_rate),
            success=True,
            message="Single-asset universe: the only long-only, fully invested portfolio is weight=1.0.",
        )

    def _build_result(self, solver_result: OptimizeResult, risk_free_rate: float) -> OptimizationResult:
        """Turn a raw SciPy result into a validated OptimizationResult, or raise.

        Never trusts ``solver_result`` merely because SciPy returned an
        object: convergence, finiteness, the sum-to-1 constraint, and
        bounds are all checked explicitly. Only once all of those pass
        within tolerance is the (still-tiny) floating-point residual
        clipped/renormalized away — a materially invalid result is never
        silently "fixed", only ever rejected via ``OptimizationError``.
        """
        if not solver_result.success:
            raise OptimizationError(
                f"Solver did not converge: {solver_result.message} "
                f"(status={solver_result.status})."
            )

        weights = np.asarray(solver_result.x, dtype=float)

        if not np.all(np.isfinite(weights)):
            raise OptimizationError("Solver returned non-finite weights.")
        if abs(weights.sum() - 1.0) > _SUM_TOLERANCE:
            raise OptimizationError(
                f"Solver weights sum to {weights.sum():.8f}, not 1 within tolerance "
                f"({_SUM_TOLERANCE})."
            )
        if np.any(weights < -_BOUNDS_TOLERANCE) or np.any(weights > self._max_weight + _BOUNDS_TOLERANCE):
            raise OptimizationError(
                f"Solver weights violate bounds [0, {self._max_weight}]: "
                f"min={weights.min():.8f}, max={weights.max():.8f}."
            )

        # Both checks above already confirmed the deviation is trivial
        # floating-point noise (within _SUM_TOLERANCE / _BOUNDS_TOLERANCE);
        # this clip+renormalize only ever tidies up noise already proven
        # small, never masks a materially invalid result.
        weights = np.clip(weights, 0.0, self._max_weight)
        weights = weights / weights.sum()

        return OptimizationResult(
            weights=self._label_weights(weights),
            expected_return=metrics.portfolio_return(weights, self._mu),
            volatility=metrics.portfolio_volatility(weights, self._sigma),
            sharpe_ratio=self._safe_sharpe_ratio(weights, risk_free_rate),
            success=True,
            message=str(solver_result.message),
        )

    def _build_risk_parity_result(self, solver_result: OptimizeResult) -> RiskParityResult:
        """Turn a raw SciPy result into a validated RiskParityResult, or raise.

        Same never-trust-the-solver discipline as ``_build_result``
        (convergence, finiteness, sum-to-1, bounds all checked
        explicitly before any floating-point-noise cleanup), plus a
        Risk-Parity-specific check: the final risk contributions
        themselves must be computable (portfolio volatility not at/near
        zero at the solution).
        """
        if not solver_result.success:
            raise OptimizationError(
                f"Risk Parity solver did not converge: {solver_result.message} "
                f"(status={solver_result.status})."
            )

        weights = np.asarray(solver_result.x, dtype=float)

        if not np.all(np.isfinite(weights)):
            raise OptimizationError("Risk Parity solver returned non-finite weights.")
        if abs(weights.sum() - 1.0) > _SUM_TOLERANCE:
            raise OptimizationError(
                f"Risk Parity solver weights sum to {weights.sum():.8f}, not 1 within tolerance "
                f"({_SUM_TOLERANCE})."
            )
        if np.any(weights < -_BOUNDS_TOLERANCE) or np.any(weights > self._max_weight + _BOUNDS_TOLERANCE):
            raise OptimizationError(
                f"Risk Parity solver weights violate bounds [0, {self._max_weight}]: "
                f"min={weights.min():.8f}, max={weights.max():.8f}."
            )

        weights = np.clip(weights, 0.0, self._max_weight)
        weights = weights / weights.sum()

        try:
            volatility = metrics.portfolio_volatility(weights, self._sigma)
            risk_contribs = metrics.risk_contributions(weights, self._sigma)
            normalized_risk_contribs = metrics.normalized_risk_contributions(weights, self._sigma)
        except ValueError as exc:
            raise OptimizationError(
                f"Risk Parity solution has undefined risk contributions: {exc}"
            ) from exc

        return RiskParityResult(
            weights=self._label_weights(weights),
            volatility=volatility,
            risk_contributions=self._label_weights(np.asarray(risk_contribs), name="risk_contribution"),
            normalized_risk_contributions=self._label_weights(
                np.asarray(normalized_risk_contribs), name="normalized_risk_contribution"
            ),
            success=True,
            message=str(solver_result.message),
        )

    def _label_weights(self, weights: npt.NDArray[np.float64], name: str = "weight") -> pd.Series:
        index = self._asset_labels if self._asset_labels is not None else pd.RangeIndex(self._n_assets)
        return pd.Series(weights, index=index, name=name)

    def _safe_sharpe_ratio(self, weights: npt.NDArray[np.float64], risk_free_rate: float) -> float | None:
        try:
            return metrics.sharpe_ratio(weights, self._mu, self._sigma, risk_free_rate=risk_free_rate)
        except ValueError:
            # Volatility at/near zero: Sharpe is undefined, not an optimizer failure.
            return None
