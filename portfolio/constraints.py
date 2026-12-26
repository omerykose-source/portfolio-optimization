"""Portfolio constraint builders for use with scipy.optimize.minimize.

Centralizes constraint/bound construction so optimization objectives in
``portfolio.optimizer`` stay focused on the objective function itself, and
so a bound/constraint shape used by multiple optimizer methods is defined
in exactly one place.

Current assumptions (long-only, fully invested):
    - weight >= 0 for every asset
    - weight <= max_weight for every asset (default max_weight=1.0, i.e.
      effectively unconstrained beyond long-only)
    - sum(weights) == 1

``long_only_bounds`` already takes ``max_weight`` as a parameter so a
future phase can pass e.g. 0.3 for a "no single asset over 30%" rule
without touching the optimizer's call sites — no per-asset or per-sector
exposure rules are implemented yet.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt


def long_only_bounds(n_assets: int, max_weight: float = 1.0) -> tuple[tuple[float, float], ...]:
    """Build per-asset (min, max) weight bounds for a long-only portfolio.

    Args:
        n_assets: Number of assets in the portfolio. Must be positive.
        max_weight: Maximum allowed weight per asset (default 1.0 = no
            cap beyond long-only). Must be in (0, 1] and large enough
            that a fully invested portfolio is still reachable
            (``max_weight >= 1 / n_assets``).

    Returns:
        Tuple of ``(0.0, max_weight)`` bounds, one per asset, suitable
        for ``scipy.optimize.minimize(..., bounds=...)``.

    Raises:
        ValueError: If ``n_assets`` is not positive, ``max_weight`` is
            not in ``(0, 1]``, or ``max_weight`` is too small for a
            fully invested portfolio to be reachable.
    """
    if n_assets <= 0:
        raise ValueError(f"n_assets must be positive, got {n_assets}.")
    if not (0.0 < max_weight <= 1.0):
        raise ValueError(f"max_weight must be in (0, 1], got {max_weight}.")
    if max_weight < 1.0 / n_assets:
        raise ValueError(
            f"max_weight ({max_weight}) is below the minimum per-asset weight "
            f"(1/{n_assets} = {1.0 / n_assets:.6f}) needed for a fully invested "
            "portfolio to be reachable."
        )
    return tuple((0.0, max_weight) for _ in range(n_assets))


def fully_invested_constraint() -> dict[str, Any]:
    """Build the scipy equality constraint enforcing sum(weights) == 1.

    Returns:
        A ``scipy.optimize.minimize`` constraint dict of type "eq".
    """
    return {"type": "eq", "fun": lambda weights: float(np.sum(weights) - 1.0)}


def target_return_constraint(
    mu: npt.NDArray[np.float64],
    target_return: float,
) -> dict[str, Any]:
    """Build the scipy equality constraint enforcing w.T @ mu == target_return.

    Args:
        mu: Expected returns, shape (n_assets,). Must be on the same
            basis (e.g. annualized) as ``target_return``.
        target_return: Required portfolio expected return.

    Returns:
        A ``scipy.optimize.minimize`` constraint dict of type "eq".
    """
    mu_arr = np.asarray(mu, dtype=float)
    return {"type": "eq", "fun": lambda weights: float(np.dot(weights, mu_arr) - target_return)}
