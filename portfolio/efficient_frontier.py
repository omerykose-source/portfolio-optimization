"""Efficient frontier construction.

Traces the constrained efficient frontier by repeated constrained
minimum-variance optimization across a grid of target returns — never by
randomly sampling portfolios. This module orchestrates
``portfolio.optimizer.PortfolioOptimizer`` (specifically its
``target_return`` method); it does not duplicate any MPT math of its own.

Branch selection (why the grid starts at the min-variance return, not the
absolute minimum feasible return):

    For a given volatility, there are generally two feasible portfolios:
    one on the upper (efficient) branch and one on the lower (inefficient)
    branch of the risk/return curve. The "efficient frontier" means only
    the upper branch — the set of portfolios that no other feasible
    portfolio both matches-or-beats on return and matches-or-beats on
    risk. The global minimum-variance portfolio is the single point where
    the two branches meet (the leftmost point of the curve); every
    feasible return above it traces the upper branch, every feasible
    return below it traces the (excluded) lower branch. So the displayed
    frontier's target-return grid runs from
    ``optimizer.min_variance().expected_return`` up to
    ``optimizer.feasible_return_range()[1]`` (the constrained maximum
    achievable return), not from ``feasible_return_range()[0]``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from portfolio.optimizer import PortfolioOptimizer


def generate_efficient_frontier(
    optimizer: PortfolioOptimizer,
    n_points: int = 50,
    risk_free_rate: float = 0.0,
) -> pd.DataFrame:
    """Trace the upper (efficient) branch of the constrained risk/return frontier.

    For each target return in an evenly spaced grid from the global
    minimum-variance portfolio's return up to the constrained maximum
    feasible return (see module docstring), solves
    ``optimizer.target_return(target_return=target, risk_free_rate=risk_free_rate)``
    and records the resulting portfolio. ``risk_free_rate`` and
    ``max_weight`` are therefore applied identically to every frontier
    point and to the optimizer's own ``min_variance``/``max_sharpe``
    results, since all of it runs through the same ``optimizer`` instance.

    No point is silently skipped: if any target in the grid is
    infeasible or the solver fails for it, the underlying ``ValueError``/
    ``OptimizationError`` propagates and frontier generation fails as a
    whole, rather than returning a frontier with quietly missing points.

    Args:
        optimizer: A constructed ``PortfolioOptimizer`` (already carries
            ``expected_returns``, ``covariance_matrix``, and
            ``max_weight``).
        n_points: Number of target-return points to sample. Must be >= 2.
        risk_free_rate: Annual decimal risk-free rate, used for every
            frontier point's reported ``sharpe_ratio`` (same convention
            as ``PortfolioOptimizer.min_variance``/``target_return``).

    Returns:
        DataFrame with one row per frontier point, columns
        ``target_return``, ``expected_return``, ``volatility``,
        ``sharpe_ratio``, and one ``weight_<asset>`` column per asset
        (named from the optimizer's own asset labels, or integer
        positions if the optimizer was constructed unlabeled).

    Raises:
        ValueError: If ``n_points < 2``.
        OptimizationError: If any frontier point's underlying
            ``target_return`` solve fails.
    """
    if n_points < 2:
        raise ValueError(f"n_points must be >= 2, got {n_points}.")

    min_variance_result = optimizer.min_variance(risk_free_rate=risk_free_rate)
    _, max_feasible_return = optimizer.feasible_return_range()

    target_grid = np.linspace(min_variance_result.expected_return, max_feasible_return, n_points)

    rows = []
    for target in target_grid:
        result = optimizer.target_return(target_return=float(target), risk_free_rate=risk_free_rate)
        row: dict[str, object] = {
            "target_return": float(target),
            "expected_return": result.expected_return,
            "volatility": result.volatility,
            "sharpe_ratio": result.sharpe_ratio,
        }
        for asset, weight in result.weights.items():
            row[f"weight_{asset}"] = weight
        rows.append(row)

    return pd.DataFrame(rows)
