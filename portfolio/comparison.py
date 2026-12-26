"""Historical / in-sample strategy comparison against an Equal Weight benchmark.

**This is NOT backtesting.** Every number this module produces is
evaluated on the exact same historical ``mu``/``Sigma`` estimates that
were used to find the optimized weights in the first place. It describes
how these portfolios would have looked *on the data they were fit to* —
it says nothing about future or out-of-sample performance, and nothing
here should be read as a prediction, a ranking, or a recommendation.
Rolling-window, look-ahead-bias-free backtesting is a separate, later
feature (see ``backtesting``).

This module orchestrates ``portfolio.optimizer``/``portfolio.metrics``;
it does not reproduce any portfolio-return, volatility, or Sharpe
formula of its own. Every strategy compared is a method call on the
SAME ``PortfolioOptimizer`` instance passed in, so every strategy is
guaranteed to share one expected-return vector, one covariance matrix,
one ``max_weight``, and (since the caller passes it once) one
``risk_free_rate``.
"""

from __future__ import annotations

import pandas as pd

from portfolio.optimizer import OptimizationResult, PortfolioOptimizer

STRATEGY_EQUAL_WEIGHT = "Equal Weight"
STRATEGY_MIN_VARIANCE = "Minimum Variance"
STRATEGY_MAX_SHARPE = "Maximum Sharpe"
STRATEGY_RISK_PARITY = "Risk Parity"
STRATEGY_TARGET_RETURN = "Target Return"


def compare_strategies(
    optimizer: PortfolioOptimizer,
    risk_free_rate: float,
    target_return: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare Equal Weight, Minimum Variance, Maximum Sharpe, and Risk Parity (plus optionally Target Return).

    Historical/in-sample only — see module docstring.

    Every strategy is produced by calling a method on the SAME
    ``optimizer`` instance, so every one necessarily shares:
        - the same expected-return vector and covariance matrix
        - the same ``max_weight`` constraint (Equal Weight is not itself
          constrained by an optimization, but is always feasible under
          ``max_weight`` by construction — see
          ``PortfolioOptimizer.equal_weight``)
        - the same ``risk_free_rate``, passed once here and forwarded
          identically to every strategy's reported Sharpe ratio

    Risk Parity is special: ``PortfolioOptimizer.risk_parity()`` never
    reads ``expected_returns`` at all, so its WEIGHTS do not depend on
    the optimizer's ``mu``. Its reported "Expected Return"/"Sharpe
    Ratio" in the returned ``summary`` are evaluation metrics only —
    computed by running those (mu-independent) weights back through
    ``PortfolioOptimizer.evaluate`` against this SAME ``mu`` — and never
    fed back into (or used to choose) the Risk Parity weights
    themselves. Changing only ``mu`` changes the reported Expected
    Return/Sharpe for Risk Parity but never its weights (see tests).

    Args:
        optimizer: A constructed ``PortfolioOptimizer`` — reused as-is,
            never re-constructed with different assumptions. Passing an
            optimizer built with a non-default ``max_weight`` is exactly
            how that constraint reaches every row of this comparison.
        risk_free_rate: Annual decimal risk-free rate, applied
            identically to every strategy's reported Sharpe ratio.
        target_return: If given, also compute a Target Return row using
            exactly this value — the same target the user actually
            selected; this function never invents one. Omitted entirely
            when ``None``.

    Returns:
        ``(summary, weights)``:
            - ``summary``: DataFrame indexed by strategy name (in a
              fixed order: Equal Weight, Minimum Variance, Maximum
              Sharpe, Risk Parity, [Target Return]), with columns
              "Expected Return", "Volatility", "Sharpe Ratio", and "Max
              Asset Weight" — all raw decimals. Formatting (percentages,
              rounding) is a UI concern and is not done here.
            - ``weights``: DataFrame indexed by strategy name (same
              order), one column per asset, raw decimal weights.

    Raises:
        ValueError: If ``risk_free_rate``/``target_return`` is invalid
            for this optimizer (see ``PortfolioOptimizer``).
        OptimizationError: If an underlying solve fails.
    """
    risk_parity_weights = optimizer.risk_parity().weights
    results: dict[str, OptimizationResult] = {
        STRATEGY_EQUAL_WEIGHT: optimizer.equal_weight(risk_free_rate=risk_free_rate),
        STRATEGY_MIN_VARIANCE: optimizer.min_variance(risk_free_rate=risk_free_rate),
        STRATEGY_MAX_SHARPE: optimizer.max_sharpe(risk_free_rate=risk_free_rate),
        STRATEGY_RISK_PARITY: optimizer.evaluate(risk_parity_weights, risk_free_rate=risk_free_rate),
    }
    if target_return is not None:
        results[STRATEGY_TARGET_RETURN] = optimizer.target_return(
            target_return=target_return, risk_free_rate=risk_free_rate
        )

    strategy_order = list(results.keys())

    weights = pd.DataFrame({name: result.weights for name, result in results.items()}).T
    weights = weights.loc[strategy_order]
    weights.index.name = "Strategy"

    summary = pd.DataFrame(
        {
            "Expected Return": {name: r.expected_return for name, r in results.items()},
            "Volatility": {name: r.volatility for name, r in results.items()},
            "Sharpe Ratio": {name: r.sharpe_ratio for name, r in results.items()},
        }
    ).loc[strategy_order]
    summary["Max Asset Weight"] = weights.max(axis=1)
    summary.index.name = "Strategy"

    return summary, weights
