"""Rebalance schedule generation used by ``backtesting.engine``.

Pure schedule mechanics only — this module has no knowledge of prices,
returns, weights, or optimization. It answers exactly one question:
"given a date index, which of those dates are rebalance dates?"
"""

from __future__ import annotations

import pandas as pd

REBALANCE_FREQUENCY_MONTHLY = "monthly"
REBALANCE_FREQUENCY_QUARTERLY = "quarterly"
REBALANCE_FREQUENCY_YEARLY = "yearly"
REBALANCE_FREQUENCIES = (
    REBALANCE_FREQUENCY_MONTHLY,
    REBALANCE_FREQUENCY_QUARTERLY,
    REBALANCE_FREQUENCY_YEARLY,
)

_PANDAS_PERIOD_ALIAS = {
    REBALANCE_FREQUENCY_MONTHLY: "M",
    REBALANCE_FREQUENCY_QUARTERLY: "Q",
    REBALANCE_FREQUENCY_YEARLY: "Y",
}


def generate_rebalance_dates(
    index: pd.DatetimeIndex,
    frequency: str = REBALANCE_FREQUENCY_MONTHLY,
) -> pd.DatetimeIndex:
    """Generate rebalance dates: the last available date in each calendar period.

    For ``frequency="monthly"``, this is the last date present in
    ``index`` within each calendar month (not necessarily the last
    *calendar* day of the month — whatever trading/observation date is
    actually last available that month). Analogously for "quarterly" and
    "yearly". This anchors rebalancing to real observed data rather than
    an arbitrary calendar date that might not exist in ``index`` (e.g. a
    weekend or holiday).

    Args:
        index: Full, chronologically sorted date index to schedule
            against (typically a returns DataFrame's index).
        frequency: One of ``REBALANCE_FREQUENCIES`` ("monthly",
            "quarterly", "yearly").

    Returns:
        Sorted ``DatetimeIndex`` subset of ``index``, one date per
        calendar period.

    Raises:
        ValueError: If ``index`` is empty, not sorted chronologically, or
            ``frequency`` is not one of ``REBALANCE_FREQUENCIES``.
    """
    if len(index) == 0:
        raise ValueError("index is empty; cannot generate rebalance dates.")
    if not index.is_monotonic_increasing:
        raise ValueError("index must be sorted chronologically.")
    if frequency not in REBALANCE_FREQUENCIES:
        raise ValueError(
            f"Unknown rebalance frequency {frequency!r}; expected one of {REBALANCE_FREQUENCIES}."
        )

    dates = pd.Series(index, index=index)
    period_labels = dates.dt.to_period(_PANDAS_PERIOD_ALIAS[frequency])
    last_date_per_period = dates.groupby(period_labels).max()
    return pd.DatetimeIndex(last_date_per_period.to_numpy()).sort_values()
