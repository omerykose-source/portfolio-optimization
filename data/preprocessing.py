"""Price cleaning utilities.

Each function performs exactly one, explicit transformation. Nothing here
runs implicitly as part of loading — callers opt into forward-filling,
row-dropping, or date-alignment individually, so it is always clear from
calling code which decisions were made about the data.
"""

from __future__ import annotations

import pandas as pd


def missing_value_summary(prices: pd.DataFrame) -> pd.DataFrame:
    """Report missing-value counts and percentages per asset.

    Args:
        prices: Price DataFrame, one column per asset.

    Returns:
        DataFrame indexed by asset with columns "missing_count" and
        "missing_pct" (0-100).

    Raises:
        ValueError: If ``prices`` is empty.
    """
    if prices.empty:
        raise ValueError("prices is empty; nothing to inspect.")

    missing_count = prices.isna().sum()
    missing_pct = missing_count / len(prices) * 100
    return pd.DataFrame({"missing_count": missing_count, "missing_pct": missing_pct})


def forward_fill_prices(prices: pd.DataFrame, limit: int | None = None) -> pd.DataFrame:
    """Forward-fill missing prices with the last known value per asset.

    Args:
        prices: Price DataFrame, one column per asset.
        limit: Maximum number of consecutive NaNs to fill per asset.
            ``None`` means no limit.

    Returns:
        A new DataFrame with missing values forward-filled. Leading NaNs
        (before an asset's first observation) are left unchanged.

    Raises:
        ValueError: If ``prices`` is empty.
    """
    if prices.empty:
        raise ValueError("prices is empty; nothing to fill.")
    if limit is not None and limit < 1:
        raise ValueError("limit must be a positive integer when provided.")

    return prices.ffill(limit=limit)


def drop_rows_with_missing_data(
    prices: pd.DataFrame,
    max_missing_assets: int = 0,
) -> pd.DataFrame:
    """Drop rows (dates) whose missing-asset count exceeds a threshold.

    Args:
        prices: Price DataFrame, one column per asset.
        max_missing_assets: Maximum number of assets allowed to be NaN in
            a row before that row is dropped. Default 0 drops any row
            containing at least one missing value.

    Returns:
        A new DataFrame with insufficient rows removed.

    Raises:
        ValueError: If ``prices`` is empty or ``max_missing_assets`` is
            negative.
    """
    if prices.empty:
        raise ValueError("prices is empty; nothing to drop.")
    if max_missing_assets < 0:
        raise ValueError("max_missing_assets must be >= 0.")

    missing_per_row = prices.isna().sum(axis=1)
    return prices.loc[missing_per_row <= max_missing_assets].copy()


def align_to_common_dates(prices: pd.DataFrame) -> pd.DataFrame:
    """Restrict prices to dates where every asset has a valid observation.

    Useful when assets have different listing dates or trading calendars
    and a fully-populated matrix is required (e.g. before computing a
    covariance matrix).

    Args:
        prices: Price DataFrame, one column per asset.

    Returns:
        A new DataFrame containing only fully-populated rows, sorted by
        date.

    Raises:
        ValueError: If ``prices`` is empty, or if no dates remain once
            rows with any missing asset are dropped.
    """
    if prices.empty:
        raise ValueError("prices is empty; nothing to align.")

    aligned = prices.dropna(how="any").sort_index()
    if aligned.empty:
        raise ValueError("No common trading dates across all assets after alignment.")
    return aligned
