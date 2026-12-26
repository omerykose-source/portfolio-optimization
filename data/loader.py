"""Historical price retrieval from yfinance and local CSV files.

This module is responsible only for fetching/reading raw price data and
validating that it is well-formed. Cleaning decisions (forward-filling,
dropping rows, aligning dates) belong in ``data.preprocessing``.
"""

from __future__ import annotations

from pathlib import Path
from typing import IO, Any

import pandas as pd
import yfinance as yf

CSVSource = str | Path | IO[str] | IO[bytes]
"""A CSV input: a filesystem path, or a readable file-like/buffer object
(e.g. a Streamlit ``UploadedFile``, ``io.StringIO``/``io.BytesIO``)."""


def load_prices_from_yfinance(
    tickers: list[str],
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Download adjusted close prices for a set of tickers via yfinance.

    yfinance's ``auto_adjust=True`` mode (used here) returns a "Close"
    field that is already split/dividend-adjusted; there is no separate
    "Adj Close" column in this mode.

    Args:
        tickers: List of ticker symbols (e.g. ["AAPL", "MSFT"]). Must be
            non-empty and contain no duplicates.
        start_date: Start date in "YYYY-MM-DD" format (inclusive).
        end_date: End date in "YYYY-MM-DD" format (exclusive, per yfinance).

    Returns:
        DataFrame indexed by date ("Date"), one numeric price column per
        ticker, sorted chronologically.

    Raises:
        ValueError: If ``tickers`` is empty or contains duplicates, if
            ``start_date`` is not before ``end_date``, if yfinance returns
            no data at all, or if one or more tickers have no data.
    """
    _validate_tickers(tickers)
    _validate_date_range(start_date, end_date)

    raw = yf.download(
        tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
        group_by="column",
        multi_level_index=True,
    )

    if raw is None or raw.empty:
        raise ValueError(
            f"No price data returned for tickers {tickers} "
            f"between {start_date} and {end_date}."
        )

    prices = _extract_close_prices(raw)

    missing_tickers = sorted(set(tickers) - set(prices.columns))
    all_nan_tickers = [t for t in prices.columns if t in tickers and prices[t].isna().all()]
    unavailable = sorted(set(missing_tickers) | set(all_nan_tickers))
    if unavailable:
        raise ValueError(f"No data available for ticker(s): {unavailable}")

    prices = prices[tickers].sort_index()
    prices.index.name = "Date"
    return prices


def _extract_close_prices(raw: pd.DataFrame) -> pd.DataFrame:
    """Pull the "Close" field out of a multi-field yfinance response."""
    if not isinstance(raw.columns, pd.MultiIndex) or "Close" not in raw.columns.get_level_values(0):
        raise ValueError("Unexpected response format from yfinance: no 'Close' field present.")
    return raw["Close"].copy()


def _validate_tickers(tickers: list[str]) -> None:
    if not tickers:
        raise ValueError("tickers must be a non-empty list.")
    if len(set(tickers)) != len(tickers):
        raise ValueError(f"tickers contains duplicate entries: {tickers}")


def _validate_date_range(start_date: str, end_date: str) -> None:
    try:
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Could not parse start_date/end_date: {exc}") from exc
    if start >= end:
        raise ValueError(f"start_date ({start_date}) must be before end_date ({end_date}).")


def describe_csv_source(file_or_buffer: CSVSource) -> str:
    """Human-readable label for a CSV source, for error messages.

    A path prints as itself; a file-like object (e.g. a Streamlit
    ``UploadedFile``) prints its ``.name`` if it has one, since those
    objects' default ``repr`` is not useful to an end user.
    """
    if isinstance(file_or_buffer, (str, Path)):
        return str(file_or_buffer)
    return str(getattr(file_or_buffer, "name", "<uploaded file>"))


def read_csv_source(file_or_buffer: CSVSource, **read_csv_kwargs: Any) -> pd.DataFrame:
    """Read a CSV from a filesystem path or an in-memory file-like buffer.

    Shared by ``load_prices_from_csv`` and ``data.tefas.load_tefas_csv`` so
    both accept the same two input shapes consistently: a path (``str``/
    ``Path``) is checked for existence and read from disk; anything else
    (a Streamlit ``UploadedFile``, ``io.StringIO``/``io.BytesIO``, ...) is
    assumed to already be a readable file-like object and is handed
    straight to pandas — never written to a temporary file.

    Args:
        file_or_buffer: A filesystem path, or a file-like/buffer object.
        **read_csv_kwargs: Forwarded to ``pandas.read_csv`` (e.g. ``sep``,
            ``decimal``, ``encoding``).

    Returns:
        The raw (unvalidated) DataFrame as read by pandas.

    Raises:
        FileNotFoundError: If ``file_or_buffer`` is a path that doesn't exist.
        ValueError: If the CSV has no columns to parse (an empty source).
    """
    if isinstance(file_or_buffer, (str, Path)):
        path = Path(file_or_buffer)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {file_or_buffer}")
        source: CSVSource = path
    else:
        source = file_or_buffer

    try:
        return pd.read_csv(source, **read_csv_kwargs)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"CSV source is empty: {describe_csv_source(file_or_buffer)}") from exc


def _resolve_csv_source_arg(
    file_or_buffer: CSVSource | None, file_path: CSVSource | None
) -> CSVSource:
    """Reconcile the current ``file_or_buffer`` positional with the
    deprecated ``file_path`` keyword so old keyword-style calls
    (``load_prices_from_csv(file_path="prices.csv")``) keep working.
    """
    if file_or_buffer is not None and file_path is not None:
        raise TypeError(
            "load_prices_from_csv() got both 'file_or_buffer' and 'file_path'; pass only one."
        )
    source = file_or_buffer if file_or_buffer is not None else file_path
    if source is None:
        raise TypeError(
            "load_prices_from_csv() missing required argument: 'file_or_buffer' "
            "(or the deprecated 'file_path' keyword)."
        )
    return source


def load_prices_from_csv(
    file_or_buffer: CSVSource | None = None,
    *,
    file_path: CSVSource | None = None,
) -> pd.DataFrame:
    """Load price data from a canonical wide-format CSV (path or buffer).

    The CSV must have a "Date" column and one numeric price column per
    asset, e.g.::

        Date,AAPL,MSFT,GOOGL
        2023-01-03,125.07,239.58,89.12
        2023-01-04,126.36,229.10,88.08

    Rows are sorted chronologically and duplicate dates are collapsed,
    keeping the last occurrence.

    Args:
        file_or_buffer: Path to the CSV file, or a file-like/buffer
            object (e.g. a Streamlit ``UploadedFile``). Positional or
            keyword.
        file_path: Deprecated alias for ``file_or_buffer``, kept for
            backward compatibility with callers using the pre-buffer-
            support keyword (``load_prices_from_csv(file_path=...)``).
            Pass exactly one of the two.

    Returns:
        DataFrame indexed by date ("Date"), one numeric price column per
        asset, sorted chronologically with no duplicate dates.

    Raises:
        TypeError: If neither or both of ``file_or_buffer``/``file_path``
            are given.
        FileNotFoundError: If ``file_or_buffer`` is a path that doesn't exist.
        ValueError: If the source is empty, has no "Date" column, has no
            asset columns, has unparseable dates, or has non-numeric
            values in an asset column.
    """
    file_or_buffer = _resolve_csv_source_arg(file_or_buffer, file_path)
    label = describe_csv_source(file_or_buffer)
    df = read_csv_source(file_or_buffer)

    if df.empty:
        raise ValueError(f"CSV file is empty: {label}")

    if "Date" not in df.columns:
        raise ValueError(f"CSV file {label} must contain a 'Date' column.")

    asset_columns = [c for c in df.columns if c != "Date"]
    if not asset_columns:
        raise ValueError(f"CSV file {label} must contain at least one asset price column.")

    df = df.copy()
    try:
        df["Date"] = pd.to_datetime(df["Date"], errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Could not parse 'Date' column in {label}: {exc}") from exc

    for column in asset_columns:
        numeric = pd.to_numeric(df[column], errors="coerce")
        invalid_mask = numeric.isna() & df[column].notna()
        if invalid_mask.any():
            bad_values = df.loc[invalid_mask, column].unique().tolist()
            raise ValueError(
                f"Column '{column}' in {label} contains non-numeric value(s): {bad_values}"
            )
        df[column] = numeric

    df = df.sort_values("Date").drop_duplicates(subset="Date", keep="last")

    prices = df.set_index("Date")[asset_columns]
    prices.index.name = "Date"
    return prices
