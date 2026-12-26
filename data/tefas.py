"""TEFAS-compatible fund-history CSV adapter.

This is a **CSV import adapter**, not an official TEFAS API integration —
it parses tabular fund-history exports a user already has (e.g.
downloaded manually from tefas.gov.tr or another source) into this
project's canonical price format. It does not fetch anything over the
network.

Two conceptual input layouts are supported, both via the same
``load_tefas_csv`` entrypoint:

    Format A — single-fund history (no fund-code column needed; the fund
    code is passed explicitly as ``fund_code``):

        Tarih,Fiyat
        2024-01-02,1.2345
        2024-01-03,1.2410

    Format B — long format, one or more funds, one row per
    (date, fund) observation (pass ``fund_code_column``):

        Date,FundCode,Price
        2024-01-02,ABC,1.2345
        2024-01-02,XYZ,2.3456
        2024-01-03,ABC,1.2410
        2024-01-03,XYZ,2.3601

    Format C — a real tefas.gov.tr historical-price export, recognized
    automatically (no extra arguments needed):

        Dışa Aktarım Tarihi:,13.11.2026 16:03:58
        Toplam Kayıt Sayısı:,828

        Fon Kodu,Fon Adı,Tarih,Fiyat,Tedavüldeki Pay Sayısı,...
        AAA,Örnek Fon,13.10.2026,"44,770581",...

    A file is treated as Format C only when one of its leading lines
    contains ALL of ``Fon Kodu``, ``Fon Adı``, ``Tarih`` and ``Fiyat`` as
    exact header cells (under the configured ``separator``); any number
    of metadata/blank lines may precede it. In that mode ``Fiyat`` is
    parsed as a Turkish decimal-comma number *after* CSV tokenization
    (``"44,770581"`` -> 44.770581), ``Tarih`` is parsed strictly as
    ``DD.MM.YYYY``, the other numeric columns are ignored, and
    ``fund_code`` (if given) filters the file to that one fund. Formats A
    and B are parsed exactly as before.

Several monthly exports can be combined with ``load_and_merge_tefas_csvs``
(see ``merge_tefas_exports`` for the boundary-duplicate rules).

Column names are never guessed beyond a small, fixed alias list
(``Tarih``/``Date`` for the date column, ``Fiyat``/``Price``/``NAV`` for
the price column, ``Fon Kodu``/``FundCode``/``Kod`` for the fund-code
column); any other layout must be told its column names explicitly via
``date_column``/``price_column``/``fund_code_column``. Ambiguity (zero or
more than one alias match) always raises — it is never guessed.

Output is the same canonical contract used everywhere else in this
project: a ``pd.DataFrame`` with a ``DatetimeIndex`` named "Date", one
numeric column per fund, sorted chronologically, no implicit filling.
Everything downstream (``data.preprocessing``, ``portfolio.metrics``,
``portfolio.optimizer``, ``portfolio.efficient_frontier``) consumes this
exactly like a yfinance or generic-CSV price frame — it has no knowledge
that the data came from TEFAS.
"""

from __future__ import annotations

import csv
import io
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from data.loader import CSVSource, describe_csv_source

_DATE_COLUMN_ALIASES = ("Tarih", "Date")
_PRICE_COLUMN_ALIASES = ("Fiyat", "Price", "NAV")
_FUND_CODE_COLUMN_ALIASES = ("Fon Kodu", "FundCode", "Kod")

# Header cells that must ALL appear together on one line for that line to
# be taken as the table header of a real tefas.gov.tr export (Format C).
TEFAS_EXPORT_HEADER_COLUMNS = ("Fon Kodu", "Fon Adı", "Tarih", "Fiyat")
TEFAS_EXPORT_DATE_FORMAT = "%d.%m.%Y"
TEFAS_EXPORT_RECORD_COUNT_KEY = "Toplam Kayıt Sayısı"

# Only the leading part of a file is searched for the export header; the
# metadata block of a real export is a handful of lines.
_HEADER_SEARCH_LINES = 50

# Tried in order when no explicit encoding is given. Each is a STRICT
# decode (never errors="replace"): UTF-8 (with or without BOM) first, then
# Windows-1254 (Turkish), the usual encoding of CSVs re-saved by Excel on
# Turkish-locale Windows.
_AUTO_ENCODINGS = ("utf-8-sig", "cp1254")

# Turkish-formatted number: optional "." thousands groups, optional ","
# decimal part, e.g. "44,770581", "1.234,56", "12".
_TURKISH_NUMBER_PATTERN = r"-?(?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?"

# Two prices for the same (date, fund) from different files count as the
# same observation only if they agree to within this tolerance.
_OVERLAP_RTOL = 1e-9
_OVERLAP_ATOL = 1e-12


def load_tefas_csv(
    file_or_buffer: CSVSource,
    date_column: str | None = None,
    price_column: str | None = None,
    fund_code_column: str | None = None,
    fund_code: str | None = None,
    separator: str = ",",
    decimal: str = ".",
    dayfirst: bool = False,
    encoding: str | None = None,
) -> pd.DataFrame:
    """Load TEFAS-style fund-history CSV into the canonical price format.

    Exactly one of ``fund_code_column`` (long format, Format B — also
    covers a single-fund file that already carries its own code column)
    or ``fund_code`` (single-fund Format A, no code column in the file)
    must effectively apply. If neither is given, a fund-code column is
    inferred from a small alias list; if that is ambiguous or absent,
    this raises rather than guessing.

    A real tefas.gov.tr export (Format C, see module docstring) is
    detected automatically; ``decimal`` and ``dayfirst`` do not apply to
    it (its ``Fiyat`` is always decimal-comma, its ``Tarih`` always
    ``DD.MM.YYYY``), and ``fund_code`` there selects one fund out of the
    file instead of naming a single-fund file.

    Args:
        file_or_buffer: Path to the CSV, or a file-like/buffer object
            (e.g. a Streamlit ``UploadedFile``).
        date_column: Name of the date column. If ``None``, inferred from
            ``("Tarih", "Date")`` — exactly one must be present.
        price_column: Name of the price/NAV column. If ``None``, inferred
            from ``("Fiyat", "Price", "NAV")`` — exactly one must be
            present.
        fund_code_column: Name of the fund-code column, for long-format
            input. Takes precedence over ``fund_code`` if both are given.
        fund_code: Fund code to use for a single-fund file with no code
            column. Ignored if ``fund_code_column`` resolves to a real
            column. For a real TEFAS export, instead keeps only this
            fund's rows (raising if the file has none).
        separator: CSV field separator (e.g. ``";"`` for common
            semicolon-delimited Turkish exports).
        decimal: Decimal point character (e.g. ``","`` for decimal-comma
            numbers like ``"1,2345"``). Passed straight to
            ``pandas.read_csv``, which parses decimal-comma numbers
            correctly as long as ``separator`` is not also ``","``.
        dayfirst: Whether ambiguous dates are day-first (e.g.
            ``"31.01.2025"`` needs ``dayfirst=True``). Unambiguous ISO
            dates (``"2025-01-31"``) parse correctly regardless.
        encoding: Text encoding of the file. If ``None``, tries UTF-8
            (with or without BOM) and then Windows-1254, each strictly —
            undecodable bytes raise, they are never replaced.

    Returns:
        DataFrame indexed by date ("Date"), one numeric column per fund
        code, sorted chronologically. NaNs are possible (and left as-is,
        never filled) where a fund's long-format rows don't cover every
        date another fund has — that is a real difference-in-observation-
        history fact, not something this adapter resolves; see
        ``data.preprocessing.align_to_common_dates`` for that decision
        downstream.

    Raises:
        FileNotFoundError: If ``file_or_buffer`` is a path that doesn't exist.
        ValueError: If the source is empty or can't be decoded; it looks
            like a TEFAS export but its table header can't be located;
            the date/price/fund-code column can't be identified or
            doesn't exist; any date is unparseable or missing; the price
            column contains non-numeric, missing, or non-positive values;
            fund identity is missing for a row; a (date, fund) pair is
            duplicated; no fund code was resolved; a requested
            ``fund_code`` is absent from an export; or no usable
            observations remain.
    """
    label = describe_csv_source(file_or_buffer)
    lines = _read_source_text(file_or_buffer, encoding, label).splitlines()
    header_row = find_tefas_export_header_row(lines, separator)
    is_export = header_row is not None

    if is_export:
        df = _read_table(lines[header_row:], label, sep=separator, dtype=str)
    else:
        if _has_export_metadata(lines, separator):
            raise ValueError(
                f"{label} looks like a TEFAS export (it starts with metadata rows) but its "
                f"table header could not be located: expected one row containing all of "
                f"{list(TEFAS_EXPORT_HEADER_COLUMNS)} separated by {separator!r}. Check the "
                "column separator setting."
            )
        df = _read_table(lines, label, sep=separator, decimal=decimal)

    if df.empty:
        raise ValueError(f"TEFAS CSV source is empty: {label}")

    resolved_date_col = _resolve_column(df.columns, date_column, _DATE_COLUMN_ALIASES, "date")
    resolved_price_col = _resolve_column(df.columns, price_column, _PRICE_COLUMN_ALIASES, "price")
    if is_export:
        resolved_fund_col = _resolve_fund_code_column(df.columns, fund_code_column, None)
    else:
        resolved_fund_col = _resolve_fund_code_column(df.columns, fund_code_column, fund_code)

    df = df.copy()

    try:
        if is_export:
            df[resolved_date_col] = pd.to_datetime(
                df[resolved_date_col].str.strip(), format=TEFAS_EXPORT_DATE_FORMAT, errors="raise"
            )
        else:
            df[resolved_date_col] = pd.to_datetime(df[resolved_date_col], dayfirst=dayfirst, errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Could not parse '{resolved_date_col}' as dates in {label}: {exc}") from exc
    if df[resolved_date_col].isna().any():
        raise ValueError(f"'{resolved_date_col}' contains invalid or missing dates in {label}.")

    # A blank/non-numeric price cell is invalid here (unlike the generic
    # canonical CSV loader): TEFAS rows are meant to carry one real
    # observation each, and this distinguishes "bad data in the file"
    # from the structural NaNs a later pivot can legitimately introduce
    # when funds have different observation histories (see docstring).
    if is_export:
        numeric_price = parse_turkish_decimal(df[resolved_price_col])
    else:
        numeric_price = pd.to_numeric(df[resolved_price_col], errors="coerce")
    if numeric_price.isna().any():
        raise ValueError(
            f"'{resolved_price_col}' contains non-numeric or missing values in {label}."
        )
    if (numeric_price <= 0).any():
        raise ValueError(
            f"'{resolved_price_col}' contains non-positive value(s) in {label}; "
            "fund prices/NAVs must be positive."
        )
    df[resolved_price_col] = numeric_price

    if is_export:
        _warn_on_record_count_mismatch(lines[:header_row], separator, len(df), label)
        if fund_code is not None:
            df = _filter_export_to_fund(df, resolved_fund_col, fund_code, label)

    if resolved_fund_col is not None:
        prices = _build_long_format_prices(df, resolved_date_col, resolved_price_col, resolved_fund_col, label)
    else:
        prices = _build_single_fund_prices(df, resolved_date_col, resolved_price_col, fund_code, label)

    prices = prices.sort_index()
    prices.index.name = "Date"

    if prices.empty:
        raise ValueError(f"No usable observations found in {label}.")

    return prices


def merge_tefas_funds(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Merge multiple canonical TEFAS price frames into one, by outer-joining on date.

    Useful when several single-fund files are uploaded independently
    (one ``load_tefas_csv`` call per file, each in single-fund mode) and
    need to become one wide price DataFrame for the optimizer. Dates are
    outer-joined — the union of all dates across frames — so a date a
    given fund has no observation for becomes NaN, never forward-filled,
    the same policy ``load_tefas_csv``'s own pivot already follows.

    Args:
        frames: Canonical price DataFrames (``DatetimeIndex`` named
            "Date", one column per fund), e.g. each from a separate
            ``load_tefas_csv`` call.

    Returns:
        A single canonical price DataFrame, columns = the union of all
        input columns, sorted chronologically.

    Raises:
        ValueError: If ``frames`` is empty, or the same fund code
            appears in more than one input frame — this never silently
            picks one over the other.
    """
    if not frames:
        raise ValueError("frames must contain at least one DataFrame.")

    seen_columns: set[str] = set()
    for frame in frames:
        overlap = seen_columns & set(frame.columns)
        if overlap:
            raise ValueError(
                f"Fund code(s) {sorted(overlap)} appear in more than one input frame."
            )
        seen_columns |= set(frame.columns)

    merged = pd.concat(frames, axis=1, join="outer").sort_index()
    merged.index.name = "Date"
    return merged


def merge_tefas_exports(
    frames: Sequence[pd.DataFrame], labels: Sequence[str] | None = None
) -> pd.DataFrame:
    """Combine canonical price frames from several (e.g. monthly) TEFAS exports.

    Unlike ``merge_tefas_funds`` (one fund per frame, no fund overlap
    allowed), the frames here may share funds AND dates: consecutive
    TEFAS exports such as 13.05→13.06 and 13.06→13.07 both contain the
    boundary day. A (date, fund) observation present in more than one
    frame is kept once if every copy agrees to within a tight numeric
    tolerance, and rejected otherwise — a conflict is never resolved by
    picking one value. (Duplicates *within* one file are already rejected
    by ``load_tefas_csv``.)

    Funds absent from some frames simply leave NaN on those dates; nothing
    is forward-filled — missing-data handling belongs to
    ``data.preprocessing``.

    The result is independent of input order: dates are sorted ascending
    and fund columns alphabetically (the same order ``load_tefas_csv``'s
    own long-format pivot produces).

    Args:
        frames: Canonical price DataFrames, e.g. one ``load_tefas_csv``
            result per export file.
        labels: Optional source names (one per frame) used in conflict
            messages; defaults to "file 1", "file 2", ...

    Returns:
        One canonical price DataFrame ("Date" index, one column per fund).

    Raises:
        ValueError: If ``frames`` is empty, ``labels`` has the wrong
            length, a frame has duplicate dates or fund columns, or the
            same (date, fund) has conflicting prices across frames.
    """
    if not frames:
        raise ValueError("frames must contain at least one DataFrame.")
    if labels is None:
        labels = [f"file {i + 1}" for i in range(len(frames))]
    if len(labels) != len(frames):
        raise ValueError(f"labels has {len(labels)} entries but {len(frames)} frames were given.")

    long_parts: list[pd.DataFrame] = []
    for frame, label in zip(frames, labels):
        if frame.index.duplicated().any():
            raise ValueError(f"Duplicate dates found within {label}.")
        if frame.columns.duplicated().any():
            raise ValueError(f"Duplicate fund columns found within {label}.")
        long = frame.rename_axis("Date").reset_index().melt(
            id_vars="Date", var_name="fund", value_name="price"
        )
        long = long.dropna(subset=["price"])
        long["source"] = label
        long_parts.append(long)

    combined = pd.concat(long_parts, ignore_index=True)
    combined["Date"] = pd.to_datetime(combined["Date"])
    combined["price"] = combined["price"].astype(float)
    _raise_on_conflicting_overlaps(combined)

    # Copies of one observation agree within tolerance; keeping the smallest
    # (rather than first-seen) makes the choice independent of file order.
    deduplicated = combined.sort_values(["Date", "fund", "price"]).drop_duplicates(
        subset=["Date", "fund"], keep="first"
    )
    merged = deduplicated.pivot(index="Date", columns="fund", values="price")

    # Funds with no observation at all still keep their column.
    all_funds = sorted({str(c) for frame in frames for c in frame.columns})
    merged = merged.reindex(columns=all_funds).sort_index()
    merged.columns.name = None
    merged.index.name = "Date"
    return merged


def load_and_merge_tefas_csvs(
    files: Sequence[CSVSource],
    *,
    fund_codes: Sequence[str] | None = None,
    **load_kwargs: object,
) -> pd.DataFrame:
    """Parse several TEFAS CSV files independently and merge them into one price matrix.

    Each file goes through ``load_tefas_csv`` on its own (so a real
    export, a long-format file, or a single-fund file each work), then
    the canonical frames are combined with ``merge_tefas_exports``.

    Args:
        files: Paths or file-like objects (e.g. Streamlit ``UploadedFile``s).
        fund_codes: If given, keep only these fund columns (output stays
            alphabetical). Every code must exist in the merged data.
        **load_kwargs: Forwarded unchanged to every ``load_tefas_csv`` call
            (``separator``, ``decimal``, ``dayfirst``, ``date_column``, ...).

    Returns:
        One canonical price DataFrame.

    Raises:
        ValueError: If ``files`` is empty, any file fails to parse, the
            files contain conflicting overlapping observations, or a
            requested fund code is absent.
        FileNotFoundError: If a path does not exist.
    """
    if not files:
        raise ValueError("At least one TEFAS CSV file is required.")

    frames = [load_tefas_csv(f, **load_kwargs) for f in files]
    labels = [describe_csv_source(f) for f in files]
    merged = merge_tefas_exports(frames, labels)

    if fund_codes is not None:
        requested = [code.strip() for code in fund_codes if code.strip()]
        missing = sorted(set(requested) - set(merged.columns))
        if missing:
            raise ValueError(
                f"Fund code(s) {missing} not found in the uploaded TEFAS data "
                f"(available: {list(merged.columns)})."
            )
        merged = merged[sorted(set(requested))]

    return merged


def read_tefas_export_metadata(
    file_or_buffer: CSVSource, separator: str = ",", encoding: str | None = None
) -> dict[str, str]:
    """Return the ``Key:,value`` metadata rows above a real TEFAS export's table.

    E.g. ``{"Dışa Aktarım Tarihi": "13.11.2026 16:03:58",
    "Toplam Kayıt Sayısı": "828"}``. Informational only — never part of
    the price DataFrame. Returns ``{}`` if the file is not a recognized
    export or has no metadata rows. A seekable buffer is rewound
    afterwards so it can be loaded next.
    """
    label = describe_csv_source(file_or_buffer)
    lines = _read_source_text(file_or_buffer, encoding, label).splitlines()
    if hasattr(file_or_buffer, "seek"):
        file_or_buffer.seek(0)
    header_row = find_tefas_export_header_row(lines, separator)
    if header_row is None:
        return {}
    return _parse_metadata_rows(lines[:header_row], separator)


def is_tefas_export(
    file_or_buffer: CSVSource, separator: str = ",", encoding: str | None = None
) -> bool:
    """Whether a file is a real TEFAS export (Format C). Rewinds a seekable buffer."""
    label = describe_csv_source(file_or_buffer)
    lines = _read_source_text(file_or_buffer, encoding, label).splitlines()
    if hasattr(file_or_buffer, "seek"):
        file_or_buffer.seek(0)
    return find_tefas_export_header_row(lines, separator) is not None


def find_tefas_export_header_row(lines: Sequence[str], separator: str = ",") -> int | None:
    """Index of the first leading line whose cells include every ``TEFAS_EXPORT_HEADER_COLUMNS``.

    Cells must match exactly (after stripping whitespace), so metadata such
    as ``"Dışa Aktarım Tarihi:"`` never matches ``"Tarih"``. Returns
    ``None`` if no such line is found within the first lines of the file.
    """
    required = set(TEFAS_EXPORT_HEADER_COLUMNS)
    for index, line in enumerate(lines[:_HEADER_SEARCH_LINES]):
        cells = {cell.strip() for cell in _split_csv_line(line, separator)}
        if required <= cells:
            return index
    return None


def parse_turkish_decimal(values: pd.Series) -> pd.Series:
    """Parse already-tokenized Turkish-formatted numbers into floats.

    ``"44,770581"`` -> 44.770581, ``"1.234,5"`` -> 1234.5, ``"12"`` -> 12.0.
    Anything not matching that format (including ``"12.5"``, which is
    ambiguous in Turkish notation) becomes NaN, for the caller to reject.
    Operates on individual cell values only, never on raw file text.
    """
    text = values.astype("string").str.strip()
    valid = text.str.fullmatch(_TURKISH_NUMBER_PATTERN).fillna(False).astype(bool)
    normalized = text.where(valid).str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    return pd.to_numeric(normalized, errors="coerce").astype(float)


def _resolve_column(
    columns: pd.Index, given: str | None, aliases: tuple[str, ...], role: str
) -> str:
    if given is not None:
        if given not in columns:
            raise ValueError(f"{role}_column '{given}' not found in CSV columns: {list(columns)}.")
        return given
    matches = [c for c in columns if c in aliases]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ValueError(
            f"Could not identify a valid {role} column. Specify {role}_column explicitly "
            f"(available columns: {list(columns)})."
        )
    raise ValueError(
        f"Multiple possible {role} columns found {matches}; specify {role}_column explicitly."
    )


def _resolve_fund_code_column(
    columns: pd.Index, fund_code_column: str | None, fund_code: str | None
) -> str | None:
    """Returns the fund-code column to pivot on, or None for single-fund mode."""
    if fund_code_column is not None:
        if fund_code_column not in columns:
            raise ValueError(
                f"fund_code_column '{fund_code_column}' not found in CSV columns: {list(columns)}."
            )
        return fund_code_column
    if fund_code is not None:
        return None
    matches = [c for c in columns if c in _FUND_CODE_COLUMN_ALIASES]
    if len(matches) == 1:
        return matches[0]
    raise ValueError("No fund-code column was selected and no single fund code was provided.")


def _build_long_format_prices(
    df: pd.DataFrame, date_col: str, price_col: str, fund_col: str, label: str
) -> pd.DataFrame:
    fund_series = df[fund_col].astype(str).str.strip()
    if (fund_series == "").any() or df[fund_col].isna().any():
        raise ValueError(f"'{fund_col}' (fund identity) is missing for one or more rows in {label}.")
    df = df.copy()
    df[fund_col] = fund_series

    duplicated = df.duplicated(subset=[date_col, fund_col], keep=False)
    if duplicated.any():
        examples = sorted(
            {(d.strftime("%Y-%m-%d"), f) for d, f in df.loc[duplicated, [date_col, fund_col]].itertuples(index=False)}
        )[:5]
        raise ValueError(
            "Duplicate observations exist for the same fund and date in "
            f"{label} (columns '{fund_col}'/'{date_col}'): {examples}."
        )

    pivoted = df.pivot(index=date_col, columns=fund_col, values=price_col)
    pivoted.columns.name = None
    return pivoted


def _build_single_fund_prices(
    df: pd.DataFrame, date_col: str, price_col: str, fund_code: str | None, label: str
) -> pd.DataFrame:
    if fund_code is None or not fund_code.strip():
        raise ValueError("No fund-code column was selected and no single fund code was provided.")
    fund_code_clean = fund_code.strip()

    if df[date_col].duplicated().any():
        raise ValueError(
            "Duplicate observations exist for the same fund and date in "
            f"{label} (fund '{fund_code_clean}')."
        )

    prices = df[[date_col, price_col]].set_index(date_col)
    prices.columns = [fund_code_clean]
    return prices


def _read_source_text(file_or_buffer: CSVSource, encoding: str | None, label: str) -> str:
    """Read a path or buffer fully and decode it strictly (see ``_AUTO_ENCODINGS``)."""
    if isinstance(file_or_buffer, (str, Path)):
        path = Path(file_or_buffer)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {file_or_buffer}")
        raw: str | bytes = path.read_bytes()
    else:
        if hasattr(file_or_buffer, "seek"):
            file_or_buffer.seek(0)
        raw = file_or_buffer.read()

    if isinstance(raw, str):
        return raw.removeprefix("﻿")

    candidates = (encoding,) if encoding is not None else _AUTO_ENCODINGS
    errors: list[str] = []
    for candidate in candidates:
        try:
            return raw.decode(candidate)
        except UnicodeDecodeError as exc:
            errors.append(f"{candidate}: {exc}")
    raise ValueError(f"Could not decode {label} (tried {list(candidates)}): {'; '.join(errors)}")


def _read_table(lines: Sequence[str], label: str, **read_csv_kwargs: object) -> pd.DataFrame:
    try:
        return pd.read_csv(io.StringIO("\n".join(lines)), **read_csv_kwargs)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"CSV source is empty: {label}") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(
            f"Could not parse {label} as a TEFAS CSV: {exc}. Check the column separator setting."
        ) from exc


def _split_csv_line(line: str, separator: str) -> list[str]:
    return next(csv.reader([line], delimiter=separator), [])


def _has_export_metadata(lines: Sequence[str], separator: str) -> bool:
    """Whether the file starts with a ``Key:,value`` row, as real exports do."""
    first_non_blank = next((line for line in lines if line.strip()), "")
    cells = _split_csv_line(first_non_blank, separator)
    return bool(cells) and cells[0].strip().endswith(":")


def _parse_metadata_rows(lines: Sequence[str], separator: str) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for line in lines:
        cells = [c.strip() for c in _split_csv_line(line, separator)]
        if len(cells) >= 2 and cells[0].endswith(":"):
            metadata[cells[0].removesuffix(":").strip()] = cells[1]
    return metadata


def _warn_on_record_count_mismatch(
    metadata_lines: Sequence[str], separator: str, n_rows: int, label: str
) -> None:
    # Warning only: what exactly TEFAS counts in this field isn't documented,
    # so a mismatch is surfaced, never treated as a corrupt file.
    stated = _parse_metadata_rows(metadata_lines, separator).get(TEFAS_EXPORT_RECORD_COUNT_KEY)
    if stated is None or not stated.isdigit():
        return
    if int(stated) != n_rows:
        warnings.warn(
            f"{label}: export metadata states {stated} records but {n_rows} data rows were parsed.",
            UserWarning,
            stacklevel=3,
        )


def _filter_export_to_fund(df: pd.DataFrame, fund_col: str, fund_code: str, label: str) -> pd.DataFrame:
    code = fund_code.strip()
    codes = df[fund_col].astype(str).str.strip()
    if not (codes == code).any():
        raise ValueError(
            f"Fund code '{code}' not found in {label} (available: {sorted(codes.dropna().unique())})."
        )
    return df.loc[codes == code]


def _raise_on_conflicting_overlaps(combined: pd.DataFrame) -> None:
    """Raise if any (Date, fund) has copies that disagree beyond tolerance."""
    grouped = combined.groupby(["Date", "fund"], sort=True)["price"]
    low, high = grouped.min(), grouped.max()
    conflicting = ~np.isclose(high, low, rtol=_OVERLAP_RTOL, atol=_OVERLAP_ATOL)
    if not conflicting.any():
        return

    details: list[str] = []
    for date, fund in low.index[conflicting][:10]:
        rows = combined[(combined["Date"] == date) & (combined["fund"] == fund)]
        values = ", ".join(f"{price!r} ({source})" for price, source in zip(rows["price"], rows["source"]))
        details.append(f"{date.strftime('%Y-%m-%d')} {fund}: {values}")
    raise ValueError(
        f"Conflicting prices for {int(conflicting.sum())} overlapping (date, fund) observation(s) "
        "across TEFAS files; refusing to choose one: " + "; ".join(details)
    )
