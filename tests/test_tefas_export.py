"""Tests for real tefas.gov.tr export support and multi-file merging in data.tefas.

Fixtures are small and synthetic (fund codes AAA/BBB/CCC, made-up names
and prices), reproducing the structure of a real TEFAS export: metadata
rows, a blank line, Turkish header names, and CSV-quoted decimal-comma
prices. No network access.
"""

from __future__ import annotations

import io
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.tefas import (
    find_tefas_export_header_row,
    is_tefas_export,
    load_and_merge_tefas_csvs,
    load_tefas_csv,
    merge_tefas_exports,
    parse_turkish_decimal,
    read_tefas_export_metadata,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "tefas_export_sample.csv"

EXPORT_HEADER = (
    "Fon Kodu,Fon Adı,Tarih,Fiyat,Tedavüldeki Pay Sayısı,Kişi Sayısı,"
    "Fon Toplam Değer,Borsa Bülten Fiyatı"
)


def _export_csv(
    rows: list[tuple[str, str, str]],
    metadata: list[str] | None = None,
    blank_line: bool = True,
) -> str:
    """Build real-export-style CSV text from (fund_code, DD.MM.YYYY, "price,with,comma") rows."""
    if metadata is None:
        metadata = ["Dışa Aktarım Tarihi:,13.11.2026 16:03:58", f"Toplam Kayıt Sayısı:,{len(rows)}"]
    lines = list(metadata)
    if blank_line and metadata:
        lines.append("")
    lines.append(EXPORT_HEADER)
    for code, day, price in rows:
        lines.append(f'{code},Örnek Fon {code},{day},"{price}","1.000.000",100,"1.234.567,89",')
    return "\n".join(lines) + "\n"


def _upload(text: str, name: str, encoding: str = "utf-8") -> io.BytesIO:
    """Mimic a Streamlit UploadedFile: a named, seekable bytes buffer."""
    buffer = io.BytesIO(text.encode(encoding))
    buffer.name = name
    return buffer


TWO_DAY_ROWS = [("AAA", "12.11.2026", "44,770581"), ("AAA", "13.11.2026", "44,991234")]


# ---------------------------------------------------------------------------
# Header detection
# ---------------------------------------------------------------------------


def test_real_export_fixture_file_parses_from_path():
    result = load_tefas_csv(FIXTURE_PATH)

    expected = pd.DataFrame(
        {
            "AAA": [44.770581, 44.991234],
            "BBB": [1.234567, 1.240001],
            "CCC": [0.012345678, 0.012400001],
        },
        index=pd.DatetimeIndex(["2026-11-12", "2026-11-13"], name="Date"),
    )
    pd.testing.assert_frame_equal(result, expected)


def test_header_with_zero_metadata_rows():
    result = load_tefas_csv(io.StringIO(_export_csv(TWO_DAY_ROWS, metadata=[])))
    assert list(result.columns) == ["AAA"]
    assert result.iloc[0, 0] == pytest.approx(44.770581)


def test_header_after_three_metadata_rows():
    metadata = [
        "Dışa Aktarım Tarihi:,13.11.2026 16:03:58",
        "Toplam Kayıt Sayısı:,2",
        "Fon Türü:,Yatırım Fonları",
    ]
    lines = _export_csv(TWO_DAY_ROWS, metadata=metadata, blank_line=False).splitlines()
    assert find_tefas_export_header_row(lines) == 3
    assert len(load_tefas_csv(io.StringIO("\n".join(lines)))) == 2


@pytest.mark.parametrize("n_metadata_rows", [1, 2, 5, 8])
def test_header_after_varying_number_of_metadata_rows(n_metadata_rows):
    metadata = [f"Bilgi {i}:,değer {i}" for i in range(n_metadata_rows)]
    result = load_tefas_csv(io.StringIO(_export_csv(TWO_DAY_ROWS, metadata=metadata)))
    assert result.loc[pd.Timestamp("2026-11-13"), "AAA"] == pytest.approx(44.991234)


def test_blank_line_before_real_header():
    text = _export_csv(TWO_DAY_ROWS)
    lines = text.splitlines()
    assert lines[2] == ""
    assert find_tefas_export_header_row(lines) == 3
    assert len(load_tefas_csv(io.StringIO(text))) == 2


def test_metadata_text_mentioning_column_names_is_not_a_header():
    # "Tarih" inside "Dışa Aktarım Tarihi:" and a partial header-like row must
    # not be mistaken for the real header.
    metadata = ["Dışa Aktarım Tarihi:,13.11.2026 16:03:58", "Fon Kodu,Fon Adı"]
    lines = _export_csv(TWO_DAY_ROWS, metadata=metadata).splitlines()
    assert find_tefas_export_header_row(lines) == 3


def test_malformed_export_without_locatable_header_raises():
    text = (
        "Dışa Aktarım Tarihi:,13.11.2026 16:03:58\n"
        "Toplam Kayıt Sayısı:,2\n"
        "\n"
        "Kod,Ad,Gün,Değer\n"
        'AAA,Örnek,12.11.2026,"44,770581"\n'
    )
    with pytest.raises(ValueError, match="table header could not be located"):
        load_tefas_csv(io.StringIO(text))


def test_original_bug_file_shape_now_parses():
    # The exact shape that used to fail with
    # "Error tokenizing data. C error: Expected 2 fields in line 4, saw 8".
    result = load_tefas_csv(io.StringIO(_export_csv(TWO_DAY_ROWS)))
    assert len(result) == 2


def test_wrong_separator_for_export_raises_clear_error():
    text = _export_csv(TWO_DAY_ROWS).replace(",", ";")
    with pytest.raises(ValueError):
        load_tefas_csv(io.StringIO(text), separator=",")


def test_semicolon_separated_export_with_configured_separator():
    text = (
        "Dışa Aktarım Tarihi:;13.11.2026 16:03:58\n\n"
        "Fon Kodu;Fon Adı;Tarih;Fiyat\n"
        "AAA;Örnek;12.11.2026;44,770581\n"
        "AAA;Örnek;13.11.2026;44,991234\n"
    )
    result = load_tefas_csv(io.StringIO(text), separator=";")
    assert result.loc[pd.Timestamp("2026-11-12"), "AAA"] == pytest.approx(44.770581)


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1254"])
def test_export_encodings_parse_and_preserve_turkish_text(encoding):
    text = _export_csv(TWO_DAY_ROWS)
    result = load_tefas_csv(_upload(text, "export.csv", encoding))
    assert result.iloc[0, 0] == pytest.approx(44.770581)

    metadata = read_tefas_export_metadata(_upload(text, "export.csv", encoding))
    assert metadata["Dışa Aktarım Tarihi"] == "13.11.2026 16:03:58"
    assert "Toplam Kayıt Sayısı" in metadata


def test_turkish_characters_in_fund_codes_column_values_preserved():
    text = "Fon Kodu,Fon Adı,Tarih,Fiyat\nÇĞŞ,İçerik ışığı,12.11.2026,\"1,5\"\n"
    result = load_tefas_csv(_upload(text, "x.csv", "utf-8-sig"))
    assert list(result.columns) == ["ÇĞŞ"]


def test_explicit_wrong_encoding_raises_instead_of_replacing():
    buffer = _upload(_export_csv(TWO_DAY_ROWS), "export.csv", "cp1254")
    with pytest.raises(ValueError, match="Could not decode"):
        load_tefas_csv(buffer, encoding="utf-8")


def test_uploaded_buffer_can_be_inspected_then_loaded():
    buffer = _upload(_export_csv(TWO_DAY_ROWS), "export.csv")
    assert is_tefas_export(buffer)
    assert len(load_tefas_csv(buffer)) == 2


# ---------------------------------------------------------------------------
# Decimal commas
# ---------------------------------------------------------------------------


def test_quoted_decimal_comma_price_parses():
    result = load_tefas_csv(io.StringIO(_export_csv(TWO_DAY_ROWS)))
    assert result.loc[pd.Timestamp("2026-11-12"), "AAA"] == pytest.approx(44.770581, abs=1e-12)


def test_decimal_comma_with_many_digits():
    rows = [("AAA", "12.11.2026", "0,0123456789012"), ("AAA", "13.11.2026", "123,987654321")]
    result = load_tefas_csv(io.StringIO(_export_csv(rows)))
    assert result.iloc[0, 0] == pytest.approx(0.0123456789012, rel=1e-12)
    assert result.iloc[1, 0] == pytest.approx(123.987654321, rel=1e-12)


@pytest.mark.parametrize(
    "raw, expected",
    [("44,770581", 44.770581), ("1.234,5", 1234.5), ("12", 12.0), (" 7,25 ", 7.25), ("-1,5", -1.5)],
)
def test_parse_turkish_decimal_valid(raw, expected):
    assert parse_turkish_decimal(pd.Series([raw])).iloc[0] == pytest.approx(expected)


@pytest.mark.parametrize("raw", ["12.5", "abc", "1,2,3", "", None])
def test_parse_turkish_decimal_invalid_becomes_nan(raw):
    assert np.isnan(parse_turkish_decimal(pd.Series([raw], dtype=object)).iloc[0])


def test_non_numeric_export_price_raises():
    rows = [("AAA", "12.11.2026", "n/a"), ("AAA", "13.11.2026", "44,99")]
    with pytest.raises(ValueError, match="non-numeric"):
        load_tefas_csv(io.StringIO(_export_csv(rows)))


def test_non_positive_export_price_raises():
    rows = [("AAA", "12.11.2026", "0,0"), ("AAA", "13.11.2026", "44,99")]
    with pytest.raises(ValueError, match="non-positive"):
        load_tefas_csv(io.StringIO(_export_csv(rows)))


def test_unused_export_columns_need_not_be_numeric():
    text = (
        "Fon Kodu,Fon Adı,Tarih,Fiyat,Kişi Sayısı,Fon Toplam Değer\n"
        'AAA,Örnek,12.11.2026,"1,5",-,yok\n'
        'AAA,Örnek,13.11.2026,"1,6",,???\n'
    )
    result = load_tefas_csv(io.StringIO(text))
    assert list(result["AAA"]) == pytest.approx([1.5, 1.6])


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------


def test_turkish_day_first_date_is_not_month_first():
    rows = [("AAA", "01.02.2026", "1,0"), ("AAA", "02.02.2026", "1,1")]
    result = load_tefas_csv(io.StringIO(_export_csv(rows)))
    assert result.index[0] == pd.Timestamp(2026, 2, 1)
    assert result.index[1] == pd.Timestamp(2026, 2, 2)


def test_export_output_is_sorted_datetime_index_named_date():
    rows = [("AAA", "13.11.2026", "2,0"), ("AAA", "11.11.2026", "1,0"), ("AAA", "12.11.2026", "1,5")]
    result = load_tefas_csv(io.StringIO(_export_csv(rows)))
    assert isinstance(result.index, pd.DatetimeIndex)
    assert result.index.name == "Date"
    assert result.index.is_monotonic_increasing


def test_export_with_non_turkish_date_format_raises():
    rows = [("AAA", "2026-11-12", "1,0"), ("AAA", "2026-11-13", "1,1")]
    with pytest.raises(ValueError, match="Could not parse 'Tarih' as dates"):
        load_tefas_csv(io.StringIO(_export_csv(rows)))


# ---------------------------------------------------------------------------
# Multi-fund files, fund-code filtering, duplicates, metadata count
# ---------------------------------------------------------------------------


def test_real_multi_fund_file_pivots_dates_by_fund_codes():
    rows = [
        ("BBB", "12.11.2026", "2,5"),
        ("AAA", "12.11.2026", "1,5"),
        ("CCC", "12.11.2026", "3,5"),
        ("AAA", "13.11.2026", "1,6"),
        ("BBB", "13.11.2026", "2,6"),
        ("CCC", "13.11.2026", "3,6"),
    ]
    result = load_tefas_csv(io.StringIO(_export_csv(rows)))
    expected = pd.DataFrame(
        {"AAA": [1.5, 1.6], "BBB": [2.5, 2.6], "CCC": [3.5, 3.6]},
        index=pd.DatetimeIndex(["2026-11-12", "2026-11-13"], name="Date"),
    )
    pd.testing.assert_frame_equal(result, expected)


def test_export_fund_code_filter_selects_one_fund():
    result = load_tefas_csv(FIXTURE_PATH, fund_code="BBB")
    assert list(result.columns) == ["BBB"]
    assert list(result["BBB"]) == pytest.approx([1.234567, 1.240001])


def test_export_unknown_fund_code_raises():
    with pytest.raises(ValueError, match="Fund code 'ZZZ' not found"):
        load_tefas_csv(FIXTURE_PATH, fund_code="ZZZ")


def test_duplicate_within_single_export_raises():
    rows = [("AAA", "12.11.2026", "1,5"), ("AAA", "12.11.2026", "1,5")]
    with pytest.raises(ValueError, match="Duplicate observations"):
        load_tefas_csv(io.StringIO(_export_csv(rows)))


def test_record_count_mismatch_warns_but_loads():
    metadata = ["Dışa Aktarım Tarihi:,13.11.2026 16:03:58", "Toplam Kayıt Sayısı:,99"]
    with pytest.warns(UserWarning, match="states 99 records but 2"):
        result = load_tefas_csv(io.StringIO(_export_csv(TWO_DAY_ROWS, metadata=metadata)))
    assert len(result) == 2


def test_record_count_match_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_tefas_csv(FIXTURE_PATH)


def test_metadata_is_not_part_of_price_frame():
    result = load_tefas_csv(FIXTURE_PATH)
    assert list(result.columns) == ["AAA", "BBB", "CCC"]
    assert read_tefas_export_metadata(FIXTURE_PATH) == {
        "Dışa Aktarım Tarihi": "13.11.2026 16:03:58",
        "Toplam Kayıt Sayısı": "6",
    }


def test_non_export_file_has_no_metadata_and_is_not_export():
    buffer = io.StringIO("Tarih,Fiyat\n2024-01-02,1.0\n")
    assert read_tefas_export_metadata(buffer) == {}
    assert not is_tefas_export(buffer)


# ---------------------------------------------------------------------------
# Backward compatibility of simplified formats (explicit regressions)
# ---------------------------------------------------------------------------


def test_regression_simple_single_fund_csv():
    result = load_tefas_csv(io.StringIO("Tarih,Fiyat\n13.11.2026,1.234\n"), fund_code="ABC", dayfirst=True)
    assert list(result.columns) == ["ABC"]
    assert result.loc[pd.Timestamp("2026-11-13"), "ABC"] == pytest.approx(1.234)


def test_regression_long_format_csv():
    result = load_tefas_csv(io.StringIO("Date,FundCode,Price\n2026-11-13,ABC,1.234\n"))
    assert result.loc[pd.Timestamp("2026-11-13"), "ABC"] == pytest.approx(1.234)


def test_regression_turkish_long_format_without_fund_name_is_not_export_mode():
    # No "Fon Adı" -> legacy Format B; "." decimals keep working.
    result = load_tefas_csv(io.StringIO("Tarih,Fon Kodu,Fiyat\n2025-01-31,ABC,1.5\n"))
    assert result.iloc[0, 0] == pytest.approx(1.5)


def test_regression_separator_and_decimal_settings():
    csv = "Tarih;Fon Kodu;Fiyat\n31.01.2025;ABC;1,2345\n"
    result = load_tefas_csv(io.StringIO(csv), separator=";", decimal=",", dayfirst=True)
    assert result.loc[pd.Timestamp("2025-01-31"), "ABC"] == pytest.approx(1.2345)


def test_regression_legacy_utf8_bom_header():
    buffer = _upload("Tarih,Fiyat\n2024-01-02,1.0\n", "x.csv", "utf-8-sig")
    assert list(load_tefas_csv(buffer, fund_code="ABC").columns) == ["ABC"]


# ---------------------------------------------------------------------------
# Multi-file merge
# ---------------------------------------------------------------------------


MAY = [
    ("AAA", "13.05.2026", "1,00"), ("BBB", "13.05.2026", "2,00"), ("CCC", "13.05.2026", "3,00"),
    ("AAA", "12.06.2026", "1,05"), ("BBB", "12.06.2026", "2,05"), ("CCC", "12.06.2026", "3,05"),
]
JUNE = [
    ("AAA", "12.06.2026", "1,05"), ("BBB", "12.06.2026", "2,05"), ("CCC", "12.06.2026", "3,05"),
    ("AAA", "13.07.2026", "1,10"), ("BBB", "13.07.2026", "2,10"), ("CCC", "13.07.2026", "3,10"),
]
JULY = [
    ("AAA", "13.07.2026", "1,10"), ("BBB", "13.07.2026", "2,10"), ("CCC", "13.07.2026", "3,10"),
    ("AAA", "13.08.2026", "1,15"), ("BBB", "13.08.2026", "2,15"), ("CCC", "13.08.2026", "3,15"),
]


def _monthly_files() -> dict[str, io.BytesIO]:
    return {
        "May.csv": _upload(_export_csv(MAY), "May.csv"),
        "June.csv": _upload(_export_csv(JUNE), "June.csv"),
        "July.csv": _upload(_export_csv(JULY), "July.csv"),
    }


def test_merge_three_monthly_exports():
    files = _monthly_files()
    merged = load_and_merge_tefas_csvs(list(files.values()))

    assert list(merged.columns) == ["AAA", "BBB", "CCC"]
    assert list(merged.index) == [
        pd.Timestamp("2026-05-13"),
        pd.Timestamp("2026-06-12"),
        pd.Timestamp("2026-07-13"),
        pd.Timestamp("2026-08-13"),
    ]
    assert merged.index.name == "Date"
    assert merged.loc[pd.Timestamp("2026-08-13"), "CCC"] == pytest.approx(3.15)
    assert merged.loc[pd.Timestamp("2026-06-12"), "BBB"] == pytest.approx(2.05)
    assert not merged.isna().any().any()


def test_identical_overlap_is_deduplicated():
    a = _upload(_export_csv([("AAA", "13.06.2026", "1,23")]), "A.csv")
    b = _upload(_export_csv([("AAA", "13.06.2026", "1,23")]), "B.csv")
    merged = load_and_merge_tefas_csvs([a, b])
    assert merged.shape == (1, 1)
    assert merged.loc[pd.Timestamp("2026-06-13"), "AAA"] == pytest.approx(1.23)


def test_overlap_within_tight_tolerance_is_deduplicated():
    idx = pd.DatetimeIndex(["2026-06-13"], name="Date")
    a = pd.DataFrame({"AAA": [1.23]}, index=idx)
    b = pd.DataFrame({"AAA": [1.23 + 1e-13]}, index=idx)
    assert merge_tefas_exports([a, b]).shape == (1, 1)


def test_conflicting_overlap_raises_with_details():
    a = _upload(_export_csv([("AAA", "13.06.2026", "1,23")]), "A.csv")
    b = _upload(_export_csv([("AAA", "13.06.2026", "1,24")]), "B.csv")
    with pytest.raises(ValueError, match="Conflicting prices") as excinfo:
        load_and_merge_tefas_csvs([a, b])
    message = str(excinfo.value)
    assert "2026-06-13 AAA" in message
    assert "1.23 (A.csv)" in message
    assert "1.24 (B.csv)" in message


def test_merge_is_independent_of_upload_order():
    files = _monthly_files()
    abc = load_and_merge_tefas_csvs([files["May.csv"], files["June.csv"], files["July.csv"]])
    files = _monthly_files()
    cab = load_and_merge_tefas_csvs([files["July.csv"], files["May.csv"], files["June.csv"]])
    pd.testing.assert_frame_equal(abc, cab)


def test_fund_missing_in_one_month_stays_nan():
    january = _export_csv([("AAA", "05.01.2026", "1,0"), ("BBB", "05.01.2026", "2,0"), ("CCC", "05.01.2026", "3,0")])
    february = _export_csv([("AAA", "02.02.2026", "1,1"), ("CCC", "02.02.2026", "3,1")])
    merged = load_and_merge_tefas_csvs([_upload(january, "jan.csv"), _upload(february, "feb.csv")])

    assert list(merged.columns) == ["AAA", "BBB", "CCC"]
    assert pd.isna(merged.loc[pd.Timestamp("2026-02-02"), "BBB"])
    assert merged.loc[pd.Timestamp("2026-01-05"), "BBB"] == pytest.approx(2.0)
    assert merged.isna().sum().sum() == 1  # no loader-level forward fill


def test_merge_single_file_equals_direct_load():
    pd.testing.assert_frame_equal(load_and_merge_tefas_csvs([FIXTURE_PATH]), load_tefas_csv(FIXTURE_PATH))


def test_merge_mixed_simple_and_export_formats():
    simple = io.StringIO("Date,FundCode,Price\n2026-11-11,AAA,44.5\n")
    simple.name = "simple.csv"
    merged = load_and_merge_tefas_csvs([simple, FIXTURE_PATH])
    assert len(merged) == 3
    assert pd.isna(merged.loc[pd.Timestamp("2026-11-11"), "BBB"])


def test_merge_fund_codes_filter_and_unknown_code():
    merged = load_and_merge_tefas_csvs([FIXTURE_PATH], fund_codes=["CCC", "AAA"])
    assert list(merged.columns) == ["AAA", "CCC"]
    with pytest.raises(ValueError, match=r"\['ZZZ'\] not found"):
        load_and_merge_tefas_csvs([FIXTURE_PATH], fund_codes=["AAA", "ZZZ"])


def test_merge_requires_at_least_one_file():
    with pytest.raises(ValueError, match="At least one"):
        load_and_merge_tefas_csvs([])


def test_merge_tefas_exports_label_length_mismatch_raises():
    frame = load_tefas_csv(FIXTURE_PATH)
    with pytest.raises(ValueError, match="labels"):
        merge_tefas_exports([frame], labels=["a", "b"])


def test_merge_tefas_exports_empty_raises():
    with pytest.raises(ValueError, match="at least one"):
        merge_tefas_exports([])
