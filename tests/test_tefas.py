"""Tests for data.tefas (TEFAS-compatible CSV adapter).

All fixtures are in-memory (io.StringIO) — no network, no temp files
except where explicitly testing path-based input.
"""

from __future__ import annotations

import io

import pandas as pd
import pytest

from data.tefas import load_tefas_csv, merge_tefas_funds

# ---------------------------------------------------------------------------
# Single fund (Format A)
# ---------------------------------------------------------------------------


def test_single_fund_turkish_columns():
    csv = "Tarih,Fiyat\n2024-01-02,1.2345\n2024-01-03,1.2410\n"
    result = load_tefas_csv(io.StringIO(csv), fund_code="ABC")

    assert list(result.columns) == ["ABC"]
    assert result.index.name == "Date"
    assert isinstance(result.index, pd.DatetimeIndex)
    assert result.loc[pd.Timestamp("2024-01-02"), "ABC"] == pytest.approx(1.2345)
    assert result.index.is_monotonic_increasing


def test_single_fund_english_columns_explicit():
    csv = "Date,Price\n2024-01-02,1.2345\n2024-01-03,1.2410\n"
    result = load_tefas_csv(
        io.StringIO(csv), date_column="Date", price_column="Price", fund_code="ABC"
    )
    assert list(result.columns) == ["ABC"]
    assert len(result) == 2


# ---------------------------------------------------------------------------
# Long format (Format B) — multiple funds
# ---------------------------------------------------------------------------


def test_long_format_multiple_funds_pivot_exact():
    csv = (
        "Date,FundCode,Price\n"
        "2024-01-02,ABC,1.2345\n"
        "2024-01-02,XYZ,2.3456\n"
        "2024-01-03,ABC,1.2410\n"
        "2024-01-03,XYZ,2.3601\n"
    )
    result = load_tefas_csv(
        io.StringIO(csv), date_column="Date", price_column="Price", fund_code_column="FundCode"
    )

    expected = pd.DataFrame(
        {"ABC": [1.2345, 1.2410], "XYZ": [2.3456, 2.3601]},
        index=pd.DatetimeIndex(["2024-01-02", "2024-01-03"], name="Date"),
    )
    pd.testing.assert_frame_equal(result.sort_index(axis=1), expected.sort_index(axis=1))


def test_inference_without_explicit_columns():
    csv = (
        "Date,FundCode,Price\n"
        "2024-01-02,ABC,1.2345\n"
        "2024-01-02,XYZ,2.3456\n"
        "2024-01-03,ABC,1.2410\n"
        "2024-01-03,XYZ,2.3601\n"
    )
    result = load_tefas_csv(io.StringIO(csv))
    assert sorted(result.columns) == ["ABC", "XYZ"]
    assert len(result) == 2


def test_different_fund_histories_produce_nan_not_filled():
    # XYZ has no observation on 2024-01-03 -- must stay NaN, not be filled.
    csv = (
        "Date,FundCode,Price\n"
        "2024-01-02,ABC,1.00\n"
        "2024-01-02,XYZ,2.00\n"
        "2024-01-03,ABC,1.10\n"
    )
    result = load_tefas_csv(io.StringIO(csv))
    assert pd.isna(result.loc[pd.Timestamp("2024-01-03"), "XYZ"])
    assert result.loc[pd.Timestamp("2024-01-02"), "XYZ"] == pytest.approx(2.00)


# ---------------------------------------------------------------------------
# Date formats
# ---------------------------------------------------------------------------


def test_date_format_iso():
    csv = "Tarih,Fon Kodu,Fiyat\n2025-01-31,ABC,1.5\n2025-02-01,ABC,1.6\n"
    result = load_tefas_csv(io.StringIO(csv))
    assert result.index[0] == pd.Timestamp("2025-01-31")


def test_date_format_ddmmyyyy_requires_dayfirst():
    csv = "Tarih,Fon Kodu,Fiyat\n31.01.2025,ABC,1.5\n01.02.2025,ABC,1.6\n"
    result = load_tefas_csv(io.StringIO(csv), dayfirst=True)
    assert result.index[0] == pd.Timestamp("2025-01-31")
    assert result.index[1] == pd.Timestamp("2025-02-01")


# ---------------------------------------------------------------------------
# Delimiter / decimal configuration
# ---------------------------------------------------------------------------


def test_semicolon_delimiter():
    csv = "Tarih;Fon Kodu;Fiyat\n2024-01-02;ABC;1.5\n2024-01-03;ABC;1.6\n"
    result = load_tefas_csv(io.StringIO(csv), separator=";")
    assert result.loc[pd.Timestamp("2024-01-02"), "ABC"] == pytest.approx(1.5)


def test_decimal_comma():
    csv = "Tarih;Fon Kodu;Fiyat\n2024-01-02;ABC;1,2345\n2024-01-03;ABC;1,2410\n"
    result = load_tefas_csv(io.StringIO(csv), separator=";", decimal=",")
    assert result.loc[pd.Timestamp("2024-01-02"), "ABC"] == pytest.approx(1.2345)
    assert result.loc[pd.Timestamp("2024-01-03"), "ABC"] == pytest.approx(1.2410)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_duplicate_fund_date_raises():
    csv = "Date,FundCode,Price\n2024-01-02,ABC,1.0\n2024-01-02,ABC,1.1\n2024-01-03,ABC,1.2\n"
    with pytest.raises(ValueError, match="Duplicate observations"):
        load_tefas_csv(io.StringIO(csv))


def test_duplicate_date_single_fund_mode_raises():
    csv = "Tarih,Fiyat\n2024-01-02,1.0\n2024-01-02,1.1\n"
    with pytest.raises(ValueError, match="Duplicate observations"):
        load_tefas_csv(io.StringIO(csv), fund_code="ABC")


def test_non_positive_price_raises():
    csv = "Date,FundCode,Price\n2024-01-02,ABC,-1.0\n2024-01-03,ABC,1.2\n"
    with pytest.raises(ValueError, match="non-positive"):
        load_tefas_csv(io.StringIO(csv))


def test_zero_price_raises():
    csv = "Date,FundCode,Price\n2024-01-02,ABC,0.0\n2024-01-03,ABC,1.2\n"
    with pytest.raises(ValueError, match="non-positive"):
        load_tefas_csv(io.StringIO(csv))


def test_missing_fund_identity_raises():
    csv = "Date,FundCode,Price\n2024-01-02,,1.0\n2024-01-03,ABC,1.2\n"
    with pytest.raises(ValueError, match="fund identity"):
        load_tefas_csv(io.StringIO(csv))


def test_non_numeric_price_raises():
    csv = "Date,FundCode,Price\n2024-01-02,ABC,abc\n2024-01-03,ABC,1.2\n"
    with pytest.raises(ValueError, match="non-numeric"):
        load_tefas_csv(io.StringIO(csv))


def test_empty_file_raises():
    with pytest.raises(ValueError, match="empty"):
        load_tefas_csv(io.StringIO(""))


def test_nan_date_raises():
    csv = "Date,FundCode,Price\n,ABC,1.0\n2024-01-03,ABC,1.2\n"
    with pytest.raises(ValueError, match="invalid or missing dates"):
        load_tefas_csv(io.StringIO(csv))


def test_no_fund_code_column_or_fund_code_raises():
    csv = "Date,Price\n2024-01-02,1.0\n2024-01-03,1.2\n"
    with pytest.raises(ValueError, match="No fund-code column"):
        load_tefas_csv(io.StringIO(csv))


def test_explicit_date_column_not_found_raises():
    csv = "Tarih,Fon Kodu,Fiyat\n2024-01-02,ABC,1.0\n2024-01-03,ABC,1.2\n"
    with pytest.raises(ValueError, match="not found in CSV columns"):
        load_tefas_csv(io.StringIO(csv), date_column="NotAColumn")


def test_ambiguous_price_column_raises():
    # Both "Price" and "NAV" are valid price aliases -- ambiguous without
    # an explicit price_column.
    csv = "Tarih,Fon Kodu,Price,NAV\n2024-01-02,ABC,1.0,1.0\n2024-01-03,ABC,1.2,1.2\n"
    with pytest.raises(ValueError, match="Multiple possible price columns"):
        load_tefas_csv(io.StringIO(csv))


def test_file_not_found_raises():
    with pytest.raises(FileNotFoundError):
        load_tefas_csv("does_not_exist_tefas.csv")


# ---------------------------------------------------------------------------
# merge_tefas_funds (optional multi-file support)
# ---------------------------------------------------------------------------


def test_merge_tefas_funds_outer_join_preserves_nan():
    abc = load_tefas_csv(io.StringIO("Tarih,Fiyat\n2024-01-02,1.0\n2024-01-03,1.1\n"), fund_code="ABC")
    xyz = load_tefas_csv(io.StringIO("Tarih,Fiyat\n2024-01-02,2.0\n"), fund_code="XYZ")

    merged = merge_tefas_funds([abc, xyz])

    assert sorted(merged.columns) == ["ABC", "XYZ"]
    assert merged.loc[pd.Timestamp("2024-01-02"), "XYZ"] == pytest.approx(2.0)
    assert pd.isna(merged.loc[pd.Timestamp("2024-01-03"), "XYZ"])
    assert merged.index.name == "Date"


def test_merge_tefas_funds_overlapping_fund_code_raises():
    abc1 = load_tefas_csv(io.StringIO("Tarih,Fiyat\n2024-01-02,1.0\n"), fund_code="ABC")
    abc2 = load_tefas_csv(io.StringIO("Tarih,Fiyat\n2024-01-03,1.1\n"), fund_code="ABC")

    with pytest.raises(ValueError, match="more than one"):
        merge_tefas_funds([abc1, abc2])


def test_merge_tefas_funds_empty_list_raises():
    with pytest.raises(ValueError, match="at least one"):
        merge_tefas_funds([])
