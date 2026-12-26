"""Tests for data.loader.

yfinance calls are always mocked via monkeypatch — no test in this file
touches the network. yfinance's ``download(..., multi_level_index=True)``
returns columns as a MultiIndex of (field, ticker); the fakes built here
mimic that shape.
"""

from __future__ import annotations

import io

import pandas as pd
import pytest

from data import loader


def _fake_close_response(tickers: list[str], dates: pd.DatetimeIndex, values: dict) -> pd.DataFrame:
    fake = pd.DataFrame(values, index=dates)
    fake.columns = pd.MultiIndex.from_product([["Close"], tickers])
    return fake


def _fail_if_called(*args, **kwargs):
    raise AssertionError("yf.download should not be called for invalid input")


# --- yfinance loader: valid input -------------------------------------------------


def test_load_prices_from_yfinance_valid(monkeypatch):
    dates = pd.date_range("2023-01-01", periods=3, freq="D")
    tickers = ["AAPL", "MSFT"]
    fake = _fake_close_response(
        tickers, dates, {"AAPL": [100.0, 101.0, 102.0], "MSFT": [200.0, 201.0, 202.0]}
    )
    monkeypatch.setattr(loader.yf, "download", lambda *a, **k: fake)

    result = loader.load_prices_from_yfinance(tickers, "2023-01-01", "2023-01-04")

    assert list(result.columns) == tickers
    assert result.index.name == "Date"
    assert len(result) == 3
    assert result.index.is_monotonic_increasing


def test_load_prices_from_yfinance_single_ticker(monkeypatch):
    dates = pd.date_range("2023-01-01", periods=2, freq="D")
    fake = _fake_close_response(["AAPL"], dates, {"AAPL": [100.0, 101.0]})
    monkeypatch.setattr(loader.yf, "download", lambda *a, **k: fake)

    result = loader.load_prices_from_yfinance(["AAPL"], "2023-01-01", "2023-01-03")

    assert list(result.columns) == ["AAPL"]
    assert len(result) == 2


# --- yfinance loader: validation before any network call ---------------------------


def test_load_prices_from_yfinance_empty_tickers(monkeypatch):
    monkeypatch.setattr(loader.yf, "download", _fail_if_called)
    with pytest.raises(ValueError, match="non-empty"):
        loader.load_prices_from_yfinance([], "2023-01-01", "2023-02-01")


def test_load_prices_from_yfinance_duplicate_tickers(monkeypatch):
    monkeypatch.setattr(loader.yf, "download", _fail_if_called)
    with pytest.raises(ValueError, match="duplicate"):
        loader.load_prices_from_yfinance(["AAPL", "AAPL"], "2023-01-01", "2023-02-01")


def test_load_prices_from_yfinance_invalid_date_range(monkeypatch):
    monkeypatch.setattr(loader.yf, "download", _fail_if_called)
    with pytest.raises(ValueError, match="must be before"):
        loader.load_prices_from_yfinance(["AAPL"], "2023-05-01", "2023-01-01")


def test_load_prices_from_yfinance_unparseable_dates(monkeypatch):
    monkeypatch.setattr(loader.yf, "download", _fail_if_called)
    with pytest.raises(ValueError, match="Could not parse"):
        loader.load_prices_from_yfinance(["AAPL"], "not-a-date", "2023-02-01")


# --- yfinance loader: broken / incomplete responses ---------------------------------


def test_load_prices_from_yfinance_empty_response(monkeypatch):
    monkeypatch.setattr(loader.yf, "download", lambda *a, **k: pd.DataFrame())
    with pytest.raises(ValueError, match="No price data returned"):
        loader.load_prices_from_yfinance(["AAPL"], "2023-01-01", "2023-02-01")


def test_load_prices_from_yfinance_unavailable_ticker(monkeypatch):
    dates = pd.date_range("2023-01-01", periods=3, freq="D")
    fake = _fake_close_response(
        ["AAPL", "FAKE"],
        dates,
        {"AAPL": [100.0, 101.0, 102.0], "FAKE": [float("nan")] * 3},
    )
    monkeypatch.setattr(loader.yf, "download", lambda *a, **k: fake)

    with pytest.raises(ValueError, match="No data available for ticker"):
        loader.load_prices_from_yfinance(["AAPL", "FAKE"], "2023-01-01", "2023-02-01")


def test_load_prices_from_yfinance_missing_close_field(monkeypatch):
    dates = pd.date_range("2023-01-01", periods=2, freq="D")
    fake = pd.DataFrame({"Open": [1.0, 2.0]}, index=dates)
    fake.columns = pd.MultiIndex.from_product([["Open"], ["AAPL"]])
    monkeypatch.setattr(loader.yf, "download", lambda *a, **k: fake)

    with pytest.raises(ValueError, match="Close"):
        loader.load_prices_from_yfinance(["AAPL"], "2023-01-01", "2023-02-01")


# --- CSV loader: valid input --------------------------------------------------------


def test_load_prices_from_csv_valid(tmp_path):
    csv_path = tmp_path / "prices.csv"
    csv_path.write_text(
        "Date,AAPL,MSFT\n"
        "2023-01-03,125.07,239.58\n"
        "2023-01-02,124.00,238.00\n"
        "2023-01-04,126.36,229.10\n"
    )

    result = loader.load_prices_from_csv(str(csv_path))

    assert list(result.columns) == ["AAPL", "MSFT"]
    assert result.index.name == "Date"
    assert len(result) == 3
    assert result.index.is_monotonic_increasing
    assert result.index[0] == pd.Timestamp("2023-01-02")


def test_load_prices_from_csv_duplicate_dates_keeps_last(tmp_path):
    csv_path = tmp_path / "dupes.csv"
    csv_path.write_text(
        "Date,AAPL\n2023-01-02,100.0\n2023-01-02,105.0\n2023-01-03,110.0\n"
    )

    result = loader.load_prices_from_csv(str(csv_path))

    assert len(result) == 2
    assert result.loc[pd.Timestamp("2023-01-02"), "AAPL"] == 105.0


# --- CSV loader: validation ----------------------------------------------------------


def test_load_prices_from_csv_missing_file():
    with pytest.raises(FileNotFoundError):
        loader.load_prices_from_csv("does_not_exist.csv")


def test_load_prices_from_csv_empty_file(tmp_path):
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text("")

    with pytest.raises(ValueError, match="empty"):
        loader.load_prices_from_csv(str(csv_path))


def test_load_prices_from_csv_header_only(tmp_path):
    csv_path = tmp_path / "header_only.csv"
    csv_path.write_text("Date,AAPL,MSFT\n")

    with pytest.raises(ValueError, match="empty"):
        loader.load_prices_from_csv(str(csv_path))


def test_load_prices_from_csv_missing_date_column(tmp_path):
    csv_path = tmp_path / "no_date.csv"
    csv_path.write_text("AAPL,MSFT\n125.07,239.58\n")

    with pytest.raises(ValueError, match="Date"):
        loader.load_prices_from_csv(str(csv_path))


def test_load_prices_from_csv_no_asset_columns(tmp_path):
    csv_path = tmp_path / "date_only.csv"
    csv_path.write_text("Date\n2023-01-02\n")

    with pytest.raises(ValueError, match="asset price column"):
        loader.load_prices_from_csv(str(csv_path))


def test_load_prices_from_csv_invalid_dates(tmp_path):
    csv_path = tmp_path / "bad_dates.csv"
    csv_path.write_text("Date,AAPL\nnot-a-date,125.07\n2023-01-02,126.00\n")

    with pytest.raises(ValueError, match="Could not parse"):
        loader.load_prices_from_csv(str(csv_path))


def test_load_prices_from_csv_invalid_numeric_values(tmp_path):
    csv_path = tmp_path / "bad_numeric.csv"
    csv_path.write_text(
        "Date,AAPL,MSFT\n2023-01-02,abc,238.00\n2023-01-03,125.07,239.58\n"
    )

    with pytest.raises(ValueError, match="non-numeric"):
        loader.load_prices_from_csv(str(csv_path))


# --- CSV loader: file-like / buffer support (e.g. Streamlit uploads) ---------------


def test_load_prices_from_csv_accepts_stringio_buffer():
    buffer = io.StringIO("Date,AAPL,MSFT\n2023-01-02,124.00,238.00\n2023-01-03,125.07,239.58\n")

    result = loader.load_prices_from_csv(buffer)

    assert list(result.columns) == ["AAPL", "MSFT"]
    assert result.index.name == "Date"
    assert len(result) == 2


def test_load_prices_from_csv_buffer_errors_use_buffer_name_when_present():
    class _FakeUploadedFile(io.StringIO):
        name = "my_prices.csv"

    buffer = _FakeUploadedFile("Date\n2023-01-02\n")  # no asset columns

    with pytest.raises(ValueError, match="my_prices.csv"):
        loader.load_prices_from_csv(buffer)


# --- CSV loader: backward-compatible 'file_path' keyword (pre-Phase-7 callers) -----


def test_load_prices_from_csv_accepts_legacy_file_path_keyword(tmp_path):
    csv_path = tmp_path / "prices.csv"
    csv_path.write_text("Date,AAPL,MSFT\n2023-01-02,124.00,238.00\n2023-01-03,125.07,239.58\n")

    result = loader.load_prices_from_csv(file_path=str(csv_path))

    assert list(result.columns) == ["AAPL", "MSFT"]
    assert len(result) == 2


def test_load_prices_from_csv_rejects_both_positional_and_file_path():
    with pytest.raises(TypeError, match="only one"):
        loader.load_prices_from_csv("a.csv", file_path="b.csv")


def test_load_prices_from_csv_rejects_no_arguments():
    with pytest.raises(TypeError, match="missing required argument"):
        loader.load_prices_from_csv()


def test_read_csv_source_and_describe_csv_source_roundtrip():
    df = loader.read_csv_source(io.StringIO("A,B\n1,2\n"))
    assert list(df.columns) == ["A", "B"]
    assert loader.describe_csv_source("some/path.csv") == "some/path.csv"
    assert loader.describe_csv_source(io.StringIO("x")) == "<uploaded file>"
