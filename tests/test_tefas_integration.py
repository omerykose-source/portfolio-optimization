"""Integration test: TEFAS long-format CSV through the EXACT same
downstream pipeline Yahoo/generic-CSV prices already use:

    load_tefas_csv -> align_to_common_dates -> simple_returns ->
    annualized_return -> covariance_matrix -> PortfolioOptimizer
    (max_weight=...) -> Max Sharpe -> Efficient Frontier

This proves TEFAS integration is not merely a parser — it works through
the whole existing product, with metrics/optimizer/efficient_frontier
having zero awareness the data originated from TEFAS. No network access.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from data.preprocessing import align_to_common_dates
from data.tefas import load_and_merge_tefas_csvs, load_tefas_csv
from portfolio.efficient_frontier import generate_efficient_frontier
from portfolio.estimators import estimate_parameters
from portfolio.metrics import annualized_return, covariance_matrix, simple_returns
from portfolio.optimizer import PortfolioOptimizer


def _build_long_format_tefas_csv(n_days: int = 120) -> str:
    rng = np.random.default_rng(seed=3)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    # (drift, vol, start_price) per fund -- deterministic synthetic NAVs,
    # clearly fund-style (small decimal values), not stock-style prices.
    funds = {
        "ABC": (0.0003, 0.010, 1.00),
        "XYZ": (0.0004, 0.014, 2.50),
        "TI2": (0.0002, 0.008, 10.00),
    }

    rows: list[str] = ["Tarih,Fon Kodu,Fiyat"]
    for fund_code, (drift, vol, start_price) in funds.items():
        prices = start_price * np.cumprod(1 + rng.normal(drift, vol, size=n_days))
        for date, price in zip(dates, prices):
            rows.append(f"{date.strftime('%Y-%m-%d')},{fund_code},{price:.4f}")

    return "\n".join(rows) + "\n"


def test_tefas_long_format_through_full_pipeline():
    csv_text = _build_long_format_tefas_csv(n_days=120)

    # 1. TEFAS CSV -> canonical prices (data-layer, TEFAS-specific)
    prices = load_tefas_csv(io.StringIO(csv_text))
    assert sorted(prices.columns) == ["ABC", "TI2", "XYZ"]
    assert prices.index.name == "Date"
    assert isinstance(prices.index, pd.DatetimeIndex)

    # 2. preprocessing -- the SAME function used for Yahoo/generic-CSV prices
    clean_prices = align_to_common_dates(prices)
    assert len(clean_prices) <= len(prices)

    # 3. returns / risk statistics -- portfolio.metrics has no idea this
    #    came from TEFAS rather than yfinance
    returns = simple_returns(clean_prices)
    assert len(returns) >= 60  # existing MVP minimum-observation threshold

    mu = annualized_return(returns)
    sigma = covariance_matrix(returns)
    assert np.isfinite(mu).all()
    assert np.isfinite(sigma.to_numpy()).all()

    # 4. optimizer, with a max_weight constraint (Phase 6 feature)
    max_weight = 0.5
    optimizer = PortfolioOptimizer(
        expected_returns=mu, covariance_matrix=sigma, max_weight=max_weight
    )

    # 5. Max Sharpe
    max_sharpe_result = optimizer.max_sharpe(risk_free_rate=0.03)
    assert max_sharpe_result.weights.sum() == pytest.approx(1.0)
    assert (max_sharpe_result.weights <= max_weight + 1e-6).all()
    assert (max_sharpe_result.weights >= -1e-8).all()
    assert np.isfinite(max_sharpe_result.expected_return)
    assert np.isfinite(max_sharpe_result.volatility)

    # 6. Efficient Frontier
    frontier = generate_efficient_frontier(optimizer, n_points=20, risk_free_rate=0.03)
    assert len(frontier) == 20
    weight_cols = [c for c in frontier.columns if c.startswith("weight_")]
    assert (frontier[weight_cols] >= -1e-6).all().all()
    assert (frontier[weight_cols] <= max_weight + 1e-6).all().all()
    assert frontier[weight_cols].sum(axis=1).to_numpy() == pytest.approx(
        np.ones(len(frontier)), abs=1e-6
    )
    assert frontier["expected_return"].is_monotonic_increasing
    assert np.isfinite(frontier["volatility"]).all()


def _build_monthly_tefas_exports(n_months: int = 4, days_per_month: int = 22) -> list[io.BytesIO]:
    """Real-export-style monthly files (metadata rows, Turkish headers,
    quoted decimal-comma prices, DD.MM.YYYY dates). Consecutive files share
    their boundary day with identical prices, like adjacent TEFAS exports.
    """
    rng = np.random.default_rng(seed=7)
    n_days = n_months * days_per_month + 1
    dates = pd.bdate_range("2026-03-02", periods=n_days)
    funds = {
        "AAA": (0.0003, 0.010, 1.20),
        "BBB": (0.0004, 0.014, 2.50),
        "CCC": (0.0002, 0.006, 10.00),
        "DDD": (0.0005, 0.018, 44.77),
    }
    paths = {
        code: start * np.cumprod(1 + rng.normal(drift, vol, size=n_days))
        for code, (drift, vol, start) in funds.items()
    }

    files: list[io.BytesIO] = []
    for month in range(n_months):
        start, end = month * days_per_month, (month + 1) * days_per_month  # inclusive end = overlap
        rows: list[str] = []
        for i in range(start, end + 1):
            for code in funds:
                price = f"{paths[code][i]:.6f}".replace(".", ",")
                rows.append(f'{code},Örnek {code} Fonu,{dates[i]:%d.%m.%Y},"{price}","1.000",10,"1.000,00",')
        text = (
            "Dışa Aktarım Tarihi:,13.11.2026 16:03:58\n"
            f"Toplam Kayıt Sayısı:,{len(rows)}\n\n"
            "Fon Kodu,Fon Adı,Tarih,Fiyat,Tedavüldeki Pay Sayısı,Kişi Sayısı,Fon Toplam Değer,"
            "Borsa Bülten Fiyatı\n" + "\n".join(rows) + "\n"
        )
        buffer = io.BytesIO(text.encode("utf-8-sig"))
        buffer.name = f"tefas_month_{month + 1}.csv"
        files.append(buffer)
    return files


def test_multi_file_tefas_exports_through_full_pipeline():
    files = _build_monthly_tefas_exports(n_months=4, days_per_month=22)

    # 1. several monthly real-format exports -> one canonical price matrix
    prices = load_and_merge_tefas_csvs(files)
    assert list(prices.columns) == ["AAA", "BBB", "CCC", "DDD"]
    assert len(prices) == 4 * 22 + 1  # boundary days deduplicated, not doubled
    assert prices.index.is_monotonic_increasing

    # 2-3. the SAME preprocessing/returns used for every other source
    clean_prices = align_to_common_dates(prices)
    returns = simple_returns(clean_prices)
    assert len(returns) > 60

    # 4. parameter estimation
    params = estimate_parameters(returns)
    assert np.isfinite(params.expected_returns).all()
    assert np.isfinite(params.covariance_matrix.to_numpy()).all()

    # 5. optimizer: Risk Parity and Maximum Sharpe
    optimizer = PortfolioOptimizer(
        expected_returns=params.expected_returns, covariance_matrix=params.covariance_matrix
    )
    risk_parity = optimizer.risk_parity()
    assert risk_parity.weights.sum() == pytest.approx(1.0)
    assert risk_parity.normalized_risk_contributions.to_numpy() == pytest.approx(
        np.full(4, 0.25), abs=1e-3
    )

    max_sharpe = optimizer.max_sharpe(risk_free_rate=0.03)
    assert max_sharpe.weights.sum() == pytest.approx(1.0)
    assert (max_sharpe.weights >= -1e-8).all()
    assert np.isfinite(max_sharpe.sharpe_ratio)
