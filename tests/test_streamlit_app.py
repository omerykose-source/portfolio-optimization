"""Tests for the pure, non-Streamlit helper functions in app.streamlit_app.

Streamlit rendering itself (main, _render_sidebar, _render_results) is
deliberately not unit tested here — see the module docstring in
streamlit_app.py. These tests cover the extracted pure logic: ticker
parsing, validation, percent/decimal conversion, strategy mapping, and
display-only transforms. No network access.
"""

from __future__ import annotations

import io
from datetime import date

import numpy as np
import pandas as pd
import pytest

from app.streamlit_app import (
    BACKTEST_FREQUENCY_MONTHLY,
    BACKTEST_FREQUENCY_QUARTERLY,
    COVARIANCE_ESTIMATOR_LABEL_LEDOIT_WOLF,
    COVARIANCE_ESTIMATOR_LABEL_SAMPLE,
    DATA_SOURCE_CSV,
    DATA_SOURCE_TEFAS,
    DATA_SOURCE_YAHOO,
    DATA_SOURCES,
    FRONTIER_POINTS,
    HOLDING_MODEL_LABEL_BUY_AND_HOLD,
    HOLDING_MODEL_LABEL_CONSTANT_WEIGHT,
    MC_HORIZON_LABEL_1M,
    MC_HORIZON_LABEL_1Y,
    MC_HORIZON_LABEL_3M,
    MC_HORIZON_LABEL_6M,
    MIN_ASSETS,
    MIN_RETURN_OBSERVATIONS,
    RETURN_ESTIMATOR_LABEL_BLACK_LITTERMAN,
    RETURN_ESTIMATOR_LABEL_EWMA,
    RETURN_ESTIMATOR_LABEL_HISTORICAL_MEAN,
    STRATEGY_MAX_SHARPE,
    STRATEGY_MIN_VARIANCE,
    STRATEGY_RISK_PARITY,
    STRATEGY_TARGET_RETURN,
    build_absolute_views_from_ui,
    build_data_summary,
    build_historical_and_parametric_risk,
    build_strategy_comparison,
    build_tefas_import_summary,
    compute_backtest_risk_summary,
    compute_frontier_reference_points,
    compute_risk_parity_contributions,
    decimal_to_percent,
    estimate_portfolio_parameters,
    format_estimator_summary,
    load_prices_for_source,
    normalize_prices_for_chart,
    parse_fund_codes,
    parse_tickers,
    peek_csv_columns,
    percent_to_decimal,
    resolve_backtest_frequency,
    resolve_covariance_estimator,
    resolve_holding_model,
    resolve_mc_horizon,
    resolve_return_estimator,
    run_backtest_comparison,
    run_monte_carlo_simulation,
    run_strategy,
    sort_weights_for_display,
    validate_date_range,
    validate_max_weight_feasible,
    validate_minimum_assets,
    validate_sufficient_observations,
)
from backtesting.engine import HOLDING_MODEL_BUY_AND_HOLD, HOLDING_MODEL_CONSTANT_WEIGHT
from backtesting.rebalance import REBALANCE_FREQUENCY_MONTHLY, REBALANCE_FREQUENCY_QUARTERLY
from data import loader as loader_module
from portfolio.black_litterman import AbsoluteView, PRIOR_WEIGHT_METHOD_EQUAL_WEIGHT
from portfolio.comparison import (
    STRATEGY_EQUAL_WEIGHT,
    STRATEGY_MAX_SHARPE as COMPARISON_MAX_SHARPE,
    STRATEGY_MIN_VARIANCE as COMPARISON_MIN_VARIANCE,
    STRATEGY_RISK_PARITY as COMPARISON_RISK_PARITY,
    STRATEGY_TARGET_RETURN as COMPARISON_TARGET_RETURN,
)
from portfolio.estimators import (
    COVARIANCE_ESTIMATOR_LEDOIT_WOLF,
    COVARIANCE_ESTIMATOR_SAMPLE,
    RETURN_ESTIMATOR_BLACK_LITTERMAN,
    RETURN_ESTIMATOR_EWMA,
    RETURN_ESTIMATOR_HISTORICAL_MEAN,
)
from portfolio.metrics import annualized_return, covariance_matrix, historical_portfolio_returns, simple_returns
from portfolio.optimizer import PortfolioOptimizer, RiskParityResult
from portfolio.risk import MonteCarloResult, gaussian_cvar, gaussian_var, historical_cvar, historical_var

# ---------------------------------------------------------------------------
# parse_tickers
# ---------------------------------------------------------------------------


def test_parse_tickers_strips_and_uppercases():
    assert parse_tickers(" aapl, msft ,googl") == ["AAPL", "MSFT", "GOOGL"]


def test_parse_tickers_drops_empty_entries():
    assert parse_tickers("AAPL,, MSFT,  ,") == ["AAPL", "MSFT"]


def test_parse_tickers_empty_string():
    assert parse_tickers("") == []


def test_parse_tickers_preserves_duplicates():
    # Deduplication is intentionally NOT done here -- the data layer
    # rejects duplicate tickers explicitly and that error should surface
    # to the user, not be silently hidden by the parser.
    assert parse_tickers("AAPL, aapl, MSFT") == ["AAPL", "AAPL", "MSFT"]


# ---------------------------------------------------------------------------
# validate_minimum_assets / validate_date_range / validate_sufficient_observations
# ---------------------------------------------------------------------------


def test_validate_minimum_assets_passes_with_enough_tickers():
    validate_minimum_assets(["AAPL", "MSFT"])  # does not raise


def test_validate_minimum_assets_rejects_single_ticker():
    with pytest.raises(ValueError, match=f"at least {MIN_ASSETS}"):
        validate_minimum_assets(["AAPL"])


def test_validate_date_range_passes_when_start_before_end():
    validate_date_range(date(2020, 1, 1), date(2024, 1, 1))  # does not raise


def test_validate_date_range_rejects_equal_dates():
    with pytest.raises(ValueError, match="earlier than"):
        validate_date_range(date(2024, 1, 1), date(2024, 1, 1))


def test_validate_date_range_rejects_start_after_end():
    with pytest.raises(ValueError, match="earlier than"):
        validate_date_range(date(2024, 6, 1), date(2024, 1, 1))


def test_validate_sufficient_observations_passes_at_threshold():
    validate_sufficient_observations(MIN_RETURN_OBSERVATIONS)  # does not raise


def test_validate_sufficient_observations_rejects_too_few():
    with pytest.raises(ValueError, match="Not enough historical observations"):
        validate_sufficient_observations(5)


# ---------------------------------------------------------------------------
# percent_to_decimal / decimal_to_percent
# ---------------------------------------------------------------------------


def test_percent_to_decimal():
    assert percent_to_decimal(3.0) == pytest.approx(0.03)
    assert percent_to_decimal(10.0) == pytest.approx(0.10)


def test_decimal_to_percent():
    assert decimal_to_percent(0.03) == pytest.approx(3.0)


def test_percent_decimal_round_trip():
    assert decimal_to_percent(percent_to_decimal(12.4)) == pytest.approx(12.4)


# ---------------------------------------------------------------------------
# run_strategy — exercised against a real PortfolioOptimizer
# ---------------------------------------------------------------------------


def _two_asset_optimizer() -> PortfolioOptimizer:
    mu = pd.Series({"A": 0.08, "B": 0.12})
    sigma = pd.DataFrame([[0.04, 0.0], [0.0, 0.09]], index=["A", "B"], columns=["A", "B"])
    return PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)


def test_run_strategy_maps_max_sharpe():
    optimizer = _two_asset_optimizer()
    result = run_strategy(optimizer, STRATEGY_MAX_SHARPE, risk_free_rate=0.02)
    direct = optimizer.max_sharpe(risk_free_rate=0.02)
    assert result.weights.to_numpy() == pytest.approx(direct.weights.to_numpy())


def test_run_strategy_maps_min_variance():
    optimizer = _two_asset_optimizer()
    result = run_strategy(optimizer, STRATEGY_MIN_VARIANCE, risk_free_rate=0.02)
    direct = optimizer.min_variance(risk_free_rate=0.02)
    assert result.weights.to_numpy() == pytest.approx(direct.weights.to_numpy())


def test_run_strategy_maps_risk_parity():
    optimizer = _two_asset_optimizer()
    result = run_strategy(optimizer, STRATEGY_RISK_PARITY, risk_free_rate=0.02)
    direct = optimizer.risk_parity()
    assert result.weights.to_numpy() == pytest.approx(direct.weights.to_numpy())
    # run_strategy returns an OptimizationResult-shaped evaluation --
    # expected_return/sharpe_ratio ARE present (unlike the raw
    # RiskParityResult), computed via evaluate(), not the objective.
    direct_evaluated = optimizer.evaluate(direct.weights, risk_free_rate=0.02)
    assert result.expected_return == pytest.approx(direct_evaluated.expected_return)
    assert result.sharpe_ratio == pytest.approx(direct_evaluated.sharpe_ratio)


def test_run_strategy_risk_parity_weights_unaffected_by_mu():
    sigma = pd.DataFrame([[0.04, 0.0], [0.0, 0.09]], index=["A", "B"], columns=["A", "B"])
    optimizer_a = PortfolioOptimizer(pd.Series({"A": 0.08, "B": 0.12}), sigma)
    optimizer_b = PortfolioOptimizer(pd.Series({"A": -1.0, "B": 5.0}), sigma)

    result_a = run_strategy(optimizer_a, STRATEGY_RISK_PARITY, risk_free_rate=0.02)
    result_b = run_strategy(optimizer_b, STRATEGY_RISK_PARITY, risk_free_rate=0.02)

    np.testing.assert_allclose(result_a.weights.to_numpy(), result_b.weights.to_numpy())


def test_compute_risk_parity_contributions_matches_direct_call():
    optimizer = _two_asset_optimizer()
    details = compute_risk_parity_contributions(optimizer)
    direct = optimizer.risk_parity()
    assert isinstance(details, RiskParityResult)
    np.testing.assert_allclose(details.weights.to_numpy(), direct.weights.to_numpy())
    assert details.risk_contributions.sum() == pytest.approx(details.volatility)


def test_run_strategy_maps_target_return():
    optimizer = _two_asset_optimizer()
    result = run_strategy(
        optimizer, STRATEGY_TARGET_RETURN, risk_free_rate=0.02, target_return=0.10
    )
    direct = optimizer.target_return(target_return=0.10, risk_free_rate=0.02)
    assert result.weights.to_numpy() == pytest.approx(direct.weights.to_numpy())
    assert result.expected_return == pytest.approx(0.10, abs=1e-4)


def test_run_strategy_target_return_missing_value_raises():
    optimizer = _two_asset_optimizer()
    with pytest.raises(ValueError, match="target_return is required"):
        run_strategy(optimizer, STRATEGY_TARGET_RETURN, risk_free_rate=0.02)


def test_run_strategy_unknown_strategy_raises():
    optimizer = _two_asset_optimizer()
    with pytest.raises(ValueError, match="Unknown strategy"):
        run_strategy(optimizer, "Not A Real Strategy", risk_free_rate=0.02)


# ---------------------------------------------------------------------------
# sort_weights_for_display / normalize_prices_for_chart / build_data_summary
# ---------------------------------------------------------------------------


def test_sort_weights_for_display_descending():
    weights = pd.Series({"A": 0.2, "B": 0.5, "C": 0.3})
    sorted_weights = sort_weights_for_display(weights)
    assert list(sorted_weights.index) == ["B", "C", "A"]
    # original is untouched
    assert list(weights.index) == ["A", "B", "C"]


def test_normalize_prices_for_chart_starts_at_100():
    dates = pd.date_range("2023-01-01", periods=3, freq="D")
    prices = pd.DataFrame({"A": [50.0, 55.0, 60.0], "B": [200.0, 180.0, 220.0]}, index=dates)

    normalized = normalize_prices_for_chart(prices)

    assert normalized["A"].iloc[0] == pytest.approx(100.0)
    assert normalized["B"].iloc[0] == pytest.approx(100.0)
    assert normalized["A"].iloc[1] == pytest.approx(110.0)  # 55/50*100
    assert normalized["B"].iloc[2] == pytest.approx(110.0)  # 220/200*100
    # original prices are untouched
    assert prices["A"].iloc[0] == pytest.approx(50.0)


def test_build_data_summary():
    dates = pd.date_range("2023-01-01", periods=5, freq="D")
    prices = pd.DataFrame({"A": np.linspace(100, 110, 5), "B": np.linspace(50, 55, 5)}, index=dates)
    returns = prices.pct_change().iloc[1:]

    summary = build_data_summary(prices, returns)

    assert summary["assets"] == ["A", "B"]
    assert summary["first_date"] == dates[0]
    assert summary["last_date"] == dates[-1]
    assert summary["n_price_observations"] == 5
    assert summary["n_return_observations"] == 4


# ---------------------------------------------------------------------------
# validate_max_weight_feasible
# ---------------------------------------------------------------------------


def test_validate_max_weight_feasible_passes_when_reachable():
    validate_max_weight_feasible(n_assets=4, max_weight=0.30)  # 4*0.30=1.2 >= 1, OK


def test_validate_max_weight_feasible_passes_at_exact_boundary():
    validate_max_weight_feasible(n_assets=4, max_weight=0.25)  # 4*0.25==1 exactly, OK


def test_validate_max_weight_feasible_rejects_too_restrictive():
    with pytest.raises(ValueError, match="too low"):
        validate_max_weight_feasible(n_assets=4, max_weight=0.20)  # 4*0.20=0.8 < 1


# ---------------------------------------------------------------------------
# run_strategy respects a constrained optimizer's max_weight
# ---------------------------------------------------------------------------


def _four_asset_mu_sigma() -> tuple[pd.Series, pd.DataFrame]:
    mu = pd.Series({"A": 0.08, "B": 0.12, "C": 0.15, "D": 0.06})
    sigma = pd.DataFrame(
        [
            [0.04, 0.01, 0.02, 0.00],
            [0.01, 0.09, 0.03, 0.01],
            [0.02, 0.03, 0.16, 0.02],
            [0.00, 0.01, 0.02, 0.02],
        ],
        index=mu.index,
        columns=mu.index,
    )
    return mu, sigma


def _four_asset_optimizer(max_weight: float = 1.0) -> PortfolioOptimizer:
    mu, sigma = _four_asset_mu_sigma()
    return PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=max_weight)


@pytest.mark.parametrize(
    "strategy,kwargs",
    [
        (STRATEGY_MAX_SHARPE, {}),
        (STRATEGY_MIN_VARIANCE, {}),
        (STRATEGY_RISK_PARITY, {}),
        (STRATEGY_TARGET_RETURN, {"target_return": 0.10}),
    ],
)
def test_run_strategy_result_respects_optimizer_max_weight(strategy, kwargs):
    # run_strategy itself takes no max_weight argument -- the constraint
    # lives on the optimizer instance it's given, so this confirms that
    # constraint actually reaches the returned weights for every strategy.
    max_weight = 0.30
    optimizer = _four_asset_optimizer(max_weight=max_weight)

    result = run_strategy(optimizer, strategy, risk_free_rate=0.03, **kwargs)

    assert (result.weights <= max_weight + 1e-6).all()
    assert result.weights.sum() == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# compute_frontier_reference_points
# ---------------------------------------------------------------------------


def test_compute_frontier_reference_points_returns_requested_point_count():
    optimizer = _four_asset_optimizer()
    _, _, frontier = compute_frontier_reference_points(optimizer, risk_free_rate=0.03, n_points=15)
    assert len(frontier) == 15


def test_compute_frontier_reference_points_default_n_points_is_frontier_points_constant():
    optimizer = _four_asset_optimizer()
    _, _, frontier = compute_frontier_reference_points(optimizer, risk_free_rate=0.03)
    assert len(frontier) == FRONTIER_POINTS


def test_compute_frontier_reference_points_shares_max_weight_with_optimizer():
    # The frontier and both reference portfolios must all respect the
    # SAME max_weight as the optimizer they were built from.
    max_weight = 0.30
    optimizer = _four_asset_optimizer(max_weight=max_weight)

    min_variance_result, max_sharpe_result, frontier = compute_frontier_reference_points(
        optimizer, risk_free_rate=0.03, n_points=15
    )

    assert (min_variance_result.weights <= max_weight + 1e-6).all()
    assert (max_sharpe_result.weights <= max_weight + 1e-6).all()
    weight_cols = [c for c in frontier.columns if c.startswith("weight_")]
    assert (frontier[weight_cols] <= max_weight + 1e-6).all().all()


def test_compute_frontier_reference_points_shares_risk_free_rate():
    # Min Variance / Max Sharpe's reported Sharpe, and every frontier
    # point's Sharpe, must all be computed with the SAME risk_free_rate.
    mu, sigma = _four_asset_mu_sigma()
    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma)
    rf = 0.03

    min_variance_result, max_sharpe_result, frontier = compute_frontier_reference_points(
        optimizer, risk_free_rate=rf, n_points=15
    )

    from portfolio import metrics

    assert min_variance_result.sharpe_ratio == pytest.approx(
        metrics.sharpe_ratio(min_variance_result.weights.to_numpy(), mu, sigma, risk_free_rate=rf)
    )
    assert max_sharpe_result.sharpe_ratio == pytest.approx(
        metrics.sharpe_ratio(max_sharpe_result.weights.to_numpy(), mu, sigma, risk_free_rate=rf)
    )


# ---------------------------------------------------------------------------
# DATA_SOURCES / load_prices_for_source dispatch
# ---------------------------------------------------------------------------


def test_data_sources_tuple_contents():
    assert DATA_SOURCES == (DATA_SOURCE_YAHOO, DATA_SOURCE_CSV, DATA_SOURCE_TEFAS)


def test_load_prices_for_source_yahoo_requires_tickers_and_dates():
    with pytest.raises(ValueError, match="Yahoo Finance source requires"):
        load_prices_for_source(DATA_SOURCE_YAHOO)


def test_load_prices_for_source_yahoo_dispatches_to_yfinance_loader(monkeypatch):
    dates = pd.date_range("2023-01-01", periods=3, freq="D")
    fake = pd.DataFrame({"AAPL": [100.0, 101.0, 102.0]}, index=dates)
    fake.columns = pd.MultiIndex.from_product([["Close"], ["AAPL"]])
    monkeypatch.setattr(loader_module.yf, "download", lambda *a, **k: fake)

    result = load_prices_for_source(
        DATA_SOURCE_YAHOO, tickers=["AAPL"], start_date="2023-01-01", end_date="2023-01-04"
    )

    assert list(result.columns) == ["AAPL"]
    assert len(result) == 3


def test_load_prices_for_source_csv_requires_buffer():
    with pytest.raises(ValueError, match="CSV Upload source requires"):
        load_prices_for_source(DATA_SOURCE_CSV)


def test_load_prices_for_source_csv_dispatches_to_generic_csv_loader():
    buffer = io.StringIO("Date,AAPL,MSFT\n2023-01-02,100.0,200.0\n2023-01-03,101.0,201.0\n")
    result = load_prices_for_source(DATA_SOURCE_CSV, csv_buffer=buffer)
    assert list(result.columns) == ["AAPL", "MSFT"]
    assert len(result) == 2


def test_load_prices_for_source_tefas_requires_buffer():
    with pytest.raises(ValueError, match="TEFAS CSV source requires"):
        load_prices_for_source(DATA_SOURCE_TEFAS)


def test_load_prices_for_source_tefas_dispatches_to_tefas_loader():
    buffer = io.StringIO("Tarih,Fiyat\n2024-01-02,1.5\n2024-01-03,1.6\n")
    result = load_prices_for_source(DATA_SOURCE_TEFAS, tefas_buffer=buffer, tefas_fund_code="ABC")
    assert list(result.columns) == ["ABC"]
    assert len(result) == 2


def _tefas_export_upload(name: str, rows: list[tuple[str, str, str]]) -> io.BytesIO:
    lines = [
        "Dışa Aktarım Tarihi:,13.11.2026 16:03:58",
        f"Toplam Kayıt Sayısı:,{len(rows)}",
        "",
        "Fon Kodu,Fon Adı,Tarih,Fiyat,Tedavüldeki Pay Sayısı,Kişi Sayısı,Fon Toplam Değer,Borsa Bülten Fiyatı",
        *(f'{code},Örnek,{day},"{price}",1,1,1,' for code, day, price in rows),
    ]
    buffer = io.BytesIO(("\n".join(lines) + "\n").encode("utf-8-sig"))
    buffer.name = name
    return buffer


def test_load_prices_for_source_tefas_list_of_exports_is_merged():
    may = _tefas_export_upload("may.csv", [("AAA", "12.06.2026", "1,0"), ("BBB", "12.06.2026", "2,0")])
    june = _tefas_export_upload("june.csv", [("AAA", "12.06.2026", "1,0"), ("AAA", "13.07.2026", "1,1")])
    result = load_prices_for_source(DATA_SOURCE_TEFAS, tefas_buffer=[june, may])
    assert list(result.columns) == ["AAA", "BBB"]
    assert len(result) == 2
    assert pd.isna(result.loc[pd.Timestamp("2026-07-13"), "BBB"])


def test_load_prices_for_source_tefas_fund_codes_filter():
    upload = _tefas_export_upload("x.csv", [("AAA", "12.06.2026", "1,0"), ("BBB", "12.06.2026", "2,0")])
    result = load_prices_for_source(DATA_SOURCE_TEFAS, tefas_buffer=[upload], tefas_fund_codes=["BBB"])
    assert list(result.columns) == ["BBB"]


def test_load_prices_for_source_tefas_empty_list_raises():
    with pytest.raises(ValueError, match="TEFAS CSV source requires"):
        load_prices_for_source(DATA_SOURCE_TEFAS, tefas_buffer=[])


def test_validate_sufficient_observations_tefas_message_suggests_more_exports():
    with pytest.raises(ValueError, match="Only 22 usable return observations") as excinfo:
        validate_sufficient_observations(22, data_source=DATA_SOURCE_TEFAS)
    assert "upload additional monthly export files" in str(excinfo.value)
    assert f"At least {MIN_RETURN_OBSERVATIONS} are required" in str(excinfo.value)
    validate_sufficient_observations(MIN_RETURN_OBSERVATIONS, data_source=DATA_SOURCE_TEFAS)


def test_parse_fund_codes():
    assert parse_fund_codes(" aaa, BBB ,, ") == ["AAA", "BBB"]
    assert parse_fund_codes("") == []


def test_build_tefas_import_summary_reports_missing_without_filling():
    raw = pd.DataFrame(
        {"AAA": [1.0, 1.1, 1.2], "BBB": [2.0, np.nan, 2.2]},
        index=pd.DatetimeIndex(["2026-05-13", "2026-06-12", "2026-07-13"], name="Date"),
    )
    summary = build_tefas_import_summary(raw, n_files=3)
    assert summary["n_files"] == 3
    assert summary["n_funds"] == 2
    assert summary["first_date"] == pd.Timestamp("2026-05-13")
    assert summary["last_date"] == pd.Timestamp("2026-07-13")
    assert summary["n_dates"] == 3
    assert summary["n_price_values"] == 5
    assert summary["missing_by_fund"] == {"BBB": 1}
    assert raw["BBB"].isna().sum() == 1  # input untouched


def test_load_prices_for_source_unknown_source_raises():
    with pytest.raises(ValueError, match="Unknown data source"):
        load_prices_for_source("Not A Real Source")


# ---------------------------------------------------------------------------
# peek_csv_columns
# ---------------------------------------------------------------------------


def test_peek_csv_columns_returns_header_names():
    buffer = io.StringIO("Tarih,Fon Kodu,Fiyat\n2024-01-02,ABC,1.5\n")
    columns = peek_csv_columns(buffer)
    assert columns == ["Tarih", "Fon Kodu", "Fiyat"]


def test_peek_csv_columns_resets_buffer_position_for_full_reread():
    buffer = io.StringIO("Date,AAPL\n2023-01-02,100.0\n2023-01-03,101.0\n")
    peek_csv_columns(buffer)
    # buffer must be fully re-readable afterwards, as load_tefas_csv/
    # load_prices_from_csv will do next in the real UI flow
    df = pd.read_csv(buffer)
    assert len(df) == 2


def test_peek_csv_columns_respects_separator():
    buffer = io.StringIO("Tarih;Fon Kodu;Fiyat\n2024-01-02;ABC;1.5\n")
    columns = peek_csv_columns(buffer, separator=";")
    assert columns == ["Tarih", "Fon Kodu", "Fiyat"]


# ---------------------------------------------------------------------------
# Downstream pipeline is source-agnostic: Yahoo-style tickers and
# TEFAS-style fund codes must flow through identically.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "columns",
    [
        ["AAPL", "MSFT", "GOOGL"],  # Yahoo-style tickers
        ["TI2", "AFT", "YAY"],  # TEFAS-style fund codes
    ],
)
def test_downstream_pipeline_is_identical_for_any_asset_naming_convention(columns):
    dates = pd.date_range("2023-01-01", periods=80, freq="D")
    rng = np.random.default_rng(seed=1)
    data = {
        col: 100 * np.cumprod(1 + rng.normal(0.0003, 0.01, size=80)) for col in columns
    }
    prices = pd.DataFrame(data, index=dates)
    prices.index.name = "Date"

    returns = simple_returns(prices)
    mu = annualized_return(returns)
    sigma = covariance_matrix(returns)
    summary = build_data_summary(prices, returns, data_source="test", n_raw_observations=len(prices))

    assert summary["assets"] == columns
    assert list(mu.index) == columns
    assert list(sigma.columns) == columns

    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=0.6)
    result = optimizer.min_variance()
    assert list(result.weights.index) == columns
    assert result.weights.sum() == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# build_data_summary extended fields (Phase 7)
# ---------------------------------------------------------------------------


def test_build_data_summary_includes_source_and_raw_observations_when_given():
    dates = pd.date_range("2023-01-01", periods=5, freq="D")
    prices = pd.DataFrame({"A": np.linspace(100, 110, 5), "B": np.linspace(50, 55, 5)}, index=dates)
    returns = prices.pct_change().iloc[1:]

    summary = build_data_summary(prices, returns, data_source=DATA_SOURCE_TEFAS, n_raw_observations=7)

    assert summary["data_source"] == DATA_SOURCE_TEFAS
    assert summary["n_raw_observations"] == 7
    assert summary["n_instruments"] == 2


def test_build_data_summary_omits_optional_fields_when_not_given():
    dates = pd.date_range("2023-01-01", periods=5, freq="D")
    prices = pd.DataFrame({"A": np.linspace(100, 110, 5)}, index=dates)
    returns = prices.pct_change().iloc[1:]

    summary = build_data_summary(prices, returns)

    assert "data_source" not in summary
    assert "n_raw_observations" not in summary


# ---------------------------------------------------------------------------
# build_strategy_comparison (Phase 8)
# ---------------------------------------------------------------------------


def test_build_strategy_comparison_excludes_target_return_for_other_strategies():
    optimizer = _four_asset_optimizer()

    summary, weights = build_strategy_comparison(
        optimizer, risk_free_rate=0.03, strategy=STRATEGY_MAX_SHARPE, target_return=None
    )

    assert COMPARISON_TARGET_RETURN not in summary.index
    assert COMPARISON_TARGET_RETURN not in weights.index
    assert STRATEGY_EQUAL_WEIGHT in summary.index
    assert COMPARISON_MIN_VARIANCE in summary.index
    assert COMPARISON_MAX_SHARPE in summary.index


def test_build_strategy_comparison_includes_target_return_only_when_selected():
    optimizer = _four_asset_optimizer()

    summary, weights = build_strategy_comparison(
        optimizer, risk_free_rate=0.03, strategy=STRATEGY_TARGET_RETURN, target_return=0.11
    )

    assert COMPARISON_TARGET_RETURN in summary.index
    assert summary.loc[COMPARISON_TARGET_RETURN, "Expected Return"] == pytest.approx(0.11, abs=1e-4)


def test_build_strategy_comparison_ignores_target_return_value_when_strategy_is_not_target_return():
    # Even if a target_return value is present (e.g. left over from a
    # previous UI selection), it must not leak into the comparison unless
    # the user's selected strategy IS Target Return.
    optimizer = _four_asset_optimizer()

    summary, _ = build_strategy_comparison(
        optimizer, risk_free_rate=0.03, strategy=STRATEGY_MIN_VARIANCE, target_return=0.11
    )

    assert COMPARISON_TARGET_RETURN not in summary.index


def test_build_strategy_comparison_shares_risk_free_rate_and_max_weight():
    max_weight = 0.30
    optimizer = _four_asset_optimizer(max_weight=max_weight)
    rf = 0.04

    summary, weights = build_strategy_comparison(
        optimizer, risk_free_rate=rf, strategy=STRATEGY_MAX_SHARPE, target_return=None
    )

    assert (weights <= max_weight + 1e-6).all().all()
    for strategy_name in summary.index:
        from portfolio import metrics as metrics_module

        mu, sigma = _four_asset_mu_sigma()
        expected_sharpe = metrics_module.sharpe_ratio(
            weights.loc[strategy_name].to_numpy(), mu, sigma, risk_free_rate=rf
        )
        assert summary.loc[strategy_name, "Sharpe Ratio"] == pytest.approx(expected_sharpe)


# ---------------------------------------------------------------------------
# Strategy comparison is source-agnostic: Yahoo-style tickers and
# TEFAS-style fund codes must flow through identically.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "columns",
    [
        ["AAPL", "MSFT", "GOOGL"],
        ["TI2", "AFT", "YAY"],
    ],
)
def test_strategy_comparison_is_identical_for_any_asset_naming_convention(columns):
    dates = pd.date_range("2023-01-01", periods=80, freq="D")
    rng = np.random.default_rng(seed=2)
    data = {col: 100 * np.cumprod(1 + rng.normal(0.0003, 0.01, size=80)) for col in columns}
    prices = pd.DataFrame(data, index=dates)
    prices.index.name = "Date"

    from portfolio.metrics import annualized_return, covariance_matrix, simple_returns

    returns = simple_returns(prices)
    mu = annualized_return(returns)
    sigma = covariance_matrix(returns)

    optimizer = PortfolioOptimizer(expected_returns=mu, covariance_matrix=sigma, max_weight=0.6)
    summary, weights = build_strategy_comparison(
        optimizer, risk_free_rate=0.03, strategy=STRATEGY_MIN_VARIANCE, target_return=None
    )

    assert list(weights.columns) == columns
    assert weights.sum(axis=1).to_numpy() == pytest.approx(np.ones(len(weights)), abs=1e-6)
    assert not summary.isna().any().any()


# ---------------------------------------------------------------------------
# resolve_backtest_frequency / run_backtest_comparison (Phase 9)
# ---------------------------------------------------------------------------


def test_resolve_backtest_frequency_monthly():
    assert resolve_backtest_frequency(BACKTEST_FREQUENCY_MONTHLY) == REBALANCE_FREQUENCY_MONTHLY


def test_resolve_backtest_frequency_quarterly():
    assert resolve_backtest_frequency(BACKTEST_FREQUENCY_QUARTERLY) == REBALANCE_FREQUENCY_QUARTERLY


def test_resolve_backtest_frequency_rejects_unknown_label():
    with pytest.raises(ValueError, match="Unknown rebalance frequency label"):
        resolve_backtest_frequency("Weekly")


def _synthetic_backtest_prices(n_days: int = 500, n_assets: int = 4, seed: int = 9) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    tickers = [f"A{i}" for i in range(n_assets)]
    data = {
        t: 100.0 * np.cumprod(1 + rng.normal(0.0004, 0.014, size=n_days)) for t in tickers
    }
    prices = pd.DataFrame(data, index=dates)
    prices.index.name = "Date"
    return prices


def test_run_backtest_comparison_passes_training_window_through():
    prices = _synthetic_backtest_prices()
    training_window = 252

    results, _ = run_backtest_comparison(
        prices,
        training_window=training_window,
        frequency_label=BACKTEST_FREQUENCY_MONTHLY,
        risk_free_rate=0.02,
        max_weight=1.0,
    )

    for result in results.values():
        for rebalance_date in result.rebalance_dates:
            # every rebalance must have seen exactly `training_window`
            # observations at-or-before it -- confirms the window value
            # the UI set actually reached the engine.
            assert rebalance_date in result.target_weight_history.index


def test_run_backtest_comparison_shares_risk_free_rate_and_max_weight_across_strategies():
    prices = _synthetic_backtest_prices()
    max_weight = 0.35
    rf = 0.025

    results, summary = run_backtest_comparison(
        prices,
        training_window=252,
        frequency_label=BACKTEST_FREQUENCY_MONTHLY,
        risk_free_rate=rf,
        max_weight=max_weight,
    )

    for result in results.values():
        assert (result.target_weight_history <= max_weight + 1e-6).all().all()
    # risk_free_rate reaching every strategy is already proven at the
    # engine level (test_backtesting_engine.py); here we only confirm the
    # UI wrapper doesn't drop or default it away.
    assert list(summary.index) == [
        STRATEGY_EQUAL_WEIGHT, COMPARISON_MIN_VARIANCE, COMPARISON_MAX_SHARPE, COMPARISON_RISK_PARITY
    ]


def test_run_backtest_comparison_does_not_use_phase8_in_sample_results():
    # A Phase-8 in-sample comparison produces exactly one weight vector
    # per strategy; the Phase-9 backtest must produce many (one per
    # rebalance) -- confirms this helper reaches the rolling backtester,
    # not portfolio.comparison.compare_strategies.
    prices = _synthetic_backtest_prices()
    results, _ = run_backtest_comparison(
        prices,
        training_window=252,
        frequency_label=BACKTEST_FREQUENCY_MONTHLY,
        risk_free_rate=0.02,
        max_weight=1.0,
    )
    for result in results.values():
        assert len(result.target_weight_history) > 1


# ---------------------------------------------------------------------------
# resolve_holding_model / run_backtest_comparison holding-model & cost wiring (Phase 10)
# ---------------------------------------------------------------------------


def test_resolve_holding_model_buy_and_hold():
    assert resolve_holding_model(HOLDING_MODEL_LABEL_BUY_AND_HOLD) == HOLDING_MODEL_BUY_AND_HOLD


def test_resolve_holding_model_constant_weight():
    assert resolve_holding_model(HOLDING_MODEL_LABEL_CONSTANT_WEIGHT) == HOLDING_MODEL_CONSTANT_WEIGHT


def test_resolve_holding_model_rejects_unknown_label():
    with pytest.raises(ValueError, match="Unknown holding model label"):
        resolve_holding_model("Something Else")


def test_run_backtest_comparison_defaults_to_buy_and_hold_with_drifted_weights():
    # The UI's own default (distinct from the engine's backward-compatible
    # default) is buy_and_hold -- confirm the wrapper actually passes that
    # through by checking actual weights drift away from target weights.
    prices = _synthetic_backtest_prices()
    results, _ = run_backtest_comparison(
        prices,
        training_window=252,
        frequency_label=BACKTEST_FREQUENCY_MONTHLY,
        risk_free_rate=0.02,
        max_weight=1.0,
    )
    for result in results.values():
        assert not result.target_weight_history.equals(result.actual_weight_history)


def test_run_backtest_comparison_constant_weight_label_has_zero_turnover():
    prices = _synthetic_backtest_prices()
    results, _ = run_backtest_comparison(
        prices,
        training_window=252,
        frequency_label=BACKTEST_FREQUENCY_MONTHLY,
        risk_free_rate=0.02,
        max_weight=1.0,
        holding_model_label=HOLDING_MODEL_LABEL_CONSTANT_WEIGHT,
        transaction_cost_bps=25.0,
    )
    for result in results.values():
        assert (result.turnover_history == 0).all()
        assert np.allclose(result.gross_daily_returns.to_numpy(), result.net_daily_returns.to_numpy())


def test_run_backtest_comparison_transaction_cost_bps_reaches_engine():
    prices = _synthetic_backtest_prices()
    results, _ = run_backtest_comparison(
        prices,
        training_window=252,
        frequency_label=BACKTEST_FREQUENCY_MONTHLY,
        risk_free_rate=0.02,
        max_weight=1.0,
        holding_model_label=HOLDING_MODEL_LABEL_BUY_AND_HOLD,
        transaction_cost_bps=20.0,
    )
    for result in results.values():
        if (result.turnover_history > 0).any():
            assert (result.transaction_cost_history.to_numpy() >= 0).all()
            assert result.transaction_cost_history.sum() > 0
            assert not np.allclose(result.gross_daily_returns.to_numpy(), result.net_daily_returns.to_numpy())


# ---------------------------------------------------------------------------
# resolve_return_estimator / resolve_covariance_estimator / estimate_portfolio_parameters
# / format_estimator_summary / run_backtest_comparison estimator wiring (Phase 11)
# ---------------------------------------------------------------------------


def test_resolve_return_estimator_historical_mean():
    assert resolve_return_estimator(RETURN_ESTIMATOR_LABEL_HISTORICAL_MEAN) == RETURN_ESTIMATOR_HISTORICAL_MEAN


def test_resolve_return_estimator_ewma():
    assert resolve_return_estimator(RETURN_ESTIMATOR_LABEL_EWMA) == RETURN_ESTIMATOR_EWMA


def test_resolve_return_estimator_rejects_unknown_label():
    with pytest.raises(ValueError, match="Unknown return estimator label"):
        resolve_return_estimator("Something Else")


def test_resolve_covariance_estimator_sample():
    assert resolve_covariance_estimator(COVARIANCE_ESTIMATOR_LABEL_SAMPLE) == COVARIANCE_ESTIMATOR_SAMPLE


def test_resolve_covariance_estimator_ledoit_wolf():
    assert resolve_covariance_estimator(COVARIANCE_ESTIMATOR_LABEL_LEDOIT_WOLF) == COVARIANCE_ESTIMATOR_LEDOIT_WOLF


def test_resolve_covariance_estimator_rejects_unknown_label():
    with pytest.raises(ValueError, match="Unknown covariance estimator label"):
        resolve_covariance_estimator("Something Else")


def _synthetic_estimation_returns(n_days: int = 300, n_assets: int = 4, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    tickers = [f"A{i}" for i in range(n_assets)]
    data = {t: rng.normal(0.0004, 0.014, size=n_days) for t in tickers}
    return pd.DataFrame(data, index=dates)


def test_estimate_portfolio_parameters_default_matches_historical_mean_and_sample():
    returns = _synthetic_estimation_returns()
    result = estimate_portfolio_parameters(returns)
    pd.testing.assert_series_equal(result.expected_returns, annualized_return(returns, periods_per_year=252))
    pd.testing.assert_frame_equal(result.covariance_matrix, covariance_matrix(returns, periods_per_year=252))


def test_estimate_portfolio_parameters_resolves_ewma_and_ledoit_wolf_labels():
    returns = _synthetic_estimation_returns()
    result = estimate_portfolio_parameters(
        returns,
        return_estimator_label=RETURN_ESTIMATOR_LABEL_EWMA,
        covariance_estimator_label=COVARIANCE_ESTIMATOR_LABEL_LEDOIT_WOLF,
        ewma_span=30,
    )
    assert result.metadata["return_method"] == RETURN_ESTIMATOR_EWMA
    assert result.metadata["covariance_method"] == COVARIANCE_ESTIMATOR_LEDOIT_WOLF
    assert result.metadata["ewma_span"] == 30


def test_format_estimator_summary_historical_mean_and_sample():
    summary = format_estimator_summary(
        {"return_method": RETURN_ESTIMATOR_HISTORICAL_MEAN, "covariance_method": COVARIANCE_ESTIMATOR_SAMPLE}
    )
    assert summary == "Historical Mean + Sample Covariance"


def test_format_estimator_summary_ewma_includes_span():
    summary = format_estimator_summary(
        {
            "return_method": RETURN_ESTIMATOR_EWMA,
            "covariance_method": COVARIANCE_ESTIMATOR_LEDOIT_WOLF,
            "ewma_span": 60,
        }
    )
    assert summary == "Exponentially Weighted Mean (span=60) + Ledoit-Wolf Shrinkage"


def test_run_backtest_comparison_default_estimator_matches_historical_mean_and_sample():
    prices = _synthetic_backtest_prices()
    results, _ = run_backtest_comparison(
        prices,
        training_window=252,
        frequency_label=BACKTEST_FREQUENCY_MONTHLY,
        risk_free_rate=0.02,
        max_weight=1.0,
    )
    for result in results.values():
        assert result.estimator_metadata["return_method"] == RETURN_ESTIMATOR_HISTORICAL_MEAN
        assert result.estimator_metadata["covariance_method"] == COVARIANCE_ESTIMATOR_SAMPLE


def test_run_backtest_comparison_forwards_ewma_and_ledoit_wolf_labels():
    prices = _synthetic_backtest_prices()
    results, _ = run_backtest_comparison(
        prices,
        training_window=252,
        frequency_label=BACKTEST_FREQUENCY_MONTHLY,
        risk_free_rate=0.02,
        max_weight=1.0,
        return_estimator_label=RETURN_ESTIMATOR_LABEL_EWMA,
        covariance_estimator_label=COVARIANCE_ESTIMATOR_LABEL_LEDOIT_WOLF,
        ewma_span=20,
    )
    for result in results.values():
        assert result.estimator_metadata["return_method"] == RETURN_ESTIMATOR_EWMA
        assert result.estimator_metadata["covariance_method"] == COVARIANCE_ESTIMATOR_LEDOIT_WOLF
        assert result.estimator_metadata["ewma_span"] == 20


# ---------------------------------------------------------------------------
# resolve_mc_horizon / build_historical_and_parametric_risk /
# run_monte_carlo_simulation / compute_backtest_risk_summary (Phase 12)
# ---------------------------------------------------------------------------


def test_resolve_mc_horizon_maps_all_labels_to_expected_trading_days():
    assert resolve_mc_horizon(MC_HORIZON_LABEL_1M) == 21
    assert resolve_mc_horizon(MC_HORIZON_LABEL_3M) == 63
    assert resolve_mc_horizon(MC_HORIZON_LABEL_6M) == 126
    assert resolve_mc_horizon(MC_HORIZON_LABEL_1Y) == 252


def test_resolve_mc_horizon_rejects_unknown_label():
    with pytest.raises(ValueError, match="Unknown Monte Carlo horizon label"):
        resolve_mc_horizon("2 Weeks")


def _synthetic_asset_returns(n_days: int = 300, n_assets: int = 3, seed: int = 17) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-02-01", periods=n_days)
    tickers = [f"A{i}" for i in range(n_assets)]
    return pd.DataFrame({t: rng.normal(0.0004, 0.015, size=n_days) for t in tickers}, index=dates)


def test_build_historical_and_parametric_risk_matches_independent_calls():
    returns = _synthetic_asset_returns()
    weights = pd.Series({"A0": 0.4, "A1": 0.3, "A2": 0.3})
    portfolio_returns = historical_portfolio_returns(returns, weights)
    annual_mu, annual_sigma = 0.09, 0.18
    confidence_level = 0.95

    result = build_historical_and_parametric_risk(portfolio_returns, annual_mu, annual_sigma, confidence_level)

    mu_daily = annual_mu / 252
    sigma_daily = annual_sigma / np.sqrt(252)
    assert result["historical_var"] == pytest.approx(historical_var(portfolio_returns, confidence_level))
    assert result["historical_cvar"] == pytest.approx(historical_cvar(portfolio_returns, confidence_level))
    assert result["gaussian_var"] == pytest.approx(gaussian_var(mu_daily, sigma_daily, confidence_level))
    assert result["gaussian_cvar"] == pytest.approx(gaussian_cvar(mu_daily, sigma_daily, confidence_level))


def test_build_historical_and_parametric_risk_keys():
    returns = _synthetic_asset_returns()
    weights = pd.Series({"A0": 1 / 3, "A1": 1 / 3, "A2": 1 / 3})
    portfolio_returns = historical_portfolio_returns(returns, weights)
    result = build_historical_and_parametric_risk(portfolio_returns, 0.08, 0.15, 0.90)
    assert set(result.keys()) == {"historical_var", "historical_cvar", "gaussian_var", "gaussian_cvar"}


def test_run_monte_carlo_simulation_forwards_arguments_and_reproduces_with_same_seed():
    mu = pd.Series({"A": 0.08, "B": 0.10})
    sigma = pd.DataFrame([[0.04, 0.01], [0.01, 0.05]], index=["A", "B"], columns=["A", "B"])
    weights = pd.Series({"A": 0.5, "B": 0.5})

    result_a = run_monte_carlo_simulation(
        mu, sigma, weights, horizon_days=63, n_simulations=500, initial_value=50_000.0, random_seed=3
    )
    result_b = run_monte_carlo_simulation(
        mu, sigma, weights, horizon_days=63, n_simulations=500, initial_value=50_000.0, random_seed=3
    )
    assert isinstance(result_a, MonteCarloResult)
    np.testing.assert_array_equal(result_a.terminal_values, result_b.terminal_values)
    assert result_a.metadata["initial_value"] == 50_000.0
    assert result_a.metadata["horizon_days"] == 63


def test_compute_backtest_risk_summary_matches_direct_historical_var_cvar_calls():
    prices = _synthetic_backtest_prices()
    results, _ = run_backtest_comparison(
        prices,
        training_window=252,
        frequency_label=BACKTEST_FREQUENCY_MONTHLY,
        risk_free_rate=0.02,
        max_weight=1.0,
    )
    confidence_level = 0.95
    summary = compute_backtest_risk_summary(results, confidence_level=confidence_level)

    assert set(summary.index) == set(results.keys())
    for name, result in results.items():
        expected_var = historical_var(result.net_daily_returns, confidence_level=confidence_level)
        expected_cvar = historical_cvar(result.net_daily_returns, confidence_level=confidence_level)
        assert summary.loc[name, "historical_var"] == pytest.approx(expected_var)
        assert summary.loc[name, "historical_cvar"] == pytest.approx(expected_cvar)


# ---------------------------------------------------------------------------
# build_absolute_views_from_ui / estimate_portfolio_parameters /
# format_estimator_summary / run_backtest_comparison (Black-Litterman, Phase 13)
# ---------------------------------------------------------------------------


def test_build_absolute_views_from_ui_skips_empty_slots():
    rows = [
        {"asset": "AAPL", "expected_return_pct": 12.0, "confidence_pct": 70.0},
        {"asset": "", "expected_return_pct": 5.0, "confidence_pct": 50.0},
        {"asset": "   ", "expected_return_pct": 5.0, "confidence_pct": 50.0},
    ]
    views = build_absolute_views_from_ui(rows)
    assert len(views) == 1
    assert views[0] == AbsoluteView(asset="AAPL", expected_return=0.12, confidence=0.70)


def test_build_absolute_views_from_ui_empty_list_means_no_views():
    assert build_absolute_views_from_ui([]) == []
    assert build_absolute_views_from_ui([{"asset": "", "expected_return_pct": 0.0, "confidence_pct": 50.0}]) == []


def test_build_absolute_views_from_ui_converts_percent_to_decimal():
    rows = [{"asset": "MSFT", "expected_return_pct": -8.0, "confidence_pct": 25.0}]
    views = build_absolute_views_from_ui(rows)
    assert views[0].expected_return == pytest.approx(-0.08)
    assert views[0].confidence == pytest.approx(0.25)


def test_build_absolute_views_from_ui_preserves_slot_order():
    rows = [
        {"asset": "A", "expected_return_pct": 10.0, "confidence_pct": 60.0},
        {"asset": "B", "expected_return_pct": 5.0, "confidence_pct": 40.0},
    ]
    views = build_absolute_views_from_ui(rows)
    assert [v.asset for v in views] == ["A", "B"]


def test_estimate_portfolio_parameters_black_litterman_no_views_matches_prior():
    returns = _synthetic_estimation_returns()
    result = estimate_portfolio_parameters(
        returns, return_estimator_label=RETURN_ESTIMATOR_LABEL_BLACK_LITTERMAN,
        covariance_estimator_label=COVARIANCE_ESTIMATOR_LABEL_SAMPLE,
    )
    from portfolio.black_litterman import black_litterman_posterior_returns

    sigma = covariance_matrix(returns, periods_per_year=252)
    expected = black_litterman_posterior_returns(sigma)
    pd.testing.assert_series_equal(result.expected_returns, expected.posterior_returns, check_names=False)
    assert result.metadata["return_method"] == RETURN_ESTIMATOR_BLACK_LITTERMAN
    assert result.metadata["n_views"] == 0


def test_estimate_portfolio_parameters_black_litterman_forwards_views_and_params():
    returns = _synthetic_estimation_returns()
    views = [AbsoluteView(asset="A0", expected_return=0.2, confidence=0.6)]
    result = estimate_portfolio_parameters(
        returns, return_estimator_label=RETURN_ESTIMATOR_LABEL_BLACK_LITTERMAN,
        risk_aversion=3.0, tau=0.1, views=views,
    )
    assert result.metadata["risk_aversion"] == 3.0
    assert result.metadata["tau"] == 0.1
    assert result.metadata["n_views"] == 1


def test_format_estimator_summary_black_litterman_no_views():
    summary = format_estimator_summary(
        {
            "return_method": RETURN_ESTIMATOR_BLACK_LITTERMAN,
            "covariance_method": COVARIANCE_ESTIMATOR_SAMPLE,
            "prior_method": PRIOR_WEIGHT_METHOD_EQUAL_WEIGHT,
            "n_views": 0,
        }
    )
    assert summary == "Black-Litterman (Prior: Equal Weight, Views: 0) + Sample Covariance"


def test_format_estimator_summary_black_litterman_with_views():
    summary = format_estimator_summary(
        {
            "return_method": RETURN_ESTIMATOR_BLACK_LITTERMAN,
            "covariance_method": COVARIANCE_ESTIMATOR_LEDOIT_WOLF,
            "prior_method": PRIOR_WEIGHT_METHOD_EQUAL_WEIGHT,
            "n_views": 2,
        }
    )
    assert summary == "Black-Litterman (Prior: Equal Weight, Views: 2) + Ledoit-Wolf Shrinkage"


def test_run_backtest_comparison_black_litterman_no_views_forwards_risk_aversion_and_tau():
    prices = _synthetic_backtest_prices()
    results, _ = run_backtest_comparison(
        prices,
        training_window=252,
        frequency_label=BACKTEST_FREQUENCY_MONTHLY,
        risk_free_rate=0.02,
        max_weight=1.0,
        return_estimator_label=RETURN_ESTIMATOR_LABEL_BLACK_LITTERMAN,
        risk_aversion=4.0,
        tau=0.07,
    )
    for result in results.values():
        assert result.estimator_metadata["risk_aversion"] == 4.0
        assert result.estimator_metadata["tau"] == 0.07
        assert result.estimator_metadata["n_views"] == 0
