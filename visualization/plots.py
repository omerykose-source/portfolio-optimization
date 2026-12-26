"""Charting utilities built on plotly.

Kept separate from ``portfolio`` and ``backtesting`` so those packages
have no plotting dependency and remain easy to test and reuse (e.g. from
a script or notebook without pulling in a plotting backend).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd
import plotly.graph_objects as go


def plot_efficient_frontier(
    frontier: pd.DataFrame,
    min_variance_point: tuple[float, float],
    max_sharpe_point: tuple[float, float],
    selected_point: tuple[float, float] | None = None,
    selected_label: str = "Selected Portfolio",
) -> go.Figure:
    """Plot the efficient frontier with Min Variance / Max Sharpe / selected portfolios highlighted.

    x-axis is annual volatility, y-axis is annual expected return, both
    shown as percentages. Purely a display transform over already-computed
    financial data (``frontier`` plus the three highlighted points) — no
    portfolio math happens here.

    Args:
        frontier: Output of
            ``portfolio.efficient_frontier.generate_efficient_frontier``
            (must have "volatility" and "expected_return" columns, as
            decimals).
        min_variance_point: ``(volatility, expected_return)`` of the
            global minimum-variance portfolio, as decimals.
        max_sharpe_point: ``(volatility, expected_return)`` of the
            maximum-Sharpe portfolio, as decimals.
        selected_point: ``(volatility, expected_return)`` of the
            portfolio the user actually ran, or ``None`` to omit it. If
            it coincides (within floating-point tolerance) with
            ``min_variance_point`` or ``max_sharpe_point``, no separate
            marker is added — this avoids a duplicate overlapping label
            when the selected strategy IS Min Variance or Max Sharpe.
        selected_label: Legend label for ``selected_point`` (e.g.
            "Target Return Portfolio").

    Returns:
        A ``plotly.graph_objects.Figure``.
    """
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=frontier["volatility"] * 100,
            y=frontier["expected_return"] * 100,
            mode="lines",
            name="Efficient Frontier",
            line={"color": "#1f77b4", "width": 2},
            hovertemplate="Volatility: %{x:.2f}%<br>Return: %{y:.2f}%<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[min_variance_point[0] * 100],
            y=[min_variance_point[1] * 100],
            mode="markers",
            name="Minimum Variance",
            marker={"size": 13, "symbol": "diamond", "color": "#2ca02c"},
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[max_sharpe_point[0] * 100],
            y=[max_sharpe_point[1] * 100],
            mode="markers",
            name="Maximum Sharpe",
            marker={"size": 13, "symbol": "star", "color": "#d62728"},
        )
    )

    if (
        selected_point is not None
        and not _is_same_point(selected_point, min_variance_point)
        and not _is_same_point(selected_point, max_sharpe_point)
    ):
        fig.add_trace(
            go.Scatter(
                x=[selected_point[0] * 100],
                y=[selected_point[1] * 100],
                mode="markers",
                name=selected_label,
                marker={"size": 15, "symbol": "x", "color": "#9467bd"},
            )
        )

    fig.update_layout(
        xaxis_title="Annual Volatility (%)",
        yaxis_title="Annual Expected Return (%)",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        height=420,
    )
    return fig


def _is_same_point(a: tuple[float, float], b: tuple[float, float], tol: float = 1e-9) -> bool:
    return abs(a[0] - b[0]) < tol and abs(a[1] - b[1]) < tol


def plot_strategy_comparison(summary: pd.DataFrame, selected_strategy: str | None = None) -> go.Figure:
    """Simple risk/return scatter: one labeled point per compared strategy.

    Deliberately separate from (and simpler than) ``plot_efficient_frontier``
    — this is a historical/in-sample comparison, not a frontier, and
    never implies one strategy is "best": ``selected_strategy`` is only
    distinguished visually (a different marker) and labeled "Selected
    strategy", never "recommended" or "best".

    Args:
        summary: The first element returned by
            ``portfolio.comparison.compare_strategies`` — indexed by
            strategy name, with "Volatility" and "Expected Return"
            columns (decimals).
        selected_strategy: Name of the strategy the user chose as their
            primary strategy (one of ``summary.index``), if any.

    Returns:
        A ``plotly.graph_objects.Figure``.
    """
    fig = go.Figure()
    for name, row in summary.iterrows():
        is_selected = name == selected_strategy
        fig.add_trace(
            go.Scatter(
                x=[row["Volatility"] * 100],
                y=[row["Expected Return"] * 100],
                mode="markers+text",
                text=[name],
                textposition="top center",
                name=f"{name} (Selected strategy)" if is_selected else name,
                marker={
                    "size": 16 if is_selected else 12,
                    "symbol": "star" if is_selected else "circle",
                },
            )
        )

    fig.update_layout(
        xaxis_title="Annual Volatility (%)",
        yaxis_title="Annual Expected Return (%)",
        showlegend=True,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        height=380,
    )
    return fig


def plot_backtest_performance(cumulative_returns_by_strategy: dict[str, pd.Series]) -> go.Figure:
    """Plot cumulative out-of-sample backtest performance, one line per strategy.

    This is the Phase 9 ROLLING OUT-OF-SAMPLE backtest chart — deliberately
    separate from the Phase 8 in-sample comparison, and never drawn on
    the same chart as it. Starting wealth is normalized to 1.0 for every
    strategy (each series should already be a cumulative-return series
    starting near 0; this adds 1.0 so the chart reads as portfolio
    growth rather than percentage return).

    Args:
        cumulative_returns_by_strategy: Mapping of strategy name ->
            cumulative-return ``pd.Series`` (e.g.
            ``BacktestResult.cumulative_returns`` for each strategy —
            decimals, where 0.0 means unchanged from the start).

    Returns:
        A ``plotly.graph_objects.Figure``.
    """
    fig = go.Figure()
    for name, series in cumulative_returns_by_strategy.items():
        fig.add_trace(
            go.Scatter(
                x=series.index,
                y=series + 1.0,
                mode="lines",
                name=name,
                hovertemplate="%{x|%Y-%m-%d}<br>Growth: %{y:.3f}<extra>" + name + "</extra>",
            )
        )

    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Portfolio Growth (start = 1.0)",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        height=420,
    )
    return fig


def plot_terminal_value_distribution(
    terminal_values: npt.ArrayLike,
    initial_value: float,
    median_terminal_value: float,
    percentile_5: float,
    percentile_95: float,
) -> go.Figure:
    """Histogram of Monte Carlo simulated terminal portfolio values.

    This is the preferred Monte Carlo visualization (over plotting every
    simulated wealth path) — a decision-useful summary of the terminal
    distribution, with the initial value and the 5th/median/95th
    percentiles marked as vertical reference lines. Purely a display
    transform over already-computed simulation output (see
    ``portfolio.risk.simulate_portfolio_paths``) — no simulation math
    happens here.

    Args:
        terminal_values: Simulated terminal portfolio values
            (``MonteCarloResult.terminal_values``), one per simulation.
        initial_value: The simulation's starting portfolio value.
        median_terminal_value, percentile_5, percentile_95: Summary
            statistics of ``terminal_values`` (already computed by
            ``simulate_portfolio_paths`` — not recomputed here).

    Returns:
        A ``plotly.graph_objects.Figure``.
    """
    values = np.asarray(terminal_values, dtype=float)
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=values,
            name="Simulated terminal value",
            marker={"color": "#1f77b4"},
            opacity=0.85,
        )
    )

    markers = [
        (initial_value, "Initial Value", "#444444"),
        (percentile_5, "5th Percentile", "#d62728"),
        (median_terminal_value, "Median", "#2ca02c"),
        (percentile_95, "95th Percentile", "#9467bd"),
    ]
    for x, label, color in markers:
        fig.add_vline(x=x, line={"color": color, "width": 2, "dash": "dash"})
        fig.add_annotation(
            x=x, y=1.0, yref="paper", text=label, showarrow=False, yshift=10, font={"color": color, "size": 11}
        )

    fig.update_layout(
        xaxis_title="Terminal Portfolio Value",
        yaxis_title="Simulation Count",
        showlegend=False,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        height=380,
    )
    return fig


def plot_sample_wealth_paths(paths: npt.ArrayLike, initial_value: float) -> go.Figure:
    """Plot a small, already-capped sample of simulated wealth paths.

    Deliberately NOT the main Monte Carlo visualization — see
    ``plot_terminal_value_distribution``'s docstring. Intended to be
    placed behind an expander in the UI; ``paths`` should already be a
    small, capped array (e.g. ``MonteCarloResult.paths``, capped at
    ``simulate_portfolio_paths``'s ``max_stored_paths``), never the full
    simulation count.

    Args:
        paths: Array of shape ``(n_paths, horizon_days + 1)`` — wealth
            paths including day 0.
        initial_value: The simulation's starting portfolio value (used
            only for the reference line, not recomputed from ``paths``).

    Returns:
        A ``plotly.graph_objects.Figure``.
    """
    arr = np.asarray(paths, dtype=float)
    fig = go.Figure()
    for i in range(arr.shape[0]):
        fig.add_trace(
            go.Scatter(
                x=list(range(arr.shape[1])),
                y=arr[i],
                mode="lines",
                line={"width": 1},
                opacity=0.4,
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig.add_hline(y=initial_value, line={"color": "#444444", "width": 2, "dash": "dash"})

    fig.update_layout(
        xaxis_title="Trading Day",
        yaxis_title="Portfolio Value",
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        height=380,
    )
    return fig
