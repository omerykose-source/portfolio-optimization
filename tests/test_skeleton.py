"""Phase 1 sanity check: every package module should import cleanly."""

import importlib

import pytest

MODULES = [
    "app.streamlit_app",
    "data.loader",
    "data.preprocessing",
    "portfolio.metrics",
    "portfolio.optimizer",
    "portfolio.efficient_frontier",
    "portfolio.constraints",
    "backtesting.engine",
    "backtesting.rebalance",
    "visualization.plots",
]


@pytest.mark.parametrize("module_name", MODULES)
def test_module_imports(module_name: str) -> None:
    importlib.import_module(module_name)
