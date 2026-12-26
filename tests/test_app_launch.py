"""End-to-end smoke tests for the Streamlit app itself. No network access."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"


def test_app_script_finds_project_packages_from_any_directory(tmp_path):
    # `streamlit run app/streamlit_app.py` puts app/ (not the project root) on
    # sys.path. pytest adds the root itself, so only a clean process shows
    # whether the script can import its sibling packages on its own.
    code = f"import runpy; runpy.run_path({str(APP_PATH)!r}, run_name='app_under_test')"
    completed = subprocess.run(
        [sys.executable, "-I", "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=120
    )
    assert completed.returncode == 0, completed.stderr


def test_optimize_and_backtest_render_without_result_widgets():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-01", periods=900, name="Date")
    tickers = ["AAPL", "MSFT", "GOOGL", "NVDA"]
    prices = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0.0005, 0.01, (len(dates), len(tickers))), axis=0),
        index=dates,
        columns=tickers,
    )
    with patch("yfinance.download", return_value=pd.concat({"Close": prices}, axis=1)):
        app = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
        next(c for c in app.checkbox if c.label == "Run historical backtest").check().run()
        next(b for b in app.button if b.label == "Optimize Portfolio").click().run()

    assert not app.exception
    assert not app.error
    assert not app.warning
    assert "Historical Backtest" in [h.value for h in app.header]
    # Any input widget in the results area would trigger a rerun that clears
    # the results, so every one must live in the sidebar.
    assert len(app.main.selectbox) == 0
    assert [t.label for t in app.tabs] == ["Equal Weight", "Minimum Variance", "Maximum Sharpe", "Risk Parity"] * 2
