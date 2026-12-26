# Portfolio Optimization & Backtesting

An interactive Python toolkit for building, comparing, and backtesting investment portfolios, based on Modern Portfolio Theory.

## Project Overview

Choosing how much to invest in each asset is a trade-off between risk and return. This project turns historical prices into portfolio weights, shows the trade-off visually, and then tests each strategy on data it has not seen.

The portfolio math is written directly with NumPy and SciPy instead of a ready-made optimization library, so every formula can be read and checked in the code.

**Key features**

- **Data sources:** Yahoo Finance, generic price CSVs, and fund-history CSVs exported from TEFAS (the Turkish fund platform), including merging of monthly files
- **Optimization strategies:** Maximum Sharpe, Minimum Variance, Risk Parity, and Target Return, with a configurable maximum weight per asset
- **Efficient frontier** and side-by-side strategy comparison against an equal-weight benchmark
- **Estimators:** historical mean, exponentially weighted mean, and Black-Litterman returns; sample and Ledoit-Wolf covariance
- **Rolling out-of-sample backtest** with monthly or quarterly rebalancing, weight drift, turnover, and transaction costs
- **Risk analytics:** historical and parametric VaR/CVaR, plus Monte Carlo simulation

The models and assumptions are explained in [docs/methodology.md](docs/methodology.md).

## Tech Stack / Libraries Used

| Area | Libraries |
| --- | --- |
| Language | Python 3.11+ |
| Data and numerics | pandas, NumPy |
| Optimization and statistics | SciPy, scikit-learn (Ledoit-Wolf shrinkage) |
| Market data | yfinance |
| User interface and charts | Streamlit, Plotly |
| Testing | pytest |

## Project Structure

```
portfolio-optimization/
├── app/                  # Streamlit user interface
│   └── streamlit_app.py
├── data/                 # Price loading (Yahoo, CSV, TEFAS) and cleaning
├── portfolio/            # Metrics, estimators, optimizer, frontier, risk
├── backtesting/          # Rolling backtest engine and rebalance schedule
├── visualization/        # Plotly charts
├── tests/                # pytest suite
├── docs/                 # Methodology notes
├── notebooks/            # Placeholder for exploratory analysis
└── requirements.txt
```

## Setup & Installation

1. Clone the repository and enter its folder:

   ```bash
   git clone https://github.com/omerykose-source/portfolio-optimization
   cd portfolio-optimization
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv

   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1

   # macOS / Linux
   source .venv/bin/activate
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

No API keys or environment variables are required, so there is no `.env` file to set up.

## Usage

Start the app:

```bash
streamlit run app/streamlit_app.py
```

Then, in the browser:

1. Choose a data source in the sidebar and enter tickers or upload a CSV.
2. Pick a strategy, a risk-free rate, and a maximum weight per asset.
3. Optionally enable the historical backtest or the Monte Carlo simulation.
4. Click **Optimize Portfolio**.

A price CSV needs a `Date` column and one column per asset:

```csv
Date,AAPL,MSFT,GOOGL
2024-01-02,185.64,370.87,138.17
2024-01-03,184.25,370.60,138.92
```

The packages also work without the interface. Run this from the project root:

```python
from data.loader import load_prices_from_yfinance
from data.preprocessing import align_to_common_dates
from portfolio.estimators import estimate_parameters
from portfolio.metrics import simple_returns
from portfolio.optimizer import PortfolioOptimizer

prices = load_prices_from_yfinance(["AAPL", "MSFT", "GOOGL"], "2020-01-01", "2024-01-01")
returns = simple_returns(align_to_common_dates(prices))
params = estimate_parameters(returns)

optimizer = PortfolioOptimizer(params.expected_returns, params.covariance_matrix, max_weight=0.5)
result = optimizer.max_sharpe(risk_free_rate=0.03)
print(result.weights)
```

Run the tests, which need no network access:

```bash
pytest
```

## Limitations

- Market data comes from Yahoo Finance through the unofficial `yfinance` package, so downloads can occasionally fail or be rate-limited. CSV upload works as an alternative.
- TEFAS support is file import only. The CSVs must be exported from the TEFAS website by hand.
- Portfolios are long-only and fully invested. The backtest uses a fixed set of assets and a simple proportional trading cost, without taxes or slippage.
- Results describe historical data under stated assumptions. This is an educational project, not investment advice.
