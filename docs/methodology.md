# Methodology

Detailed notes on the models, conventions, and assumptions behind the
project. For an overview and setup instructions, see the
[README](../README.md).

## Core math

```
Portfolio expected return:  E(Rp) = w.T @ mu
Portfolio variance:         w.T @ Sigma @ w
Portfolio volatility:       sqrt(w.T @ Sigma @ w)
Sharpe ratio:                (E(Rp) - risk_free_rate) / portfolio_volatility
```

Initial constraints: long-only (`0 <= w_i <= max_weight`), fully invested
(`sum(w) == 1`), with a configurable per-asset `max_weight` (default `1.0`,
i.e. plain long-only).

## Parameter estimation

`PortfolioOptimizer` only ever receives an already-built
`(expected_returns, covariance_matrix)` pair — it has no idea how they were
produced. Estimation is a separate layer (`portfolio/estimators.py`):

```
historical returns -> estimation layer -> mu, Sigma -> PortfolioOptimizer
```

### Expected returns

- **Historical Arithmetic Mean** (default) — `mean(periodic_return) *
  periods_per_year`. Equal weight on every observation in the window.
- **Exponentially Weighted Mean** — a pandas EWMA (`span=`, `adjust=True`)
  of periodic returns, then annualized the same way. Recent observations
  are weighted more heavily than older ones, at the cost of being more
  sensitive to short-term noise.
- **Black-Litterman** — combines a market-equilibrium prior with your
  optional investor views (see [Black-Litterman](#black-litterman) below).

### Covariance

- **Sample Covariance** (default) — the existing `ddof=1` sample
  covariance, annualized.
- **Ledoit-Wolf Shrinkage** — `sklearn.covariance.LedoitWolf`, annualized.
  Shrinks the sample covariance toward a structured target. A sample
  covariance matrix estimated from a short history, a relatively large
  number of assets, or highly correlated assets can be noisy and poorly
  conditioned; shrinkage improves estimation **stability**, not
  necessarily investment performance — it is not claimed to always
  produce better returns or a better Sharpe ratio.

### Why this matters

MPT optimization is sensitive to its inputs: changing the estimator can
materially change the optimized weights, even though the optimization math
itself (`PortfolioOptimizer`) never changes. The current optimization, the
efficient frontier, the in-sample strategy comparison, and the rolling
backtest all consume estimates from the SAME `estimate_parameters(...)`
call for a given configuration — never three different ad hoc
calculations. Defaults (Historical Mean + Sample Covariance) are
the plain textbook estimators. In the rolling
backtest, EWMA/Ledoit-Wolf are re-estimated at every rebalance from ONLY
that rebalance's training window — never from future data.

## Black-Litterman

Black-Litterman (`portfolio/black_litterman.py`) is a THIRD expected-return
option alongside Historical Mean and EWMA — not a separate optimizer. It
still produces a plain expected-return vector that flows into the exact
same `PortfolioOptimizer`, Efficient Frontier, Strategy Comparison, Risk
Analytics, and Monte Carlo simulation as any other estimator:

```
covariance estimate + equilibrium prior + optional investor views
    -> Black-Litterman posterior expected returns
    -> existing PortfolioOptimizer -> existing downstream pipeline
```

**Equilibrium prior:** `pi = risk_free_rate + delta * Sigma @ w_market`,
where `delta` is the risk-aversion coefficient. The second term is the
implied *excess* return; adding the risk-free rate gives a total return,
the same basis as the other estimators, absolute views, and the Sharpe
ratio. This project has **no reliable market-cap
data** for arbitrary Yahoo tickers, CSV assets, or TEFAS funds, so the
default — and currently only UI option — is the **Equal-Weight
Equilibrium Prior** (`w_market = [1/n, ..., 1/n]`), explicitly never
labeled a "market-cap prior." The backend also accepts explicit
`market_weights` for a caller that has them.

**Investor views:** optional `AbsoluteView` ("AAPL expected annual return
= 12%") and `RelativeView` ("AAPL expected to outperform MSFT by 3
percentage points annually") objects. No views means the posterior
equals the prior exactly (no linear system is even solved). All views —
and the posterior itself — are **annual** decimal returns, matching the
rest of the project's annualization convention.

**View uncertainty (Omega):** a simple, transparent rule, not a
rigorous probabilistic calibration: `omega_i = tau * p_i @ Sigma @ p_i.T
* (1 - confidence_i) / confidence_i`. Higher confidence (bounded to
`[0.01, 0.99]`) means a smaller `omega_i`, pulling the posterior closer
to that view's level.

**Rolling backtesting:** supported ONLY with **zero investor views** —
`backtesting.engine` has no `views` parameter at all, so there is no way
to inject manually entered views into a historical rebalance date. This
is deliberate: a view entered today represents information known today,
and applying it at a past rebalance would leak present-day information
into history even though the price data itself stays leak-free. The
Streamlit UI shows an explicit message (never a silent drop) if
Black-Litterman is selected with manual views and backtesting is
requested.

**UI scope:** the sidebar exposes Risk Aversion, Tau, the (currently
single) Prior Weight Method, and up to a small fixed number of optional
**absolute** view slots (asset / expected return / confidence — leave
the asset blank to skip a slot). Relative-view support is backend-only
(fully tested) and not exposed in the UI, to keep the
sidebar manageable.

Black-Litterman is not marketed as objectively superior to Historical
Mean or EWMA — it is simply a different, more structured way to express
a view on expected returns, and MPT optimization is sensitive to
whichever estimator is chosen.

## Risk Parity / Equal Risk Contribution

A fourth portfolio strategy (`PortfolioOptimizer.risk_parity()`), built
entirely from the covariance matrix — **it never uses expected returns
at all**. Capital allocation is chosen so each asset contributes an
approximately **equal amount of total portfolio volatility**, not an
equal capital weight:

```
portfolio volatility:        sigma_p = sqrt(w.T @ Sigma @ w)
marginal risk contribution:  MRC_i = (Sigma @ w)_i / sigma_p
risk contribution:           RC_i = w_i * MRC_i          (sum(RC_i) == sigma_p)
normalized risk contribution: RC_i / sigma_p             (sums to 1.0)
```

Equal Risk Contribution (ERC) targets `normalized_RC_i ≈ 1/n` for every
asset, found by minimizing
`sum((normalized_RC_i - risk_budget_i)^2)` subject to the SAME
`sum(w)=1`, `0 <= w_i <= max_weight` bounds every other strategy on
`PortfolioOptimizer` uses (long-only, fully invested, no leverage).

**Architecture note:** Risk Parity lives as a method on the same
`PortfolioOptimizer` class (not a separate class or module) — every
caller already builds a full `(mu, Sigma)` pair before constructing an
optimizer regardless of which strategy is ultimately run, so this costs
nothing extra, and it reuses the exact same bounds/label/validation
machinery `min_variance()` already does (which likewise never reads
`mu`).

**What this means in practice:**
- Not equal weights — weights are generally unequal, shaped entirely by
  the covariance structure (for uncorrelated assets, weights reduce to
  being proportional to inverse volatility).
- No expected-return forecast is required or used — changing the
  expected-return estimator (Historical Mean, EWMA, Black-Litterman,
  with any views) while holding the covariance estimator fixed never
  changes Risk Parity's weights.
- The covariance **estimate** still matters a great deal — Sample vs.
  Ledoit-Wolf covariance can (and generally will) produce different
  Risk Parity weights.
- A binding `max_weight` constraint can make EXACT equal risk
  contribution mathematically impossible; the solver then returns the
  best constrained solution and reports its actual (generally unequal)
  normalized risk contributions — never a false claim of equality.
- Risk Parity does not generally lie on the mean-variance efficient
  frontier and is shown only as a reference point on that chart, never
  as if it defines the frontier.
- Like every other strategy here, Risk Parity is not guaranteed to
  outperform — it is a different, risk-based way to allocate capital,
  not a forecast or a guarantee.

## Data sources

Every source produces the same canonical price `pd.DataFrame` — a
`DatetimeIndex` named `"Date"`, one numeric column per asset/instrument,
sorted chronologically, no implicit forward-filling. Everything below the
data layer (`data.preprocessing`, `portfolio.metrics`, `portfolio.optimizer`,
`portfolio.efficient_frontier`) is completely source-agnostic.

### Yahoo Finance (`data/loader.py`, default)

```python
from data.loader import load_prices_from_yfinance
prices = load_prices_from_yfinance(["AAPL", "MSFT"], "2020-01-01", "2024-01-01")
```

### Generic historical-price CSV (`data/loader.py`)

Accepts a file path or a file-like/buffer object (e.g. a Streamlit upload):

```csv
Date,AAPL,MSFT,GOOGL
2024-01-02,185.64,370.87,138.17
2024-01-03,184.25,370.60,138.92
```

```python
from data.loader import load_prices_from_csv
prices = load_prices_from_csv("prices.csv")
```

### TEFAS-compatible CSV import (`data/tefas.py`)

A **CSV import adapter** for TEFAS-style fund-history exports you already
have — not an official TEFAS API integration. Supports a single-fund file:

```csv
Tarih,Fiyat
2024-01-02,1.2345
2024-01-03,1.2410
```

```python
from data.tefas import load_tefas_csv
prices = load_tefas_csv("fund_abc.csv", fund_code="ABC")
```

or a long-format file with multiple funds:

```csv
Date,FundCode,Price
2024-01-02,ABC,1.2345
2024-01-02,XYZ,2.3456
2024-01-03,ABC,1.2410
2024-01-03,XYZ,2.3601
```

```python
prices = load_tefas_csv("funds.csv", fund_code_column="FundCode")
```

Column names are inferred from a small alias list (`Tarih`/`Date`,
`Fiyat`/`Price`/`NAV`, `Fon Kodu`/`FundCode`/`Kod`) when unambiguous, or can
be given explicitly via `date_column`/`price_column`/`fund_code_column`.
Semicolon delimiters, decimal-comma numbers, and day-first dates are
supported via `separator=";"`, `decimal=","`, `dayfirst=True`. Duplicate
`(date, fund)` observations always raise rather than silently keeping one.

#### Real TEFAS exports (tefas.gov.tr historical CSV)

Historical-price CSVs exported from tefas.gov.tr are supported directly,
with no extra settings. Such files start with metadata rows, use Turkish
column names, and quote decimal-comma prices:

```csv
Dışa Aktarım Tarihi:,13.11.2026 16:03:58
Toplam Kayıt Sayısı:,828

Fon Kodu,Fon Adı,Tarih,Fiyat,Tedavüldeki Pay Sayısı,Kişi Sayısı,Fon Toplam Değer,Borsa Bülten Fiyatı
AAA,Örnek Fon,13.10.2026,"44,770581",...
```

The table header is located automatically: it is the first row that
contains all of `Fon Kodu`, `Fon Adı`, `Tarih` and `Fiyat`, however many
metadata or blank rows come before it. `Fiyat` is parsed as a Turkish
decimal **after** CSV tokenization (`"44,770581"` → `44.770581`), and
`Tarih` is parsed strictly as `DD.MM.YYYY`, so `01.02.2026` is
1 February. The other numeric columns are ignored. Files may be UTF-8
(with or without BOM) or Windows-1254; decoding is always strict.
Metadata stays out of the price frame. `read_tefas_export_metadata()`
exposes it, and a `Toplam Kayıt Sayısı` that differs from the parsed row
count only raises a warning. Pass `fund_code="AAA"` to keep a single fund;
an unknown code raises an error.

TEFAS limits each export to about one month, so a usable 6–12+ month
history needs several files. Load and merge them in one call:

```python
from data.tefas import load_and_merge_tefas_csvs
prices = load_and_merge_tefas_csvs(["may.csv", "june.csv", "july.csv"])
```

- Each file is parsed independently and converted to the canonical format. Then dates and funds are combined.
- Boundary days that appear in two adjacent exports are **deduplicated** if their prices are identical (within a tight tolerance). If they **conflict**, merging is rejected with an error that names the date, the fund, and each file's value.
- A duplicate `(date, fund)` *within one file* is still an error.
- The result does not depend on file order. Dates are sorted ascending and fund columns alphabetically.
- A fund missing from some months is left as `NaN`. The loader never forward-fills; `data.preprocessing` handles missing data.

Workflow:

```
TEFAS historical data → export monthly CSVs → upload all files together
→ application merges them → optimize/analyze
```

In the Streamlit app, the **TEFAS CSV** source accepts multiple files.
After loading, it shows the file count, fund count, date range,
observation count, and any per-fund missing dates. If fewer than 60
return observations remain, it asks you to upload more monthly exports;
the minimum is not lowered.

This is file import only. There is **no** live/official TEFAS API
integration, and no scraping or automatic downloading is performed. You
export the CSVs from TEFAS yourself.

## Historical backtesting (rolling, out-of-sample)

To avoid look-ahead bias, portfolios are never optimized and evaluated on
the same historical period (`backtesting/engine.py`, `backtesting/rebalance.py`):

```
past training window (trailing N return observations)
  -> estimate expected returns and covariance
  -> optimize portfolio (PortfolioOptimizer, unchanged — it has no
     knowledge of dates at all)
  -> apply those FIXED weights to the subsequent, unseen holding period
  -> rebalance at the next scheduled date, re-estimate, repeat
```

Concretely: at rebalance date `d`, **target weights** are computed from
the `training_window` returns ending AT `d`, then applied starting the
FIRST return strictly AFTER `d` — never to `d`'s own return. Supports
`"monthly"`/`"quarterly"`/`"yearly"` rebalancing; `training_window` is an
observation count (not calendar time), with a documented minimum (see
`backtesting.engine.MIN_TRAINING_OBSERVATIONS`). Strategies: Equal
Weight, Minimum Variance, Maximum Sharpe, Risk Parity (Target Return is intentionally
excluded from the rolling backtest — its "same target every rebalance"
semantics would need a separate design decision not made here). The
optimization math itself (`PortfolioOptimizer`) is unaware dates even
exist and is unchanged by any of the execution detail below.

### Holding models: how weights behave *between* rebalances

Once a target weight vector is chosen at date `d`, the engine needs a
model for what happens to it day by day until the next rebalance. Two
are supported via `holding_model=`:

- **`"buy_and_hold"`** (the Streamlit UI's default) — the realistic
  model. Shares are bought at the target weights and then simply held:
  each asset's weight drifts with its own daily return, recursively,
  until the next scheduled rebalance date. Concretely, for a one-day
  return vector `r_t` and pre-drift weights `w`, the portfolio return is
  `R_t = sum_i w_i * r_i,t`, and the post-drift weights become
  `w_i,new = w_i * (1 + r_i,t) / (1 + R_t)` — applied one day at a time,
  never reset to target until the engine actually rebalances. Because of
  this drift, a strategy's **actual (pre-trade) weights** at the next
  rebalance date are generally different from its **target weights**,
  and a `max_weight` constraint (see below) can be transiently exceeded
  by drift even though it is always respected by every freshly computed
  target.
- **`"constant_weight"`** — an idealized model. Weights are treated as
  a fixed daily exposure for the whole holding period (as if the
  portfolio were costlessly reset to target every day); there is no
  drift, so actual weights always equal target weights and turnover is
  always exactly zero, regardless of any transaction-cost setting.

### Turnover and transaction costs

At each rebalance after the first, the engine trades the actual
(drifted) weights back to the newly computed target weights. **Turnover**
is the one-way fraction of the portfolio traded:
`turnover = 0.5 * sum(abs(target_weight - actual_weight))`. A
**transaction cost**, configured as `transaction_cost_bps` (basis points
per 100% one-way turnover), is charged exactly once per rebalance as
`cost = turnover * transaction_cost_bps / 10_000` — never daily, and
never for passive drift alone. The very first-ever allocation is free by
default (`charge_initial_transaction_cost=False`); setting it `True`
treats that first trade as coming from 100% cash.

This cost model is intentionally simple: a single proportional rate
applied to one-way turnover. It is **not** a specific broker's fee
schedule, bid/ask spread, market-impact model, or tax calculation.

### Gross vs. net performance

Every `BacktestResult` keeps **gross** (before any transaction cost) and
**net** (after cost) daily returns, cumulative wealth curves, and the
full metrics set (annualized return, CAGR, volatility, Sharpe, Sortino,
max drawdown) separately — the cost is applied as a multiplicative wealth
deduction on the first day of each new holding period, not subtracted
from an annualized number after the fact. With `transaction_cost_bps=0`,
gross and net are identical by construction (covered by a regression
test); with a positive cost, net wealth can never exceed gross wealth.
Streamlit's results chart and summary table show **net** figures by
default; gross figures and the full per-rebalance turnover/cost history
remain inspectable in the "Rebalancing & Turnover" expander.

**This is distinct from the in-sample Strategy Comparison** (`portfolio/comparison.py`): that comparison
evaluates every strategy on the *same* historical data used to optimize
it (always feasible, never "wrong", but says nothing about unseen data).
This backtest evaluates each portfolio only on data that came *after*
the window used to compute its weights — a genuine out-of-sample
historical simulation, still under real modeling simplifications (fixed
asset universe for the whole run, a simplified proportional
transaction-cost model, no taxes/slippage/market-impact). It is a
historical simulation, not a prediction, accuracy test, or guarantee of
future performance, and results across strategies should not be read as
a ranking.

## Risk Analytics

A dedicated risk layer (`portfolio/risk.py`) kept independent of the
optimizer — it only ever receives an already-computed return series or
`(expected_returns, covariance_matrix)` pair, never re-estimates or
re-optimizes anything. Three conceptually different risk estimates are
offered, kept deliberately separate in both the code and the Streamlit
UI (never merged into one unexplained "VaR" number):

- **Historical VaR / CVaR (Expected Shortfall)** — empirical quantiles
  of a REALIZED return series (the selected portfolio's historical
  fixed-weight returns, or a backtest's realized net daily returns). No
  distributional assumption, but entirely backward-looking.
- **Parametric (Gaussian) VaR / CVaR** — closed-form, assuming periodic
  returns are Normally distributed around a given mu/sigma (the SAME
  mu/sigma the selected optimization used, scaled down to one trading
  day). Exact under that assumption, only as good as the assumption
  itself.
- **Monte Carlo scenario simulation** — simulates many possible future
  outcomes from a multivariate Normal return model built on a given
  `(expected_returns, covariance_matrix)` pair and a FIXED set of
  portfolio weights (weights are a simulation input, never optimized
  inside a scenario), then summarizes the simulated terminal-value
  distribution (median, 5th/95th percentile, simulated probability of
  loss, simulated VaR/CVaR of the terminal RETURN distribution — not a
  maximum-drawdown statistic).

**Sign convention:** VaR and CVaR are always returned as POSITIVE loss
magnitudes (e.g. `0.025` = a 2.5% loss threshold), never negative. If
the estimated loss quantile isn't actually a loss, both are reported as
exactly `0.0`. Historical CVaR's tail-inclusion rule is `{r : r <=
VaR quantile}` (the threshold itself is included), which guarantees
`CVaR >= VaR` for any finite sample by construction.

**Monte Carlo model choice:** simulated daily asset returns are drawn
from a multivariate Normal distribution over SIMPLE returns (not log
returns), matching this project's simple-return convention everywhere
else (`portfolio.metrics`/`portfolio.estimators`). The alternative —
simulating log returns, which naturally keeps wealth positive — was
considered, but converting a full covariance *matrix* into exact
lognormal parameters requires a correlation-structure conversion that
doesn't simply extend from the single-asset case and adds real
ambiguity. Instead, one explicit, documented, and tested guard is used:
a simulated single-day asset return is floored at -99.9999% before
computing the portfolio return, since simple returns at or below -100%
are mathematically impossible (they would imply zero/negative wealth).
For realistic volatility inputs this floor never actually triggers.

Reproducibility: simulations use `np.random.default_rng(random_seed)`
exclusively (never global NumPy random state) — the same seed and
inputs always reproduce identical terminal values.

**Limitations** (read before interpreting any number from this
section):
- VaR is a quantile threshold, not a worst-case-loss guarantee — losses
  beyond VaR are expected `(1 - confidence_level)` of the time by
  definition.
- Gaussian VaR/CVaR assume Normally distributed returns; real returns
  often have fatter tails than the Normal distribution predicts.
- Monte Carlo results depend entirely on the model and inputs selected
  (which estimator produced `mu`/`Sigma`, the assumed Normal return
  distribution) — they are a model output, not an objective forecast.
- The simulated "probability of loss" describes this simulation's
  outcome distribution under its stated assumptions, not a real-world
  probability.
