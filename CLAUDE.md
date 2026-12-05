# CLAUDE.md: project context for AI assistants

## Project
var-forecasting-ml (package `varlab`): forecast 1-day Value-at-Risk and Expected
Shortfall for 11 equities, comparing classical models (historical, normal, EWMA,
GARCH/GJR-t) with ML quantile models (LightGBM quantile, QRF). Evaluated with
Kupiec and Christoffersen backtests and pinball loss.
Part 1 of 2; part 2 (ml-strategy-backtest) uses these vol forecasts for sizing.

## Team
- Ishaanya (S): walk-forward harness, features, ML models, CI, packaging
- Harrish (P): data download/cleaning, EDA, classical models, VaR backtests
Both: beginners in finance, learning as we go. Explain finance concepts simply.
P is newer to Python: prefer clear, short, well-commented code.

## Fixed design decisions
- Tickers: ^NSEI, RELIANCE.NS, HDFCBANK.NS, INFY.NS, TCS.NS, ICICIBANK.NS,
  EQNR.OL, DNB.OL, NHY.OL, TEL.OL, MOWI.OL (yfinance, auto_adjust=True)
- Data 2010-01-01 to 2025-12-31; training before 2016; out-of-sample 2016-2025
- VaR levels 95%, 97.5%, 99%; ES at 97.5%
- GARCH refit every 21 trading days (rolling 1000-day window);
  ML refit every 63 days (expanding window)
- Log returns for risk models. Returns computed per asset on its own calendar;
  never forward-fill prices across holidays.
- A forecast for day t+1 may only use data up to the close of day t.

## Conventions
- Code in src/varlab/, tests in tests/, raw data in data/ (gitignored)
- Every function that touches dates needs a test
- Work on branches, merge via pull request, CI (ruff + pytest) must pass

## Status (update in every PR)
- [x] Day 1 (S): repo skeleton, returns.py + tests, CI
- [x] Day 1 (S, covering for P): data.py download + cache + load_prices, tests. All 11 tickers OK.
- [ ] P (6 Dec): review data/download PR; ticker check report. Investigate why ^NSEI
      has 20 fewer rows than the Indian stocks.
- [ ] Day 2: volatility lesson; S: panel format; P: EDA notebook