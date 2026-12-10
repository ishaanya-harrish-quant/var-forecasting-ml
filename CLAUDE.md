# CLAUDE.md: project context for AI assistants

## Rules for editing this file
- Design decisions, task order and ownership change ONLY when the humans paste in
  new text from their planning chat. Do not edit those sections yourself.
- When a task is finished, update the Status section in the same PR: tick the box
  and add a one-line note. Nothing else.
- If code or instructions conflict with this file, stop and ask the humans.

## Project
var-forecasting-ml (package `varlab`): forecast 1-day Value-at-Risk and Expected
Shortfall for 11 equities, comparing classical models (historical, normal, EWMA,
filtered historical simulation, GARCH/GJR-t) with ML quantile models (LightGBM
quantile, raw and EWMA-filtered; possibly QRF). Evaluated with hit rates,
Kupiec and Christoffersen backtests, and pinball loss.
Central question: when does ML add value to tail-risk forecasting?
Part 1 of 2; part 2 (ml-strategy-backtest) uses these vol forecasts for sizing.

## Team
- Ishaanya (S): walk-forward harness, features, ML models, FHS, scoring, CI, packaging
- Harrish (H): data checks and cleaning, EDA, classical VaR models, GARCH, VaR backtests
Both are beginners in finance, learning as we go. H is newer to Python.

## How to help us (instructions for Claude)
- We are learning. Before writing code, briefly explain the approach and the finance idea.
- Keep changes small: one function or one file at a time. No large rewrites.
- After each change, explain what each important line does, especially any
  shift / rolling / fit / date logic, and why it can't see future data.
- Never edit or delete a test just to make it pass. If a test fails, explain why.
- For finance maths (VaR, GARCH, backtests, metrics), show the formula and a
  tiny worked example alongside the code.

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
- Data cleaning: drop zero-volume rows for stocks (not indices); drop verified bad
  rows listed in KNOWN_BAD_ROWS (data.py). Never auto-filter large returns.

## Conventions
- Code in src/varlab/, tests in tests/, raw data in data/ (gitignored)
- Every function that touches dates needs a test
- Work on branches, merge via pull request with 1 approval; CI (ruff + pytest) must pass
- Every model variant evaluated goes in docs/trials.md, with any success rule
  decided BEFORE seeing the result

## Working style
Our free time is unpredictable (exams 18-31 Dec, college from 4 Jan), so we work
from task queues with no hard deadlines and continue into January and beyond.
Project 2 (ML strategy) follows Project 1; its design is not final yet
(possibly a cross-sectional NIFTY 100 version).

## Status
Lessons done: returns and stylized facts; volatility, rolling and EWMA;
VaR, Expected Shortfall, what makes a VaR model good (hit count, no clustering).

Main result (11 tickers, 2016-2025, trial 12): filtered historical simulation (FHS)
is best or tied-best at every VaR level, with avg hit rates 4.96/2.48/1.07%.
Regularised LightGBM matches it (pinball within ±1%) but doesn't beat it; QRF is
1-6% worse. EWMA-normal ties FHS at 95/97.5% but is 2.7% worse at 99% (fat tails).
Fixed-window models are 4-15% worse, more so further into the tail. Still to add:
Kupiec/Christoffersen tests (H) and GARCH-t.

Done:
- [x] S: repo skeleton, returns.py + tests, CI, branch protection
- [x] S: data.py (download, cache, load_prices) + tests; all 11 tickers OK
- [x] H: laptop setup; reviewed data.py PR
- [x] S: walk-forward harness (VaRModel interface, one-step-ahead loop, panel format)
- [x] S: ML features (lagged returns, realised/EWMA vol, drawdown, range) + truncation test
- [x] S: LightGBM quantile VaR, raw and EWMA-filtered (trials 2-3)
- [x] H: ticker check report. ^NSEI's 20 fewer rows = 18 days missing from Yahoo's
      index data + 2 fake zero-volume rows in Indian stocks (2014 Mumbai election
      holidays); MOWI has one bad price on 2012-06-21
- [x] S: FHS as a VaRModel class (reproduces trial 4 exactly)
- [x] S: trial 5, heavily regularised LightGBM (tie with FHS on hit rate)
- [x] S: scoring.py, hit rate + pinball loss summary (trial 6)

S queue:
- [x] Classical models as VaRModel classes: historical 250/500, normal, EWMA-normal
      (taken over from H). Finding: vol-tracking models beat fixed-window models
      by 15-25% on pinball; historical-500 has the best 99% hit rate but the worst
      pinball, so hit rate alone misleads (trials 7-10)
- [x] All-11-ticker comparison script (varlab/compare.py): caches forecasts,
      builds results tables. NOT YET RUN: waiting for H's data-cleaning fix
- [x] Ran python -m varlab.compare: results/tables/all_results.csv (trial 12)
- [x] Diebold-Mariano test (scoring.py, compare.dm_vs_baseline): 0 of 198 tests significantly
      better than FHS, 37 significantly worse; LightGBM's wins are within noise
- [x] Quantile Regression Forest (filtered). Not an improvement: worse than calm
      LightGBM at 95/97.5% and FHS at 99% (trial 11)
- [x] S: EDA notebook (01_stylized_facts.ipynb, figures in results/figures/), swapped
      from H's queue. Confirms fat tails, volatility clustering, the 27 Apr 2020 cliff
- [x] README first draft (TODOs: key figure, GARCH rows, Kupiec/Christoffersen, contributions)

H queue:
- [x] Data-cleaning fix: drop zero-volume stock rows; KNOWN_BAD_ROWS (in progress)
- [x] GARCH lesson, then GARCH/GJR with Student-t. On ^NSEI, GJR-t beats FHS by 3-4%
      on pinball at every level (99% hits 1.22%); plain GARCH-t doesn't (trials 13-14)
- [ ] Kupiec and Christoffersen tests

To understand later (catch-up lessons before CV/interviews):
- (add items here as we skip them)