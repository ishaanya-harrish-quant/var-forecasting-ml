# Forecasting Value-at-Risk: when does machine learning help?

![CI](https://github.com/ishaanya-harrish-quant/var-forecasting-ml/actions/workflows/ci.yml/badge.svg)

We forecast next-day **Value-at-Risk (VaR)** for 11 Indian and Norwegian equities (2016–2025)
with seven models, from classical historical simulation to LightGBM and quantile regression
forests, all tested in a strict walk-forward setup with no look-ahead.

**Headline result:** a simple model, **filtered historical simulation** (EWMA volatility ×
the empirical shape of past returns), matched or beat every alternative. Its average hit rates
were **4.96% / 2.48% / 1.07%** against targets of 5% / 2.5% / 1%. Regularised LightGBM matched it
but did not beat it (within ±1% on pinball loss); ML added at most 0.4% at moderate VaR levels
and nothing at 99%. The factor that mattered most was **reacting quickly to changing volatility**:
fixed-window models were 4–15% worse, and the gap grew further into the tail.

![Key result](results/figures/key_result_relative_pinball.png)
*Each grey dot is one stock; black dots are averages. Left of the dashed line = better than FHS.*

---

## The question

VaR answers: *"How much could we lose tomorrow, on a bad day?"* A 99% one-day VaR of 3% means
losses should exceed 3% on only about 1 day in 100. Banks use VaR (and, since the Basel FRTB
rules, **97.5% Expected Shortfall**) to set capital, so forecasting it well matters.

Daily stock returns are hard to forecast in **direction** but their **size** is predictable,
because volatility clusters. We ask: **given a good volatility model, does machine learning add
anything in the tail?** We test this at three levels (95%, 97.5%, 99%), because the answer could
differ between the moderate tail (more data) and the extreme tail (very little data).

## Data

| | |
|---|---|
| Source | Yahoo Finance via `yfinance`, adjusted daily closes (splits and dividends removed) |
| Universe | NIFTY 50 index (`^NSEI`); RELIANCE, HDFCBANK, INFY, TCS, ICICIBANK (NSE); EQNR, DNB, NHY, TEL, MOWI (Oslo Børs) |
| Period | 2010–2025; models only ever see data before each forecast day; evaluated on 2016–2025 (~2,460 days per stock) |
| Returns | Daily log returns, each stock on its own trading calendar (no forward-filling across holidays) |

**Data cleaning** (`notebooks/00_ticker_check.ipynb`): we removed zero-volume rows for stocks,
where Yahoo repeats the previous price on days the market was closed (e.g. 2014 Mumbai election
holidays, Easter week in Oslo), and one verified bad price (MOWI, 21 Jun 2012: a fake −21% then
+25%). We deliberately do **not** auto-filter large returns, since real crashes are exactly what
VaR is about.

**Known limitations of the data:**
- **Survivorship bias:** we use today's large companies, which by definition survived and grew.
  This matters less for VaR than for return prediction, but it's real.
- `^NSEI` is missing 18 trading days in Yahoo's data; Oslo stocks have many exact-0% days
  (prices move in fixed ticks). Both are left as they are and are too small to affect results.

## What the data looks like

From `notebooks/01_stylized_facts.ipynb`:

- **Fat tails:** kurtosis is 16.7 (NIFTY), 9.1 (Reliance), 8.8 (Equinor) vs 3 for a normal
  distribution. NIFTY's worst day (−13.9%, 23 Mar 2020) is about 4× a bell curve's most extreme value.
- **Direction has no memory; size does:** the autocorrelation of returns is near zero, but that of
  |returns| stays at 0.10–0.25 for 20+ days. That is why risk can be forecast.
- **Diversification shrinks ordinary days more than crashes:** NIFTY has the lowest volatility
  (1.04% vs ~1.7% for single stocks) but the highest kurtosis, since in a crash everything falls together.

![QQ plots](results/figures/qq_plots.png)
![Volatility clustering](results/figures/volatility_clustering_acf.png)

## Models

Every model forecasts tomorrow's return quantile at 5%, 2.5% and 1%. Most are
*a volatility model × a tail shape*:

| Model | Volatility | Tail shape |
|---|---|---|
| Historical simulation (250 / 500 days) | implicit, fixed window | empirical, recent window |
| Normal (250 days) | rolling standard deviation | bell curve |
| EWMA-normal | EWMA (λ = 0.94, RiskMetrics) | bell curve |
| **Filtered historical simulation (FHS)** | EWMA | empirical quantile of all past standardised returns |
| LightGBM quantile (regularised) | EWMA | learned from features (lagged returns, realised/EWMA vol, drawdown) |
| Quantile regression forest | EWMA | learned from the same features |
| GARCH-t / GJR-t | GARCH(1,1), fitted per stock | Student-t, fitted | <!-- TODO: results -->

## Method

**Walk-forward forecasting:** for each day in 2016–2025, every model sees only returns up to the
previous day's close, forecasts that day, and is scored against what actually happened. Parameters
are refitted on a schedule (ML every 63 days, GARCH every 21 days on the last 1,000 days).

**No look-ahead, enforced by tests:**
- A "spy" model records the last date it's shown: it's always the previous trading day.
- Features computed on all the data equal features computed on data cut off early (truncation test).
- ML training pairs never include a label from the forecast day.

**Metrics:**
- **Hit rate:** how often the loss exceeded VaR (should be 5% / 2.5% / 1%).
- **Pinball (quantile) loss:** scores every day's forecast, not just the hits; lower is better.
  We report it relative to FHS, averaged over per-stock ratios, so volatile stocks don't dominate.
- **Diebold–Mariano test:** is a model's average pinball loss significantly different from
  FHS's on a given stock? Uses Newey–West standard errors because bad days cluster.
- **Kupiec and Christoffersen tests:** <!-- TODO: right number of hits / no clustering of hits -->

## Results

Average hit rate across the 11 stocks (%):

| Model | 95% (target 5.0) | 97.5% (target 2.5) | 99% (target 1.0) |
|---|---|---|---|
| **FHS** | **4.96** | **2.48** | **1.07** |
| LightGBM (regularised) | 4.95 | 2.73 | 1.34 |
| Quantile regression forest | 5.00 | 2.71 | 1.33 |
| EWMA-normal | 4.96 | 3.09 | 1.79 |
| Historical 250 | 5.23 | 2.76 | 1.39 |
| Historical 500 | 5.08 | 2.65 | 1.23 |
| Normal 250 | 4.30 | 2.72 | 1.67 |

Pinball loss relative to FHS (below 1 = better):

| Model | 95% | 97.5% | 99% |
|---|---|---|---|
| FHS | 1.000 | 1.000 | 1.000 |
| LightGBM (regularised) | **0.996** | 1.000 | 1.009 |
| EWMA-normal | 0.999 | 1.001 | 1.027 |
| Quantile regression forest | 1.013 | 1.026 | 1.056 |
| Normal 250 | 1.037 | 1.059 | 1.123 |
| Historical 250 | 1.038 | 1.075 | 1.110 |
| Historical 500 | 1.046 | 1.080 | 1.153 |

**Statistical significance (Diebold–Mariano, 5% level):** across 198 tests (6 models ×
11 stocks × 3 VaR levels), **no model was significantly better than FHS on any stock at
any level**, while 37 results were significantly worse. With 198 tests, about 10 significant
results would be expected by chance, split roughly evenly; 0 better versus 37 worse is not
chance. LightGBM's wins over FHS are all within noise.

<!-- TODO: GARCH-t, GJR-t rows; Kupiec/Christoffersen pass rates -->

**What we found:**
1. **Reacting fast to volatility matters most.** Fixed-window models are 4–15% worse, and the
   gap grows from the 95% to the 99% level.
2. **The tail shape matters only in the extreme tail.** EWMA-normal ties FHS at 95% and 97.5%
   but is 2.7% worse at 99%, with 1.79% hits instead of 1%: the bell curve's tails are too thin.
3. **ML matches but doesn't beat a strong classical baseline.** Regularised LightGBM beats FHS
   on 8 of 11 stocks at 95%, 6 at 97.5% and 4 at 99%, always by small margins. Even 8 of 11
   would happen about 11% of the time if the two were equally good, so it is suggestive, not
   proof. Its 2.3% edge at 95% on NIFTY shrank to 0.4% across all stocks. At 99% there are
   only ~30 tail days in each training set, too few for ML, and pooling all history (FHS) wins.
   The quantile regression forest beat FHS on just 1 stock at each level.
4. **Hit rate alone misleads.** Historical-500 has a respectable 99% hit rate (1.23%) but the
   worst 99% pinball: it's too cautious in calm years and too slow when crises start.

## How we tried not to fool ourselves

- Every model variant we evaluated is logged in [`docs/trials.md`](docs/trials.md), including
  the failures, with the success rule written down **before** each run.
- We first developed on one index (NIFTY), then checked everything on all 11 stocks. Several
  NIFTY-only effects shrank, which is exactly why we checked.
- Each ML model got one principled tuning attempt, not a search until something looked good.

## What didn't work

- **LightGBM on raw returns:** 2.6% hits at 99%. Trees can't extrapolate to crisis-level volatility.
- **LightGBM on EWMA-standardised returns (default settings):** no better. A controlled comparison
  with FHS showed the problem was **forecast noise**: a wobbly VaR threshold always adds hits.
  Heavy regularisation fixed it, but then LightGBM behaves almost exactly like FHS.
- **Quantile regression forest:** 1–6% worse than FHS. A 1% quantile read from leaves of ~50 days is noisy.

## Limitations and next steps

- Results cover 11 large, liquid stocks; smaller stocks or other asset classes may differ.
- Diebold–Mariano tests are run per stock, and daily losses are noisy, so even 4–15% average
  differences are only significant on some stocks. A pooled test across all stocks would
  have more power.
- Expected Shortfall is forecast but not yet formally backtested.
- Untested ideas: larger leaves for the forest; features from other markets (e.g. index
  volatility for single stocks).

## Reproduce

```bash
pip install -e ".[dev]"
python -m varlab.data       # download and cache prices (~30 s)
python -m varlab.compare    # all models x all stocks (~1 h; cached, resumable)
pytest                      # tests
```

Python 3.11+.

## Repository structure

```
src/varlab/
  data.py          download, cache, clean, load prices
  returns.py       simple and log returns, per-asset calendars
  features.py      ML features (no look-ahead, truncation-tested)
  walkforward.py   one-step-ahead forecasting harness
  scoring.py       hit rate, pinball loss
  compare.py       run every model on every stock; results tables
  models/          classical, FHS, LightGBM, QRF, GARCH
notebooks/         ticker check, stylized facts
results/           tables and figures
docs/trials.md     every model variant tried, with results
tests/             look-ahead, data, model and scoring tests
```

## Contributions

- **Ishaanya Singh:** walk-forward harness, features, ML models (LightGBM, QRF), FHS, classical
  models, scoring, comparison pipeline, EDA, CI.
- **Harrish [surname]:** data checks and cleaning (found the bad rows), GARCH-t / GJR-t,
  Kupiec and Christoffersen backtests. <!-- TODO: confirm when done -->

## References

- J.P. Morgan / Reuters (1996), *RiskMetrics Technical Document* (EWMA, λ = 0.94).
- Bollerslev (1986), *Generalized autoregressive conditional heteroskedasticity* (GARCH).
- Glosten, Jagannathan and Runkle (1993) (GJR-GARCH).
- Barone-Adesi, Giannopoulos and Vosper (1999) (filtered historical simulation).
- Kupiec (1995); Christoffersen (1998) (VaR backtests).
- Meinshausen (2006), *Quantile regression forests*.
- Basel Committee, *Minimum capital requirements for market risk* (FRTB; 97.5% Expected Shortfall).