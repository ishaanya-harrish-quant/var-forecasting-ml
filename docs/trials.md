# Model trials log

Every model variant we evaluate, in order, with its out-of-sample result on ^NSEI
(2016-2025, 2,464 days). Expected hit rates: 5.0% / 2.5% / 1.0%.

| # | Date | Model | 95% hits | 97.5% hits | 99% hits | Notes |
|---|---|---|---|---|---|---|
| 1 | 8 Dec | EWMA vol × normal quantile | 5.60% | 3.25% | 1.87% | Baseline. Good scale; too many 99% hits (fat tails) |
| 2 | 8 Dec | LightGBM quantile, raw returns | 7.18% | 4.95% | 2.64% | Worse than baseline. Trees can't extrapolate to 2020-level vol |
| 3 | 8 Dec | LightGBM on EWMA-standardised returns (hybrid) | 7.47% | 4.75% | 2.52% | No better than raw, so scale was not the issue. Suspect LightGBM's forecasts are too noisy, and noise in a VaR threshold adds hits |
| 4 | 8 Dec | Filtered historical simulation (EWMA vol × empirical quantile of past standardised returns) | 5.07% | 2.39% | 1.30% | Passes Kupiec at 99% (LR ≈ 2.0). Same scale as #3 but a fixed tail shape, which confirms #3's problem was forecast noise from LightGBM |
| 5 | 8 Dec | Hybrid LightGBM, heavily regularised (num_leaves 4, min_child_samples 300, 100 trees, lr 0.03, reg_lambda 10) | 4.99% | 2.60% | 1.34% | Rule set in advance: must beat FHS at 99% without being worse elsewhere. Result: a tie (33 vs 32 hits). Confirms trial 3's problem was forecast noise. On ^NSEI, ML adds nothing beyond FHS on hit rate; pinball loss and all 11 tickers still to check |
| 6 | 8 Dec | Pinball loss comparison, FHS vs calm LightGBM (trial 5) | | | | Pinball (bps), FHS vs LGBM: 95% 11.226 vs 10.964; 97.5% 6.908 vs 6.840; 99% 3.524 vs 3.704. LightGBM slightly better at 95/97.5%, FHS better at 99% (too little tail data for ML). Small differences, one index: must check on all 11 tickers |
| 7 | 8 Dec | Historical simulation, 250-day window | 5.03% | 2.72% | 1.42% | Pinball 12.080 / 7.933 / 4.421 |
| 8 | 8 Dec | Historical simulation, 500-day window | 4.83% | 2.68% | 1.14% | Best 99% hit rate but WORST 99% pinball (4.678): slow to react, so too cautious in calm years and clustered hits in crises. Hit rate alone misleads |
| 9 | 8 Dec | Normal, 250-day window | 4.71% | 2.64% | 1.75% | Pinball 11.998 / 7.714 / 4.441 |
| 10 | 8 Dec | EWMA-normal as a class | 5.60% | 3.25% | 1.87% | Reproduces trial 1 exactly. Pinball 11.229 / 6.934 / 3.747. Vol-tracking models (EWMA, FHS, LightGBM) beat fixed-window models by 15-25% on pinball |
| 11 | 8 Dec | QRF on EWMA-standardised returns (200 trees, min_samples_leaf 50) | 4.99% | 2.39% | 1.62% | Rule set in advance: must beat calm LightGBM at 95/97.5% AND FHS at 99%. Fails: pinball 11.226 / 6.955 / 3.784. A 1% quantile from ~50-day leaves is noisy, which adds hits. Untested idea: larger leaves (300) |
| 12 | 9 Dec | All 7 models on all 11 tickers (python -m varlab.compare) | | | | Avg hit rates, FHS 4.96/2.48/1.07%. Pinball vs FHS (avg of per-ticker ratios): calm LGBM 0.996/1.000/1.009; QRF 1.013/1.026/1.056; EWMA-normal 0.999/1.001/1.027; historical-250 1.038/1.075/1.110; historical-500 1.046/1.080/1.153; normal-250 1.037/1.059/1.123. FHS best or tied everywhere; LightGBM's NIFTY edge at 95% mostly disappears across tickers |