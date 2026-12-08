# Model trials log

Every model variant we evaluate, in order, with its out-of-sample result on ^NSEI
(2016-2025, 2,464 days). Expected hit rates: 5.0% / 2.5% / 1.0%.

| # | Date | Model | 95% hits | 97.5% hits | 99% hits | Notes |
|---|---|---|---|---|---|---|
| 1 | 8 Dec | EWMA vol × normal quantile | 5.60% | 3.25% | 1.87% | Baseline. Good scale; too many 99% hits (fat tails) |
| 2 | 8 Dec | LightGBM quantile, raw returns | 7.18% | 4.95% | 2.64% | Worse than baseline. Trees can't extrapolate to 2020-level vol |
| 3 | 8 Dec | LightGBM on EWMA-standardised returns (hybrid) | 7.47% | 4.75% | 2.52% | No better than raw, so scale was not the issue. Suspect LightGBM's forecasts are too noisy, and noise in a VaR threshold adds hits |
| 4 | 8 Dec | Filtered historical simulation (EWMA vol × empirical quantile of past standardised returns) | 5.07% | 2.39% | 1.30% | Passes Kupiec at 99% (LR ≈ 2.0). Same scale as #3 but a fixed tail shape, which confirms #3's problem was forecast noise from LightGBM |