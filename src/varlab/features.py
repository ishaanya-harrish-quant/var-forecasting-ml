"""Features for the ML quantile models.

Row d holds ONLY information known at the close of day d; it is used to forecast day d+1.
"""

import numpy as np
import pandas as pd

LAMBDA = 0.94  # RiskMetrics EWMA decay


def make_features(
    returns: pd.Series,
    high: pd.Series | None = None,
    low: pd.Series | None = None,
) -> pd.DataFrame:
    """Build the feature table for one ticker from its log returns (and optionally high/low)."""
    r = returns.dropna()
    f = pd.DataFrame(index=r.index)

    # 1. Recent returns, sign kept: falls raise risk more than rises (leverage effect)
    f["ret_lag0"] = r            # today's return
    f["ret_lag1"] = r.shift(1)   # yesterday's
    f["ret_lag2"] = r.shift(2)   # the day before
    f["abs_ret"] = r.abs()       # size of today's move (volatility clustering)

    # 2. Realised volatility over a week, a month and a quarter (all windows END today)
    for n in (5, 21, 63):
        f[f"vol_{n}d"] = r.rolling(n).std()

    # 3. EWMA volatility: variance_today = 0.94 * variance_yesterday + 0.06 * return_today^2
    f["vol_ewma"] = np.sqrt(r.pow(2).ewm(alpha=1 - LAMBDA, adjust=False).mean())

    # 4. Is volatility rising? (>1 means this week is wilder than this quarter)
    f["vol_ratio_5_63"] = f["vol_5d"] / f["vol_63d"]

    # 5. Drawdown: how far below its 63-day peak (in log terms) the price is today
    log_price = r.cumsum()
    f["drawdown_63d"] = log_price - log_price.rolling(63).max()

    # 6. Intraday range: log(high / low), today and averaged over the past week
    if high is not None and low is not None:
        day_range = np.log(high / low).reindex(r.index)
        f["range_1d"] = day_range
        f["range_5d"] = day_range.rolling(5).mean()

    return f