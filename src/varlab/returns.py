"""Turn prices into returns. Input: one column per asset, dates as the index."""

import numpy as np
import pandas as pd


def _per_column(prices, fn):
    """Apply fn to each asset on its own trading days, then line the results up.

    Each column drops its own missing days first, so a holiday in India never
    creates a fake 0% day. Days an asset didn't trade stay empty (NaN).
    """
    if isinstance(prices, pd.Series):
        return fn(prices.dropna())
    return pd.DataFrame({col: fn(prices[col].dropna()) for col in prices.columns})


def simple_returns(prices):
    """Percentage change from one close to the next: P_t / P_(t-1) - 1."""
    return _per_column(prices, lambda s: s / s.shift(1) - 1)


def log_returns(prices):
    """Log return: ln(P_t / P_(t-1)). These add up correctly over time."""
    return _per_column(prices, lambda s: np.log(s / s.shift(1)))