"""The common shape every VaR model must have, so the walk-forward loop can run any of them."""

from abc import ABC, abstractmethod

import pandas as pd


class VaRModel(ABC):
    """Forecasts tomorrow's return quantiles from past returns.

    Quantiles are returns, so the left tail is negative: {0.01: -0.031} means
    "1% chance tomorrow's log return is below -3.1%", i.e. 99% VaR = 3.1%.
    """

    name = "base"

    def __init__(self, refit_every: int = 1):
        self.refit_every = refit_every  # refit parameters every N forecast days

    @abstractmethod
    def fit(self, history: pd.Series) -> None:
        """Estimate parameters from past returns (all dates before the forecast day)."""

    @abstractmethod
    def predict_quantiles(self, history: pd.Series, alphas) -> dict:
        """Return {alpha: quantile} for the next day, using only `history`."""