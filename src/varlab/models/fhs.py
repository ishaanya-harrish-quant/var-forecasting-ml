"""Filtered historical simulation (FHS): EWMA volatility x the real historical tail shape."""

import numpy as np
import pandas as pd

from varlab.models.base import VaRModel


class FHSVaR(VaRModel):
    """VaR = tomorrow's EWMA vol x the empirical quantile of past standardised returns.

    Standardised return z = return / the vol forecast made the day before.
    EWMA handles the SCALE (reacts quickly to calm or stormy markets); the empirical
    quantile of z handles the SHAPE (real fat tails, no bell-curve assumption).
    """

    name = "fhs"

    def __init__(self, refit_every: int = 1, lam: float = 0.94):
        super().__init__(refit_every)
        self.lam = lam
        self.z = None

    def _ewma_var(self, history: pd.Series) -> pd.Series:
        """Variance forecast made at each day's close, for the next day."""
        return history.pow(2).ewm(alpha=1 - self.lam, adjust=False).mean()

    def fit(self, history):
        vol_forecast = np.sqrt(self._ewma_var(history).shift(1))  # known the day before
        z = history / vol_forecast
        self.z = z.replace([np.inf, -np.inf], np.nan).dropna()

    def predict_quantiles(self, history, alphas):
        vol_tomorrow = float(np.sqrt(self._ewma_var(history).iloc[-1]))
        return {a: float(np.quantile(self.z, a)) * vol_tomorrow for a in alphas}