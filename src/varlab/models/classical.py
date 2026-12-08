"""Classical VaR models: historical simulation, normal (rolling window), EWMA-normal."""

import numpy as np
from scipy.stats import norm

from varlab.models.base import VaRModel


class HistoricalVaR(VaRModel):
    """The empirical quantile of the last `window` returns. No distribution assumed."""

    def __init__(self, window: int = 250):
        super().__init__(refit_every=1)
        self.window = window
        self.name = f"historical_{window}"

    def fit(self, history):
        pass  # nothing to estimate: it just looks at recent returns

    def predict_quantiles(self, history, alphas):
        recent = history.iloc[-self.window:]
        return {a: float(np.quantile(recent, a)) for a in alphas}


class NormalVaR(VaRModel):
    """Bell curve, with mean and volatility from the last `window` returns."""

    def __init__(self, window: int = 250):
        super().__init__(refit_every=1)
        self.window = window
        self.name = f"normal_{window}"

    def fit(self, history):
        pass

    def predict_quantiles(self, history, alphas):
        recent = history.iloc[-self.window:]
        mu, sd = recent.mean(), recent.std()
        return {a: float(mu + norm.ppf(a) * sd) for a in alphas}  # e.g. norm.ppf(0.01) = -2.33


class EWMANormalVaR(VaRModel):
    """Bell curve with EWMA volatility (RiskMetrics, lambda = 0.94) and zero mean."""

    name = "ewma_normal"

    def __init__(self, lam: float = 0.94):
        super().__init__(refit_every=1)
        self.lam = lam

    def fit(self, history):
        pass

    def predict_quantiles(self, history, alphas):
        var = history.pow(2).ewm(alpha=1 - self.lam, adjust=False).mean().iloc[-1]
        vol = float(np.sqrt(var))
        return {a: float(norm.ppf(a) * vol) for a in alphas}