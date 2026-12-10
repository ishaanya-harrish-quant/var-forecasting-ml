"""GARCH(1,1) and GJR-GARCH(1,1) with Student-t errors, fitted with the `arch` package."""

import numpy as np
from arch import arch_model

from varlab.models.base import VaRModel


class GARCHVaR(VaRModel):
    """VaR = tomorrow's GARCH volatility x a standardised Student-t quantile.

    Variance in percent units:
        sigma2[t+1] = omega + alpha * r[t]^2 (+ gamma * r[t]^2 if r[t] < 0) + beta * sigma2[t]
    Parameters are fitted by maximum likelihood on the last `window` returns every
    `refit_every` days. Between refits they stay fixed, but the variance still updates
    every day with the newest return.
    """

    def __init__(self, gjr: bool = False, window: int = 1000, refit_every: int = 21):
        super().__init__(refit_every)
        self.gjr = gjr
        self.window = window
        self.name = "gjr_t" if gjr else "garch_t"
        self.params = None

    def _model(self, history):
        """The arch model on the last `window` returns, in percent (its optimiser prefers that)."""
        y = history.iloc[-self.window:] * 100
        return arch_model(y, mean="Zero", vol="GARCH", p=1, o=1 if self.gjr else 0, q=1,
                          dist="t")

    def fit(self, history):
        res = self._model(history).fit(disp="off")  # maximum likelihood
        self.params = res.params  # omega, alpha[1], (gamma[1]), beta[1], nu

    def predict_quantiles(self, history, alphas):
        model = self._model(history)
        fixed = model.fix(self.params)  # no refitting: run the variance equation forward
        var_tomorrow = float(fixed.forecast(horizon=1, reindex=False).variance.iloc[-1, 0])
        z = model.distribution.ppf(np.asarray(alphas), [self.params["nu"]])  # unit-variance t
        vol = np.sqrt(var_tomorrow)
        return {a: float(vol * q / 100) for a, q in zip(alphas, z)}  # back to decimal returns