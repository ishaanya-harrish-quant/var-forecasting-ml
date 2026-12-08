"""LightGBM quantile regression VaR: learns tomorrow's return quantiles from features."""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from varlab.features import make_features
from varlab.models.base import VaRModel
from varlab.walkforward import ALPHAS

DEFAULT_PARAMS = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_child_samples": 50,  # tail events are rare: each leaf needs many samples
    "verbose": -1,            # silence LightGBM's training messages
}


class LGBMQuantileVaR(VaRModel):
    """One LightGBM model per quantile level, trained with the pinball (quantile) loss."""

    name = "lgbm_quantile"

    def __init__(self, refit_every: int = 63, alphas=ALPHAS, params: dict | None = None):
        super().__init__(refit_every)
        self.alphas = alphas
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.models = {}

    @staticmethod
    def training_data(history: pd.Series):
        """Pairs of (features on day d, return on day d+1), only where d+1 is in history."""
        X = make_features(history)
        y = history.shift(-1)   # the NEXT day's return: what we learn to predict
        keep = y.notna()        # the last day's "next return" is unknown, so it's dropped
        return X[keep], y[keep]

    def fit(self, history):
        X, y = self.training_data(history)
        self.models = {
            a: LGBMRegressor(objective="quantile", alpha=a, **self.params).fit(X, y)
            for a in self.alphas
        }

    def predict_quantiles(self, history, alphas):
        x_today = make_features(history).iloc[[-1]]  # features at the last known close
        return {a: float(self.models[a].predict(x_today)[0]) for a in alphas}


class LGBMFilteredVaR(LGBMQuantileVaR):
    """Hybrid: EWMA volatility sets the SCALE, LightGBM learns the tail SHAPE.

    Trains on standardised returns z = r(d+1) / ewma_vol(d), i.e. "how many
    of today's volatilities did tomorrow move?". Forecast quantile =
    predicted z-quantile x today's EWMA vol, so it scales up as far as
    volatility does, even beyond anything seen in training.
    """

    name = "lgbm_filtered"

    @staticmethod
    def training_data(history: pd.Series):
        X = make_features(history)
        y = history.shift(-1) / X["vol_ewma"]          # next return in units of today's vol
        y = y.replace([np.inf, -np.inf], np.nan)       # guard against zero vol on day one
        keep = y.notna()
        return X[keep], y[keep]

    def predict_quantiles(self, history, alphas):
        x_today = make_features(history).iloc[[-1]]
        vol_today = float(x_today["vol_ewma"].iloc[0])
        return {a: float(self.models[a].predict(x_today)[0]) * vol_today for a in alphas}