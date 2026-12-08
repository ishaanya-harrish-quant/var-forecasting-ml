"""Quantile Regression Forest VaR on EWMA-standardised returns."""

import numpy as np
from quantile_forest import RandomForestQuantileRegressor

from varlab.features import make_features
from varlab.models.base import VaRModel
from varlab.models.ml_quantile import LGBMFilteredVaR


class QRFFilteredVaR(VaRModel):
    """EWMA volatility sets the SCALE; a quantile regression forest learns the tail SHAPE.

    Same standardised labels as LGBMFilteredVaR: z = r(d+1) / ewma_vol(d).
    The forest keeps every training label in its leaves, so it can read off any
    quantile directly, and averaging 200 trees makes it smoother than boosting.
    """

    name = "qrf_filtered"

    def __init__(self, refit_every: int = 63, n_estimators: int = 200,
                 min_samples_leaf: int = 50, random_state: int = 0):
        super().__init__(refit_every)
        self.forest = RandomForestQuantileRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,  # each leaf holds >= 50 days of outcomes
            random_state=random_state,
            n_jobs=-1,                          # use all CPU cores
        )

    def fit(self, history):
        X, y = LGBMFilteredVaR.training_data(history)  # same no-look-ahead labels
        complete = X.notna().all(axis=1)                # forests can't handle empty cells
        self.forest.fit(X[complete], y[complete])

    def predict_quantiles(self, history, alphas):
        x_today = make_features(history).iloc[[-1]]
        vol_today = float(x_today["vol_ewma"].iloc[0])
        z = np.asarray(self.forest.predict(x_today, quantiles=list(alphas))).reshape(-1)
        return {a: float(z_a) * vol_today for a, z_a in zip(alphas, z)}