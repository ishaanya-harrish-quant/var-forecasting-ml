import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from varlab.features import make_features
from varlab.models.classical import EWMANormalVaR, HistoricalVaR, NormalVaR


@pytest.fixture
def returns():
    dates = pd.bdate_range("2015-01-01", periods=600)
    rng = np.random.default_rng(5)
    return pd.Series(rng.normal(0, 0.01, 600), index=dates)


def test_historical_ignores_data_outside_window(returns):
    history = returns.copy()
    history.iloc[:100] = -0.5  # absurd crashes, but older than the 250-day window
    q = HistoricalVaR(250).predict_quantiles(history, (0.01,))[0.01]
    assert q > -0.05  # unaffected by the old crashes


def test_normal_uses_window_mean_and_std():
    history = pd.Series([0.01, -0.01] * 125)  # mean 0, std ~0.01
    q = NormalVaR(250).predict_quantiles(history, (0.01,))[0.01]
    assert q == pytest.approx(norm.ppf(0.01) * history.std())


def test_ewma_normal_matches_feature_vol(returns):
    q = EWMANormalVaR().predict_quantiles(returns, (0.01,))[0.01]
    vol = make_features(returns)["vol_ewma"].iloc[-1]
    assert q == pytest.approx(norm.ppf(0.01) * vol)