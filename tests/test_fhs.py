import numpy as np
import pandas as pd
import pytest

from varlab.models.fhs import FHSVaR


@pytest.fixture
def returns():
    dates = pd.bdate_range("2015-01-01", periods=1500)
    rng = np.random.default_rng(3)
    return pd.Series(rng.normal(0, 0.01, 1500), index=dates)


def test_quantiles_sensible_on_normal_data(returns):
    model = FHSVaR()
    model.fit(returns)
    q = model.predict_quantiles(returns, (0.05, 0.01))
    assert q[0.01] < q[0.05] < 0
    assert -0.03 < q[0.01] < -0.018  # true value -2.33%; EWMA vol is a bit noisy


def test_quantile_grows_with_volatility(returns):
    model = FHSVaR()
    model.fit(returns)
    calm = model.predict_quantiles(returns, (0.01,))[0.01]
    stormy_history = returns.copy()
    stormy_history.iloc[-30:] *= 4
    stormy = model.predict_quantiles(stormy_history, (0.01,))[0.01]
    assert stormy < calm * 2


def test_standardised_returns_use_previous_day_vol(returns):
    model = FHSVaR()
    model.fit(returns)
    var = returns.pow(2).ewm(alpha=0.06, adjust=False).mean()
    d = returns.index[200]
    expected = returns.loc[d] / np.sqrt(var.iloc[199])  # vol from the day BEFORE d
    assert model.z.loc[d] == pytest.approx(expected)