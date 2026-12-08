import numpy as np
import pandas as pd
import pytest

from varlab.models.qrf import QRFFilteredVaR
from varlab.walkforward import walk_forward


@pytest.fixture
def returns():
    dates = pd.bdate_range("2015-01-01", periods=1500)
    rng = np.random.default_rng(6)
    return pd.Series(rng.normal(0, 0.01, 1500), index=dates)


def test_quantiles_sensible_on_normal_data(returns):
    model = QRFFilteredVaR(n_estimators=50)
    model.fit(returns)
    q = model.predict_quantiles(returns, (0.05, 0.01))
    assert q[0.01] < q[0.05] < 0
    assert -0.035 < q[0.01] < -0.015


def test_quantile_grows_with_volatility(returns):
    model = QRFFilteredVaR(n_estimators=50)
    model.fit(returns)
    calm = model.predict_quantiles(returns, (0.01,))[0.01]
    stormy_history = returns.copy()
    stormy_history.iloc[-30:] *= 4
    stormy = model.predict_quantiles(stormy_history, (0.01,))[0.01]
    assert stormy < calm * 2


def test_runs_inside_walk_forward(returns):
    out = walk_forward(QRFFilteredVaR(refit_every=50, n_estimators=50), returns,
                       start=returns.index[1400])
    assert len(out) == 100
    assert out.notna().all().all()  