import numpy as np
import pandas as pd
import pytest

from varlab.features import make_features
from varlab.models.ml_quantile import LGBMFilteredVaR, LGBMQuantileVaR
from varlab.walkforward import walk_forward


@pytest.fixture
def returns():
    dates = pd.bdate_range("2015-01-01", periods=1500)
    rng = np.random.default_rng(2)
    return pd.Series(rng.normal(0, 0.01, 1500), index=dates)


def test_training_pairs_never_include_unknown_future(returns):
    history = returns.iloc[:500]
    X, y = LGBMQuantileVaR.training_data(history)
    # the last training row is the second-to-last day; its label is the last day's return
    assert X.index[-1] == history.index[-2]
    assert y.iloc[-1] == history.iloc[-1]
    # every label is the FOLLOWING day's return
    assert y.loc[history.index[100]] == history.iloc[101]


def test_quantiles_sensible_on_normal_data(returns):
    model = LGBMQuantileVaR(alphas=(0.05, 0.01))
    model.fit(returns)
    q = model.predict_quantiles(returns, (0.05, 0.01))
    assert q[0.01] < q[0.05] < 0
    # the true 1% quantile of a normal with 1% vol is -2.33%; allow a wide margin
    assert -0.035 < q[0.01] < -0.015


def test_runs_inside_walk_forward(returns):
    model = LGBMQuantileVaR(refit_every=50)
    out = walk_forward(model, returns, start=returns.index[1400])
    assert len(out) == 100
    assert out.notna().all().all()

def test_filtered_labels_are_standardised(returns):
    history = returns.iloc[:500]
    _X, y = LGBMFilteredVaR.training_data(history)
    vol = make_features(history)["vol_ewma"]
    d = history.index[100]
    assert y.loc[d] == pytest.approx(history.iloc[101] / vol.loc[d])


def test_filtered_quantile_grows_with_volatility(returns):
    model = LGBMFilteredVaR(alphas=(0.01,))
    model.fit(returns)
    calm = model.predict_quantiles(returns, (0.01,))[0.01]
    stormy_history = returns.copy()
    stormy_history.iloc[-30:] *= 4           # last 30 days: 4x as volatile
    stormy = model.predict_quantiles(stormy_history, (0.01,))[0.01]
    assert stormy < calm * 2                 # much bigger loss quantile in a storm