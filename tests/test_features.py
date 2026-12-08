import numpy as np
import pandas as pd
import pytest

from varlab.features import make_features


@pytest.fixture
def returns():
    dates = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(1)
    return pd.Series(rng.normal(0, 0.01, 300), index=dates)


def test_truncation_no_look_ahead(returns):
    # Features computed on ALL the data must equal features computed on data
    # cut off at day 200. If they differ, some feature used future data.
    full = make_features(returns)
    cut = make_features(returns.iloc[:200])
    pd.testing.assert_frame_equal(full.iloc[:200], cut, check_freq=False)


def test_ewma_matches_lesson_formula():
    # Day-2 lesson: calm, then a -10% crash, then calm
    r = pd.Series([0.01, -0.10, 0.01], index=pd.bdate_range("2024-01-01", periods=3))
    f = make_features(r)
    var0 = 0.01**2                         # starts at first squared return
    var1 = 0.94 * var0 + 0.06 * 0.10**2    # crash day
    assert f["vol_ewma"].iloc[1] == pytest.approx(np.sqrt(var1))


def test_lags_point_backwards(returns):
    f = make_features(returns)
    assert f["ret_lag1"].iloc[10] == returns.iloc[9]   # yesterday, not tomorrow
    assert f["ret_lag2"].iloc[10] == returns.iloc[8]