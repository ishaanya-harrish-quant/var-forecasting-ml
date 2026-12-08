import numpy as np
import pandas as pd
import pytest

from varlab.models.base import VaRModel
from varlab.walkforward import walk_forward, walk_forward_panel


class ConstantModel(VaRModel):
    name = "constant"

    def __init__(self, refit_every=1):
        super().__init__(refit_every)
        self.fit_count = 0

    def fit(self, history):
        self.fit_count += 1

    def predict_quantiles(self, history, alphas):
        return {a: -0.02 for a in alphas}


class SpyModel(VaRModel):
    """Remembers the last date it was shown, to prove there is no look-ahead."""

    name = "spy"

    def __init__(self):
        super().__init__(refit_every=1)
        self.last_seen = []

    def fit(self, history):
        pass

    def predict_quantiles(self, history, alphas):
        self.last_seen.append(history.index[-1])
        return {a: 0.0 for a in alphas}


@pytest.fixture
def returns():
    dates = pd.bdate_range("2024-01-01", periods=30)  # 30 weekdays
    rng = np.random.default_rng(0)
    return pd.Series(rng.normal(0, 0.01, 30), index=dates)


def test_output_shape_and_realized(returns):
    out = walk_forward(ConstantModel(), returns, start=returns.index[20])
    assert len(out) == 10
    assert list(out.columns) == ["q0.05", "q0.025", "q0.01", "realized"]
    assert np.array_equal(out["realized"].values, returns.iloc[20:].values)


def test_no_look_ahead(returns):
    spy = SpyModel()
    out = walk_forward(spy, returns, start=returns.index[20])
    for forecast_day, last_seen in zip(out.index, spy.last_seen):
        assert last_seen < forecast_day
    # it saw exactly up to the previous trading day, every time
    assert spy.last_seen == list(returns.index[19:29])


def test_refit_schedule(returns):
    model = ConstantModel(refit_every=5)
    walk_forward(model, returns, start=returns.index[20])
    assert model.fit_count == 2  # 10 forecast days: refit on day 0 and day 5


def test_panel_long_format(returns):
    df = pd.DataFrame({"A": returns, "B": returns * 2})
    out = walk_forward_panel(ConstantModel, df, start=returns.index[20])
    assert out.index.names == ["date", "ticker"]
    assert len(out) == 20  # 10 days x 2 tickers