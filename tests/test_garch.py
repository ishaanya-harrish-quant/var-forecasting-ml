import numpy as np
import pandas as pd
import pytest
from arch.univariate import GARCH, StudentsT, ZeroMean

from varlab.models.garch import GARCHVaR


def simulate_garch_t(nobs: int, seed: int) -> pd.Series:
    """Daily returns (decimals) from a known GARCH(1,1)-t process.

    True parameters, in percent units: omega 0.05, alpha 0.10, beta 0.85, nu 6.
    So persistence alpha + beta = 0.95 and long-run vol = sqrt(0.05 / 0.05) = 1% a day.
    """
    process = ZeroMean(volatility=GARCH(p=1, q=1), distribution=StudentsT(seed=seed))
    sim = process.simulate([0.05, 0.10, 0.85, 6.0], nobs=nobs, burn=500)
    dates = pd.bdate_range("2010-01-01", periods=nobs)
    return pd.Series(sim["data"].to_numpy() / 100, index=dates)


@pytest.fixture
def normal_returns():
    dates = pd.bdate_range("2015-01-01", periods=1500)
    rng = np.random.default_rng(3)
    return pd.Series(rng.normal(0, 0.01, 1500), index=dates)


def test_quantiles_sensible_on_normal_data(normal_returns):
    model = GARCHVaR()
    model.fit(normal_returns)
    q = model.predict_quantiles(normal_returns, (0.05, 0.01))
    assert q[0.01] < q[0.05] < 0


def test_quantile_grows_with_volatility():
    # GARCH data, so alpha > 0 and recent returns matter (on plain normal data alpha is ~0)
    returns = simulate_garch_t(1500, seed=1)
    model = GARCHVaR()
    model.fit(returns)
    calm = model.predict_quantiles(returns, (0.01,))[0.01]
    stormy_history = returns.copy()
    stormy_history.iloc[-30:] *= 4
    stormy = model.predict_quantiles(stormy_history, (0.01,))[0.01]  # same fitted params
    assert stormy < calm  # more negative = bigger VaR


def test_fit_recovers_known_persistence():
    returns = simulate_garch_t(3000, seed=42)
    model = GARCHVaR(window=3000)
    model.fit(returns)
    persistence = model.params["alpha[1]"] + model.params["beta[1]"]
    assert abs(persistence - 0.95) < 0.05


def test_gjr_model_has_name_and_gamma():
    returns = simulate_garch_t(1500, seed=7)
    model = GARCHVaR(gjr=True)
    model.fit(returns)
    assert model.name == "gjr_t"
    assert "gamma[1]" in model.params.index