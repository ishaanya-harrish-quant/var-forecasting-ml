import numpy as np
import pandas as pd
import pytest

from varlab.returns import log_returns, simple_returns


def test_simple_returns_lesson_example():
    # 100 -> 110 -> 99: up 10%, then down 10%
    r = simple_returns(pd.Series([100.0, 110.0, 99.0]))
    assert r.iloc[1] == pytest.approx(0.10)
    assert r.iloc[2] == pytest.approx(-0.10)


def test_log_returns_add_up_over_time():
    # Sum of daily log returns = log of the total change (99/100)
    r = log_returns(pd.Series([100.0, 110.0, 99.0]))
    assert r.sum() == pytest.approx(np.log(99 / 100))


def test_holiday_does_not_create_fake_zero_return():
    dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
    prices = pd.DataFrame(
        {"INDIA": [100.0, np.nan, 102.0], "NORWAY": [50.0, 51.0, 52.0]}, index=dates
    )
    r = simple_returns(prices)
    assert np.isnan(r.loc["2024-01-02", "INDIA"])               # holiday stays empty
    assert r.loc["2024-01-03", "INDIA"] == pytest.approx(0.02)  # 100 -> 102 across the gap