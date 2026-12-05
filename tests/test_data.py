import numpy as np
import pandas as pd

from varlab.data import _file_name, load_prices


def test_file_name_for_index_ticker():
    assert _file_name("^NSEI") == "IDX_NSEI"
    assert _file_name("EQNR.OL") == "EQNR.OL"


def test_load_prices_keeps_holidays_empty(tmp_path):
    # India trades on 1st and 3rd; Norway on all three days
    india = pd.DataFrame({"Close": [100.0, 102.0]},
                         index=pd.to_datetime(["2024-01-01", "2024-01-03"]))
    norway = pd.DataFrame({"Close": [50.0, 51.0, 52.0]},
                          index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))
    india.to_parquet(tmp_path / "IN.parquet")
    norway.to_parquet(tmp_path / "NO.parquet")

    prices = load_prices(tickers=["IN", "NO"], folder=tmp_path)

    assert prices.shape == (3, 2)                       # 3 dates, 2 tickers
    assert np.isnan(prices.loc["2024-01-02", "IN"])     # India holiday stays empty
    assert prices.loc["2024-01-03", "IN"] == 102.0