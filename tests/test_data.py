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


def test_load_prices_drops_zero_volume_rows_for_stocks(tmp_path):
    # 2 Jan is a fake row: exchange closed, Yahoo copied the price, volume 0
    stock = pd.DataFrame({"Close": [100.0, 100.0, 103.0], "Volume": [500, 0, 600]},
                         index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))
    stock.to_parquet(tmp_path / "STOCK.parquet")

    prices = load_prices(tickers=["STOCK"], folder=tmp_path)

    assert list(prices.index) == list(pd.to_datetime(["2024-01-01", "2024-01-03"]))


def test_load_prices_keeps_zero_volume_rows_for_indices(tmp_path):
    # Yahoo often reports volume 0 for index rows that are real trading days
    index = pd.DataFrame({"Close": [1000.0, 1010.0, 1020.0], "Volume": [0, 0, 0]},
                         index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))
    index.to_parquet(tmp_path / "IDX_TEST.parquet")  # file name for ticker "^TEST"

    prices = load_prices(tickers=["^TEST"], folder=tmp_path)

    assert len(prices) == 3


def test_load_prices_drops_known_bad_rows(tmp_path):
    # MOWI.OL 2012-06-21 is listed in KNOWN_BAD_ROWS (single bad close of 19.03)
    mowi = pd.DataFrame({"Close": [24.15, 19.03, 23.78], "Volume": [1000, 1000, 1000]},
                        index=pd.to_datetime(["2012-06-20", "2012-06-21", "2012-06-22"]))
    mowi.to_parquet(tmp_path / "MOWI.OL.parquet")

    prices = load_prices(tickers=["MOWI.OL"], folder=tmp_path)

    assert pd.Timestamp("2012-06-21") not in prices.index
    assert len(prices) == 2