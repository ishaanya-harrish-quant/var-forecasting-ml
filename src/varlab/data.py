"""Download daily prices from Yahoo Finance, cache them, and load them back."""

import time
from pathlib import Path

import pandas as pd

TICKERS = [
    "^NSEI", "RELIANCE.NS", "HDFCBANK.NS", "INFY.NS", "TCS.NS", "ICICIBANK.NS",
    "EQNR.OL", "DNB.OL", "NHY.OL", "TEL.OL", "MOWI.OL",
]
RAW_DIR = Path("data/raw")


def _file_name(ticker: str) -> str:
    """'^NSEI' isn't a nice file name, so turn it into 'IDX_NSEI'."""
    return ticker.replace("^", "IDX_")


def download(tickers=TICKERS, start="2010-01-01", end="2026-01-01", folder=RAW_DIR):
    """Download adjusted daily prices for each ticker and save one parquet file each.

    `end` is exclusive, so end="2026-01-01" gives data up to 31 Dec 2025.
    auto_adjust=True rescales old prices for splits and dividends.
    """
    import yfinance as yf  # only needed to download; tests and load_prices skip it

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for t in tickers:
        df = yf.download(t, start=start, end=end, auto_adjust=True, progress=False)
        if df.empty:
            print(f"WARNING: no data for {t}")
            continue
        if isinstance(df.columns, pd.MultiIndex):  # newer yfinance adds a ticker level
            df.columns = df.columns.get_level_values(0)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.index.name = "Date"
        df.to_parquet(folder / f"{_file_name(t)}.parquet")
        print(f"{t}: {len(df)} rows, {df.index[0].date()} to {df.index[-1].date()}")
        time.sleep(1)  # be polite to Yahoo so we don't get blocked


def load_prices(tickers=TICKERS, folder=RAW_DIR, field="Close") -> pd.DataFrame:
    """Load cached prices into one table: dates as rows, one column per ticker.

    Different markets have different holidays, so some cells are empty (NaN).
    We deliberately do NOT fill them in. Returns are computed per column later.
    """
    folder = Path(folder)
    columns = {t: pd.read_parquet(folder / f"{_file_name(t)}.parquet")[field] for t in tickers}
    return pd.DataFrame(columns).sort_index()


if __name__ == "__main__":
    download()