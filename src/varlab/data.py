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


# Rows we checked by hand and know are wrong (see notebooks/00_ticker_check.ipynb).
# MOWI.OL 2012-06-21: a single bad close (19.03 between 24.15 and 23.78) that created
# a fake -21% return followed by a fake +25% return.
KNOWN_BAD_ROWS = {"MOWI.OL": ["2012-06-21"]}


def clean_prices(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Remove rows that are not real trading days for this ticker. Never fills anything.

    - Stocks: drop rows with Volume == 0. Yahoo copies the previous price onto days the
      exchange was closed (e.g. Mumbai election holidays in 2014). Indices (tickers
      starting with "^") are skipped, because Yahoo often reports zero volume for real
      index rows.
    - Any ticker: drop the dates listed in KNOWN_BAD_ROWS.
    """
    if not ticker.startswith("^") and "Volume" in df.columns:
        df = df[df["Volume"] != 0]
    bad_dates = pd.to_datetime(KNOWN_BAD_ROWS.get(ticker, []))
    return df.drop(index=bad_dates, errors="ignore")


def load_prices(tickers=TICKERS, folder=RAW_DIR, field="Close") -> pd.DataFrame:
    """Load cached prices into one table: dates as rows, one column per ticker.

    Each file is cleaned first with clean_prices (fake zero-volume stock rows and
    known bad rows are removed), then the requested field is taken.
    Different markets have different holidays, so some cells are empty (NaN).
    We deliberately do NOT fill them in. Returns are computed per column later.
    """
    folder = Path(folder)
    columns = {}
    for t in tickers:
        df = pd.read_parquet(folder / f"{_file_name(t)}.parquet")  # all columns, incl. Volume
        columns[t] = clean_prices(df, t)[field]
    return pd.DataFrame(columns).sort_index()


if __name__ == "__main__":
    download()