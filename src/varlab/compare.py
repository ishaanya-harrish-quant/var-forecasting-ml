"""Run every model on every ticker, cache the forecasts, and build the results tables."""

from pathlib import Path

import pandas as pd

from varlab.data import TICKERS, _file_name, load_prices
from varlab.models.classical import EWMANormalVaR, HistoricalVaR, NormalVaR
from varlab.models.fhs import FHSVaR
from varlab.models.garch import GARCHVaR
from varlab.models.ml_quantile import LGBMFilteredVaR
from varlab.models.qrf import QRFFilteredVaR
from varlab.returns import log_returns
from varlab.scoring import diebold_mariano, pinball_series, summarize
from varlab.walkforward import walk_forward

START = "2016-01-01"
FORECAST_DIR = Path("results/forecasts")
CALM_LGBM = {"num_leaves": 4, "min_child_samples": 300, "n_estimators": 100,
             "learning_rate": 0.03, "reg_lambda": 10}

MODELS = {
    "historical_250": lambda: HistoricalVaR(250),
    "historical_500": lambda: HistoricalVaR(500),
    "normal_250": lambda: NormalVaR(250),
    "ewma_normal": EWMANormalVaR,
    "fhs": FHSVaR,
    "lgbm_calm": lambda: LGBMFilteredVaR(params=CALM_LGBM),
    "qrf_filtered": QRFFilteredVaR,
    "garch_t": GARCHVaR,
    "gjr_t": lambda: GARCHVaR(gjr=True),
}


def _path(folder: Path, model: str, ticker: str) -> Path:
    return folder / f"{model}__{_file_name(ticker)}.parquet"


def run_all(returns: pd.DataFrame, models=MODELS, start=START, folder=FORECAST_DIR):
    """Walk-forward every model on every ticker; skip any result already saved."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, make_model in models.items():
        for ticker in returns.columns:
            path = _path(folder, name, ticker)
            if path.exists():
                continue  # cached from an earlier run
            print(f"running {name} on {ticker} ...", flush=True)
            walk_forward(make_model(), returns[ticker], start).to_parquet(path)


def results_table(tickers, models=MODELS, folder=FORECAST_DIR) -> pd.DataFrame:
    """One row per (model, ticker, VaR level): hit rate, hits, pinball loss."""
    parts = []
    for name in models:
        for ticker in tickers:
            s = summarize(pd.read_parquet(_path(folder, name, ticker))).reset_index()
            s["model"], s["ticker"] = name, ticker
            parts.append(s)
    return pd.concat(parts).set_index(["model", "ticker", "var_level"])


def relative_to(table: pd.DataFrame, baseline: str = "fhs") -> pd.DataFrame:
    """Pinball of each model divided by the baseline's, per ticker and level.

    1.00 = same as the baseline, below 1 = better. Dividing first stops volatile
    stocks (with big pinball numbers) from dominating the average.
    """
    pin = table["pinball_bps"].unstack("model")
    return pin.div(pin[baseline], axis=0)

def dm_vs_baseline(tickers, models=MODELS, baseline: str = "fhs", folder=FORECAST_DIR,
                   alphas=(0.05, 0.025, 0.01)) -> pd.DataFrame:
    """Diebold-Mariano test of every model against the baseline, per stock and VaR level."""
    rows = []
    for ticker in tickers:
        base = pd.read_parquet(_path(folder, baseline, ticker))
        for name in models:
            if name == baseline:
                continue
            f = pd.read_parquet(_path(folder, name, ticker))
            for a in alphas:
                loss_model = pinball_series(f["realized"], f[f"q{a}"], a)
                loss_base = pinball_series(base["realized"], base[f"q{a}"], a)
                stat, p = diebold_mariano(loss_model, loss_base)
                rows.append({"model": name, "ticker": ticker, "var_level": f"{1 - a:.1%}",
                             "dm_stat": stat, "p_value": p})
    return pd.DataFrame(rows).set_index(["model", "ticker", "var_level"])


if __name__ == "__main__":
    returns = log_returns(load_prices(TICKERS))
    run_all(returns)
    table = results_table(TICKERS)
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    table.to_csv("results/tables/all_results.csv")

    print("\nAverage hit rate (%) across the 11 tickers:")
    print(table["hit_rate_%"].groupby(["model", "var_level"]).mean().unstack().round(2))
    print("\nPinball relative to FHS (below 1 = better), averaged across tickers:")
    print(relative_to(table).groupby("var_level").mean().T.round(3))