import numpy as np
import pandas as pd

from varlab.compare import dm_vs_baseline, relative_to, results_table, run_all
from varlab.models.classical import HistoricalVaR, NormalVaR

MODELS = {"hist": lambda: HistoricalVaR(50), "fhs": lambda: NormalVaR(50)}


def make_returns():
    dates = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(7)
    return pd.DataFrame({"AAA": rng.normal(0, 0.01, 300),
                         "BBB": rng.normal(0, 0.02, 300)}, index=dates)


def test_run_all_saves_and_skips_cached(tmp_path):
    returns = make_returns()
    start = returns.index[250]
    run_all(returns, MODELS, start, tmp_path)
    files = sorted(tmp_path.glob("*.parquet"))
    assert len(files) == 4  # 2 models x 2 tickers
    before = [f.stat().st_mtime for f in files]
    run_all(returns, MODELS, start, tmp_path)  # second run: everything cached
    assert [f.stat().st_mtime for f in files] == before


def test_results_and_relative_tables(tmp_path):
    returns = make_returns()
    run_all(returns, MODELS, returns.index[250], tmp_path)
    table = results_table(["AAA", "BBB"], MODELS, tmp_path)
    assert len(table) == 2 * 2 * 3  # models x tickers x VaR levels
    rel = relative_to(table)
    assert (rel["fhs"] == 1.0).all()  # the baseline relative to itself

def test_dm_vs_baseline_table(tmp_path):
    returns = make_returns()
    run_all(returns, MODELS, returns.index[250], tmp_path)
    dm = dm_vs_baseline(["AAA", "BBB"], MODELS, "fhs", tmp_path)
    assert len(dm) == 1 * 2 * 3        # 1 non-baseline model x 2 tickers x 3 levels
    assert dm["p_value"].between(0, 1).all()