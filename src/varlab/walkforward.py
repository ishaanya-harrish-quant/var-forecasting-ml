"""Walk-forward (one-step-ahead) forecasting: the engine every VaR model runs inside."""

import pandas as pd

from varlab.models.base import VaRModel

ALPHAS = (0.05, 0.025, 0.01)  # 95%, 97.5% and 99% VaR


def walk_forward(model: VaRModel, returns: pd.Series, start, alphas=ALPHAS) -> pd.DataFrame:
    """Forecast every day from `start` on, using only returns BEFORE that day.

    For forecast day d the model sees returns up to the previous trading day's
    close and nothing from d or later. Refits every `model.refit_every` days.
    Output: one row per forecast day, a column per alpha ('q0.01', ...) and 'realized'.
    """
    r = returns.dropna()
    first = r.index.searchsorted(pd.Timestamp(start))
    if first == 0:
        raise ValueError("start must leave some history before it")

    rows = []
    for k, pos in enumerate(range(first, len(r))):
        history = r.iloc[:pos]  # strictly before day `pos`: no look-ahead
        if k % model.refit_every == 0:
            model.fit(history)
        q = model.predict_quantiles(history, alphas)
        row = {f"q{a}": q[a] for a in alphas}
        row["realized"] = r.iloc[pos]
        rows.append(pd.Series(row, name=r.index[pos]))

    out = pd.DataFrame(rows)
    out.index.name = "date"
    return out


def walk_forward_panel(make_model, returns: pd.DataFrame, start, alphas=ALPHAS) -> pd.DataFrame:
    """Run walk_forward for every ticker with a fresh model each.

    Long ("panel") format: one row per (date, ticker), easy to group and compare later.
    """
    parts = []
    for ticker in returns.columns:
        f = walk_forward(make_model(), returns[ticker], start, alphas)
        f["ticker"] = ticker
        parts.append(f)
    return pd.concat(parts).reset_index().set_index(["date", "ticker"]).sort_index()