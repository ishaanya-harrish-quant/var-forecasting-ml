"""Scores for quantile (VaR) forecasts: hit rate and pinball loss."""

import numpy as np
import pandas as pd


def pinball_loss(realized: pd.Series, quantile: pd.Series, alpha: float) -> float:
    """Average pinball (quantile) loss. Lower is better; minimised by the true quantile.

    On a hit (realized < quantile) the penalty is (1 - alpha) x the miss;
    otherwise it is alpha x the gap. For alpha = 0.01, misses cost 99 times more.
    """
    diff = realized - quantile
    loss = np.where(diff < 0, (alpha - 1) * diff, alpha * diff)
    return float(np.mean(loss))


def summarize(out: pd.DataFrame, alphas=(0.05, 0.025, 0.01)) -> pd.DataFrame:
    """One row per VaR level: expected and actual hit rate, hit count, pinball loss.

    `out` is a walk_forward() result: columns 'q0.05', ..., and 'realized'.
    Pinball loss is reported in basis points (x 10,000) so the numbers are readable.
    """
    rows = []
    for a in alphas:
        q, y = out[f"q{a}"], out["realized"]
        hits = y < q
        rows.append({
            "var_level": f"{1 - a:.1%}",
            "expected_%": round(a * 100, 2),
            "hit_rate_%": round(hits.mean() * 100, 2),
            "hits": int(hits.sum()),
            "pinball_bps": round(pinball_loss(y, q, a) * 1e4, 3),
        })
    return pd.DataFrame(rows).set_index("var_level")