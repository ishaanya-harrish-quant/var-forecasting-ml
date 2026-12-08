import numpy as np
import pandas as pd
import pytest

from varlab.scoring import pinball_loss, summarize


def test_pinball_hand_example():
    # alpha = 1%, VaR quantile = -2%
    # day 1: -3% (a hit, 1% past it): 0.99 x 0.01 = 0.0099
    # day 2: +1% (no hit, 3% above): 0.01 x 0.03 = 0.0003
    y = pd.Series([-0.03, 0.01])
    q = pd.Series([-0.02, -0.02])
    assert pinball_loss(y, q, 0.01) == pytest.approx((0.0099 + 0.0003) / 2)


def test_true_quantile_scores_best():
    rng = np.random.default_rng(4)
    y = pd.Series(rng.normal(0, 0.01, 200_000))
    true_q = -0.0232635  # 1% quantile of a normal with 1% vol
    best = pinball_loss(y, pd.Series(true_q, index=y.index), 0.01)
    too_low = pinball_loss(y, pd.Series(true_q * 1.3, index=y.index), 0.01)
    too_high = pinball_loss(y, pd.Series(true_q * 0.7, index=y.index), 0.01)
    assert best < too_low and best < too_high


def test_summarize_counts_hits():
    out = pd.DataFrame({
        "q0.01": [-0.02, -0.02, -0.02, -0.02],
        "realized": [-0.03, 0.01, -0.05, 0.00],
    })
    s = summarize(out, alphas=(0.01,))
    assert s.loc["99.0%", "hits"] == 2
    assert s.loc["99.0%", "hit_rate_%"] == 50.0