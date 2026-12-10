import numpy as np
import pandas as pd
import pytest

from varlab.scoring import diebold_mariano, pinball_loss, pinball_series, summarize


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

def test_pinball_series_averages_to_pinball_loss():
    rng = np.random.default_rng(8)
    y = pd.Series(rng.normal(0, 0.01, 500))
    q = pd.Series(-0.02, index=y.index)
    assert pinball_series(y, q, 0.01).mean() == pytest.approx(pinball_loss(y, q, 0.01))


def test_dm_detects_a_clearly_better_model():
    rng = np.random.default_rng(9)
    loss_b = pd.Series(rng.exponential(1.0, 2000))
    loss_a = loss_b * 0.8              # A is always 20% lower
    stat, p = diebold_mariano(loss_a, loss_b)
    assert stat < 0 and p < 0.01


def test_dm_no_difference_for_equal_models():
    rng = np.random.default_rng(10)
    loss_a = pd.Series(rng.exponential(1.0, 2000))
    loss_b = pd.Series(rng.exponential(1.0, 2000))
    _stat, p = diebold_mariano(loss_a, loss_b)
    assert p > 0.05                    # same distribution: no significant difference


def test_dm_identical_losses():
    loss = pd.Series([1.0, 2.0, 3.0])
    assert diebold_mariano(loss, loss) == (0.0, 1.0)