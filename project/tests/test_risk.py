"""Tests for ConformalRiskControl and LearnThenTest (risk.py)."""

from __future__ import annotations

import math
import pickle

import numpy as np
import pytest

import pyconformal as pc
from pyconformal.risk import _binom_cdf


def test_binom_cdf_exact_values():
    # Bin(4, 0.5): pmf = [1, 4, 6, 4, 1] / 16
    assert _binom_cdf(-1, 4, 0.5) == 0.0
    assert _binom_cdf(0, 4, 0.5) == pytest.approx(1 / 16, abs=1e-15)
    assert _binom_cdf(1, 4, 0.5) == pytest.approx(5 / 16, abs=1e-15)
    assert _binom_cdf(2, 4, 0.5) == pytest.approx(11 / 16, abs=1e-15)
    assert _binom_cdf(3, 4, 0.5) == pytest.approx(15 / 16, abs=1e-15)
    assert _binom_cdf(4, 4, 0.5) == 1.0
    # Matches scipy if available
    try:
        from scipy.stats import binom
    except ImportError:
        return
    for n, p in [(10, 0.1), (100, 0.05), (500, 0.2), (1000, 0.01)]:
        for k in [0, 1, int(n * p), int(n * p) + 5, n - 1]:
            assert _binom_cdf(k, n, p) == pytest.approx(binom.cdf(k, n, p), abs=1e-12)


def test_crc_exact_formula_and_unachievable():
    # n = 9, B = 1, alpha = 0.1 -> B/(n+1) = 0.1; need sum L_i = 0 for <= 0.1
    lambdas = np.array([0.0, 0.5, 1.0])
    L = np.column_stack([np.ones(9), np.array([0.0] * 8 + [0.2]), np.zeros(9)])
    crc = pc.ConformalRiskControl(alpha=0.1, B=1.0).calibrate(losses=L, lambdas=lambdas)
    assert crc.threshold() == pytest.approx(1.0)
    # At alpha = 0.05, even zero loss gives 1/10 = 0.1 > 0.05 -> +inf
    assert math.isinf(crc.threshold(alpha=0.05)) and crc.threshold(alpha=0.05) > 0

    # At alpha = 0.2, middle lambda gives (0.2 + 1) / 10 = 0.12 <= 0.2
    assert crc.threshold(alpha=0.2) == pytest.approx(0.5)

    # set_params(alpha=...) preserves calibration
    crc.set_params(alpha=0.2)
    assert crc.lambda_hat_ == pytest.approx(0.5)


def test_crc_increasing_direction():
    lambdas = np.array([0.1, 0.5, 0.9])
    # Increasing loss in lambda: smallest lambda has lowest loss
    L = np.column_stack([np.zeros(19), np.full(19, 0.15), np.ones(19)])
    crc = pc.ConformalRiskControl(alpha=0.1, B=1.0, direction="increasing")
    crc.calibrate(losses=L, lambdas=lambdas)
    assert crc.threshold() == pytest.approx(0.1)
    assert crc.threshold(alpha=0.25) == pytest.approx(0.5)
    assert crc.threshold(alpha=0.04) == -math.inf


def test_crc_callable_loss_fn_and_monte_carlo_guarantee():
    """Verify E[L_{n+1}(lambda_hat)] <= alpha on multi-label FNR control."""
    rng = np.random.default_rng(0)
    K = 6
    alpha = 0.15
    grid = np.linspace(0.0, 1.0, 51)

    def fnr_loss(probs, y_multi, lam):
        # Include label k if prob >= 1 - lam (larger lam -> larger set -> smaller FNR)
        pred_set = probs >= (1.0 - lam)
        pos = y_multi.sum(axis=1)
        fn = ((y_multi == 1) & (~pred_set)).sum(axis=1)
        return np.where(pos > 0, fn / np.maximum(pos, 1), 0.0)

    trial_losses = []
    for _ in range(250):
        probs = rng.uniform(0.0, 1.0, size=(81, K))
        y = (rng.uniform(0.0, 1.0, size=(81, K)) < probs).astype(int)
        # Ensure at least one positive label per row
        y[np.arange(81), probs.argmax(axis=1)] = 1
        crc = pc.ConformalRiskControl(alpha=alpha, B=1.0, loss_fn=fnr_loss)
        crc.calibrate(y_pred=probs[:80], y=y[:80], lambdas=grid)
        lam = crc.threshold()
        if math.isfinite(lam):
            loss_next = float(fnr_loss(probs[80:], y[80:], lam)[0])
        else:
            loss_next = 0.0
        trial_losses.append(loss_next)
    assert np.mean(trial_losses) <= alpha + 0.025


def test_crc_rejects_non_monotone_and_out_of_bounds():
    L_nonmono = np.array([[0.5, 0.2, 0.8], [0.5, 0.2, 0.8]])
    with pytest.raises(ValueError, match="non-increasing"):
        pc.ConformalRiskControl(alpha=0.5).calibrate(losses=L_nonmono, lambdas=[0.1, 0.5, 0.9])
    with pytest.raises(ValueError, match="B="):
        pc.ConformalRiskControl(alpha=0.5, B=1.0).calibrate(losses=np.array([[1.5], [0.2]]), lambdas=[0.5])


def test_ltt_non_monotone_and_corrections():
    rng = np.random.default_rng(42)
    n = 400
    # True risks across 5 non-monotone candidates: [0.30, 0.03, 0.25, 0.02, 0.40]
    true_risks = np.array([0.30, 0.03, 0.25, 0.02, 0.40])
    lambdas = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    L = (rng.random((n, 5)) < true_risks[None, :]).astype(float)

    for bound in ("binomial", "hb", "hoeffding", "bentkus"):
        for corr in ("bonferroni", "holm"):
            ltt = pc.LearnThenTest(alpha=0.10, delta=0.05, bound=bound, correction=corr)
            ltt.calibrate(losses=L, lambdas=lambdas)
            valid = set(ltt.valid_lambdas_.tolist())
            # Must never select risky configs (>0.10) on this well-separated draw
            assert valid <= {2.0, 4.0}
            if bound in ("binomial", "hb"):
                assert valid == {2.0, 4.0}

    # Fixed-sequence testing stops at first failure
    # Reorder so safe configs come first
    order = [1, 3, 0, 2, 4]
    ltt_fst = pc.LearnThenTest(alpha=0.10, delta=0.05, bound="binomial", correction="fixed_sequence")
    ltt_fst.calibrate(losses=L[:, order], lambdas=lambdas[order])
    assert ltt_fst.valid_lambdas_.tolist() == [2.0, 4.0]

    # Pickle round-trip
    rt = pickle.loads(pickle.dumps(ltt_fst))
    np.testing.assert_array_equal(rt.select(), ltt_fst.select())


def test_ltt_fwer_empirical_control():
    """Under null R(lambda) = 0.15 > alpha=0.10 across all candidates, FWER <= delta."""
    rng = np.random.default_rng(7)
    n, m = 100, 5
    false_discoveries = 0
    trials = 300
    for _ in range(trials):
        L = (rng.random((n, m)) < 0.15).astype(float)
        ltt = pc.LearnThenTest(alpha=0.10, delta=0.05, bound="binomial", correction="holm")
        ltt.calibrate(losses=L, lambdas=np.arange(m, dtype=float))
        if ltt.valid_lambdas_.size > 0:
            false_discoveries += 1
    assert false_discoveries / trials <= 0.05 + 0.02
