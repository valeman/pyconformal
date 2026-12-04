"""Tests for ConformalAnomalyDetector and ConformalMartingale (anomaly.py)."""

from __future__ import annotations

import math
import pickle

import numpy as np
import pytest

import pyconformal as pc


def test_anomaly_detector_exact_pvalues_and_type1_control():
    cal = np.array([1.0, 2.0, 3.0, 4.0])  # n = 4
    det = pc.ConformalAnomalyDetector(alpha=0.2).calibrate(scores=cal)
    # Test score 5.0 > all 4 -> (1 + 0) / 5 = 0.2
    # Test score 2.0 -> #{s_i >= 2.0} = 3 -> (1 + 3) / 5 = 0.8
    # Test score 0.0 -> #{s_i >= 0.0} = 4 -> (1 + 4) / 5 = 1.0
    p = det.predict_pvalue(scores=[5.0, 2.0, 0.0])
    np.testing.assert_allclose(p, [0.2, 0.8, 1.0])
    flags = det.predict_anomaly(scores=[5.0, 2.0, 0.0], alpha=0.2)
    np.testing.assert_array_equal(flags, [True, False, False])

    # Finite-sample false-alarm control on exchangeable inliers
    rng = np.random.default_rng(0)
    cal_big = rng.normal(size=1000)
    inliers = rng.normal(size=2000)
    outliers = rng.normal(loc=4.0, size=500)
    det_big = pc.ConformalAnomalyDetector(alpha=0.05).calibrate(scores=cal_big)
    fpr = det_big.predict_anomaly(scores=inliers).mean()
    tpr = det_big.predict_anomaly(scores=outliers).mean()
    assert fpr <= 0.05 + 0.02
    assert tpr >= 0.95


def test_anomaly_detector_randomized_uniform_and_mondrian_and_bh():
    rng = np.random.default_rng(1)
    cal = rng.normal(size=500)
    inliers = rng.normal(size=1000)
    det = pc.ConformalAnomalyDetector(randomized=True, random_state=42).calibrate(scores=cal)
    p = det.predict_pvalue(scores=inliers)
    assert np.all((p >= 0.0) & (p <= 1.0))
    # Randomized conformal p-values have mean ~0.5
    assert 0.45 <= p.mean() <= 0.55

    # Mondrian groups
    s_cal = np.concatenate([rng.normal(0.0, 1.0, 200), rng.normal(10.0, 1.0, 200)])
    g_cal = np.array(["A"] * 200 + ["B"] * 200)
    det_m = pc.ConformalAnomalyDetector(alpha=0.05).calibrate(scores=s_cal, groups=g_cal)
    # Score 10.0 is normal for B, extreme for A
    p_m = det_m.predict_pvalue(scores=[10.0, 10.0], groups=["A", "B"])
    assert p_m[0] < 0.01 and p_m[1] > 0.3

    # Benjamini-Hochberg conformal FDR control
    scores_mix = np.concatenate([rng.normal(0.0, 1.0, 180), rng.normal(5.0, 1.0, 20)])
    p_mix = det.predict_pvalue(scores=scores_mix)
    selected = det.bh_select(p_mix, fdr=0.1)
    assert selected[180:].mean() >= 0.85
    fdp = selected[:180].sum() / max(int(selected.sum()), 1)
    assert fdp <= 0.25

    # Estimator wrapper with negate=True
    class DummyScorer:
        def decision_function(self, X):
            return -np.linalg.norm(X, axis=1)

    det_est = pc.ConformalAnomalyDetector(DummyScorer(), score_method="decision_function", negate=True)
    X_cal = rng.normal(size=(200, 2))
    det_est.calibrate(X_cal)
    assert det_est.predict_anomaly(np.array([[10.0, 10.0]]))[0]
    assert not det_est.predict_anomaly(np.array([[0.0, 0.0]]))[0]

    # Pickle round-trip
    rt = pickle.loads(pickle.dumps(det_m))
    np.testing.assert_array_equal(
        rt.predict_pvalue(scores=[10.0, 10.0], groups=["A", "B"]),
        p_m,
    )


@pytest.mark.parametrize("betting", ["jumper", "power", "mixture"])
def test_conformal_martingale_stationarity_and_drift_detection(betting):
    # Under drift (p-values concentrated near 0), all martingales raise alarm quickly
    rng = np.random.default_rng(7)
    p_drift = np.concatenate([rng.uniform(0.0, 1.0, 100), rng.beta(0.3, 3.0, 200)])
    m = pc.ConformalMartingale(betting=betting, threshold=20.0, random_state=0)
    res = m.run(p_drift)
    assert res.alarm_step is not None and res.alarm_step >= 100
    assert m.alarm_
    assert res.log_martingale.shape == (300,)

    # Stepwise update matches run() on pvalues
    m_step = pc.ConformalMartingale(betting=betting, threshold=20.0, random_state=0)
    lm_step = np.array([m_step.update(float(p)) for p in p_drift])
    np.testing.assert_allclose(lm_step, res.log_martingale, rtol=1e-12, atol=1e-12)

    # Ville's inequality false-alarm rate under i.i.d. Uniform(0,1) <= 1 / threshold
    threshold = 10.0
    alarms = 0
    trials = 150
    for seed in range(trials):
        u = np.random.default_rng(seed + 100).uniform(0.0, 1.0, 200)
        mt = pc.ConformalMartingale(betting=betting, threshold=threshold)
        if mt.run(u).alarm_step is not None:
            alarms += 1
    assert alarms / trials <= (1.0 / threshold) + 0.04


def test_conformal_martingale_from_raw_scores_and_pickle():
    rng = np.random.default_rng(99)
    scores = np.concatenate([rng.normal(0.0, 1.0, 150), rng.normal(3.5, 1.0, 150)])
    m = pc.ConformalMartingale(betting="jumper", threshold=20.0, random_state=0)
    res = m.run(scores=scores)
    assert res.alarm_step is not None and res.alarm_step >= 150
    assert math.isfinite(m.log_martingale_)

    # Pickle mid-stream and continue identically
    m1 = pc.ConformalMartingale(betting="jumper", threshold=20.0, random_state=1)
    m1.run(scores=scores[:50])
    m2 = pickle.loads(pickle.dumps(m1))
    r1 = m1.run(scores=scores[50:80])
    r2 = m2.run(scores=scores[50:80])
    np.testing.assert_allclose(r1.log_martingale, r2.log_martingale)
