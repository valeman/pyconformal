"""Tests for Tier 1 methods: ClusteredConformalClassifier,
LocalizedConformalRegressor, ConformalSelector, ConformalSurvivalRegressor,
and LabelShiftConformalClassifier."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import pyconformal as pc
from pyconformal.point_models import ExtraTrees, Ridge


# ----------------------------------------------------------- ClusteredConformalClassifier


def test_clustered_conformal_classifier_many_classes_and_rare_classes():
    rng = np.random.default_rng(10)
    K = 30
    # 20 frequent classes + 10 very rare classes (2 samples each in cal!)
    # Easy classes (0..9) have high confidence, hard classes (10..19) lower confidence
    y_cal = np.concatenate([np.repeat(np.arange(20), 40), np.repeat(np.arange(20, 30), 2)])
    n_cal = y_cal.size
    y_te = rng.integers(0, K, size=1000)

    def make_proba(y):
        n = y.size
        logits = rng.normal(0.0, 1.0, size=(n, K))
        boost = np.where(y < 10, 4.5, np.where(y < 20, 2.2, 2.8))
        logits[np.arange(n), y] += boost
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True)

    P_cal = make_proba(y_cal)
    P_te = make_proba(y_te)

    clf = pc.ClusteredConformalClassifier(alpha=0.1, score="aps", n_clusters=2, random_state=0)
    clf.calibrate(proba=P_cal, y=y_cal)
    # Rare classes (20..29) fall back to cluster -1 instead of getting infinite thresholds!
    assert np.all(clf.class_clusters_[20:] == -1)
    assert np.all(np.isfinite(list(clf.cluster_thresholds_.values())))

    sets = clf.predict_set(proba=P_te)
    assert sets.shape == (1000, K)
    cov = sets[np.arange(1000), y_te].mean()
    assert cov >= 0.86
    # Compare to standard class_conditional=True where rare classes enter EVERY set (>=10 size)
    assert sets.sum(axis=1).mean() < 12.0

    # Multi-alpha nesting & pickle
    multi = clf.predict_set(proba=P_te[:50], alpha=[0.2, 0.1, 0.05])
    assert multi.shape == (50, K, 3)
    assert np.all(multi[:, :, 0] <= multi[:, :, 1]) and np.all(multi[:, :, 1] <= multi[:, :, 2])
    rt = pickle.loads(pickle.dumps(clf))
    assert np.array_equal(rt.predict(proba=P_te[:20]), clf.predict(proba=P_te[:20]))


# ----------------------------------------------------------- LocalizedConformalRegressor


@pytest.mark.parametrize("mode", ["rlcp", "lcp"])
@pytest.mark.parametrize("kernel", ["gaussian", "laplace", "epanechnikov"])
def test_localized_conformal_regressor_heteroscedastic(mode, kernel):
    rng = np.random.default_rng(21)
    n = 1600
    X = rng.uniform(0.0, 10.0, size=(n, 1))
    sigma = 0.2 + 0.4 * X[:, 0]
    y = np.sin(X[:, 0]) + rng.normal(0.0, sigma)

    m = ExtraTrees(n_estimators=40, max_depth=7, random_state=0).fit(X[:500], y[:500])
    lcp = pc.LocalizedConformalRegressor(m, alpha=0.1, bandwidth=0.35, kernel=kernel, mode=mode, random_state=0)
    lcp.calibrate(X[500:1100], y[500:1100])
    iv = lcp.predict_interval(X[1100:])
    assert iv.shape == (500, 2)
    cov = np.mean((y[1100:] >= iv[:, 0]) & (y[1100:] <= iv[:, 1]))
    assert cov >= 0.85

    # Local width adapts strongly: wider for large X than for small X
    w = iv[:, 1] - iv[:, 0]
    finite = np.isfinite(w)
    assert finite.mean() > 0.95
    low_x = (X[1100:, 0] < 3.0) & finite
    high_x = (X[1100:, 0] > 7.0) & finite
    assert w[high_x].mean() > 1.8 * w[low_x].mean()

    # Pickle round-trip (same input batch reproduces identical RLCP/LCP intervals)
    rt = pickle.loads(pickle.dumps(lcp))
    np.testing.assert_allclose(rt.predict_interval(X[1100:]), iv, equal_nan=True)


# ----------------------------------------------------------- ConformalSelector


def test_conformal_selector_exact_fdr_control_and_power():
    rng = np.random.default_rng(7)
    fdr_target = 0.10
    fdps = []
    powers = []
    for _ in range(120):
        n_cal, m_test = 300, 200
        x = rng.normal(size=n_cal + m_test)
        y = 1.5 * x + rng.normal(0.0, 0.7, size=n_cal + m_test)
        yhat = 1.5 * x  # good predictor
        sel = pc.ConformalSelector(fdr=fdr_target, threshold=1.5, direction="above")
        sel.calibrate(y_pred=yhat[:n_cal], y=y[:n_cal])
        chosen = sel.select(y_pred=yhat[n_cal:])
        true_pos = y[n_cal:] > 1.5
        n_sel = int(chosen.sum())
        fdp = float(np.sum(chosen & (~true_pos)) / n_sel) if n_sel > 0 else 0.0
        power = float(np.sum(chosen & true_pos) / max(int(true_pos.sum()), 1))
        fdps.append(fdp)
        powers.append(power)
    assert np.mean(fdps) <= fdr_target + 0.025
    assert np.mean(powers) >= 0.35

    # direction="below" and per-sample thresholds + estimator route
    X = rng.normal(size=(400, 2))
    y = X[:, 0] - 0.5 * X[:, 1] + rng.normal(0.0, 0.3, size=400)
    mod = Ridge().fit(X[:150], y[:150])
    sel_lo = pc.ConformalSelector(mod, fdr=0.1, threshold=-1.0, direction="below", randomized=True, random_state=0)
    sel_lo.calibrate(X[150:300], y[150:300])
    pvals = sel_lo.predict_pvalue(X[300:])
    assert pvals.shape == (100,) and np.all((pvals >= 0.0) & (pvals <= 1.0))
    rt = pickle.loads(pickle.dumps(sel_lo))
    np.testing.assert_allclose(rt.predict_pvalue(X[300:320]), pvals[:20])


# ----------------------------------------------------------- ConformalSurvivalRegressor


def test_kaplan_meier_and_conformal_survival_coverage():
    # Exact hand-checked Kaplan-Meier: t=[1,2,3,4], e=[1,0,1,1]
    # At t=1: 3/4=0.75; t=2 censored: 0.75; t=3: 0.75*(1/2)=0.375; t=4: 0.0
    uniq, surv = pc.kaplan_meier([1.0, 2.0, 3.0, 4.0], [1, 0, 1, 1])
    np.testing.assert_allclose(uniq, [1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(surv, [0.75, 0.75, 0.375, 0.0])

    # Right-censored survival benchmark (independent censoring ~30%)
    rng = np.random.default_rng(5)
    n = 2000
    X = rng.normal(size=(n, 2))
    T_true = np.exp(1.5 + 0.4 * X[:, 0] + rng.normal(0.0, 0.4, size=n))
    C = rng.exponential(scale=12.0, size=n)
    T_obs = np.minimum(T_true, C)
    events = T_true <= C
    assert 0.15 < (~events).mean() < 0.65

    pred = np.exp(1.5 + 0.4 * X[:, 0])
    for method in ("cutoff", "ipcw"):
        cs = pc.ConformalSurvivalRegressor(alpha=0.1, method=method)
        cs.calibrate(times=T_obs[:1000], events=events[:1000], y_pred=pred[:1000])
        lpb = cs.predict_lower_bound(y_pred=pred[1000:])
        assert lpb.shape == (1000,) and np.all(lpb >= 0.0)
        cov = np.mean(T_true[1000:] >= lpb)
        assert cov >= 0.87, f"method={method} undercovered: {cov:.3f}"
        # Multi-alpha monotonicity: smaller alpha -> smaller (safer) lower bound
        multi = cs.predict_lower_bound(y_pred=pred[1000:1050], alpha=[0.2, 0.1, 0.05])
        assert multi.shape == (50, 3)
        assert np.all(multi[:, 2] <= multi[:, 1] + 1e-12) and np.all(multi[:, 1] <= multi[:, 0] + 1e-12)
        rt = pickle.loads(pickle.dumps(cs))
        np.testing.assert_allclose(rt.predict_lower_bound(y_pred=pred[1000:1020]), lpb[:20])


# ----------------------------------------------------------- LabelShiftConformalClassifier


def test_label_shift_conformal_classifier_exact_and_mlls():
    rng = np.random.default_rng(9)
    K = 3
    # Class-conditional feature distributions P(X | Y = k)
    means = np.array([[0.0, 0.0], [2.5, 0.0], [0.0, 2.5]])
    scales = np.array([0.8, 1.5, 0.9])  # class 1 is much harder!

    def sample(priors, n):
        y = rng.choice(K, size=n, p=priors)
        X = means[y] + rng.normal(size=(n, 2)) * scales[y, None]
        # True Bayes posteriors under source prior (classifier trained on source)
        logp = np.column_stack([
            np.log(priors_src[k]) - 0.5 * np.sum(((X - means[k]) / scales[k]) ** 2, axis=1) - 2.0 * np.log(scales[k])
            for k in range(K)
        ])
        P = np.exp(logp - logp.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        return X, y, P

    priors_src = np.array([0.70, 0.10, 0.20])
    priors_tgt = np.array([0.15, 0.70, 0.15])  # hard class jumps 7x!

    _, y_cal, P_cal = sample(priors_src, 1500)
    _, y_te, P_te = sample(priors_tgt, 1500)

    # Naive split conformal loses heavy coverage under 7x shift toward hard class
    naive = pc.SplitConformalClassifier(alpha=0.1, score="lac").calibrate(proba=P_cal, y=y_cal)
    naive_cov = naive.predict_set(proba=P_te)[np.arange(1500), y_te].mean()

    # Exact oracle weights recover >= 90% coverage
    w_true = priors_tgt / priors_src
    ls_exact = pc.LabelShiftConformalClassifier(alpha=0.1, score="lac", class_weights=w_true)
    ls_exact.calibrate(proba=P_cal, y=y_cal)
    cov_exact = ls_exact.predict_set(proba=P_te)[np.arange(1500), y_te].mean()
    assert cov_exact >= 0.88

    # MLLS estimated weights from unlabeled P_te recover coverage without knowing priors_tgt!
    ls_mlls = pc.LabelShiftConformalClassifier(alpha=0.1, score="lac", class_weights="mlls")
    ls_mlls.calibrate(proba=P_cal, y=y_cal)
    cov_mlls = ls_mlls.predict_set(proba=P_te)[np.arange(1500), y_te].mean()
    assert cov_mlls >= 0.87
    assert cov_mlls > naive_cov + 0.03
    assert ls_mlls.estimated_weights_[1] > 4.0  # accurately detected ~7x jump

    # Pickle round-trip
    rt = pickle.loads(pickle.dumps(ls_mlls))
    np.testing.assert_array_equal(rt.predict_set(proba=P_te[:25]), ls_mlls.predict_set(proba=P_te[:25]))
