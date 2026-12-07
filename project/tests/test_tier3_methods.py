"""Tests for Tier 3 methods: GraphConformalClassifier (DAPS & CF-GNN) and
FullConformalRegressor (exact Burnaev-Vovk transductive full CP)."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import pyconformal as pc
import pyconformal.full as full_mod
import pyconformal.graph as graph_mod


def _make_homophilic_sbm_graph(n_per_class=250, K=4, seed=42):
    """Stochastic block model with strong intra-class homophily and noisy node logits."""
    rng = np.random.default_rng(seed)
    N = n_per_class * K
    y = np.repeat(np.arange(K), n_per_class)
    src_list, dst_list = [], []
    # 8 intra-class edges and 1 inter-class edge per node on average
    for i in range(N):
        same = np.flatnonzero(y == y[i])
        diff = np.flatnonzero(y != y[i])
        nb_same = rng.choice(same, size=8, replace=False)
        nb_diff = rng.choice(diff, size=1, replace=False)
        for nb in np.concatenate([nb_same, nb_diff]):
            if nb != i:
                src_list.append(i)
                dst_list.append(int(nb))
    edge_index = np.vstack([src_list, dst_list])
    # Noisy node-level logits (GNN before smoothing)
    logits = rng.normal(0.0, 1.3, size=(N, K))
    logits[np.arange(N), y] += 1.6
    logits -= logits.max(axis=1, keepdims=True)
    P = np.exp(logits)
    P /= P.sum(axis=1, keepdims=True)
    return P, edge_index, y


def test_graph_conformal_daps_and_cfgnn_coverage_and_efficiency():
    P, edge_index, y = _make_homophilic_sbm_graph(n_per_class=250, K=4, seed=7)
    N = P.shape[0]
    rng = np.random.default_rng(7)
    perm = rng.permutation(N)
    cal_idx, te_idx = perm[:500], perm[500:]

    # Baseline plain split CP (lam=0)
    base = pc.GraphConformalClassifier(alpha=0.10, method="daps", score="aps", lam=0.0, random_state=0)
    base.calibrate(proba=P, edge_index=edge_index, cal_idx=cal_idx, y_cal=y[cal_idx])
    sets_base = base.predict_set(te_idx)
    cov_base = sets_base[np.arange(te_idx.size), y[te_idx]].mean()
    sz_base = sets_base.sum(axis=1).mean()
    assert cov_base >= 0.87

    # DAPS & CF-GNN should maintain ~90% coverage with significantly smaller sets on homophilic graph
    for method in ("daps", "cfgnn"):
        gc = pc.GraphConformalClassifier(alpha=0.10, method=method, score="aps", lam=0.6, n_hops=2, random_state=0)
        gc.calibrate(proba=P, edge_index=edge_index, cal_idx=cal_idx, y_cal=y[cal_idx])
        sets = gc.predict_set(te_idx)
        cov = sets[np.arange(te_idx.size), y[te_idx]].mean()
        sz = sets.sum(axis=1).mean()
        assert cov >= 0.87
        assert sz < sz_base * 0.85

        # Multi-alpha output & pickle round-trip
        sets_multi = gc.predict_set(te_idx[:20], alpha=[0.05, 0.2])
        assert sets_multi.shape == (20, 4, 2)
        rt = pickle.loads(pickle.dumps(gc))
        np.testing.assert_array_equal(rt.predict_set(te_idx[:20]), sets[:20])


def test_graph_conformal_numba_numpy_parity():
    P, edge_index, y = _make_homophilic_sbm_graph(n_per_class=60, K=3, seed=3)
    cal_idx = np.arange(0, 90)
    te_idx = np.arange(90, 180)
    orig = graph_mod._HAVE_NUMBA
    try:
        m1 = pc.GraphConformalClassifier(alpha=0.1, method="daps", score="lac", lam=0.5, n_hops=2).calibrate(
            proba=P, edge_index=edge_index, cal_idx=cal_idx, y_cal=y[cal_idx]
        )
        s1 = m1.predict_set(te_idx)
        graph_mod._HAVE_NUMBA = False
        m2 = pc.GraphConformalClassifier(alpha=0.1, method="daps", score="lac", lam=0.5, n_hops=2).calibrate(
            proba=P, edge_index=edge_index, cal_idx=cal_idx, y_cal=y[cal_idx]
        )
        s2 = m2.predict_set(te_idx)
        np.testing.assert_array_equal(s1, s2)
    finally:
        graph_mod._HAVE_NUMBA = orig


def test_full_conformal_regressor_matches_brute_force_refit_exactly():
    """Verify closed-form Burnaev-Vovk Sherman-Morrison intervals agree with
    brute-force ridge refitting on a dense y-grid."""
    rng = np.random.default_rng(11)
    n, d = 40, 3
    X_tr = rng.normal(size=(n, d))
    y_tr = 2.0 * X_tr[:, 0] - 1.5 * X_tr[:, 1] + 0.7 * rng.normal(size=n)
    X_te = rng.normal(size=(5, d))

    lam = 1.5
    alpha = 0.10
    fc = pc.FullConformalRegressor(alpha=alpha, lam=lam, fit_intercept=True).fit(X_tr, y_tr)
    iv = fc.predict_interval(X_te)

    # Brute-force check on a dense grid for test point 0
    x0 = X_te[0]
    Z_aug = np.vstack([np.column_stack([X_tr, np.ones(n)]), np.append(x0, 1.0)])
    pen = np.eye(d + 1) * lam
    pen[-1, -1] = 0.0
    H = Z_aug @ np.linalg.inv(Z_aug.T @ Z_aug + pen) @ Z_aug.T
    I_minus_H = np.eye(n + 1) - H

    # Check interior and exterior points around [iv[0, 0], iv[0, 1]]
    lo, hi = iv[0, 0], iv[0, 1]
    assert np.isfinite(lo) and np.isfinite(hi) and lo < hi
    for y_cand, expect_in in [(0.5 * (lo + hi), True), (lo + 1e-4, True), (hi - 1e-4, True), (lo - 1e-3, False), (hi + 1e-3, False)]:
        y_aug = np.append(y_tr, y_cand)
        res = np.abs(I_minus_H @ y_aug)
        pval = np.mean(res >= res[-1] - 1e-12)
        assert (pval > alpha) == expect_in


def test_full_conformal_coverage_and_numba_numpy_parity():
    rng = np.random.default_rng(21)
    # Monte Carlo check on small-sample exchangeable regression (n=30, zero split!)
    hits = []
    for rep in range(120):
        X = rng.normal(size=(31, 3))
        y = 1.5 * X[:, 0] - X[:, 1] + rng.normal(size=31)
        iv = pc.FullConformalRegressor(alpha=0.10, lam=1.0).fit(X[:30], y[:30]).predict_interval(X[30:31])
        hits.append(bool(iv[0, 0] <= y[30] <= iv[0, 1]))
    assert np.mean(hits) >= 0.85

    # Numba == NumPy parity & pickle
    X = rng.normal(size=(80, 4))
    y = X @ np.array([2.0, -1.0, 0.5, 0.0]) + rng.normal(size=80)
    X_te = rng.normal(size=(25, 4))
    orig = full_mod._HAVE_NUMBA
    try:
        m1 = pc.FullConformalRegressor(alpha=0.10, lam=0.5).fit(X, y)
        iv1 = m1.predict_interval(X_te, alpha=[0.05, 0.1, 0.2])
        full_mod._HAVE_NUMBA = False
        m2 = pc.FullConformalRegressor(alpha=0.10, lam=0.5).fit(X, y)
        iv2 = m2.predict_interval(X_te, alpha=[0.05, 0.1, 0.2])
        np.testing.assert_allclose(iv1, iv2, atol=1e-11)
        rt = pickle.loads(pickle.dumps(m1))
        np.testing.assert_allclose(rt.predict_interval(X_te, alpha=[0.05, 0.1, 0.2]), iv1, atol=1e-12)
    finally:
        full_mod._HAVE_NUMBA = orig
