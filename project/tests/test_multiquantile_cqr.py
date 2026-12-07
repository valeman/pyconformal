"""Tests for ConformalizedMultiQuantileRegressor (Multi-Quantile CQR)."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import pyconformal as pc
import pyconformal.quantile as q_mod


def _make_heteroscedastic_data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2.0, 2.0, size=(n, 3))
    mu = np.sin(X[:, 0]) + 0.5 * X[:, 1]
    sigma = 0.25 + 0.75 * np.abs(X[:, 0])
    y = mu + sigma * rng.normal(size=n)
    return X, y


def test_multiquantile_cqr_matches_per_level_loop_exactly():
    """With enforce_monotonicity=False, matches a manual loop over
    ConformalizedQuantileRegressor to floating-point precision."""
    rng = np.random.default_rng(42)
    n_cal, n_te = 1200, 1200
    alphas = [0.05, 0.10, 0.20, 0.40, 0.60]
    levels = np.array(sorted({round(a / 2, 12) for a in alphas} | {round(1 - a / 2, 12) for a in alphas}))
    # Deliberately under-dispersed synthetic quantiles (so CQR must widen them)
    z = np.array([-1.2, -1.0, -0.8, -0.5, -0.3, 0.3, 0.5, 0.8, 1.0, 1.2])
    y_all = rng.normal(0.0, 2.0, size=n_cal + n_te)
    Q_all = np.tile(z, (n_cal + n_te, 1)) + rng.normal(0.0, 0.1, size=(n_cal + n_te, len(levels)))

    for sym in (True, False):
        mq = pc.ConformalizedMultiQuantileRegressor(
            alpha=alphas, symmetric=sym, enforce_monotonicity=False
        ).calibrate(multiquantiles=Q_all[:n_cal], y=y_all[:n_cal])
        iv_mq = mq.predict_interval(multiquantiles=Q_all[n_cal:])
        iv_dict = mq.predict_interval(multiquantiles=Q_all[n_cal:], as_dict=True)
        assert iv_mq.shape == (n_te, 2, len(alphas))

        for k, a in enumerate(alphas):
            i_lo = int(np.argmin(np.abs(levels - a / 2)))
            i_hi = int(np.argmin(np.abs(levels - (1 - a / 2))))
            cqr = pc.ConformalizedQuantileRegressor(alpha=a, symmetric=sym).calibrate(
                quantiles=Q_all[:n_cal, [i_lo, i_hi]], y=y_all[:n_cal]
            )
            iv_ref = cqr.predict_interval(quantiles=Q_all[n_cal:, [i_lo, i_hi]])
            np.testing.assert_allclose(iv_mq[:, :, k], iv_ref, atol=1e-12)
            np.testing.assert_allclose(iv_dict[a], iv_ref, atol=1e-12)
            cov = ((y_all[n_cal:] >= iv_mq[:, 0, k]) & (y_all[n_cal:] <= iv_mq[:, 1, k])).mean()
            assert cov >= (1.0 - a) - 0.04


def test_multiquantile_cqr_dict_input_and_monotonicity():
    """Supports Stephane Degeye's competition dict {alpha: (n, 2)} input & output
    and guarantees non-crossing quantiles when enforce_monotonicity=True."""
    rng = np.random.default_rng(7)
    n_cal, n_te = 600, 300
    alphas = [0.1, 0.2, 0.5]
    y_cal = rng.normal(size=n_cal)
    # Create intentionally noisy/crossing raw intervals
    d_cal = {
        0.1: np.column_stack([rng.normal(-0.8, 0.3, n_cal), rng.normal(0.8, 0.3, n_cal)]),
        0.2: np.column_stack([rng.normal(-0.9, 0.3, n_cal), rng.normal(0.7, 0.3, n_cal)]),
        0.5: np.column_stack([rng.normal(-0.3, 0.3, n_cal), rng.normal(0.3, 0.3, n_cal)]),
    }
    d_te = {
        0.1: np.column_stack([rng.normal(-0.8, 0.3, n_te), rng.normal(0.8, 0.3, n_te)]),
        0.2: np.column_stack([rng.normal(-0.9, 0.3, n_te), rng.normal(0.7, 0.3, n_te)]),
        0.5: np.column_stack([rng.normal(-0.3, 0.3, n_te), rng.normal(0.3, 0.3, n_te)]),
    }

    mq = pc.ConformalizedMultiQuantileRegressor(alpha=alphas, enforce_monotonicity=True)
    mq.calibrate(multiquantiles=d_cal, y=y_cal)
    Q_te = mq.predict_quantiles(multiquantiles=d_te)
    assert Q_te.shape == (n_te, 6)
    # Strict non-crossing across all columns
    assert np.all(np.diff(Q_te, axis=1) >= -1e-12)
    out_dict = mq.predict_interval(multiquantiles=d_te, as_dict=True)
    assert set(out_dict.keys()) == set(alphas)
    # Nested intervals: wider nominal coverage (smaller alpha) contains narrower interval
    assert np.all(out_dict[0.1][:, 0] <= out_dict[0.2][:, 0] + 1e-12)
    assert np.all(out_dict[0.1][:, 1] >= out_dict[0.2][:, 1] - 1e-12)


def test_multiquantile_cqr_with_quantile_forest_and_median():
    """End-to-end fit + calibrate + predict_quantiles with built-in QuantileForest
    and an explicit 9-quantile grid including the 0.5 median."""
    X, y = _make_heteroscedastic_data(n=1800, seed=11)
    alphas = [0.1, 0.2, 0.4, 0.6, 0.8]
    qlevels = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    qf = pc.QuantileForest(n_estimators=40, min_samples_leaf=8, random_state=0)
    mq = pc.ConformalizedMultiQuantileRegressor(
        qf, alpha=alphas, quantile_levels=qlevels, enforce_monotonicity=True
    )
    mq.fit(X[:600], y[:600]).calibrate(X[600:1200], y[600:1200])
    Q_cal = mq.predict_quantiles(X[1200:])
    assert Q_cal.shape == (600, len(qlevels))
    assert np.all(np.diff(Q_cal, axis=1) >= -1e-12)

    iv = mq.predict_interval(X[1200:])
    assert iv.shape == (600, 2, len(alphas))
    for k, a in enumerate(alphas):
        cov = ((y[1200:] >= iv[:, 0, k]) & (y[1200:] <= iv[:, 1, k])).mean()
        assert abs(cov - (1.0 - a)) < 0.06

    # Pickle round-trip
    rt = pickle.loads(pickle.dumps(mq))
    np.testing.assert_allclose(rt.predict_quantiles(X[1200:1250]), Q_cal[:50], atol=1e-12)


def test_multiquantile_cqr_numba_numpy_parity():
    rng = np.random.default_rng(5)
    n_cal, n_te = 2000, 1500
    alphas = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
    K = 2 * len(alphas)
    Q_cal = np.sort(rng.normal(size=(n_cal, K)), axis=1)
    y_cal = rng.normal(0.0, 1.5, size=n_cal)
    Q_te = np.sort(rng.normal(size=(n_te, K)), axis=1)

    orig = q_mod.HAVE_NUMBA
    try:
        m1 = pc.ConformalizedMultiQuantileRegressor(alpha=alphas, enforce_monotonicity=True).calibrate(
            multiquantiles=Q_cal, y=y_cal
        )
        q1 = m1.predict_quantiles(multiquantiles=Q_te)
        q_mod.HAVE_NUMBA = False
        m2 = pc.ConformalizedMultiQuantileRegressor(alpha=alphas, enforce_monotonicity=True).calibrate(
            multiquantiles=Q_cal, y=y_cal
        )
        q2 = m2.predict_quantiles(multiquantiles=Q_te)
        np.testing.assert_allclose(q1, q2, atol=1e-12)
    finally:
        q_mod.HAVE_NUMBA = orig
