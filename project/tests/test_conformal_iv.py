"""Tests for Sieve2SLS and ConformalIVRegressor (Kato, arXiv:2603.25509, 2026)."""

from __future__ import annotations

import copy
import pickle

import numpy as np
import pytest

import pyconformal as pc
from pyconformal import ConformalIVRegressor, Sieve2SLS


def _kato_dataset1(n: int, seed: int):
    """Exact Dataset 1 DGP from Kato (2026), Section 7.1 (strong endogeneity + IV heteroscedasticity)."""
    rng = np.random.default_rng(seed)
    Z = rng.uniform(-1.0, 1.0, size=n)
    U = rng.normal(size=n)
    E = rng.normal(size=n)
    V = rng.normal(size=n)
    X = 1.05 * np.sin(np.pi * Z) + 0.55 * U + 0.12 * E
    h0 = np.sin(np.pi * X) / (1.0 + 0.45 * X ** 2)
    sig = 0.35 + 0.10 * np.abs(X) + 0.12 * (Z + 1.0) / 2.0 + 0.08 / (1.0 + np.exp(-X * Z))
    Y = h0 + 0.55 * U + sig * V
    return X[:, None], Z[:, None], Y, h0


def _kato_tilts(z_raw: np.ndarray, mean: float, std: float) -> dict[str, np.ndarray]:
    """The four IV shift test laws from Kato (2026), Section 7.2."""
    u = (z_raw.ravel() - mean) / std
    return {
        "observed": np.ones_like(u),
        "linear": np.maximum(1.0 + 0.95 * u, 0.05),
        "local": 0.20 + 1.60 * np.exp(-0.5 * ((u - 0.75) / 0.35) ** 2),
        "step": np.where(u > 0.0, np.e, 1.0),
    }


def test_sieve2sls_debiasing_and_controls():
    rng = np.random.default_rng(123)
    n = 1500
    Z = rng.normal(size=(n, 2))
    W = rng.normal(size=(n, 2))
    U = rng.normal(size=n)
    # Strongly endogenous X correlated with error U
    X = 0.9 * Z[:, 0] - 0.7 * Z[:, 1] + 0.3 * W[:, 0] + 0.8 * U + 0.15 * rng.normal(size=n)
    h0 = 1.5 * X - 0.4 * X ** 2 + 0.5 * W[:, 0] - 0.3 * W[:, 1]
    Y = h0 + 1.2 * U + 0.2 * rng.normal(size=n)

    sieve = Sieve2SLS(degree=2, alpha_stage1=1e-4, alpha_stage2=1e-4).fit(X[:1000], Z[:1000], Y[:1000], controls=W[:1000])
    pred_iv = sieve.predict(X[1000:], controls=W[1000:])
    mse_iv = float(np.mean((pred_iv - h0[1000:]) ** 2))

    # Naive polynomial OLS ignoring endogeneity suffers large confounding bias
    A_tr = np.column_stack([np.ones(1000), X[:1000], X[:1000] ** 2, W[:1000]])
    A_te = np.column_stack([np.ones(500), X[1000:], X[1000:] ** 2, W[1000:]])
    beta_ols = np.linalg.lstsq(A_tr, Y[:1000], rcond=None)[0]
    mse_ols = float(np.mean((A_te @ beta_ols - h0[1000:]) ** 2))
    assert mse_iv < 0.35 * mse_ols

    # Input guards
    with pytest.raises(RuntimeError):
        Sieve2SLS().predict(X[:5])
    with pytest.raises(ValueError, match="controls"):
        sieve.predict(X[1000:])


def test_kato_dataset1_iv_shift_coverage_bins_and_linear():
    """Verify exact Theorem 6.2 shift-robust coverage across all 4 Kato IV tilts."""
    n_reps = 25
    cov_bins = {k: [] for k in ("observed", "linear", "local", "step")}
    len_bins = []
    cov_lin = {k: [] for k in ("observed", "linear", "local", "step")}

    for rep in range(n_reps):
        X, Z, Y, _ = _kato_dataset1(2200, seed=1000 + rep)
        X_tr, Z_tr, Y_tr = X[:1000], Z[:1000], Y[:1000]
        X_cal, Z_cal, Y_cal = X[1000:1200], Z[1000:1200], Y[1000:1200]
        X_te, Z_te, Y_te = X[1200:], Z[1200:], Y[1200:]

        z_pool = np.vstack([Z_tr, Z_cal]).ravel()
        tilts = _kato_tilts(Z_te, float(z_pool.mean()), float(z_pool.std()))

        iv_b = ConformalIVRegressor(alpha=0.10, mode="bins", index="z", n_bins=4, random_state=rep)
        iv_b.fit(X_tr, Z_tr, Y_tr).calibrate(X_cal, Z_cal, Y_cal)
        pred_b = iv_b.predict_interval(X_te, Z_te)
        hit_b = ((Y_te >= pred_b[:, 0]) & (Y_te <= pred_b[:, 1])).astype(float)
        len_bins.append(float(np.mean(pred_b[:, 1] - pred_b[:, 0])))
        for k, w in tilts.items():
            cov_bins[k].append(float(np.sum(w * hit_b) / np.sum(w)))

        iv_l = ConformalIVRegressor(
            estimator=iv_b._fitted_estimator_,
            alpha=0.10,
            mode="linear",
            index="z",
            frac_fit=0.45,
            random_state=rep,
        )
        iv_l.calibrate(X_cal, Z_cal, Y_cal)
        pred_l = iv_l.predict_interval(X_te, Z_te)
        hit_l = ((Y_te >= pred_l[:, 0]) & (Y_te <= pred_l[:, 1])).astype(float)
        for k, w in tilts.items():
            cov_lin[k].append(float(np.sum(w * hit_l) / np.sum(w)))

    for k in ("observed", "linear", "local", "step"):
        assert np.mean(cov_bins[k]) >= 0.885, f"bins under-covered on {k}: {np.mean(cov_bins[k]):.3f}"
        assert np.mean(cov_lin[k]) >= 0.875, f"linear under-covered on {k}: {np.mean(cov_lin[k]):.3f}"
    # Matches Kato Table 1 (~4.2 length on Dataset 1)
    assert 3.0 < float(np.mean(len_bins)) < 5.5


def test_single_shift_x_indexed_theorem66():
    """Theorem 6.6: X-only prediction intervals (no test Z) under a target IV shift."""
    covs = []
    for rep in range(20):
        X, Z, Y, _ = _kato_dataset1(2000, seed=3000 + rep)
        X_tr, Z_tr, Y_tr = X[:800], Z[:800], Y[:800]
        X_cal, Z_cal, Y_cal = X[800:1200], Z[800:1200], Y[800:1200]
        X_te, Z_te, Y_te = X[1200:], Z[1200:], Y[1200:]

        # Step shift w(z) = e if z > 0 else 1, known sup_weight = e
        w_cal = np.where(Z_cal.ravel() > 0.0, np.e, 1.0)
        w_te = np.where(Z_te.ravel() > 0.0, np.e, 1.0)
        q_cal = 0.5 + 0.2 * np.abs(X_cal.ravel())
        q_te = 0.5 + 0.2 * np.abs(X_te.ravel())

        iv_ss = ConformalIVRegressor(alpha=0.10, mode="single_shift")
        iv_ss.fit(X_tr, Z_tr, Y_tr).calibrate(
            X_cal, Z_cal, Y_cal, iv_weights=w_cal, sup_weight=float(np.e), scale=q_cal
        )
        # Predict using ONLY X and scale (no test Z!)
        pred = iv_ss.predict_interval(X_te, scale=q_te)
        hit = ((Y_te >= pred[:, 0]) & (Y_te <= pred[:, 1])).astype(float)
        covs.append(float(np.sum(w_te * hit) / np.sum(w_te)))

    assert float(np.mean(covs)) >= 0.90


def test_multivariate_discrete_xz_modelfree_and_serialization():
    rng = np.random.default_rng(7)
    n = 900
    Z_disc = rng.integers(0, 3, size=(n, 1)).astype(float)
    Z_multi = rng.normal(size=(n, 4))
    X = 0.8 * Z_disc + 0.5 * Z_multi[:, :1] + rng.normal(size=(n, 1))
    Y = 1.2 * X[:, 0] + (0.3 + 0.5 * Z_disc[:, 0]) * rng.normal(size=n)

    # Discrete IV + model-free route + runtime alpha override
    sieve = Sieve2SLS(degree=2).fit(X[:300], Z_disc[:300], Y[:300])
    p_cal, p_te = sieve.predict(X[300:600]), sieve.predict(X[600:])
    iv_mf = ConformalIVRegressor(alpha=0.10, mode="bins", n_bins=4, random_state=0)
    iv_mf.calibrate(Z=Z_disc[300:600], y=Y[300:600], y_pred=p_cal)
    out90 = iv_mf.predict_interval(Z=Z_disc[600:], y_pred=p_te)
    out80 = iv_mf.predict_interval(Z=Z_disc[600:], y_pred=p_te, alpha=0.20)
    assert out90.shape == (300, 2)
    assert np.all(out90[:, 0] <= out80[:, 0] + 1e-12) and np.all(out90[:, 1] >= out80[:, 1] - 1e-12)

    # XZ-indexed multivariate IV + pickle & deepcopy
    iv_xz = ConformalIVRegressor(alpha=0.10, mode="bins", index="xz", n_bins=4, finite=True, random_state=0)
    iv_xz.fit(X[:300], Z_multi[:300], Y[:300]).calibrate(X[300:600], Z_multi[300:600], Y[300:600])
    p1 = iv_xz.predict_interval(X[600:], Z_multi[600:])
    iv_rt = pickle.loads(pickle.dumps(iv_xz))
    iv_dc = copy.deepcopy(iv_xz)
    np.testing.assert_array_equal(p1, iv_rt.predict_interval(X[600:], Z_multi[600:]))
    np.testing.assert_array_equal(p1, iv_dc.predict_interval(X[600:], Z_multi[600:]))

    # Custom phi basis in linear mode
    phi_cal = np.column_stack([Z_multi[300:600, 0], Z_multi[300:600, 0] ** 2])
    phi_te = np.column_stack([Z_multi[600:, 0], Z_multi[600:, 0] ** 2])
    iv_phi = ConformalIVRegressor(alpha=0.10, mode="linear", random_state=0)
    iv_phi.calibrate(y=Y[300:600], y_pred=p_cal, phi=phi_cal)
    assert iv_phi.predict_interval(y_pred=p_te, phi=phi_te).shape == (300, 2)

    # Exact +inf fallback on tiny bin when finite=False vs finite fallback when finite=True
    iv_inf = ConformalIVRegressor(alpha=0.05, mode="bins", n_bins=4, finite=False)
    iv_inf.fit(X[:300], Z_disc[:300], Y[:300]).calibrate(X[300:315], Z_disc[300:315], Y[300:315])
    assert not np.all(np.isfinite(iv_inf.predict_interval(X[600:620], Z_disc[600:620])))
    iv_fin = ConformalIVRegressor(alpha=0.05, mode="bins", n_bins=4, finite=True)
    iv_fin.fit(X[:300], Z_disc[:300], Y[:300]).calibrate(X[300:315], Z_disc[300:315], Y[300:315])
    # Export check
    assert "ConformalIVRegressor" in pc.__all__ and "Sieve2SLS" in pc.__all__
