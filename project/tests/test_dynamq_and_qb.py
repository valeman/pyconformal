"""Tests for DynaMQ-CQR (OnlineMultiQuantileConformalRegressor),
QuantileBoostMondrianRegressor, RelevanceWeightedLocalizedRegressor,
and exact scale-relative affine equivariance of ConformalizedMultiQuantileRegressor.
"""

from __future__ import annotations

import numpy as np
import pytest

import pyconformal
from pyconformal import (
    ConformalizedMultiQuantileRegressor,
    DynaMQCQR,
    OnlineMultiQuantileConformalRegressor,
    QuantileBoostMondrianRegressor,
    RelevanceWeightedLocalizedRegressor,
)


def test_as_mqcqr_exact_affine_equivariance_small_scale():
    """Verify exact affine equivariance even when target scale is 1e-6 (scale-relative eps_k)."""
    rng = np.random.default_rng(7)
    taus = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    z = np.array([-1.64, -1.28, -0.67, 0.0, 0.67, 1.28, 1.64])
    n_cal, n_te = 300, 100
    loc = rng.normal(0.0, 1.0, n_cal + n_te)
    sig = rng.uniform(0.3, 2.0, n_cal + n_te)
    Q = loc[:, None] + sig[:, None] * z[None, :]
    y = loc + rng.normal(0.0, sig * 1.4)

    for a, b in [(1e-6, -2.5e-5), (1e5, 4200.0)]:
        m1 = ConformalizedMultiQuantileRegressor(
            alpha=(0.1, 0.2, 0.5), quantile_levels=taus, scale_mode="adaptive"
        )
        m1.calibrate(None, y[:n_cal], multiquantiles=Q[:n_cal])
        p1 = m1.predict_quantiles(None, multiquantiles=Q[n_cal:])

        m2 = ConformalizedMultiQuantileRegressor(
            alpha=(0.1, 0.2, 0.5), quantile_levels=taus, scale_mode="adaptive"
        )
        m2.calibrate(None, a * y[:n_cal] + b, multiquantiles=a * Q[:n_cal] + b)
        p2 = m2.predict_quantiles(None, multiquantiles=a * Q[n_cal:] + b)

        np.testing.assert_allclose(m2.scale_rhos_, m1.scale_rhos_, atol=1e-12)
        np.testing.assert_allclose(p2, a * p1 + b, rtol=1e-6, atol=abs(a) * 1e-6)


@pytest.mark.parametrize("mode", ["adaptive", "is_blend", "bounded_pid"])
def test_dynamq_cqr_causality_equivariance_spikes_and_coverage(mode: str):
    """Test DynaMQ-CQR bit-exact causality, affine equivariance, 25-sigma spike resilience,
    zero crossings, and dynamic tracking under distribution drift.
    """
    assert DynaMQCQR is OnlineMultiQuantileConformalRegressor
    rng = np.random.default_rng(123)
    taus = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
    z = np.array([-1.64, -1.28, -0.67, 0.0, 0.67, 1.28, 1.64])
    n_init, T = 120, 400
    t = np.arange(n_init + T, dtype=np.float64)
    drift = 2.0 * (t / (n_init + T))
    mu_hat = np.sin(2.0 * np.pi * t / 60.0)
    sig_hat = np.full(n_init + T, 0.6)
    Q = mu_hat[:, None] + sig_hat[:, None] * z[None, :] + rng.normal(0.0, 0.08, (n_init + T, 7))
    y = mu_hat + drift + rng.normal(0.0, 1.0 + 0.8 * (t / (n_init + T)))

    # 1. Bit-exact causality
    Q_pert = Q.copy()
    y_pert = y.copy()
    t_cut = 150
    y_pert[n_init + t_cut :] += 1e4
    Q_pert[n_init + t_cut + 1 :] -= 1e4

    m1 = DynaMQCQR(taus, mode=mode).fit_init(Q[:n_init], y[:n_init])
    p1 = m1.run(Q[n_init:], y[n_init:])
    m2 = DynaMQCQR(taus, mode=mode).fit_init(Q_pert[:n_init], y_pert[:n_init])
    p2 = m2.run(Q_pert[n_init:], y_pert[n_init:])
    np.testing.assert_array_equal(p1[: t_cut + 1], p2[: t_cut + 1])

    # 2. Zero crossings & valid coverage under drift
    assert np.all(np.isfinite(p1))
    assert np.all(np.diff(p1, axis=1) >= -1e-12)
    cov90 = float(np.mean((y[n_init:] >= p1[:, 0]) & (y[n_init:] <= p1[:, 6])))
    assert 0.84 <= cov90 <= 0.95, f"{mode} cov90={cov90:.3f}"

    # 3. Exact affine equivariance
    a, b = 7.3, -42.1
    m_aff = DynaMQCQR(taus, mode=mode).fit_init(a * Q[:n_init] + b, a * y[:n_init] + b)
    p_aff = m_aff.run(a * Q[n_init:] + b, a * y[n_init:] + b)
    rel_err = float(np.max(np.abs(p_aff - (a * p1 + b))) / np.std(a * p1 + b))
    assert rel_err < 1e-3, f"{mode} affine rel_err={rel_err:.3e}"

    # 4. 25-sigma isolated spike resilience
    Q_sp = rng.normal(0.0, 0.2, (360, 1)) + 0.1 * z[None, :]
    y_sp = Q_sp[:, 3] + rng.normal(0.0, 0.12, 360)
    for idx in (180, 210, 240):
        y_sp[idx] += 3.0
    m_sp = DynaMQCQR(taus, mode=mode).fit_init(Q_sp[:100], y_sp[:100])
    p_sp = m_sp.run(Q_sp[100:], y_sp[100:])
    pre_w = float(np.mean(p_sp[20:75, 6] - p_sp[20:75, 0]))
    rec_w = float(np.mean(p_sp[180:, 6] - p_sp[180:, 0]))
    assert rec_w / pre_w < 2.5


@pytest.mark.parametrize("cls", [QuantileBoostMondrianRegressor, RelevanceWeightedLocalizedRegressor])
def test_option_b_conditional_regressors_row_isolation_and_coverage(cls):
    """Test QuantileBoostMondrianRegressor & RelevanceWeightedLocalizedRegressor
    on sparse heteroscedastic data: row isolation, alpha override, and conditional improvement.
    """
    rng = np.random.default_rng(42)
    n_cal, n_te, d = 600, 800, 10
    X = rng.normal(0.0, 1.0, (n_cal + n_te, d))
    true_sig = 0.3 + 2.2 * (X[:, 0] > 0.3).astype(float)
    mu = 1.5 * X[:, 0] - 0.5 * X[:, 1]
    y = mu + rng.normal(0.0, true_sig)

    m = cls(alpha=0.10, random_state=42)
    m.calibrate(X[:n_cal], y[:n_cal], y_pred=mu[:n_cal])
    iv = m.predict_interval(X[n_cal:], y_pred=mu[n_cal:])
    assert iv.shape == (n_te, 2)
    assert np.all(np.isfinite(iv))
    assert np.all(iv[:, 0] <= iv[:, 1] + 1e-12)

    # Row-by-row isolation check (no test-batch leakage!)
    for i in range(5):
        iv_i = m.predict_interval(X[n_cal + i : n_cal + i + 1], y_pred=mu[n_cal + i : n_cal + i + 1])
        np.testing.assert_allclose(iv_i[0], iv[i], atol=1e-10)

    # Marginal and subgroup coverage on easy vs hard regime
    cov = (y[n_cal:] >= iv[:, 0]) & (y[n_cal:] <= iv[:, 1])
    assert 0.85 <= float(np.mean(cov)) <= 0.95
    hard = X[n_cal:, 0] > 0.3
    assert float(np.mean(cov[hard])) >= 0.80  # Split CP collapses to ~0.72 here!

    # alpha override works
    iv80 = m.predict_interval(X[n_cal:], y_pred=mu[n_cal:], alpha=0.20)
    assert float(np.mean(iv80[:, 1] - iv80[:, 0])) < float(np.mean(iv[:, 1] - iv[:, 0]))
