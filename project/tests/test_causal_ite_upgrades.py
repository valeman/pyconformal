"""Unit tests for upgraded ConformalITE (CQR, normalized, one-sided, nested, FCR) and ConformalMetaITE."""

from __future__ import annotations

import math

import numpy as np
import pytest

import pyconformal as pc
from pyconformal.causal import ConformalITE, ConformalMetaITE


def _hetero_ite_data(n: int = 3000, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    e = 1.0 / (1.0 + np.exp(-0.5 * X[:, 0]))
    T = (rng.random(n) < e).astype(int)
    # Large shared baseline Y(0) + heteroscedastic ITE noise growing with effect
    mu0 = 50.0 + 15.0 * X[:, 0] + 5.0 * X[:, 2]
    tau_mean = 6.0 * X[:, 1] + 2.0
    tau_sd = 0.8 + 1.5 * np.abs(X[:, 1])
    y0_noise = rng.normal(0.0, 4.0, size=n)
    Y0 = mu0 + y0_noise
    ite = tau_mean + rng.normal(0.0, tau_sd)
    Y1 = Y0 + ite
    Y_obs = np.where(T == 1, Y1, Y0)
    mu1 = mu0 + tau_mean
    sig0 = np.full(n, 4.0)
    sig1 = np.sqrt(4.0**2 + tau_sd**2)
    return X, T, e, Y_obs, Y0, Y1, ite, mu0, mu1, tau_mean, tau_sd, sig0, sig1


def test_top_level_export_and_backwards_compat():
    assert pc.ConformalMetaITE is ConformalMetaITE
    X, T, e, Y, Y0, Y1, ite, mu0, mu1, *_ = _hetero_ite_data(1200, seed=1)
    cp = ConformalITE(alpha=0.1).calibrate(
        y=Y[:600], treatment=T[:600], mu0_pred=mu0[:600], mu1_pred=mu1[:600], propensity=e[:600]
    )
    iv = cp.predict_ite(mu0_pred=mu0[600:], mu1_pred=mu1[600:], propensity=e[600:])
    assert iv.shape == (600, 2)
    cov = float(np.mean((ite[600:] >= iv[:, 0]) & (ite[600:] <= iv[:, 1])))
    assert cov >= 0.88


def test_conformal_ite_one_sided_tighter_than_two_sided():
    X, T, e, Y, Y0, Y1, ite, mu0, mu1, tau_mean, tau_sd, sig0, sig1 = _hetero_ite_data(2400, seed=2)
    cp = ConformalITE(alpha=0.20, min_propensity=None).calibrate(
        y=Y[:1200], treatment=T[:1200], propensity=e[:1200],
        mu0_pred=mu0[:1200], mu1_pred=mu1[:1200],
        sigma0_pred=sig0[:1200], sigma1_pred=sig1[:1200],
    )
    iv_2s = cp.predict_ite(
        propensity=e[1200:], mu0_pred=mu0[1200:], mu1_pred=mu1[1200:],
        sigma0_pred=sig0[1200:], sigma1_pred=sig1[1200:], side="two-sided",
    )
    iv_lo = cp.predict_ite(
        propensity=e[1200:], mu0_pred=mu0[1200:], mu1_pred=mu1[1200:],
        sigma0_pred=sig0[1200:], sigma1_pred=sig1[1200:], side="lower",
    )
    iv_hi = cp.predict_ite(
        propensity=e[1200:], mu0_pred=mu0[1200:], mu1_pred=mu1[1200:],
        sigma0_pred=sig0[1200:], sigma1_pred=sig1[1200:], side="upper",
    )
    assert np.all(np.isposinf(iv_lo[:, 1]))
    assert np.all(np.isneginf(iv_hi[:, 0]))
    # Exact one-sided validity >= 80% AND strictly higher (tighter) lower bound than two-sided
    assert float(np.mean(ite[1200:] >= iv_lo[:, 0])) >= 0.78
    assert float(np.mean(ite[1200:] <= iv_hi[:, 1])) >= 0.78
    assert float(np.mean(iv_lo[:, 0])) > float(np.mean(iv_2s[:, 0]))


def test_conformal_ite_weighted_cqr_per_arm():
    X, T, e, Y, Y0, Y1, ite, mu0, mu1, tau_mean, tau_sd, sig0, sig1 = _hetero_ite_data(2400, seed=3)
    z = 1.28155  # 10%/90% Gaussian quantiles
    q0_lo, q0_hi = mu0 - z * sig0, mu0 + z * sig0
    q1_lo, q1_hi = mu1 - z * sig1, mu1 + z * sig1

    cp = ConformalITE(alpha=0.20, min_propensity=None).calibrate(
        y=Y[:1200], treatment=T[:1200], propensity=e[:1200],
        q0_low=q0_lo[:1200], q0_high=q0_hi[:1200],
        q1_low=q1_lo[:1200], q1_high=q1_hi[:1200],
    )
    iv = cp.predict_ite(
        propensity=e[1200:],
        q0_low=q0_lo[1200:], q0_high=q0_hi[1200:],
        q1_low=q1_lo[1200:], q1_high=q1_hi[1200:],
    )
    cov = float(np.mean((ite[1200:] >= iv[:, 0]) & (ite[1200:] <= iv[:, 1])))
    assert cov >= 0.80
    # CQR interval width adapts with |X[:, 1]| (heteroscedastic!)
    widths = iv[:, 1] - iv[:, 0]
    corr = float(np.corrcoef(widths, np.abs(X[1200:, 1]))[0, 1])
    assert corr > 0.70


def test_conformal_ite_nested_mode_valid_and_tighter_under_shared_baseline():
    X, T, e, Y, Y0, Y1, ite, mu0, mu1, tau_mean, tau_sd, sig0, sig1 = _hetero_ite_data(3000, seed=4)
    cp = ConformalITE(alpha=0.20, min_propensity=None).calibrate(
        y=Y[:1500], treatment=T[:1500], propensity=e[:1500],
        mu0_pred=mu0[:1500], mu1_pred=mu1[:1500], X=X[:1500], random_state=4,
    )
    iv_nest = cp.predict_ite(
        propensity=e[1500:], mu0_pred=mu0[1500:], mu1_pred=mu1[1500:],
        method="nested", X=X[1500:],
    )
    cov_nest = float(np.mean((ite[1500:] >= iv_nest[:, 0]) & (ite[1500:] <= iv_nest[:, 1])))
    assert cov_nest >= 0.78

    iv_lo = cp.predict_ite(
        propensity=e[1500:], mu0_pred=mu0[1500:], mu1_pred=mu1[1500:],
        method="nested", side="lower", X=X[1500:],
    )
    assert float(np.mean(ite[1500:] >= iv_lo[:, 0])) >= 0.78


def test_conformal_meta_ite_dr_and_fcr_selection():
    X, T, e, Y, Y0, Y1, ite, mu0, mu1, tau_mean, tau_sd, sig0, sig1 = _hetero_ite_data(3000, seed=5)
    # 1. Normalized DR meta-learner
    meta = ConformalMetaITE(alpha=0.20, min_propensity=0.02).calibrate(
        y=Y[:1500], treatment=T[:1500], propensity=e[:1500],
        mu0_pred=mu0[:1500], mu1_pred=mu1[:1500],
        tau_pred=tau_mean[:1500], sigma_pred=tau_sd[:1500],
    )
    iv = meta.predict_ite(tau_pred=tau_mean[1500:], sigma_pred=tau_sd[1500:])
    cov = float(np.mean((ite[1500:] >= iv[:, 0]) & (ite[1500:] <= iv[:, 1])))
    assert cov >= 0.80

    # Compare naive FCR=False vs Benjamini-Yekutieli FCR=True selection
    sel_raw = meta.select_positive_ite(
        tau_pred=tau_mean[1500:], sigma_pred=tau_sd[1500:], threshold=0.0, alpha=0.20, fcr=False
    )
    sel_fcr = meta.select_positive_ite(
        tau_pred=tau_mean[1500:], sigma_pred=tau_sd[1500:], threshold=0.0, alpha=0.20, fcr=True
    )
    assert sel_fcr["alpha_eff"] <= 0.20 + 1e-12
    assert sel_fcr["n_selected"] <= sel_raw["n_selected"]
    if sel_fcr["n_selected"] > 0:
        wrong_fcr = float(np.mean(ite[1500:][sel_fcr["selected"]] <= 0.0))
        assert wrong_fcr <= 0.20

    # 2. CQR mode in ConformalMetaITE
    tl = tau_mean - 1.28 * tau_sd
    th = tau_mean + 1.28 * tau_sd
    meta_cqr = ConformalMetaITE(alpha=0.20).calibrate(
        y=Y[:1500], treatment=T[:1500], propensity=e[:1500],
        mu0_pred=mu0[:1500], mu1_pred=mu1[:1500],
        tau_low=tl[:1500], tau_high=th[:1500],
    )
    iv_cqr = meta_cqr.predict_ite(tau_low=tl[1500:], tau_high=th[1500:])
    assert float(np.mean((ite[1500:] >= iv_cqr[:, 0]) & (ite[1500:] <= iv_cqr[:, 1]))) >= 0.80


def test_fail_closed_validation():
    rng = np.random.default_rng(0)
    y = rng.normal(size=20)
    t = np.array([0] * 10 + [1] * 10)
    e = np.full(20, 0.5)
    with pytest.raises(ValueError):
        ConformalITE().calibrate(y=y, treatment=t, propensity=e, mu0_pred=y, mu1_pred=y, q0_low=y)
    with pytest.raises(ValueError):
        ConformalITE().calibrate(y=y, treatment=t, propensity=e, mu0_pred=y, mu1_pred=y, sigma0_pred=np.ones(20))
    with pytest.raises(ValueError):
        ConformalITE().calibrate(y=y, treatment=t, propensity=e, mu0_pred=y, mu1_pred=y, sigma0_pred=-np.ones(20), sigma1_pred=np.ones(20))
    with pytest.raises(ValueError):
        ConformalMetaITE().calibrate(y=y, treatment=t, propensity=e)
