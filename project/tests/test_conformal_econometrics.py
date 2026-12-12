"""Tests for conformal econometrics & causal inference extensions:

- ConformalIVParameter & IVParameterResult (permutation, ar_robust, ar_exact)
- Sieve2SLS.predict_confidence_band & predict_elasticity_band
- ConformalSyntheticControl & SyntheticControlResult (sc, did, ridge)
- ConformalSensitivityITE (Jin, Ren & Candes 2023 MSM sensitivity bounds)
"""

from __future__ import annotations

import copy
import math
import pickle

import numpy as np
import pytest

import pyconformal as pc
import pyconformal.causal as causal_mod
from pyconformal.causal import _chi2_ppf, _fit_simplex_sc


# ---------------------------------------------------------------------------
# Pure-NumPy chi-squared quantile parity
# ---------------------------------------------------------------------------


def test_chi2_ppf_matches_scipy():
    stats = pytest.importorskip("scipy.stats")
    for df in (1, 2, 3, 5, 10, 25, 50):
        for alpha in (0.001, 0.01, 0.05, 0.10, 0.25):
            got = _chi2_ppf(1.0 - alpha, df)
            ref = float(stats.chi2.ppf(1.0 - alpha, df))
            assert abs(got - ref) < 1e-9, f"df={df}, alpha={alpha}: got={got}, ref={ref}"


# ---------------------------------------------------------------------------
# ConformalIVParameter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["permutation", "ar_robust", "ar_exact"])
def test_iv_parameter_strong_iv_recovers_beta_with_controls_and_collinear_z(method):
    rng = np.random.default_rng(123)
    n = 600
    W = rng.normal(size=(n, 2))
    Z_raw = rng.normal(size=(n, 2))
    # Add an exact collinear duplicate column to verify clean rank handling
    Z = np.column_stack([Z_raw, 2.0 * Z_raw[:, 0] - Z_raw[:, 1]])
    u = rng.normal(size=n)
    X = 0.8 * Z_raw[:, 0] + 0.5 * Z_raw[:, 1] + 0.4 * W[:, 0] + 0.7 * u + rng.normal(scale=0.3, size=n)
    beta_true = -1.75
    Y = beta_true * X + 0.6 * W[:, 0] - 0.5 * W[:, 1] + u + rng.normal(scale=0.3, size=n)

    est = pc.ConformalIVParameter(alpha=0.05, method=method, n_permutations=399, random_state=42)
    res = est.fit(X, Z, Y, controls=W)

    assert isinstance(res, pc.IVParameterResult)
    assert est.result_ is res
    assert res.method == method
    assert res.is_bounded
    assert not res.weak_iv
    assert res.first_stage_f > 50.0
    assert abs(res.estimate - beta_true) < 0.20
    assert res.ci[0] <= beta_true <= res.ci[1]
    assert res.p_value_zero < 0.01


@pytest.mark.parametrize("method", ["permutation", "ar_robust", "ar_exact"])
def test_iv_parameter_irrelevant_instrument_yields_unbounded_set(method):
    rng = np.random.default_rng(0)
    n = 250
    Z = rng.normal(size=n)
    u = rng.normal(size=n)
    # Zero relevance: explicitly orthogonalize Z against X so first-stage F ~ 0
    X = 0.8 * u + rng.normal(scale=0.5, size=n)
    zc = Z - Z.mean()
    xc = X - X.mean()
    Z = zc - (float(zc @ xc) / float(xc @ xc)) * xc
    Y = 2.0 * X + u + rng.normal(scale=0.5, size=n)

    res = pc.ConformalIVParameter(alpha=0.05, method=method, n_permutations=199, random_state=0).fit(X, Z, Y)
    assert res.weak_iv
    assert res.first_stage_f < 1.0
    assert not res.is_bounded
    assert any(not math.isfinite(lo) or not math.isfinite(hi) for lo, hi in res.segments)


def test_iv_parameter_weak_iv_heavy_tails_beats_wald():
    """Under weak IV (F ~ 2-3) and heavy-tailed t_3 errors, naive 2SLS Wald CIs
    collapse severely while ConformalIVParameter maintains nominal ~95% coverage."""
    beta_true = 1.5
    n_reps = 100
    cov_perm = 0
    cov_ar = 0
    cov_wald = 0

    for seed in range(n_reps):
        rng = np.random.default_rng(1000 + seed)
        n = 200
        Z = rng.normal(size=n)
        u = rng.standard_t(df=3, size=n)
        # Weak first stage (~F=2.5) + strong endogeneity
        X = 0.14 * Z + 0.85 * u + 0.3 * rng.normal(size=n)
        Y = beta_true * X + u + 0.3 * rng.normal(size=n)

        r_perm = pc.ConformalIVParameter(
            alpha=0.05, method="permutation", n_permutations=199, random_state=seed
        ).fit(X, Z, Y)
        r_ar = pc.ConformalIVParameter(alpha=0.05, method="ar_robust").fit(X, Z, Y)

        if any(lo <= beta_true <= hi for lo, hi in r_perm.segments):
            cov_perm += 1
        if any(lo <= beta_true <= hi for lo, hi in r_ar.segments):
            cov_ar += 1

        # Naive 2SLS Wald 95% CI
        zc = Z - Z.mean()
        xc = X - X.mean()
        yc = Y - Y.mean()
        zx = float(zc @ xc)
        b_hat = float(zc @ yc) / zx if abs(zx) > 1e-12 else 0.0
        e_hat = yc - b_hat * xc
        s2 = float(e_hat @ e_hat) / (n - 2)
        se_wald = math.sqrt(s2 * float(zc @ zc)) / max(abs(zx), 1e-12)
        if b_hat - 1.96 * se_wald <= beta_true <= b_hat + 1.96 * se_wald:
            cov_wald += 1

    assert cov_perm / n_reps >= 0.91, f"Permutation weak-IV coverage too low: {cov_perm/n_reps:.3f}"
    assert cov_ar / n_reps >= 0.91, f"AR-robust weak-IV coverage too low: {cov_ar/n_reps:.3f}"
    assert cov_perm > cov_wald, f"Expected permutation ({cov_perm}) to beat naive 2SLS Wald ({cov_wald})"


def test_iv_parameter_numba_and_numpy_fallback_both_valid(monkeypatch):
    rng = np.random.default_rng(55)
    n = 300
    Z = rng.normal(size=(n, 2))
    u = rng.normal(size=n)
    X = 0.6 * Z[:, 0] + 0.4 * Z[:, 1] + 0.6 * u + 0.3 * rng.normal(size=n)
    Y = 1.2 * X + u + 0.3 * rng.normal(size=n)

    r_fast = pc.ConformalIVParameter(alpha=0.05, method="permutation", n_permutations=299, random_state=1).fit(X, Z, Y)
    monkeypatch.setattr(causal_mod, "_HAVE_NUMBA", False)
    r_np = pc.ConformalIVParameter(alpha=0.05, method="permutation", n_permutations=299, random_state=1).fit(X, Z, Y)

    assert r_fast.is_bounded and r_np.is_bounded
    assert r_fast.ci[0] <= 1.2 <= r_fast.ci[1]
    assert r_np.ci[0] <= 1.2 <= r_np.ci[1]
    assert abs(r_fast.ci[0] - r_np.ci[0]) < 0.15
    assert abs(r_fast.ci[1] - r_np.ci[1]) < 0.15


def test_iv_parameter_params_pickle_and_validation():
    est = pc.ConformalIVParameter(alpha=0.1, method="ar_exact", n_permutations=99, n_grid=101, random_state=3)
    assert est.get_params()["method"] == "ar_exact"
    est.set_params(method="ar_robust", alpha=0.05)
    assert est.method == "ar_robust" and est.alpha == 0.05
    clone_est = pickle.loads(pickle.dumps(est))
    assert clone_est.get_params() == est.get_params()

    with pytest.raises(ValueError):
        pc.ConformalIVParameter(method="unknown")
    with pytest.raises(ValueError):
        pc.ConformalIVParameter(n_permutations=5)
    with pytest.raises(ValueError):
        est.set_params(bogus=1)


# ---------------------------------------------------------------------------
# Sieve2SLS uniform confidence & elasticity bands
# ---------------------------------------------------------------------------


def test_sieve2sls_uniform_curve_and_elasticity_bands():
    x_grid = np.linspace(-1.5, 1.5, 25)
    h_true = -1.2 * x_grid + 0.35 * (x_grid ** 2) + 0.15 * (x_grid ** 3)
    el_true = -1.2 + 0.70 * x_grid + 0.45 * (x_grid ** 2)

    n_reps = 40
    unif_curve_hits = 0
    unif_el_hits = 0
    pt_curve_hits = 0

    for seed in range(n_reps):
        rng = np.random.default_rng(200 + seed)
        n = 800
        Z = rng.normal(size=(n, 2))
        u = rng.normal(size=n)
        X = 0.85 * Z[:, 0] + 0.45 * Z[:, 1] + 0.55 * u + 0.25 * rng.normal(size=n)
        Y = -1.2 * X + 0.35 * (X ** 2) + 0.15 * (X ** 3) + u + 0.4 * rng.normal(size=n)

        sieve = pc.Sieve2SLS(degree=3, alpha_stage1=1e-6, alpha_stage2=1e-6).fit(X, Z, Y)
        est, lo_u, hi_u = sieve.predict_confidence_band(x_grid, alpha=0.05, uniform=True, n_boot=400, random_state=seed)
        _, lo_p, hi_p = sieve.predict_confidence_band(x_grid, alpha=0.05, uniform=False)
        el, elo_u, ehi_u = sieve.predict_elasticity_band(x_grid, alpha=0.05, uniform=True, n_boot=400, random_state=seed)

        assert np.all(hi_u - lo_u >= hi_p - lo_p - 1e-9)
        if np.all((h_true >= lo_u) & (h_true <= hi_u)):
            unif_curve_hits += 1
        if np.all((h_true >= lo_p) & (h_true <= hi_p)):
            pt_curve_hits += 1
        if np.all((el_true >= elo_u) & (el_true <= ehi_u)):
            unif_el_hits += 1

    assert unif_curve_hits / n_reps >= 0.85, f"Uniform curve cov too low: {unif_curve_hits/n_reps:.2f}"
    assert unif_el_hits / n_reps >= 0.85, f"Uniform elasticity cov too low: {unif_el_hits/n_reps:.2f}"
    assert unif_curve_hits >= pt_curve_hits


def test_sieve2sls_bands_multifeature_and_numpy_fallback(monkeypatch):
    rng = np.random.default_rng(11)
    n = 400
    Z = rng.normal(size=(n, 3))
    W = rng.normal(size=(n, 2))
    u = rng.normal(size=n)
    X = np.column_stack([
        0.8 * Z[:, 0] + 0.5 * u + 0.3 * rng.normal(size=n),
        0.8 * Z[:, 1] - 0.4 * u + 0.3 * rng.normal(size=n),
    ])
    Y = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.5 * (X[:, 1] ** 2) + 0.4 * W[:, 0] + u

    sieve = pc.Sieve2SLS(degree=2).fit(X, Z, Y, controls=W)
    Xq = np.column_stack([np.linspace(-1, 1, 10), np.linspace(-1, 1, 10)])
    Wq = np.zeros((10, 2))

    mu_f, lo_f, hi_f = sieve.predict_confidence_band(Xq, controls=Wq, uniform=True, n_boot=300, random_state=5)
    el1_f, elo1_f, ehi1_f = sieve.predict_elasticity_band(Xq, feature=1, uniform=True, n_boot=300, random_state=5)

    monkeypatch.setattr(causal_mod, "_HAVE_NUMBA", False)
    mu_n, lo_n, hi_n = sieve.predict_confidence_band(Xq, controls=Wq, uniform=True, n_boot=300, random_state=5)
    el1_n, elo1_n, ehi1_n = sieve.predict_elasticity_band(Xq, feature=1, uniform=True, n_boot=300, random_state=5)

    np.testing.assert_allclose(mu_f, mu_n, atol=1e-12)
    np.testing.assert_allclose(el1_f, el1_n, atol=1e-12)
    assert np.all(hi_f > lo_f) and np.all(hi_n > lo_n)
    # True dY/dX_1 = -1.5 + X_1
    true_el1 = -1.5 + Xq[:, 1]
    assert np.mean((true_el1 >= elo1_f) & (true_el1 <= ehi1_f)) >= 0.8

    with pytest.raises(ValueError):
        sieve.predict_elasticity_band(Xq, feature=2)


# ---------------------------------------------------------------------------
# ConformalSyntheticControl
# ---------------------------------------------------------------------------


def test_simplex_fista_numba_matches_numpy(monkeypatch):
    rng = np.random.default_rng(9)
    X = rng.normal(size=(120, 25))
    w_true = np.zeros(25)
    w_true[:3] = [0.5, 0.3, 0.2]
    y = X @ w_true + rng.normal(scale=0.1, size=120)

    w_numba = _fit_simplex_sc(X, y)
    monkeypatch.setattr(causal_mod, "_HAVE_NUMBA", False)
    w_numpy = _fit_simplex_sc(X, y)

    assert np.all(w_numba >= -1e-12) and abs(float(w_numba.sum()) - 1.0) < 1e-9
    assert np.all(w_numpy >= -1e-12) and abs(float(w_numpy.sum()) - 1.0) < 1e-9
    np.testing.assert_allclose(w_numba, w_numpy, atol=1e-6)
    assert np.linalg.norm(w_numba - w_true) < 0.08


@pytest.mark.parametrize("method", ["sc", "did", "ridge"])
def test_synthetic_control_detects_effect_and_tests_true_null(method):
    rng = np.random.default_rng(2)
    t0, t1, J = 80, 10, 12
    Y_donors = rng.normal(loc=5.0, scale=1.0, size=(t0 + t1, J))
    w_true = np.full(J, 1.0 / J) if method == "did" else np.array([0.5, 0.3, 0.2] + [0.0] * (J - 3))
    y_treated = Y_donors @ w_true + rng.normal(scale=0.25, size=t0 + t1)
    tau = 2.0
    y_treated[t0:] += tau

    csc = pc.ConformalSyntheticControl(alpha=0.10, method=method)
    res = csc.fit(y_treated, Y_donors, t0=t0)

    assert isinstance(res, pc.SyntheticControlResult)
    assert csc.result_ is res
    assert res.counterfactual.shape == (t0 + t1,)
    assert res.effects.shape == (t1,)
    assert res.intervals.shape == (t1, 2)
    assert abs(res.att - tau) < 0.4
    assert res.p_value < 0.05
    assert np.mean((tau >= res.intervals[:, 0]) & (tau <= res.intervals[:, 1])) >= 0.7

    # Testing the TRUE sharp null tau0 = 2.0 should NOT reject
    p_true = csc.test_null(y_treated, Y_donors, t0=t0, tau0=tau)
    assert p_true > 0.10 and p_true > res.p_value


def test_synthetic_control_heavy_tail_null_type1_error():
    """Exact CWZ (2021) moving-block test controls Type-I error under heavy-tailed t_3 shocks."""
    n_reps = 100
    rejections = 0
    for seed in range(n_reps):
        rng = np.random.default_rng(3000 + seed)
        t0, t1, J = 60, 6, 8
        Y_donors = rng.normal(size=(t0 + t1, J))
        w = np.array([0.4, 0.3, 0.3, 0, 0, 0, 0, 0], dtype=float)
        # Heavy-tailed t_3 errors, zero treatment effect
        y_treated = Y_donors @ w + rng.standard_t(df=3, size=t0 + t1) * 0.5
        p = pc.ConformalSyntheticControl(alpha=0.10, method="sc").test_null(y_treated, Y_donors, t0=t0)
        if p <= 0.10:
            rejections += 1
    assert rejections / n_reps <= 0.16, f"Type-I error inflated under t_3 null: {rejections/n_reps:.3f}"


def test_synthetic_control_params_pickle_and_validation():
    csc = pc.ConformalSyntheticControl(alpha=0.1, method="ridge", ridge_alpha=2.0, q_norm=2.0)
    assert csc.get_params() == {"alpha": 0.1, "method": "ridge", "ridge_alpha": 2.0, "q_norm": 2.0, "cal_frac": 0.4}
    csc.set_params(method="sc")
    assert csc.method == "sc"
    csc2 = pickle.loads(pickle.dumps(csc))
    assert csc2.get_params() == csc.get_params()
    with pytest.raises(ValueError):
        pc.ConformalSyntheticControl(method="bad")
    with pytest.raises(ValueError):
        csc.fit(np.ones(10), np.ones((10, 3)), t0=1)


# ---------------------------------------------------------------------------
# ConformalSensitivityITE
# ---------------------------------------------------------------------------


def test_sensitivity_ite_gamma_1_matches_conformal_ite_exactly():
    rng = np.random.default_rng(77)
    n_cal, n_te = 600, 300
    x = rng.normal(size=n_cal + n_te)
    e = np.clip(1.0 / (1.0 + np.exp(-0.9 * x)), 0.05, 0.95)
    t = (rng.random(n_cal + n_te) < e).astype(int)
    mu0 = 1.0 + 0.4 * x
    mu1 = 2.5 + 1.1 * x
    y0 = mu0 + rng.normal(0.0, 0.8, size=n_cal + n_te)
    y1 = mu1 + rng.normal(0.0, 1.0, size=n_cal + n_te)
    y = np.where(t == 1, y1, y0)

    ite_base = pc.ConformalITE(alpha=0.10, min_propensity=0.02).calibrate(
        y=y[:n_cal], treatment=t[:n_cal], mu0_pred=mu0[:n_cal], mu1_pred=mu1[:n_cal], propensity=e[:n_cal]
    )
    ite_sens = pc.ConformalSensitivityITE(alpha=0.10, gamma=1.0, min_propensity=0.02).calibrate(
        y=y[:n_cal], treatment=t[:n_cal], mu0_pred=mu0[:n_cal], mu1_pred=mu1[:n_cal], propensity=e[:n_cal]
    )

    for arm, mu_te in ((0, mu0[n_cal:]), (1, mu1[n_cal:])):
        b_base = ite_base.predict_counterfactual(mu_pred=mu_te, propensity=e[n_cal:], arm=arm)
        b_sens = ite_sens.predict_counterfactual(mu_pred=mu_te, propensity=e[n_cal:], arm=arm)
        np.testing.assert_allclose(b_sens, b_base, atol=1e-12)

    iv_base = ite_base.predict_ite(mu0_pred=mu0[n_cal:], mu1_pred=mu1[n_cal:], propensity=e[n_cal:])
    iv_sens = ite_sens.predict_ite(mu0_pred=mu0[n_cal:], mu1_pred=mu1[n_cal:], propensity=e[n_cal:])
    np.testing.assert_allclose(iv_sens, iv_base, atol=1e-12)


def test_sensitivity_ite_monotonic_and_covers_under_hidden_confounding():
    rng = np.random.default_rng(2026)
    n_cal, n_te = 3000, 2000
    n = n_cal + n_te
    # Unobserved binary confounder U in {-1, +1} creates true odds shift Gamma = 2.0
    gamma_true = 2.0
    U = rng.choice([-1.0, 1.0], size=n)
    x = rng.normal(size=n)
    logit_obs = 0.5 * x
    # True treatment propensity shifts odds by gamma_true when U=+1 and 1/gamma_true when U=-1
    logit_true = logit_obs + U * math.log(gamma_true)
    e_true = 1.0 / (1.0 + np.exp(-logit_true))
    # Observed propensity marginalizing over U (P(U=+1)=0.5)
    e_obs = 0.5 / (1.0 + np.exp(-(logit_obs + math.log(gamma_true)))) + 0.5 / (
        1.0 + np.exp(-(logit_obs - math.log(gamma_true)))
    )
    t = (rng.random(n) < e_true).astype(int)

    # Hidden confounder strongly affects Y(1): treated units have U=+1 more often,
    # so naive residuals on T=1 under-represent the large residual tail when U=-1!
    mu0 = 0.5 * x
    mu1 = 2.0 + 0.5 * x
    y0 = mu0 + rng.normal(0.0, 0.5, size=n)
    y1 = mu1 + np.where(U < 0, rng.normal(0.0, 2.2, size=n), rng.normal(0.0, 0.3, size=n))
    y = np.where(t == 1, y1, y0)

    sens = pc.ConformalSensitivityITE(alpha=0.10, gamma=1.0).calibrate(
        y=y[:n_cal], treatment=t[:n_cal], mu0_pred=mu0[:n_cal], mu1_pred=mu1[:n_cal], propensity=e_obs[:n_cal]
    )

    # Monotonic widening across gamma
    widths = []
    for g in (1.0, 1.4, 2.0, 2.8):
        iv = sens.predict_counterfactual(mu_pred=mu1[n_cal:], propensity=e_obs[n_cal:], arm=1, gamma=g)
        widths.append(float(np.mean(iv[:, 1] - iv[:, 0])))
    assert widths[0] < widths[1] < widths[2] < widths[3]

    # Unadjusted gamma=1.0 under-covers Y(1) under hidden confounding; gamma=2.0 restores >= 90%
    iv_unadj = sens.predict_counterfactual(mu_pred=mu1[n_cal:], propensity=e_obs[n_cal:], arm=1, gamma=1.0)
    iv_sens = sens.predict_counterfactual(mu_pred=mu1[n_cal:], propensity=e_obs[n_cal:], arm=1, gamma=gamma_true)
    cov_unadj = float(np.mean((y1[n_cal:] >= iv_unadj[:, 0]) & (y1[n_cal:] <= iv_unadj[:, 1])))
    cov_sens = float(np.mean((y1[n_cal:] >= iv_sens[:, 0]) & (y1[n_cal:] <= iv_sens[:, 1])))
    assert cov_unadj < 0.87, f"Expected unadjusted ITE to under-cover under hidden confounding, got {cov_unadj:.3f}"
    assert cov_sens >= 0.90, f"Expected MSM sensitivity interval (gamma={gamma_true}) to cover >= 90%, got {cov_sens:.3f}"

    # Pickle + deepcopy roundtrip
    sens2 = pickle.loads(pickle.dumps(sens))
    iv_sens2 = sens2.predict_counterfactual(mu_pred=mu1[n_cal:], propensity=e_obs[n_cal:], arm=1, gamma=gamma_true)
    np.testing.assert_allclose(iv_sens2, iv_sens, atol=1e-12)
    sens_cp = copy.deepcopy(sens)
    assert sens_cp.get_params() == sens.get_params()

    with pytest.raises(ValueError):
        pc.ConformalSensitivityITE(gamma=0.8)
    with pytest.raises(RuntimeError):
        pc.ConformalSensitivityITE().predict_counterfactual(mu_pred=[1.0], propensity=[0.5], arm=1)
