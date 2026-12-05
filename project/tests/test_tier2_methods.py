"""Tests for Tier 2 methods: CopulaConformalRegressor,
EllipsoidalConformalRegressor, ConditionalConformalRegressor,
ConformalEPredictor, ConformalDecisionControl, SOCOP, ConformalITE,
ConformalLanguageFilter, worst_slab_coverage, and
conditional_coverage_diagnostic."""

from __future__ import annotations

import math
import pickle

import numpy as np
import pytest

import pyconformal as pc
from pyconformal import evaluation as ev
from pyconformal.point_models import Ridge


# ----------------------------------------------------------- Multivariate (Copula & Ellipsoidal)


def test_copula_and_ellipsoidal_correlated_targets():
    rng = np.random.default_rng(1)
    n, D = 1600, 6
    # Strongly correlated residuals across D=6 targets/horizons
    cov_true = 0.85 * np.ones((D, D)) + 0.15 * np.eye(D)
    L = np.linalg.cholesky(cov_true)
    eps = rng.standard_normal((n, D)) @ L.T
    P = rng.normal(size=(n, D))
    Y = P + eps

    # CopulaConformalRegressor: achieves >= 90% joint coverage with tighter bands than Bonferroni
    cop = pc.CopulaConformalRegressor(alpha=0.1, random_state=0).calibrate(y_pred=P[:800], y=Y[:800])
    iv = cop.predict_interval(y_pred=P[800:])
    assert iv.shape == (800, D, 2)
    joint_cov = np.all((Y[800:] >= iv[:, :, 0]) & (Y[800:] <= iv[:, :, 1]), axis=1).mean()
    assert joint_cov >= 0.86

    # Compare against Bonferroni per-coordinate alpha/D: copula should be strictly narrower
    bonf_r = np.array([pc.conformal_quantile(np.abs(Y[:800, d] - P[:800, d]), 0.1 / D) for d in range(D)])
    assert cop.radii_.mean() < bonf_r.mean()

    # Multi-alpha nesting & pickle
    multi = cop.predict_interval(y_pred=P[800:820], alpha=[0.2, 0.1, 0.05])
    assert multi.shape == (20, D, 2, 3)
    assert np.all(multi[:, :, 1, 2] >= multi[:, :, 1, 0])
    rt_cop = pickle.loads(pickle.dumps(cop))
    np.testing.assert_allclose(rt_cop.predict_interval(y_pred=P[800:820]), iv[:20])

    # EllipsoidalConformalRegressor
    ell = pc.EllipsoidalConformalRegressor(alpha=0.1, random_state=0).calibrate(y_pred=P[:800], y=Y[:800])
    cov_ell = ell.contains(y_pred=P[800:], y=Y[800:]).mean()
    assert cov_ell >= 0.86
    assert ell.volume() > 0.0 and math.isfinite(ell.volume())
    bounds = ell.predict_bounds(y_pred=P[800:820])
    assert bounds.shape == (20, D, 2)
    rt_ell = pickle.loads(pickle.dumps(ell))
    assert rt_ell.radius() == pytest.approx(ell.radius())


# ----------------------------------------------------------- ConditionalConformalRegressor


def test_conditional_conformal_regressor_overlapping_subgroups():
    rng = np.random.default_rng(3)
    n = 1800
    # Two overlapping binary demographic attributes g1, g2
    g1 = rng.integers(0, 2, size=n).astype(float)
    g2 = rng.integers(0, 2, size=n).astype(float)
    x = rng.normal(size=n)
    sigma = 0.5 + 1.5 * g1 + 1.2 * g2
    y = 2.0 * x + rng.normal(0.0, sigma)
    X = np.column_stack([x, g1, g2])
    phi = np.column_stack([g1, g2, g1 * g2])

    mod = Ridge(alpha=1.0).fit(X[:400], y[:400])
    ccr = pc.ConditionalConformalRegressor(mod, alpha=0.1, random_state=0)
    ccr.calibrate(X[400:1100], y[400:1100], phi=phi[400:1100])
    iv = ccr.predict_interval(X[1100:], phi=phi[1100:])
    cov = (y[1100:] >= iv[:, 0]) & (y[1100:] <= iv[:, 1])
    assert cov.mean() >= 0.87
    # Every overlapping subgroup stays near 90% (no severe under-coverage on high-noise slice g1=1, g2=1)
    for mask in (g1[1100:] == 0, g1[1100:] == 1, g2[1100:] == 0, g2[1100:] == 1):
        assert cov[mask].mean() >= 0.82

    # Single-split mode (frac_fit=0.0) & pickle
    ccr0 = pc.ConditionalConformalRegressor(alpha=0.1, frac_fit=0.0)
    ccr0.calibrate(X=X[400:1100], y=y[400:1100], y_pred=mod.predict(X[400:1100]))
    iv0 = ccr0.predict_interval(X=X[1100:1120], y_pred=mod.predict(X[1100:1120]))
    assert iv0.shape == (20, 2)
    rt = pickle.loads(pickle.dumps(ccr))
    np.testing.assert_allclose(rt.predict_interval(X[1100:1120], phi=phi[1100:1120]), iv[:20])


# ----------------------------------------------------------- ConformalEPredictor


@pytest.mark.parametrize("calibrator", ["power", "ratio"])
def test_conformal_e_predictor_validity_and_merging(calibrator):
    rng = np.random.default_rng(14)
    n_cal, n_te = 600, 1000
    s_cal = np.abs(rng.standard_normal(n_cal))
    s_te = np.abs(rng.standard_normal(n_te))

    ep = pc.ConformalEPredictor(alpha=0.1, calibrator=calibrator, random_state=0).calibrate(scores=s_cal)
    evals = ep.predict_evalue(scores=s_te)
    assert np.all(evals >= 0.0)
    # Valid e-value: E[e(S_{n+1})] <= 1
    assert evals.mean() <= 1.15
    # Markov coverage: P(e >= 1/alpha) <= alpha
    assert np.mean(evals >= 1.0 / 0.1) <= 0.12

    # Regression interval route & e-value merging across two predictors
    y_cal = rng.normal(size=n_cal)
    y_te = rng.normal(size=n_te)
    ep1 = pc.ConformalEPredictor(alpha=0.1, calibrator=calibrator, random_state=1).calibrate(
        y_pred=np.zeros(n_cal), y=y_cal
    )
    iv = ep1.predict_interval(y_pred=np.zeros(n_te))
    assert np.mean((y_te >= iv[:, 0]) & (y_te <= iv[:, 1])) >= 0.88

    e1 = ep1.predict_evalue(y_pred=np.zeros(n_te), y=y_te)
    e2 = ep.predict_evalue(scores=np.abs(y_te))
    merged = pc.ConformalEPredictor.merge_evalues([e1, e2], weights=[0.3, 0.7])
    assert merged.mean() <= 1.15
    rt = pickle.loads(pickle.dumps(ep1))
    np.testing.assert_allclose(rt.predict_interval(y_pred=np.zeros(10)), iv[:10])


# ----------------------------------------------------------- ConformalDecisionControl


def test_conformal_decision_control_long_run_risk():
    rng = np.random.default_rng(2)
    T = 800
    # Adversarial / drifting shocks: first half noise ~1, second half noise ~4
    shocks = np.r_[np.abs(rng.normal(0.0, 1.0, 400)), np.abs(rng.normal(0.0, 4.0, 400))]
    # Loss = 1 if shock > lambda else 0 (bounded in [0, 1], decreasing in lambda)
    loss_fn = lambda s, lam: 1.0 if s > lam else 0.0

    ctrl = pc.ConformalDecisionControl(alpha=0.10, lr=0.5, B=1.0, init_lambda=1.0)
    res = ctrl.run(loss_fn=loss_fn, data=shocks)
    assert res.lambdas.shape == (T,) and res.losses.shape == (T,)
    # Exact telescoping guarantee: mean_loss == alpha + (lambda_{T+1} - lambda_1) / (lr * T)
    expected_mean = 0.10 + (ctrl.threshold() - 1.0) / (ctrl.lr * T)
    assert res.mean_loss == pytest.approx(expected_mean, abs=1e-12)
    # Long-run average loss stays close to alpha=0.10 even across a 4x shock jump!
    assert abs(res.mean_loss - 0.10) < 0.025
    assert res.lambdas[-1] > res.lambdas[200]

    # Pickle mid-stream
    rt = pickle.loads(pickle.dumps(ctrl))
    assert rt.threshold() == pytest.approx(ctrl.threshold())


# ----------------------------------------------------------- SOCOP classification score


def test_socop_score_coverage_and_singletons():
    rng = np.random.default_rng(5)
    n, K = 2000, 5
    logits = rng.normal(0.0, 1.8, size=(n, K))
    P = np.exp(logits - logits.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    y = np.array([rng.choice(K, p=row) for row in P])

    clf_socop = pc.SplitConformalClassifier(alpha=0.1, score="socop").calibrate(proba=P[:1000], y=y[:1000])
    sets = clf_socop.predict_set(proba=P[1000:])
    cov = sets[np.arange(1000), y[1000:]].mean()
    assert cov >= 0.88
    # SOCOP(gamma=0) matches LAC exactly
    s0 = pc.SOCOP(gamma=0.0).scores(P[:20])
    np.testing.assert_allclose(s0, pc.LAC().scores(P[:20]))
    assert isinstance(pc.SOCOP(gamma=1.0), type(clf_socop.score))


# ----------------------------------------------------------- ConformalITE


def test_conformal_ite_counterfactual_and_treatment_effect():
    rng = np.random.default_rng(8)
    n = 2000
    x = rng.normal(size=n)
    # Known covariate-dependent propensity e(x) in (0.15, 0.85)
    e = 1.0 / (1.0 + np.exp(-0.8 * x))
    T = (rng.random(n) < e).astype(int)
    mu0 = 1.0 + 0.5 * x
    mu1 = 3.0 + 1.2 * x
    Y0 = mu0 + rng.normal(0.0, 0.7, size=n)
    Y1 = mu1 + rng.normal(0.0, 0.9, size=n)
    Y_obs = np.where(T == 1, Y1, Y0)

    ite = pc.ConformalITE(alpha=0.1)
    ite.calibrate(y=Y_obs[:1000], treatment=T[:1000], mu0_pred=mu0[:1000], mu1_pred=mu1[:1000], propensity=e[:1000])

    # Counterfactual Y(1) and Y(0) coverage >= 90%
    iv1 = ite.predict_counterfactual(mu_pred=mu1[1000:], propensity=e[1000:], arm=1)
    iv0 = ite.predict_counterfactual(mu_pred=mu0[1000:], propensity=e[1000:], arm=0)
    assert np.mean((Y1[1000:] >= iv1[:, 0]) & (Y1[1000:] <= iv1[:, 1])) >= 0.87
    assert np.mean((Y0[1000:] >= iv0[:, 0]) & (Y0[1000:] <= iv0[:, 1])) >= 0.87

    # Exact ITE = Y(1) - Y(0) coverage >= 90%
    iv_ite = ite.predict_ite(mu0_pred=mu0[1000:], mu1_pred=mu1[1000:], propensity=e[1000:])
    true_ite = Y1[1000:] - Y0[1000:]
    assert np.mean((true_ite >= iv_ite[:, 0]) & (true_ite <= iv_ite[:, 1])) >= 0.88

    rt = pickle.loads(pickle.dumps(ite))
    np.testing.assert_allclose(
        rt.predict_ite(mu0_pred=mu0[1000:1020], mu1_pred=mu1[1000:1020], propensity=e[1000:1020]),
        iv_ite[:20],
    )


# ----------------------------------------------------------- ConformalLanguageFilter


@pytest.mark.parametrize("guarantee", ["all_factual", "fdr"])
def test_conformal_language_filter_guarantees(guarantee):
    rng = np.random.default_rng(19)
    n_cal, n_te = 400, 400
    scores_all, factual_all = [], []
    for _ in range(n_cal + n_te):
        k = int(rng.integers(3, 10))
        sc = rng.uniform(0.0, 1.0, size=k)
        # Higher confidence score -> higher probability of being factual
        p_true = 1.0 / (1.0 + np.exp(-6.0 * (sc - 0.45)))
        fa = rng.random(k) < p_true
        scores_all.append(sc)
        factual_all.append(fa)

    flt = pc.ConformalLanguageFilter(alpha=0.15, guarantee=guarantee)
    flt.calibrate(scores_all[:n_cal], factual_all[:n_cal])
    masks = flt.filter_claims(scores_all[n_cal:])
    assert len(masks) == n_te

    if guarantee == "all_factual":
        # Fraction of responses where ALL retained claims are factual >= 1 - alpha
        all_ok = [bool(np.all(fa[m])) for fa, m in zip(factual_all[n_cal:], masks)]
        assert np.mean(all_ok) >= 0.80
    else:
        # Mean per-response false-claim rate <= alpha
        fcrs = [float(np.mean(~fa[m])) if np.any(m) else 0.0 for fa, m in zip(factual_all[n_cal:], masks)]
        assert np.mean(fcrs) <= 0.18

    rt = pickle.loads(pickle.dumps(flt))
    assert rt.threshold() == pytest.approx(flt.threshold())


# ----------------------------------------------------------- Evaluation diagnostics (WSC & ERT)


def test_worst_slab_coverage_and_conditional_coverage_diagnostic():
    rng = np.random.default_rng(4)
    n = 1000
    X = rng.normal(size=(n, 3))
    # Severe conditional failure when X[:, 0] > 0.8 (coverage drops to 30%, else 98%)
    p_cov = np.where(X[:, 0] > 0.8, 0.30, 0.98)
    cov_bad = rng.random(n) < p_cov
    cov_good = rng.random(n) < 0.90

    wsc_bad = ev.worst_slab_coverage(X, cov_bad, delta=0.2, n_directions=150, random_state=0)
    wsc_good = ev.worst_slab_coverage(X, cov_good, delta=0.2, n_directions=150, random_state=0)
    assert wsc_bad["wsc"] < 0.65
    assert wsc_good["wsc"] > 0.80

    diag_bad = ev.conditional_coverage_diagnostic(X, cov_bad, alpha=0.1, n_folds=5, random_state=0)
    diag_good = ev.conditional_coverage_diagnostic(X, cov_good, alpha=0.1, n_folds=5, random_state=0)
    assert diag_bad["ert"] > diag_good["ert"] + 0.02
    assert diag_bad["worst_decile"] < 0.55
    assert diag_good["worst_decile"] > 0.78


# ----------------------------------------------------------- Fast-kernel parity (Numba == NumPy)


def test_fast_kernels_exact_parity():
    import pyconformal.llm as llm_mod
    import pyconformal.localized as loc_mod
    import pyconformal.scores as sc_mod

    rng = np.random.default_rng(19)

    # 1. ConformalLanguageFilter(fdr) exact match vs naive O(N^2 K^2) reference (including ties & empty)
    cal_sc = [
        np.array([0.2, 0.2, 0.5, 0.8, 0.8]),
        np.array([0.1, 0.5, 0.5]),
        np.array([0.9]),
        np.array([], dtype=float),
    ]
    cal_ok = [
        np.array([False, True, False, True, False]),
        np.array([True, False, True]),
        np.array([False]),
        np.array([], dtype=bool),
    ]
    for _ in range(40):
        k = int(rng.integers(1, 10))
        s = np.round(rng.random(k), 1)
        cal_sc.append(s)
        cal_ok.append(s > rng.random(k))

    all_sc = np.concatenate([s for s in cal_sc if s.size > 0])
    uniq = np.unique(all_sc)
    grid = np.concatenate([[uniq[0] - 1.0], uniq, [uniq[-1] + 1.0]])
    loss_ref = np.zeros(grid.size)
    for s, f in zip(cal_sc, cal_ok):
        if s.size == 0:
            continue
        kept = s[None, :] > grid[:, None]
        nk = kept.sum(1)
        nf = (kept & (~f[None, :])).sum(1)
        fcr = np.where(nk > 0, nf / np.maximum(nk, 1), 0.0)
        loss_ref += np.maximum.accumulate(fcr[::-1])[::-1]
    ub_ref = (loss_ref + 1.0) / float(len(cal_sc) + 1)

    orig_llm_nb = llm_mod._HAVE_NUMBA
    try:
        m_default = pc.ConformalLanguageFilter(alpha=0.1, guarantee="fdr").calibrate(cal_sc, cal_ok)
        np.testing.assert_allclose(m_default._fdr_ub, ub_ref, atol=1e-12)
        llm_mod._HAVE_NUMBA = False
        m_np = pc.ConformalLanguageFilter(alpha=0.1, guarantee="fdr").calibrate(cal_sc, cal_ok)
        np.testing.assert_allclose(m_np._fdr_ub, ub_ref, atol=1e-12)
        assert m_default.threshold() == m_np.threshold()
    finally:
        llm_mod._HAVE_NUMBA = orig_llm_nb

    # 2. LocalizedConformalRegressor Numba == NumPy across kernels and modes
    Xc = rng.normal(size=(120, 4))
    yc = rng.normal(size=120)
    ypc = np.zeros(120)
    Xt = rng.normal(size=(40, 4))
    ypt = np.zeros(40)
    orig_loc_nb = loc_mod._HAVE_NUMBA
    try:
        for kern in ("gaussian", "laplace", "epanechnikov"):
            for mode in ("rlcp", "lcp"):
                loc_mod._HAVE_NUMBA = orig_loc_nb
                iv_a = (
                    pc.LocalizedConformalRegressor(alpha=0.1, kernel=kern, mode=mode, random_state=3)
                    .calibrate(Xc, yc, y_pred=ypc)
                    .predict_interval(Xt, y_pred=ypt, alpha=[0.05, 0.1, 0.2])
                )
                loc_mod._HAVE_NUMBA = False
                iv_b = (
                    pc.LocalizedConformalRegressor(alpha=0.1, kernel=kern, mode=mode, random_state=3)
                    .calibrate(Xc, yc, y_pred=ypc)
                    .predict_interval(Xt, y_pred=ypt, alpha=[0.05, 0.1, 0.2])
                )
                np.testing.assert_allclose(iv_a, iv_b, atol=1e-12)
    finally:
        loc_mod._HAVE_NUMBA = orig_loc_nb

    # 3. SOCOP & LAC fast paths == full matrix slice (including probability ties)
    P = rng.random((200, 12))
    P /= P.sum(1, keepdims=True)
    P[:8, 1] = P[:8, 0]
    cols = rng.integers(0, 12, 200)
    np.testing.assert_allclose(pc.LAC().label_scores(P, cols), pc.LAC().scores(P)[np.arange(200), cols], atol=1e-14)
    sc = pc.SOCOP(gamma=1.25)
    orig_sc_nb = sc_mod.HAVE_NUMBA
    try:
        s_a = sc.scores(P)
        ls_a = sc.label_scores(P, cols)
        sets_a = sc.sets(P, 0.85)
        sc_mod.HAVE_NUMBA = False
        s_b = sc.scores(P)
        ls_b = sc.label_scores(P, cols)
        sets_b = sc.sets(P, 0.85)
        np.testing.assert_allclose(s_a, s_b, atol=1e-13)
        np.testing.assert_allclose(ls_a, ls_b, atol=1e-13)
        np.testing.assert_allclose(ls_a, s_a[np.arange(200), cols], atol=1e-13)
        np.testing.assert_array_equal(sets_a, sets_b)
    finally:
        sc_mod.HAVE_NUMBA = orig_sc_nb
