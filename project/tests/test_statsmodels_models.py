"""Prediction contracts, inference edge cases and package entry points."""
import math
import numpy as np
import pytest

import pyconformal.statsmodels.api as sm


def fixture(seed=9):
    r = np.random.default_rng(seed)
    x = sm.add_constant(r.normal(size=(180, 3)))
    return x, x[:, 1] * 2 + r.normal(size=len(x))


def test_linear():
    x, y = fixture()
    a = sm.OLS(y, x).fit()
    b = sm.GLM(y, x).fit()
    np.testing.assert_allclose(a.params, b.params)
    np.testing.assert_allclose(a.params, np.linalg.lstsq(x, y, rcond=None)[0])
    assert "OLS" in a.summary() and a.df_resid == 176
    assert a.conf_int().shape == (4, 2)
    np.testing.assert_allclose(a.predict(x[3]), a.predict()[3:4])
    np.testing.assert_allclose(sm.GLS(y, x, np.arange(1.,181)).fit().params,
                               sm.WLS(y, x, 1/np.arange(1.,181)).fit().params)
    x[:] = y[:] = 0
    assert np.any(a.model.exog != 0) and np.any(a.model.endog != 0)


def test_constant():
    x, _ = fixture()
    assert sm.add_constant(x).shape == x.shape
    assert sm.add_constant(x, has_constant="add").shape[1] == x.shape[1]+1
    with pytest.raises(ValueError):
        sm.add_constant(x, has_constant="raise")
    np.testing.assert_array_equal(sm.add_constant([2,3], prepend=False), [[2,1],[3,1]])


@pytest.mark.parametrize("n,alpha,rank", [(8,.1,None), (9,.1,9), (49,.58,21), (19,.05,19), (19,.1,18)])
def test_rank(n, alpha, rank):
    x, y = fixture()
    fit = sm.OLS(y[:80], x[:80]).fit()
    cal = fit.calibrate(x[80:80+n], y[80:80+n])
    q = np.inf if rank is None else np.sort(abs(fit.predict(x[80:80+n])-y[80:80+n]))[rank-1]
    assert cal.quantile(alpha) == q
    pi = cal.predict_interval(x[-5:], alpha)
    assert pi.shape == (5,2)
    np.testing.assert_allclose(pi[:,1]-pi[:,0], 2*q)


def test_exchangeable_rank_oracle():
    x, y = fixture()
    a = sm.OLS(y[:80], x[:80]).fit()
    x, y = x[80:], y[80:]
    hits = 0
    for i in range(len(x)):
        rest = np.arange(len(x)) != i
        lo, hi = a.calibrate(x[rest], y[rest]).predict_interval(x[i], alpha=.1)[0]
        hits += int(lo <= y[i] <= hi)
    assert hits == 90


@pytest.mark.parametrize("cls", [sm.Logit, sm.Probit])
def test_sets(cls):
    x, y = fixture()
    y = (y > 0).astype(int)
    a = cls(y[:100], x[:100]).fit()
    cal = a.calibrate(x[100:150], y[100:150])
    pred = cal.predict_set(x[-30:], .1)
    p = a.predict(x[-30:])
    np.testing.assert_array_equal(pred, np.c_[p, 1-p] <= cal.quantile(.1))
    assert cal.predict_set(x[-30:], .001).all()
    with pytest.raises(TypeError):
        cal.predict_interval(x[:3])


@pytest.mark.parametrize("family", [sm.families.Poisson(), sm.families.NegativeBinomial(.5),
                                    sm.families.Gamma(link="log")])
def test_support(family):
    x, y = fixture()
    y = np.ceil(abs(y)) + 1.
    cal = sm.GLM(y[:90], x[:90], family).fit().calibrate(x[90:150], y[90:150], score="pearson")
    pi = cal.predict_interval(x[150:])
    assert (pi >= 0).all() and (pi[:, 0] <= pi[:, 1]).all()
    if not isinstance(family, sm.families.Gamma):
        assert np.all(pi == np.floor(pi))
    with pytest.raises(TypeError):
        cal.predict_set(x[:1])


def test_invalid():
    x, y = fixture()
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError):
            sm.OLS([bad, 1], [1, 2])
    with pytest.raises(ValueError):
        sm.OLS(y, x[:-1])
    with pytest.raises(ValueError):
        sm.OLS(y, np.c_[x,x[:,0]]).fit()
    with pytest.raises(ValueError):
        sm.GLS(y, x, sigma=np.zeros(10))
    with pytest.raises(ValueError):
        sm.WLS(y, x, weights=-1)
    with pytest.raises(ValueError):
        sm.Logit(y, x)
    with pytest.raises(ValueError):
        sm.Poisson(-np.ones(len(y)), x)
    with pytest.raises(ValueError):
        sm.GLM(y, x, sm.families.Gamma())
    with pytest.raises(ValueError):
        sm.GLM(y, x, sm.families.Gaussian(link="bad"))
    with pytest.raises((ValueError,RuntimeError)):
        sm.Logit((x[:, 1]>0).astype(float), x).fit()
    with pytest.raises(RuntimeError):
        sm.Poisson(np.ceil(abs(y)), x).fit(maxiter=1)
    a = sm.OLS(y[:80], x[:80]).fit()
    with pytest.raises(ValueError):
        a.calibrate(x[80:], y[81:])
    with pytest.raises(ValueError):
        a.calibrate(x[80:], y[80:]).predict_interval(x, alpha=0)
    with pytest.raises(ValueError):
        a.predict(x[:,:2])


def test_forecasting_namespace():
    for name in sm.tsa.__all__:
        assert getattr(sm.tsa, name).__name__ == name
    r = np.random.default_rng(42)
    pi = sm.tsa.CSP(seasonal_period=1,random_state=0).fit(r.normal(size=180)).forecast(h=3)
    assert pi.lower.shape == (3,) and np.all(pi.lower <= pi.upper)


def test_formula_predict_and_calibrate():
    x, y = fixture()
    group = np.where(x[:,3]>0, "a", "b")
    def sample(ix):
        return {"x":x[ix,1],"z":x[ix,2],"g":group[ix],"y":y[ix]}
    fit = sm.formula.ols("y ~ x * z + C(g)", data=sample(slice(80))).fit()
    design = np.c_[x[:,0:3], x[:,1]*x[:,2], group=="b"]
    b = sm.OLS(y[:80], design[:80]).fit()
    np.testing.assert_allclose(fit.predict(sample(slice(80,None))), b.predict(design[80:]))
    cal = fit.calibrate(sample(slice(80,140)), y[80:140])
    assert cal.predict_interval(sample(slice(140,None))).shape == (40,2)
    assert "C(g)" in fit.summary()
    with pytest.raises(ValueError):
        fit.predict({"x":[0], "z":[1], "g":["unseen"]})
    assert len(sm.formula.ols("y ~ x - 1", data=sample(slice(80))).fit().params) == 1


@pytest.mark.parametrize("formula", ["y ~ np.log(x)", "y ~ x + y", "y ~ q", "y ~ 0", "y : x"])
def test_formula_rejects_unsupported_terms(formula):
    with pytest.raises(ValueError):
        sm.formula.ols(formula, data={"x":[1,2,3], "y":[3,1,0]})


@pytest.mark.parametrize("cls", [sm.Logit, sm.Probit, sm.Poisson])
def test_nearly_collinear_fit(cls):
    r = np.random.default_rng(9)
    u = r.normal(size=500)
    x = np.c_[np.ones(500), u, u + 1e-4*r.normal(size=500)]
    y = r.binomial(1,.35,len(x))
    res = cls(y,x).fit()
    np.testing.assert_allclose(res.predict(),res.fittedvalues,atol=1e-12)
    assert np.isfinite(res.bse).all()


@pytest.mark.parametrize("cls", [sm.RLM, sm.QuantReg])
def test_robust_models(cls):
    x, y = fixture(22)
    fit = cls(y[:100], x[:100]).fit()
    assert fit.converged and np.isfinite(fit.params).all()
    assert fit.calibrate(x[100:150], y[100:150]).predict_interval(x[-30:]).shape == (30,2)
    with pytest.raises(ValueError):
        cls(y,x).fit(**({"q":1.} if cls is sm.QuantReg else {"tuning":0.}))


def test_quantile_with_ties():
    x = np.ones((11,1))
    y = [1,1,1,1,2,2,2,2,3,3,3]
    a = sm.QuantReg(y,x).fit(q=.5)
    np.testing.assert_allclose(a.params,[2.],atol=1e-6)


def test_integer_and_unavailable_conformal_ranks():
    from importlib import import_module
    mod = import_module(sm.__package__ + "._elasticnet._prediction")
    _plus_bounds, _excluded = mod._plus_bounds, mod._excluded
    for n, alpha, expected in [(10, .05, 0), (18, .05, 0), (19, .05, 1),
                               (99, .29, 29), (49, .58, 29), (49, .14, 7)]:
        assert _excluded(n, alpha) == expected
        scores = np.arange(1., n+1)[:,None]
        lo, hi = _plus_bounds(-scores, scores, alpha)
        bound = n+1-expected if expected else np.inf
        assert lo[0] == -bound and hi[0] == bound


def test_small_sample_prediction_bounds():
    rng = np.random.default_rng(2026)
    for n in (10,19):
        X = rng.normal(size=(n,2))
        y = rng.normal(size=n)
        for cls,method in [(sm.ConformalLasso, "cv_plus"), (sm.ConformalRidge, "jackknife_plus"),
                           (sm.ConformalRidge,"full")]:
            result = cls(alpha=.05,n_boot=99,random_state=3).fit(X,y,features=[0])
            _,lo,hi = result.predict_interval(np.zeros((1,2)),method=method)
            if n == 10:
                assert np.isneginf(lo[0]) and np.isposinf(hi[0])
            else:
                assert np.isfinite([lo,hi]).all() and hi[0]>=lo[0]


def test_cluster_hac_f_wald_influence():
    r = np.random.default_rng(17)
    x = sm.add_constant(r.normal(size=(150, 3)))
    groups = np.repeat(np.arange(30), 5)
    u_g = r.normal(scale=1.5, size=30)[groups]
    y = x @ [1.0, 2.0, -0.5, 0.0] + u_g + r.normal(size=150)

    fit_cl = sm.OLS(y, x).fit(cov_type="cluster", cov_kwds={"groups": groups})
    fit_hac = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    fit_ols = sm.OLS(y, x).fit()
    assert fit_cl.cov_type == "cluster" and np.all(fit_cl.bse > 0)
    assert fit_hac.cov_type == "HAC" and np.all(fit_hac.bse > 0)
    assert fit_ols.fvalue > 10 and fit_ols.f_pvalue < 1e-6

    ft = fit_ols.f_test(([0, 1, 0, 0], [2.0]))
    assert ft.pvalue > 0.05 and ft.df_num == 1 and ft.df_denom == 146
    wt = fit_cl.wald_test([[0, 1, 0, 0], [0, 0, 1, 0]], use_f=False)
    assert wt.statistic > 10 and wt.pvalue < 1e-4 and "Wald test" in wt.summary()

    infl = fit_ols.get_influence()
    np.testing.assert_allclose(infl.hat_matrix_diag.sum(), 4.0, atol=1e-12)
    assert np.all(infl.cooks_distance[0] >= 0) and np.all((infl.cooks_distance[1] >= 0) & (infl.cooks_distance[1] <= 1))
    assert np.all(np.isfinite(infl.resid_studentized_external))

    with pytest.raises(ValueError):
        sm.OLS(y, x).fit(cov_type="cluster")
    with pytest.raises(ValueError):
        sm.OLS(y, x).fit(cov_type="cluster", cov_kwds={"groups": np.zeros(len(y))})


def test_offset_exposure_nb2_zip_mnlogit():
    r = np.random.default_rng(101)
    x = sm.add_constant(r.normal(size=(400, 2)))
    exp_ = np.exp(r.uniform(-0.5, 0.5, size=400))
    off = np.log(exp_)
    mu_p = np.exp(x @ [0.4, 0.5, -0.3] + off)
    yp = r.poisson(mu_p)

    m1 = sm.Poisson(yp[:250], x[:250], exposure=exp_[:250]).fit()
    m2 = sm.Poisson(yp[:250], x[:250], offset=off[:250]).fit()
    np.testing.assert_allclose(m1.params, m2.params, atol=1e-12)
    np.testing.assert_allclose(
        m1.predict(x[250:], exposure=exp_[250:]),
        m2.predict(x[250:], offset=off[250:]),
        atol=1e-12,
    )
    cal_p = m1.calibrate(x[250:350], yp[250:350], exposure=exp_[250:350], score="pearson")
    pi_p = cal_p.predict_interval(x[350:], alpha=0.1, exposure=exp_[350:])
    assert pi_p.shape == (50, 2) and np.all(pi_p >= 0) and np.all(pi_p == np.floor(pi_p))

    # NB2 with estimated dispersion alpha
    mu_nb = np.exp(x @ [0.6, 0.4, -0.25])
    r_true = 2.0  # alpha = 0.5
    ynb = r.negative_binomial(r_true, r_true / (r_true + mu_nb))
    nb = sm.NegativeBinomial(ynb[:250], x[:250]).fit()
    assert nb.params.shape == (4,) and 0.1 < nb.alpha < 1.5 and "alpha" in nb.summary()
    pi_nb = nb.calibrate(x[250:350], ynb[250:350], score="pearson").predict_interval(x[350:], 0.1)
    assert pi_nb.shape == (50, 2) and np.all(pi_nb >= 0) and np.all(pi_nb == np.floor(pi_nb))

    # Zero-inflated Poisson
    struct_zero = r.random(400) < 0.35
    yzip = np.where(struct_zero, 0, r.poisson(np.exp(x @ [0.8, 0.5, -0.3])))
    zfit = sm.ZeroInflatedPoisson(yzip[:250], x[:250]).fit()
    assert zfit.converged and len(zfit.params) == 4
    p0 = zfit.predict(x[250:], which="prob-zero")
    assert np.all((p0 >= 0) & (p0 <= 1))
    pi_z = zfit.calibrate(x[250:350], yzip[250:350], score="pearson").predict_interval(x[350:], 0.1)
    assert pi_z.shape == (50, 2) and np.all(pi_z >= 0) and np.all(pi_z == np.floor(pi_z))

    # Multinomial logit + split-conformal LAC sets
    logits = np.column_stack((np.zeros(400), x @ [0.2, 1.2, -0.4], x @ [-0.3, -0.8, 1.1]))
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    ym = np.array([r.choice(3, p=pr) for pr in probs])
    mn = sm.MNLogit(ym[:220], x[:220]).fit()
    assert mn.params.shape == (3, 2) and mn.bse.shape == (3, 2)
    phat = mn.predict(x[220:])
    np.testing.assert_allclose(phat.sum(axis=1), 1.0, atol=1e-12)
    sets = mn.calibrate(x[220:320], ym[220:320]).predict_set(x[320:], alpha=0.1)
    assert sets.shape == (80, 3) and sets.dtype == bool
    cov = sets[np.arange(80), ym[320:]].mean()
    assert cov >= 0.78

    # Formula wrappers
    d = {"y": ynb[:120], "x1": x[:120, 1], "x2": x[:120, 2], "ym": ym[:120]}
    assert len(sm.formula.negativebinomial("y ~ x1 + x2", data=d).fit().params) == 4
    assert sm.formula.mnlogit("ym ~ x1 + x2", data=d).fit().params.shape == (3, 2)


def test_panel_ols_and_event_study_did():
    r = np.random.default_rng(77)
    n_e, n_t = 40, 8
    entity = np.repeat(np.arange(n_e), n_t)
    time = np.tile(np.arange(n_t), n_e)
    alpha_i = r.normal(scale=3.0, size=n_e)
    gamma_t = np.linspace(-1.0, 2.0, n_t)
    # Correlate x with alpha_i so pooled OLS is severely biased while FE is unbiased.
    x = np.column_stack((alpha_i[entity] + r.normal(size=n_e * n_t), r.normal(size=n_e * n_t)))
    y = alpha_i[entity] + gamma_t[time] + x @ [1.5, -0.8] + r.normal(scale=0.5, size=n_e * n_t)

    # Drop a few rows to verify unbalanced 2-way panel demeaning.
    keep = np.ones(len(y), dtype=bool)
    keep[[3, 19, 44, 102]] = False
    res = sm.PanelOLS(y[keep], x[keep], entity[keep], time[keep],
                      entity_effects=True, time_effects=True).fit()
    np.testing.assert_allclose(res.params, [1.5, -0.8], atol=0.15)
    assert res.rsquared_within > 0.8 and res.fvalue > 50 and "PanelOLS" in res.summary()
    cal = res.calibrate(x[~keep], y[~keep], entity=entity[~keep], time=time[~keep])
    pi = cal.predict_interval(x[:5], alpha=0.2, entity=entity[:5], time=time[:5])
    assert pi.shape == (5, 2) and np.all(pi[:, 0] <= pi[:, 1])

    # Staggered EventStudyDiD: Cohort 1 treated at t=3 (effect +2), Cohort 2 at t=5 (effect +5),
    # Never-treated control group. Sun-Abraham IW recovers exact positive dynamic ATT and passes pretrend.
    n_u, t_max = 90, 8
    ent = np.repeat(np.arange(n_u), t_max)
    tm = np.tile(np.arange(t_max), n_u)
    first_treat = np.repeat(np.array([3.0] * 30 + [5.0] * 30 + [np.inf] * 30), t_max)
    fe_u = r.normal(scale=2.0, size=n_u)[ent]
    fe_t = (0.3 * tm)
    eff = np.where((first_treat == 3.0) & (tm >= 3), 2.0 + 0.5 * (tm - 3),
          np.where((first_treat == 5.0) & (tm >= 5), 5.0, 0.0))
    y_did = fe_u + fe_t + eff + r.normal(scale=0.4, size=len(ent))

    es = sm.EventStudyDiD(y_did, ent, tm, first_treat, estimator="sun_abraham").fit()
    pt = es.pretrend_test()
    assert pt.pvalue > 0.05
    # k=0 averages 30 units with effect 2.0 and 30 units with effect 5.0 -> true IW effect = 3.5!
    k0 = int(np.where(es.event_times == 0)[0][0])
    np.testing.assert_allclose(es.event_params[k0], 3.5, atol=0.35)
    assert es.att > 2.5 and es.att_pvalue < 1e-6 and "sun_abraham" in es.summary()

    es_twfe = sm.EventStudyDiD(y_did, ent, tm, first_treat, estimator="twfe").fit()
    assert len(es_twfe.event_times) == len(es.event_times)


def test_mixedlm_and_gee():
    r = np.random.default_rng(123)
    n_g, m = 45, 6
    g = np.repeat(np.arange(n_g), m)
    x = sm.add_constant(r.normal(size=(n_g * m, 2)))
    u0 = r.normal(scale=1.5, size=n_g)[g]
    y = x @ [1.0, 2.0, -0.5] + u0 + r.normal(scale=0.6, size=n_g * m)

    # Fit on first 30 clusters, calibrate on next 10 disjoint clusters, evaluate on last 5 clusters.
    tr = g < 30
    ca = (g >= 30) & (g < 40)
    te = g >= 40
    mfit = sm.MixedLM(y[tr], x[tr], groups=g[tr]).fit(reml=True)
    assert mfit.converged and mfit.cov_re[0, 0] > 0.5 and "MixedLM" in mfit.summary()
    np.testing.assert_allclose(mfit.fe_params[1:], [2.0, -0.5], atol=0.2)
    cal_cl = mfit.calibrate(x[ca], y[ca], groups=g[ca], level="cluster")
    pi_cl = cal_cl.predict_interval(x[te], alpha=0.1)
    assert pi_cl.shape == (np.sum(te), 2) and np.all(pi_cl[:, 0] <= pi_cl[:, 1])
    cal_sim = mfit.calibrate(x[ca], y[ca], groups=g[ca], level="cluster_simultaneous")
    assert cal_sim.quantile(0.2) >= cal_cl.quantile(0.2) - 1e-12

    # Random slope MixedLM
    z_re = np.column_stack((np.ones(np.sum(tr)), x[tr, 1]))
    m2 = sm.MixedLM(y[tr], x[tr], groups=g[tr], exog_re=z_re).fit(reml=False)
    assert m2.cov_re.shape == (2, 2) and np.all(np.isfinite(m2.fe_params))

    # GEE across Independence, Exchangeable, Autoregressive + Poisson family
    for cs in (sm.Independence(), sm.Exchangeable(), sm.Autoregressive()):
        gf = sm.GEE(y[tr], x[tr], groups=g[tr], cov_struct=cs).fit()
        assert gf.converged and np.all(gf.bse > 0) and "GEE" in gf.summary()
    yp = r.poisson(np.exp(0.2 + 0.4 * x[:, 1] - 0.3 * x[:, 2]))
    gp = sm.GEE(yp[tr], x[tr], groups=g[tr], family=sm.families.Poisson(), cov_struct="exchangeable").fit()
    pi_gp = gp.calibrate(x[ca], yp[ca], score="pearson").predict_interval(x[te], alpha=0.1)
    assert np.all(pi_gp >= 0) and np.all(pi_gp == np.floor(pi_gp))


def test_var_garch_and_unit_root():
    r = np.random.default_rng(55)
    t_len = 220
    Y = np.zeros((t_len, 2))
    A1 = np.array([[0.55, 0.25], [0.0, 0.45]])
    for t in range(1, t_len):
        Y[t] = [0.1, -0.05] + A1 @ Y[t - 1] + r.normal(scale=0.5, size=2)

    vf = sm.VAR(Y[:150]).fit(maxlags=4, ic="bic")
    assert vf.k_ar == 1 and vf.is_stable() and "VAR(1)" in vf.summary()
    fc, lo, hi = vf.forecast_interval(Y[148:150], steps=3, alpha=0.1)
    assert fc.shape == (3, 2) and np.all(lo < hi)
    irf = vf.irf(periods=5, orth=True)
    fevd = vf.fevd(periods=5)
    assert irf.shape == (6, 2, 2) and fevd.shape == (2, 5, 2)
    np.testing.assert_allclose(fevd.sum(axis=-1), 1.0, atol=1e-12)
    # Series 1 Granger-causes Series 0 (A1[0,1]=0.25), whereas Series 0 does not cause Series 1 (A1[1,0]=0.0).
    assert vf.test_causality(0, 1).pvalue < 0.05
    assert vf.test_causality(1, 0).pvalue > 0.05
    cal_v = vf.calibrate_forecast(Y[150:], steps=3)
    pi_v = cal_v.predict_interval(Y[-1:], steps=3, alpha=0.1)
    assert pi_v.shape == (3, 2, 2) and np.all(pi_v[:, :, 0] <= pi_v[:, :, 1])
    assert cal_v.ellipsoid_radius(step=1, alpha=0.1) > 0

    # GARCH(1, 1) on simulated volatility clustering
    n_g = 600
    eps = np.empty(n_g)
    h = np.empty(n_g)
    h[0] = 1.0
    for t in range(n_g):
        if t > 0:
            h[t] = 0.08 + 0.12 * eps[t - 1] ** 2 + 0.80 * h[t - 1]
        eps[t] = math.sqrt(h[t]) * r.normal()
    gf = sm.GARCH(eps[:450], p=1, q=1).fit()
    assert gf.converged and 0.5 < gf.persistence < 0.999 and "GARCH(1,1)" in gf.summary()
    assert np.all(gf.forecast_variance(5) > 0)
    pi_g = gf.calibrate(eps[450:]).predict_interval(horizon=4, alpha=0.1)
    assert pi_g.shape == (4, 2) and np.all(pi_g[:, 0] < pi_g[:, 1])

    # ADF & KPSS distinguish stationary series from random walk
    rw = np.cumsum(r.normal(size=200))
    stat = r.normal(size=200)
    assert sm.adfuller(stat)["pvalue"] < 0.01 and sm.adfuller(rw)["pvalue"] > 0.10
    assert sm.kpss(stat)["pvalue"] >= 0.05 and sm.kpss(rw)["pvalue"] <= 0.025


def test_ordered_coxph_and_tobit():
    r = np.random.default_rng(88)
    # OrderedModel (logit & probit) + contiguous conformal sets
    x = r.normal(size=(360, 2))
    lat = x @ [1.3, -0.7] + r.logistic(size=360)
    yo = np.digitize(lat, [-0.8, 0.3, 1.4])
    om = sm.OrderedModel(yo[:200], x[:200], distr="logit").fit()
    assert om.converged and om.thresholds.shape == (3,) and np.all(np.diff(om.thresholds) > 0)
    np.testing.assert_allclose(om.predict(x[200:]).sum(axis=1), 1.0, atol=1e-12)
    sets = om.calibrate(x[200:300], yo[200:300], mode="contiguous").predict_set(x[300:], alpha=0.1)
    assert sets.shape == (60, 4) and sets.dtype == bool
    # Verify contiguity: every non-empty row has zero interior gaps
    for row in sets:
        ix = np.flatnonzero(row)
        if ix.size >= 2:
            assert np.all(row[ix[0]:ix[-1] + 1])
    assert sets[np.arange(60), yo[300:]].mean() >= 0.80
    assert sm.OrderedModel(yo[:200], x[:200], distr="probit").fit().converged

    # CoxPH (Breslow & Efron) + IPCW conformal survival lower bounds
    xc = r.normal(size=(350, 2))
    t_true = r.exponential(1.0 / np.exp(xc @ [0.8, -0.6]))
    t_cens = r.exponential(2.5, size=350)
    t_obs = np.minimum(t_true, t_cens)
    ev = (t_true <= t_cens).astype(float)
    cox = sm.CoxPH(t_obs[:200], xc[:200], ev[:200], ties="efron").fit()
    assert cox.converged and cox.concordance_index > 0.65 and "CoxPH" in cox.summary()
    np.testing.assert_allclose(cox.params, [0.8, -0.6], atol=0.3)
    surv = cox.predict_survival(xc[200:205], times=[0.2, 0.5, 1.0])
    assert surv.shape == (5, 3) and np.all(np.diff(surv, axis=1) <= 1e-12)
    cal_c = cox.calibrate(xc[200:300], t_obs[200:300], ev[200:300])
    lb = cal_c.predict_lower_bound(xc[300:], alpha=0.1)
    assert lb.shape == (50,) and np.all(lb >= 0) and (t_true[300:] >= lb).mean() >= 0.78

    # Tobit (left-censored at 0 and two-sided [0, 3])
    xt = sm.add_constant(r.normal(size=(360, 2)))
    y_star = xt @ [0.5, 1.5, -1.0] + r.normal(scale=1.0, size=360)
    y_left = np.maximum(0.0, y_star)
    tob = sm.Tobit(y_left[:220], xt[:220], lower=0.0).fit()
    assert tob.converged and "Tobit" in tob.summary()
    np.testing.assert_allclose(tob.beta, [0.5, 1.5, -1.0], atol=0.35)
    np.testing.assert_allclose(tob.sigma, 1.0, atol=0.25)
    pi_t = tob.calibrate(xt[220:310], y_left[220:310]).predict_interval(xt[310:], alpha=0.1)
    assert pi_t.shape == (50, 2) and np.all(pi_t[:, 0] >= 0.0)
    y_two = np.clip(y_star, 0.0, 3.0)
    tob2 = sm.Tobit(y_two[:220], xt[:220], lower=0.0, upper=3.0).fit()
    assert tob2.converged and np.all((tob2.fittedvalues >= 0.0) & (tob2.fittedvalues <= 3.0))


def test_diagnostics_suite_end_to_end():
    r = np.random.default_rng(707)
    n = 300
    x_raw = r.normal(size=(n, 3))
    x_raw[:, 2] = 0.85 * x_raw[:, 0] + 0.15 * r.normal(size=n)  # collinearity for VIF
    x = sm.add_constant(x_raw)

    # 1. Heteroskedastic DGP -> monotone variance so both BP and White reject strongly
    y_het = x @ [1.0, 2.0, -1.0, 0.5] + r.normal(scale=np.exp(0.6 * x_raw[:, 0]), size=n)
    res_het = sm.OLS(y_het, x).fit()
    bp = sm.het_breuschpagan(res_het.resid, x)
    bp_nr = sm.het_breuschpagan(res_het.resid, x, robust=False)
    wh = sm.het_white(res_het.resid, x)
    assert bp.pvalue < 1e-4 and bp_nr.pvalue < 1e-4 and wh.pvalue < 1e-4
    assert "Breusch-Pagan" in bp.summary() and "White" in wh.summary()

    # 2. ARCH(1) DGP -> ARCH-LM rejects strongly
    e_arch = np.empty(n)
    h = np.empty(n)
    h[0] = 1.0
    for t in range(n):
        if t > 0:
            h[t] = 0.2 + 0.7 * e_arch[t - 1] ** 2
        e_arch[t] = math.sqrt(h[t]) * r.normal()
    arch_res = sm.het_arch(e_arch, nlags=2)
    assert arch_res.pvalue < 1e-3 and arch_res.df == 2

    # 3. AR(1) serial correlation -> DW < 1.3, Breusch-Godfrey & Ljung-Box reject
    e_ar = np.empty(n)
    e_ar[0] = r.normal()
    for t in range(1, n):
        e_ar[t] = 0.65 * e_ar[t - 1] + r.normal()
    y_ar = x @ [1.0, 0.5, -0.3, 0.2] + e_ar
    res_ar = sm.OLS(y_ar, x).fit()
    dw = sm.durbin_watson(res_ar.resid)
    bg = sm.acorr_breusch_godfrey(res_ar, nlags=2)
    lb1 = sm.acorr_ljungbox(res_ar.resid, lags=4)
    lb_seq = sm.acorr_ljungbox(res_ar.resid, lags=[1, 2, 4])
    assert dw < 1.2 and bg.pvalue < 1e-6 and lb1.pvalue < 1e-6
    assert lb_seq["lb_stat"].shape == (3,) and lb_seq["lb_pvalue"][0] < 1e-6

    # 4. Nonlinear DGP -> Ramsey RESET rejects strongly
    y_nl = 1.0 + 1.5 * x_raw[:, 0] + 1.2 * (x_raw[:, 0] ** 2) + r.normal(scale=0.5, size=n)
    res_nl = sm.OLS(y_nl, x).fit()
    rst = sm.reset_ramsey(res_nl, power=3)
    rst_chi = sm.reset_ramsey(res_nl, power=3, use_f=False)
    assert rst.pvalue < 1e-6 and rst_chi.pvalue < 1e-6

    # 5. Structural break -> Chow test rejects strongly
    y_brk = np.concatenate([
        x[:150] @ [1.0, 1.0, -0.5, 0.2] + r.normal(scale=0.5, size=150),
        x[150:] @ [3.0, -1.5, 1.0, -0.4] + r.normal(scale=0.5, size=150),
    ])
    ch = sm.chow_test(y_brk, x, split=150)
    assert ch.pvalue < 1e-10

    # 6. Normality (Jarque-Bera & Doornik-Hansen) + VIF + Condition number
    e_norm = r.normal(size=400)
    e_skew = r.exponential(scale=1.0, size=400) - 1.0
    assert sm.jarque_bera(e_norm).pvalue > 0.05
    assert sm.doornik_hansen(e_norm).pvalue > 0.05
    assert sm.jarque_bera(e_skew).pvalue < 1e-6
    assert sm.doornik_hansen(e_skew).pvalue < 1e-6
    vifs = sm.variance_inflation_factor(x)
    assert vifs.shape == (4,) and vifs[1] > 5.0 and vifs[3] > 5.0
    np.testing.assert_allclose(vifs[1], sm.variance_inflation_factor(x, 1), rtol=1e-12)
    assert sm.condition_number(x) > 5.0


def test_iv2sls_liml_and_weak_iv_ar():
    r = np.random.default_rng(808)
    n = 600
    x_exog = sm.add_constant(r.normal(size=(n, 2)))
    z_excl = r.normal(size=(n, 3))
    # Endogenous regressor correlated with structural error u
    u_shared = r.normal(size=n)
    d = 0.8 * z_excl[:, 0] + 0.6 * z_excl[:, 1] - 0.5 * z_excl[:, 2] + 0.3 * x_exog[:, 1] + 0.8 * u_shared + 0.4 * r.normal(size=n)
    y = x_exog @ [1.0, 0.5, -0.7] + 2.0 * d + 0.9 * u_shared + 0.4 * r.normal(size=n)

    # Split into train/cal/test
    iv = sm.IV2SLS(y[:400], x_exog[:400], d[:400], z_excl[:400]).fit(cov_type="HC1")
    liml = sm.LIML(y[:400], x_exog[:400], d[:400], z_excl[:400]).fit(cov_type="HC1")
    fuller = sm.LIML(y[:400], x_exog[:400], d[:400], z_excl[:400], fuller=1.0).fit()

    # True endogenous parameter = 2.0 (OLS is severely upward biased)
    ols_b = sm.OLS(y[:400], np.column_stack((x_exog[:400], d[:400]))).fit().params[-1]
    assert ols_b > 2.25
    np.testing.assert_allclose(iv.endog_params[0], 2.0, atol=0.15)
    np.testing.assert_allclose(liml.endog_params[0], 2.0, atol=0.15)
    np.testing.assert_allclose(fuller.endog_params[0], 2.0, atol=0.15)
    assert liml.kappa >= 1.0 - 1e-10 and fuller.kappa < liml.kappa
    assert iv.first_stage_f[0] > 50.0 and iv.cragg_donald_f > 50.0
    assert "IV2SLS" in iv.summary() and "LIML" in liml.summary()

    # Diagnostics: Wu-Hausman rejects exogeneity; Sargan does not reject valid overidentifying instruments
    wh = iv.wu_hausman()
    sg = iv.sargan_test()
    assert wh.pvalue < 1e-6 and sg.df == 2 and sg.pvalue > 0.01

    # Anderson-Rubin weak-IV-robust CI covers true beta=2.0
    ar = iv.anderson_rubin_ci(alpha=0.05)
    assert ar["type"] == "bounded"
    lo, hi = ar["intervals"][0]
    assert lo < 2.0 < hi

    # Weak IV stress test: near-zero first stage still covers true beta under AR
    d_weak = 0.01 * z_excl[:, 0] + u_shared
    y_weak = x_exog @ [1.0, 0.5, -0.7] + 2.0 * d_weak + u_shared + 0.5 * r.normal(size=n)
    iv_w = sm.IV2SLS(y_weak[:400], x_exog[:400], d_weak[:400], z_excl[:400]).fit()
    assert iv_w.first_stage_f[0] < 5.0
    ar_w = iv_w.anderson_rubin_ci(alpha=0.05)
    assert ar_w["type"] in ("bounded", "disjoint", "all_real")
    assert any(a <= 2.0 <= b for a, b in ar_w["intervals"])

    # Split-conformal IV prediction intervals
    cal = iv.calibrate(x_exog[400:500], d[400:500], y[400:500])
    pi = cal.predict_interval(x_exog[500:], d[500:], alpha=0.1)
    assert pi.shape == (100, 2) and np.all(pi[:, 0] < pi[:, 1])
    cov = float(np.mean((y[500:] >= pi[:, 0]) & (y[500:] <= pi[:, 1])))
    assert cov >= 0.80

    # Cluster & HAC covariance modes work cleanly
    groups = np.repeat(np.arange(40), 10)
    assert np.all(np.isfinite(sm.IV2SLS(y[:400], x_exog[:400], d[:400], z_excl[:400]).fit(cov_type="cluster", cov_kwds={"groups": groups}).bse))
    assert np.all(np.isfinite(sm.IV2SLS(y[:400], x_exog[:400], d[:400], z_excl[:400]).fit(cov_type="HAC").bse))


def test_random_effects_between_hausman_and_bp_lm():
    r = np.random.default_rng(909)
    n_g, t_len = 80, 8
    n = n_g * t_len
    ent = np.repeat(np.arange(n_g), t_len)
    x_raw = r.normal(size=(n, 2))
    x = sm.add_constant(x_raw)
    u = r.normal(scale=1.4, size=n_g)[ent]
    e = r.normal(scale=0.7, size=n)
    y_re = x @ [1.0, 2.0, -1.2] + u + e

    # Random effects DGP: u independent of x -> BP LM rejects Pooled OLS, Hausman does NOT reject RE
    re_fit = sm.RandomEffects(y_re, x, entity=ent).fit()
    fe_fit = sm.PanelOLS(y_re, x_raw, entity=ent, entity_effects=True).fit(cov_type="nonrobust")
    be_fit = sm.BetweenOLS(y_re, x, entity=ent).fit()
    assert re_fit.converged and be_fit.converged
    np.testing.assert_allclose(re_fit.params, [1.0, 2.0, -1.2], atol=0.35)
    np.testing.assert_allclose(re_fit.sigma2_e, 0.49, atol=0.12)
    np.testing.assert_allclose(re_fit.sigma2_u, 1.96, atol=0.7)
    assert 0.5 < re_fit.theta < 1.0 and 0.6 < re_fit.rho < 0.95
    assert "RandomEffects" in re_fit.summary() and "BetweenOLS" in be_fit.summary()

    bp_panel = sm.bp_lm_panel_test(y_re, x, entity=ent)
    haus_ok = sm.hausman_test(fe_fit, re_fit)
    assert bp_panel.pvalue < 1e-10
    assert haus_ok.pvalue > 0.05

    # Correlated entity effects (FE DGP) -> Hausman strongly rejects RE!
    x_corr = x_raw.copy()
    x_corr[:, 0] += 0.9 * u
    x_c = sm.add_constant(x_corr)
    y_fe = x_c @ [1.0, 2.0, -1.2] + u + e
    fe_c = sm.PanelOLS(y_fe, x_corr, entity=ent, entity_effects=True).fit(cov_type="nonrobust")
    re_c = sm.RandomEffects(y_fe, x_c, entity=ent).fit()
    haus_rej = sm.hausman_test(fe_c, re_c)
    assert haus_rej.pvalue < 1e-4

    # Conformal calibration: both row-level and entity-simultaneous coverage on unseen entities
    tr_mask = ent < 40
    cal_mask = (ent >= 40) & (ent < 60)
    te_mask = ent >= 60
    re_tr = sm.RandomEffects(y_re[tr_mask], x[tr_mask], entity=ent[tr_mask]).fit()
    pi_row = re_tr.calibrate(x[cal_mask], y_re[cal_mask], mode="row").predict_interval(x[te_mask], alpha=0.1)
    assert float(np.mean((y_re[te_mask] >= pi_row[:, 0]) & (y_re[te_mask] <= pi_row[:, 1]))) >= 0.80
    pi_ent = re_tr.calibrate(x[cal_mask], y_re[cal_mask], entity=ent[cal_mask], mode="entity_max").predict_interval(x[te_mask], alpha=0.1)
    # Simultaneous entity-level coverage: fraction of unseen test entities where ALL 8 rows are covered
    te_ents = np.unique(ent[te_mask])
    all_cov = [
        bool(np.all((y_re[te_mask][ent[te_mask] == g] >= pi_ent[ent[te_mask] == g, 0]) &
                    (y_re[te_mask][ent[te_mask] == g] <= pi_ent[ent[te_mask] == g, 1])))
        for g in te_ents
    ]
    assert float(np.mean(all_cov)) >= 0.75


def test_johansen_vecm_and_conformal_vecm():
    r = np.random.default_rng(1010)
    t_len = 360
    # Cointegrated 3-variable system with rank r = 1:
    # y1, y2 share common random walk w1; y3 is independent random walk w2
    w1 = np.cumsum(r.normal(scale=0.6, size=t_len))
    w2 = np.cumsum(r.normal(scale=0.6, size=t_len))
    e1 = r.standard_t(df=4, size=t_len) * 0.25
    e2 = r.standard_t(df=4, size=t_len) * 0.25
    y = np.column_stack((w1 + e1, 2.0 * w1 + 1.5 + e2, w2))

    # Johansen test detects cointegration rank >= 1
    joh = sm.coint_johansen(y[:240], det_order=0, k_ar_diff=1)
    assert joh.select_rank(test="trace", signif=0.05) == 1
    assert joh.select_rank(test="maxeig", signif=0.05) == 1
    assert "Johansen" in joh.summary()
    bp = joh.bootstrap_pvalues(n_boot=79, seed=1)
    assert bp["trace_pvalues"][0] < 0.05 and bp["trace_pvalues"][1] > 0.05

    # VECM fit + cointegrating vector recovery (beta = [1, -0.5, 0] up to normalization)
    vecm = sm.VECM(y[:220], k_ar_diff=1, coint_rank=1, deterministic="ci").fit()
    assert vecm.converged and "VECM" in vecm.summary()
    np.testing.assert_allclose(vecm.beta[0, 0], 1.0, atol=1e-12)
    np.testing.assert_allclose(vecm.beta[1, 0], -0.5, atol=0.12)

    # Conformal VECM multi-step bands, ellipsoids, equilibrium spread bands & online ACI
    cal = vecm.calibrate_forecast(y[220:310], max_steps=3)
    lo, hi = cal.predict_interval(steps=3, alpha=0.1)
    rad = cal.ellipsoid_radius(steps=3, alpha=0.1)
    assert lo.shape == (3, 3) and hi.shape == (3, 3) and np.all(lo < hi)
    assert rad.shape == (3,) and np.all(rad > 0)

    sp_cal = vecm.calibrate_spreads(y[220:310])
    bands = sp_cal.equilibrium_bands(alpha=0.1, mode="asymmetric")
    assert bands.shape == (1, 2) and bands[0, 0] < bands[0, 1]
    sp_te = vecm.coint_spreads(y[310:])[:, 0]
    assert float(np.mean((sp_te >= bands[0, 0]) & (sp_te <= bands[0, 1]))) >= 0.75

    on_res = cal.online_predict_intervals(y[310:], alpha=0.1, gamma=0.04)
    assert on_res["lower"].shape == (50, 3)
    cov_on = float(np.mean((y[310:] >= on_res["lower"]) & (y[310:] <= on_res["upper"])))
    assert cov_on >= 0.75


def test_volatility_varieties_and_conformal_var_es():
    r = np.random.default_rng(1111)
    n = 900
    # Asymmetric leverage GJR-GARCH(1,1,1) with heavy-tailed Student-t(5) shocks
    eps = np.empty(n)
    h = np.empty(n)
    h[0] = 1.0
    z_raw = r.standard_t(df=5, size=n) / math.sqrt(5.0 / 3.0)
    for t in range(n):
        if t > 0:
            neg = 1.0 if eps[t - 1] < 0.0 else 0.0
            h[t] = 0.06 + (0.04 + 0.16 * neg) * (eps[t - 1] ** 2) + 0.82 * h[t - 1]
        eps[t] = math.sqrt(h[t]) * z_raw[t]
    y = 0.02 + eps

    gjr_n = sm.GJRGARCH(y[:550], p=1, o=1, q=1, dist="normal").fit()
    gjr_t = sm.GJRGARCH(y[:550], p=1, o=1, q=1, dist="t").fit()
    eg_t = sm.EGARCH(y[:550], p=1, o=1, q=1, dist="t").fit()
    ap_t = sm.APARCH(y[:550], p=1, o=1, q=1, dist="t").fit()

    assert gjr_n.converged and gjr_t.converged and eg_t.converged and ap_t.converged
    # Student-t log-likelihood strictly beats Gaussian on t(5) data, and GJR captures positive leverage
    assert gjr_t.llf > gjr_n.llf + 5.0
    assert gjr_t.gamma[0] > 0.05 and eg_t.gamma[0] < -0.02
    assert gjr_t.nu is not None and 2.5 < gjr_t.nu < 15.0
    assert "GJRGARCH" in gjr_t.summary() and "EGARCH" in eg_t.summary() and "APARCH" in ap_t.summary()

    # Asymmetric conformal intervals, multi-step Conformal VaR & ES, and online ACI
    cal = gjr_t.calibrate(y[550:750], max_horizon=5)
    iv = cal.predict_interval(horizon=5, alpha=0.1, mode="asymmetric")
    assert iv.shape == (5, 2) and np.all(iv[:, 0] < iv[:, 1])
    var1 = cal.predict_var(horizon=1, alpha=0.05)
    es1 = cal.predict_es(horizon=1, alpha=0.05)
    var5 = cal.predict_var(horizon=5, alpha=0.05)
    es5 = cal.predict_es(horizon=5, alpha=0.05)
    assert es1 <= var1 and es5 <= var5 and var5 < var1

    # Online ACI stays calibrated even under a 2.5x volatility regime jump in test stream
    y_shock = y[750:].copy()
    y_shock[50:] *= 2.5
    on = cal.run_online(y_shock, alpha=0.10, gamma=0.04, mode="asymmetric")
    cov_iv = float(np.mean((y_shock >= on["lower"]) & (y_shock <= on["upper"])))
    assert cov_iv >= 0.78


def test_conformal_model_selection_mcs_and_econometric_wrappers():
    r = np.random.default_rng(1212)
    # 1. ConformalMCS: randomization & anytime-valid e-value SMCS
    t_len = 250
    base_l = r.exponential(scale=1.0, size=t_len)
    losses = np.column_stack((
        base_l + r.normal(0.0, 0.05, size=t_len),          # m0: tied best
        base_l + r.normal(0.01, 0.05, size=t_len),         # m1: tied best
        base_l + 0.65 + r.normal(0.0, 0.1, size=t_len),    # m2: clearly dominated
        base_l + 1.40 + r.normal(0.0, 0.1, size=t_len),    # m3: severely dominated
    ))
    names = ["best_A", "best_B", "bad_C", "terrible_D"]
    mcs_r = sm.ConformalMCS(alpha=0.05, method="randomization", seed=0).fit(losses, names=names)
    mcs_e = sm.ConformalMCS(alpha=0.05, method="evalue").fit(losses, names=names)
    assert "best_A" in mcs_r.included and "terrible_D" in mcs_r.eliminated and "bad_C" in mcs_r.eliminated
    assert "best_A" in mcs_e.included and "terrible_D" in mcs_e.eliminated and "bad_C" in mcs_e.eliminated
    assert "ConformalMCS" in mcs_r.summary() and "ConformalMCS" in mcs_e.summary()

    # 2. ConformalModelSelector (vfcp, efcp, mcs_ensemble) + post-selection coverage validity
    n = 900
    x = sm.add_constant(r.normal(size=(n, 3)))
    y = x @ [1.0, 2.0, -1.5, 0.8] + r.standard_t(df=4, size=n) * 0.6
    # Candidate 0: true OLS; Candidate 1: RLM (nearly tied); Candidate 2: misspecified intercept-only; Candidate 3: noisy
    fit_ols = sm.OLS(y[:300], x[:300]).fit()
    fit_rlm = sm.RLM(y[:300], x[:300]).fit()
    cands = {
        "OLS": fit_ols,
        "RLM": fit_rlm,
        "InterceptOnly": lambda X: np.full(len(X), float(np.mean(y[:300]))),
        "WrongSlope": lambda X: fit_ols.predict(X) + 2.5 * X[:, 1],
    }
    for strat in ("vfcp", "efcp", "mcs_ensemble"):
        sel = sm.ConformalModelSelector(cands, strategy=strat, criterion="wis", seed=0).calibrate(x[300:600], y[300:600], alpha=0.10)
        iv = sel.predict_interval(x[600:])
        cov = float(np.mean((y[600:] >= iv[:, 0]) & (y[600:] <= iv[:, 1])))
        assert cov >= 0.85, f"{strat} undercovered: {cov:.3f}"
        assert "InterceptOnly" not in sel.selected and "WrongSlope" not in sel.selected
        assert "ConformalModelSelector" in sel.summary()

    # 3. Weighted majority-vote interval combiner (Gasparin & Ramdas 2024)
    iv1 = fit_ols.calibrate(x[300:600], y[300:600]).predict_interval(x[600:], alpha=0.10)
    iv2 = fit_rlm.calibrate(x[300:600], y[300:600]).predict_interval(x[600:], alpha=0.10)
    iv_comb = sm.combine_conformal_intervals([iv1, iv2], weights=[0.5, 0.5])
    assert iv_comb.shape == iv1.shape and np.all(iv_comb[:, 0] <= iv_comb[:, 1])
    assert float(np.mean((y[600:] >= iv_comb[:, 0]) & (y[600:] <= iv_comb[:, 1]))) >= 0.85

    # 4. High-level econometric conformal selectors: select_volatility_model & select_vecm_rank
    eps_v = np.empty(420)
    hv = np.empty(420)
    hv[0] = 1.0
    for t in range(420):
        if t > 0:
            hv[t] = 0.08 + (0.05 + 0.18 * (eps_v[t - 1] < 0)) * eps_v[t - 1] ** 2 + 0.80 * hv[t - 1]
        eps_v[t] = math.sqrt(hv[t]) * r.normal()
    vol_sel = sm.select_volatility_model(eps_v[:280], eps_v[280:], models=("garch", "gjr", "egarch"), dist="normal", mcs_method="evalue")
    assert vol_sel["best_name"] in ("garch", "gjr", "egarch")
    assert vol_sel["best_calibrated"].predict_var(horizon=1, alpha=0.05) < 0.0

    w1 = np.cumsum(r.normal(scale=0.5, size=260))
    w2 = np.cumsum(r.normal(scale=0.5, size=260))
    y_c = np.column_stack((w1 + r.normal(scale=0.2, size=260), 1.5 * w1 + r.normal(scale=0.2, size=260), w2))
    vecm_sel = sm.select_vecm_rank(y_c[:180], y_c[180:], k_ar_diff=1, max_steps=2, mcs_method="randomization")
    assert vecm_sel["best_rank"] in (1, 2) and vecm_sel["mcs"].included




