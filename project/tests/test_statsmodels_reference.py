"""Reference comparisons use statsmodels only as an optional test dependency."""
import numpy as np
import pytest

import pyconformal.statsmodels.api as sm

ref = pytest.importorskip("statsmodels.api")


@pytest.mark.parametrize("cls", ["OLS", "WLS", "GLS"])
@pytest.mark.parametrize("cov", ["nonrobust", "HC0", "HC1", "HC2", "HC3"])
def test_linear_reference(cls, cov):
    r = np.random.default_rng(323)
    x = sm.add_constant(r.normal(size=(90, 4)))
    y = x @ r.normal(size=5) + r.normal(size=len(x))
    ix = np.arange(len(y))
    kwargs = {"OLS": {}, "WLS": {"weights": np.exp(x[:, 1])},
              "GLS": {"sigma": .45 ** abs(ix[:, None]-ix)}}[cls]
    a = getattr(sm, cls)(y, x, **kwargs).fit(cov_type=cov)
    b = getattr(ref, cls)(y, x, **kwargs).fit(cov_type=cov)
    for attr in ("params", "bse", "resid", "fittedvalues", "pvalues", "rsquared", "rsquared_adj", "ssr", "aic", "bic", "llf"):
        np.testing.assert_allclose(getattr(a, attr), getattr(b, attr), atol=2e-10)
    if cls == "OLS":
        for obs in [False,True]:
            np.testing.assert_allclose(a.get_prediction(x[:3]).conf_int(obs=obs, alpha=.1),
                                       b.get_prediction(x[:3]).conf_int(obs=obs, alpha=.1), atol=2e-9)
    np.testing.assert_allclose(a.cov_params(), b.cov_params(), atol=2e-10)
    np.testing.assert_allclose(a.conf_int(.1), b.conf_int(.1), atol=2e-10)


@pytest.mark.parametrize("family", ["Gaussian", "Poisson", "Binomial", "Gamma", "GammaLog", "NegativeBinomial"])
def test_glm_reference(family):
    r = np.random.default_rng(105)
    x = sm.add_constant(r.uniform(-1, 1, (500, 3)))
    eta = x @ [.6, .08, -.15, .16]
    y = {"Gaussian": eta + r.normal(size=len(x)),
         "Poisson": r.poisson(np.exp(eta)),
         "Binomial": r.binomial(1, 1/(1+np.exp(-eta))),
         "Gamma": r.gamma(4., .25/eta),
         "GammaLog": r.gamma(3., np.exp(eta)/3.),
         "NegativeBinomial": r.negative_binomial(2, 2/(2+np.exp(eta)))}[family]
    if family == "GammaLog":
        ours = sm.families.Gamma(link="log")
        theirs = ref.families.Gamma(link=ref.families.links.Log())
    elif family == "NegativeBinomial":
        ours, theirs = sm.families.NegativeBinomial(alpha=.5), ref.families.NegativeBinomial(alpha=.5)
    else:
        ours, theirs = getattr(sm.families, family)(), getattr(ref.families, family)()
    a = sm.GLM(y, x, family=ours).fit()
    import warnings
    from statsmodels.tools.sm_exceptions import DomainWarning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DomainWarning)
        b = ref.GLM(y, x, family=theirs).fit(tol=1e-12)
    np.testing.assert_allclose(a.params, b.params, atol=2e-8)
    np.testing.assert_allclose(a.predict(x[:5]), b.predict(x[:5]), atol=2e-8)
    np.testing.assert_allclose(a.bse, b.bse, atol=1e-7)


@pytest.mark.parametrize("name", ["Logit", "Probit", "Poisson"])
def test_discrete_reference(name):
    r = np.random.default_rng(4)
    x = sm.add_constant(r.normal(size=(400, 3)))
    y = r.poisson(np.exp(.3*x[:, 2])) if name == "Poisson" else r.binomial(1, .4, len(x))
    ours = getattr(sm, name)(y, x).fit(disp=False)
    theirs = getattr(ref, name)(y, x).fit(disp=False)
    np.testing.assert_allclose(ours.params, theirs.params, atol=1e-7)
    np.testing.assert_allclose(ours.predict(x), theirs.predict(x), atol=1e-7)


@pytest.mark.parametrize("q", [.1,.5,.9])
def test_pinball_oracle(q):
    from scipy.optimize import linprog
    r = np.random.default_rng(291)
    x = sm.add_constant(r.normal(size=(120,4)))
    y = x[:,3]+r.standard_t(2,size=len(x))
    a = sm.QuantReg(y,x).fit(q=q)
    b = linprog(-y,A_eq=x.T,b_eq=np.zeros(x.shape[1]),bounds=(q-1,q),method="highs")
    assert b.success
    np.testing.assert_allclose(np.maximum(q*a.resid,(q-1)*a.resid).sum(),-b.fun,atol=2e-7)


def test_huber_reference():
    r = np.random.default_rng(45)
    x = sm.add_constant(r.normal(size=(400,3)))
    y = x[:,1]+r.standard_t(2,size=len(x))
    a = sm.RLM(y,x).fit()
    b = ref.RLM(y,x).fit(maxiter=200,tol=1e-10)
    np.testing.assert_allclose(a.params,b.params,atol=2e-7)


def test_cluster_hac_tests_and_influence_reference():
    r = np.random.default_rng(7)
    x = sm.add_constant(r.normal(size=(120, 3)))
    y = x @ [1.0, 2.0, -0.5, 0.3] + r.normal(size=120)
    groups = np.repeat(np.arange(20), 6)

    for cov, kw in [("cluster", {"groups": groups}), ("HAC", {"maxlags": 3})]:
        a = sm.OLS(y, x).fit(cov_type=cov, cov_kwds=kw)
        b = ref.OLS(y, x).fit(cov_type=cov, cov_kwds=kw)
        np.testing.assert_allclose(a.params, b.params, atol=1e-12)
        np.testing.assert_allclose(a.cov_params(), b.cov_params(), atol=1e-10)
        np.testing.assert_allclose(a.bse, b.bse, atol=1e-10)
        np.testing.assert_allclose(a.pvalues, b.pvalues, atol=1e-10)
        np.testing.assert_allclose(a.conf_int(.1), b.conf_int(.1), atol=1e-10)
        np.testing.assert_allclose(a.fvalue, b.fvalue, rtol=1e-9)
        np.testing.assert_allclose(a.f_pvalue, b.f_pvalue, atol=1e-10)

    a0 = sm.OLS(y, x).fit()
    b0 = ref.OLS(y, x).fit()
    np.testing.assert_allclose(a0.fvalue, b0.fvalue, rtol=1e-11)
    np.testing.assert_allclose(a0.f_pvalue, b0.f_pvalue, atol=1e-12)
    rmat = [[0, 1, 0, 0], [0, 0, 1, 0]]
    fa, fb = a0.f_test(rmat), b0.f_test(rmat)
    np.testing.assert_allclose(fa.fvalue, float(fb.fvalue), rtol=1e-11)
    np.testing.assert_allclose(fa.pvalue, float(fb.pvalue), atol=1e-12)
    wa, wb = a0.wald_test(rmat, use_f=False), b0.wald_test(rmat, use_f=False, scalar=True)
    np.testing.assert_allclose(wa.statistic, float(wb.statistic), rtol=1e-11)
    np.testing.assert_allclose(wa.pvalue, float(wb.pvalue), atol=1e-12)

    ia, ib = a0.get_influence(), b0.get_influence()
    np.testing.assert_allclose(ia.hat_matrix_diag, ib.hat_matrix_diag, atol=1e-12)
    np.testing.assert_allclose(ia.resid_studentized_internal, ib.resid_studentized_internal, atol=1e-11)
    np.testing.assert_allclose(ia.resid_studentized_external, ib.resid_studentized_external, atol=1e-11)
    np.testing.assert_allclose(ia.cooks_distance[0], ib.cooks_distance[0], atol=1e-11)
    np.testing.assert_allclose(ia.cooks_distance[1], ib.cooks_distance[1], atol=1e-10)


def test_offset_nb2_zip_mnlogit_reference():
    r = np.random.default_rng(7)
    x = sm.add_constant(r.normal(size=(300, 3)))
    off = r.normal(scale=0.3, size=300)
    exp_ = np.exp(r.normal(scale=0.3, size=300))
    yp = r.poisson(np.exp(x @ [0.5, 0.3, -0.2, 0.1] + off + np.log(exp_)))
    ap = sm.Poisson(yp, x, offset=off, exposure=exp_).fit(disp=False)
    bp = ref.Poisson(yp, x, offset=off, exposure=exp_).fit(disp=False)
    np.testing.assert_allclose(ap.params, bp.params, atol=1e-7)
    np.testing.assert_allclose(ap.predict(x[:5], offset=off[:5], exposure=exp_[:5]),
                               bp.predict(x[:5], offset=off[:5], exposure=exp_[:5]), atol=1e-7)

    yc = r.negative_binomial(2, 2 / (2 + np.exp(x @ [0.5, 0.3, -0.2, 0.1])))
    anb = sm.NegativeBinomial(yc, x).fit(disp=False)
    bnb = ref.NegativeBinomial(yc, x).fit(method="newton", disp=False)
    np.testing.assert_allclose(anb.params, bnb.params, atol=1e-10)
    np.testing.assert_allclose(anb.bse, bnb.bse, atol=1e-10)
    np.testing.assert_allclose(anb.llf, bnb.llf, atol=1e-10)
    np.testing.assert_allclose(anb.predict(x[:5]), bnb.predict(x[:5]), atol=1e-10)

    ym = r.integers(0, 3, size=300)
    amn = sm.MNLogit(ym, x).fit(disp=False)
    bmn = ref.MNLogit(ym, x).fit(disp=False)
    np.testing.assert_allclose(amn.params, bmn.params, atol=1e-6)
    np.testing.assert_allclose(amn.bse, bmn.bse, atol=1e-6)
    np.testing.assert_allclose(amn.llf, bmn.llf, atol=1e-7)
    np.testing.assert_allclose(amn.predict(x[:10]), bmn.predict(x[:10]), atol=1e-6)

    from statsmodels.discrete.count_model import ZeroInflatedPoisson as RefZIP
    sz = r.random(300) < 0.3
    yz = np.where(sz, 0, r.poisson(np.exp(x @ [0.7, 0.4, -0.2, 0.1])))
    az = sm.ZeroInflatedPoisson(yz, x).fit(disp=False)
    bz = RefZIP(yz, x).fit(method="bfgs", maxiter=300, disp=False)
    np.testing.assert_allclose(az.llf, bz.llf, atol=1e-5)
    np.testing.assert_allclose(az.params, bz.params, atol=2e-4)


def test_panel_ols_reference():
    r = np.random.default_rng(19)
    n_e, n_t = 15, 6
    entity = np.repeat(np.arange(n_e), n_t)
    time = np.tile(np.arange(n_t), n_e)
    x = r.normal(size=(n_e * n_t, 2))
    y = r.normal(size=n_e)[entity] + r.normal(size=n_t)[time] + x @ [1.2, -0.7] + r.normal(size=n_e * n_t)
    # Build explicit dummy matrix for exact LSDV comparison in statsmodels OLS.
    d_e = np.eye(n_e)[entity]
    d_t = np.eye(n_t)[time][:, 1:]
    x_lsdv = np.column_stack((x, d_e, d_t))
    a = sm.PanelOLS(y, x, entity, time, entity_effects=True, time_effects=True).fit(cov_type="nonrobust")
    b = ref.OLS(y, x_lsdv).fit()
    np.testing.assert_allclose(a.params, b.params[:2], atol=1e-10)
    np.testing.assert_allclose(a.bse, b.bse[:2], atol=1e-10)
    a_cl = sm.PanelOLS(y, x, entity, time, entity_effects=True, time_effects=True).fit(cov_type="cluster")
    b_cl = ref.OLS(y, x_lsdv).fit(cov_type="cluster", cov_kwds={"groups": entity})
    np.testing.assert_allclose(a_cl.bse, b_cl.bse[:2], atol=1e-9)


def test_mixedlm_and_gee_reference():
    r = np.random.default_rng(42)
    g = np.repeat(np.arange(30), 8)
    n = len(g)
    x = sm.add_constant(r.normal(size=(n, 2)))
    u0 = r.normal(scale=1.2, size=30)[g]
    y = x @ [1.0, 2.0, -0.5] + u0 + r.normal(scale=0.8, size=n)

    for reml in (True, False):
        a = sm.MixedLM(y, x, groups=g).fit(reml=reml)
        b = ref.MixedLM(y, x, groups=g).fit(reml=reml)
        np.testing.assert_allclose(a.fe_params, b.fe_params, atol=1e-5)
        np.testing.assert_allclose(a.bse_fe, b.bse_fe, atol=1e-5)
        np.testing.assert_allclose(a.cov_re, b.cov_re, atol=1e-4)
        np.testing.assert_allclose(a.scale, b.scale, atol=1e-5)
        np.testing.assert_allclose(a.llf, b.llf, atol=1e-5)
        assert a.llf >= b.llf - 1e-8

    ga = sm.GEE(y, x, groups=g, cov_struct=sm.Exchangeable()).fit()
    gb = ref.GEE(y, x, groups=g, cov_struct=ref.cov_struct.Exchangeable()).fit()
    np.testing.assert_allclose(ga.params, gb.params, atol=1e-6)
    np.testing.assert_allclose(ga.bse, gb.bse, atol=1e-5)
    np.testing.assert_allclose(ga.cov_struct.dep_params, gb.cov_struct.dep_params, atol=1e-5)
    np.testing.assert_allclose(ga.scale, gb.scale, atol=1e-6)


def test_var_adf_kpss_reference():
    from statsmodels.tsa.api import VAR as RefVAR
    from statsmodels.tsa.stattools import adfuller as ref_adf, kpss as ref_kpss

    r = np.random.default_rng(42)
    Y = np.zeros((160, 2))
    A1 = np.array([[0.5, 0.1], [-0.2, 0.4]])
    A2 = np.array([[-0.1, 0.05], [0.1, -0.15]])
    for t in range(2, 160):
        Y[t] = [0.2, -0.1] + A1 @ Y[t - 1] + A2 @ Y[t - 2] + r.normal(scale=0.5, size=2)

    a = sm.VAR(Y).fit(2)
    b = RefVAR(Y).fit(2)
    np.testing.assert_allclose(a.coefs, b.coefs, atol=1e-11)
    np.testing.assert_allclose(a.intercept, b.intercept, atol=1e-11)
    np.testing.assert_allclose(a.sigma_u, b.sigma_u, atol=1e-11)
    np.testing.assert_allclose(a.forecast(Y[-2:], 4), b.forecast(Y[-2:], 4), atol=1e-11)
    np.testing.assert_allclose(a.irf(5, orth=True), b.irf(5).orth_irfs, atol=1e-10)

    import warnings
    from statsmodels.tools.sm_exceptions import InterpolationWarning
    adf_a = sm.adfuller(Y[:, 0], maxlag=2, autolag=None)
    adf_b = ref_adf(Y[:, 0], maxlag=2, autolag=None, result_object=False)
    np.testing.assert_allclose(adf_a["statistic"], adf_b[0], atol=1e-11)
    kpss_a = sm.kpss(Y[:, 0], regression="c", nlags=4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        kpss_b = ref_kpss(Y[:, 0], regression="c", nlags=4, result_object=False)
    np.testing.assert_allclose(kpss_a["statistic"], kpss_b[0], atol=1e-11)


def test_ordered_and_coxph_reference():
    from statsmodels.miscmodels.ordinal_model import OrderedModel as RefOrdered
    from statsmodels.duration.hazard_regression import PHReg as RefPHReg

    r = np.random.default_rng(42)
    xo = r.normal(size=(250, 2))
    lat = xo @ [1.2, -0.8] + r.logistic(size=250)
    yo = np.digitize(lat, [-0.6, 0.8])
    for distr in ("logit", "probit"):
        ao = sm.OrderedModel(yo, xo, distr=distr).fit()
        bo = RefOrdered(yo, xo, distr=distr).fit(method="bfgs", disp=False)
        np.testing.assert_allclose(ao.llf, bo.llf, atol=1e-6)
        np.testing.assert_allclose(ao.params, bo.params, atol=5e-5)
        np.testing.assert_allclose(ao.bse, bo.bse, atol=5e-4)
        np.testing.assert_allclose(ao.predict(xo[:10]), bo.model.predict(bo.params, exog=xo[:10]), atol=5e-5)

    xc = r.normal(size=(200, 2))
    t_ev = r.exponential(1.0 / np.exp(xc @ [0.7, -0.5]))
    t_c = r.exponential(2.0, size=200)
    t_obs = np.minimum(t_ev, t_c)
    # Introduce exact ties to test both Breslow and Efron tie handling!
    t_obs = np.round(t_obs, 1)
    status = (t_ev <= t_c).astype(int)
    for ties in ("breslow", "efron"):
        ac = sm.CoxPH(t_obs, xc, status, ties=ties).fit()
        bc = RefPHReg(t_obs, xc, status=status, ties=ties).fit()
        np.testing.assert_allclose(ac.params, bc.params, atol=1e-8)
        np.testing.assert_allclose(ac.bse, bc.bse, atol=1e-8)
        np.testing.assert_allclose(ac.llf, bc.llf, atol=1e-8)


