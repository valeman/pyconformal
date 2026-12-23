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


def test_diagnostics_and_iv2sls_reference():
    import statsmodels.api as ref
    from statsmodels.stats.diagnostic import (
        acorr_breusch_godfrey as ref_bg,
        acorr_ljungbox as ref_lb,
        het_arch as ref_arch,
        het_breuschpagan as ref_bp,
        het_white as ref_white,
    )
    from statsmodels.stats.outliers_influence import (
        reset_ramsey as ref_reset,
        variance_inflation_factor as ref_vif,
    )
    from statsmodels.stats.stattools import (
        durbin_watson as ref_dw,
        jarque_bera as ref_jb,
    )
    from statsmodels.sandbox.regression.gmm import IV2SLS as RefIV2SLS

    r = np.random.default_rng(1234)
    n = 240
    x = sm.add_constant(r.normal(size=(n, 3)))
    y = x @ [1.0, 2.0, -1.0, 0.5] + 0.4 * (x[:, 1] ** 2) + r.normal(scale=0.5 + 0.8 * np.abs(x[:, 1]), size=n)

    a_ols = sm.OLS(y, x).fit()
    b_ols = ref.OLS(y, x).fit()

    # Breusch-Pagan (Koenker studentized)
    a_bp = sm.het_breuschpagan(a_ols.resid, x, robust=True)
    b_bp = ref_bp(b_ols.resid, x)
    np.testing.assert_allclose(a_bp.statistic, b_bp[0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(a_bp.pvalue, b_bp[1], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(a_bp.fvalue, b_bp[2], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(a_bp.f_pvalue, b_bp[3], rtol=1e-10, atol=1e-10)

    # White heteroskedasticity test
    a_wh = sm.het_white(a_ols.resid, x)
    b_wh = ref_white(b_ols.resid, x)
    np.testing.assert_allclose(a_wh.statistic, b_wh[0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(a_wh.pvalue, b_wh[1], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(a_wh.fvalue, b_wh[2], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(a_wh.f_pvalue, b_wh[3], rtol=1e-10, atol=1e-10)

    # ARCH-LM
    import warnings
    a_arch = sm.het_arch(a_ols.resid, nlags=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        b_arch = ref_arch(b_ols.resid, nlags=3)
    np.testing.assert_allclose(a_arch.statistic, b_arch[0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(a_arch.pvalue, b_arch[1], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(a_arch.fvalue, b_arch[2], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(a_arch.f_pvalue, b_arch[3], rtol=1e-10, atol=1e-10)

    # Durbin-Watson
    np.testing.assert_allclose(sm.durbin_watson(a_ols.resid), ref_dw(b_ols.resid), rtol=1e-12, atol=1e-12)

    # Breusch-Godfrey
    a_bg = sm.acorr_breusch_godfrey(a_ols, nlags=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        b_bg = ref_bg(b_ols, nlags=3)
    np.testing.assert_allclose(a_bg.statistic, b_bg[0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(a_bg.pvalue, b_bg[1], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(a_bg.fvalue, b_bg[2], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(a_bg.f_pvalue, b_bg[3], rtol=1e-10, atol=1e-10)

    # Ljung-Box
    a_lb = sm.acorr_ljungbox(a_ols.resid, lags=[1, 3, 6])
    b_lb = ref_lb(b_ols.resid, lags=[1, 3, 6])
    np.testing.assert_allclose(a_lb["lb_stat"], b_lb["lb_stat"].to_numpy(), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(a_lb["lb_pvalue"], b_lb["lb_pvalue"].to_numpy(), rtol=1e-10, atol=1e-10)

    # Ramsey RESET
    a_rst = sm.reset_ramsey(a_ols, power=3, use_f=True)
    b_rst = ref_reset(b_ols, degree=3)
    np.testing.assert_allclose(a_rst.fvalue, float(b_rst.fvalue), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(a_rst.pvalue, float(b_rst.pvalue), rtol=1e-10, atol=1e-10)

    # Jarque-Bera
    a_jb = sm.jarque_bera(a_ols.resid)
    b_jb = ref_jb(b_ols.resid)
    np.testing.assert_allclose(a_jb.statistic, b_jb[0], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(a_jb.pvalue, b_jb[1], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(a_jb.extra["skew"], b_jb[2], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(a_jb.extra["kurtosis"], b_jb[3], rtol=1e-11, atol=1e-11)

    # VIF (all columns & single column)
    a_vifs = sm.variance_inflation_factor(x)
    b_vifs = np.array([ref_vif(x, j) for j in range(x.shape[1])])
    np.testing.assert_allclose(a_vifs, b_vifs, rtol=1e-11, atol=1e-11)

    # IV2SLS exact parity vs statsmodels.sandbox.regression.gmm.IV2SLS
    z_excl = r.normal(size=(n, 2))
    u = r.normal(size=n)
    d = 0.7 * z_excl[:, 0] - 0.5 * z_excl[:, 1] + 0.3 * x[:, 1] + 0.7 * u + 0.5 * r.normal(size=n)
    y_iv = x @ [1.0, 0.8, -0.4, 0.2] + 1.5 * d + 0.8 * u + 0.5 * r.normal(size=n)
    w_iv = np.column_stack((x, d))
    z_all = np.column_stack((x, z_excl))
    a_iv = sm.IV2SLS(y_iv, x, d, z_excl).fit(cov_type="nonrobust")
    b_iv = RefIV2SLS(y_iv, w_iv, z_all).fit()
    np.testing.assert_allclose(a_iv.params, b_iv.params, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(a_iv.bse, b_iv.bse, rtol=1e-11, atol=1e-11)


def test_johansen_and_vecm_reference():
    from statsmodels.tsa.vector_ar.vecm import VECM as RefVECM, coint_johansen as ref_johansen

    r = np.random.default_rng(2026)
    t_len = 220
    w1 = np.cumsum(r.normal(scale=0.6, size=t_len))
    w2 = np.cumsum(r.normal(scale=0.6, size=t_len))
    y = np.column_stack((w1 + r.normal(scale=0.25, size=t_len), 1.8 * w1 + 2.0 + r.normal(scale=0.25, size=t_len), w2))

    # Exact parity on coint_johansen across det_order in (-1, 0, 1) and k_ar_diff in (1, 2)
    import warnings
    for det_order in (-1, 0, 1):
        for k_diff in (1, 2):
            a_j = sm.coint_johansen(y, det_order=det_order, k_ar_diff=k_diff)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                b_j = ref_johansen(y, det_order=det_order, k_ar_diff=k_diff)
            np.testing.assert_allclose(a_j.eig, b_j.eig, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(a_j.lr1, b_j.lr1, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(a_j.lr2, b_j.lr2, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(a_j.cvt, b_j.cvt, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(a_j.cvm, b_j.cvm, rtol=1e-10, atol=1e-10)

    # Exact parity on VECM across deterministic specs ("n", "co", "ci", "lo", "li")
    for det in ("n", "co", "ci", "lo", "li"):
        a_v = sm.VECM(y, k_ar_diff=1, coint_rank=1, deterministic=det).fit()
        b_v = RefVECM(y, k_ar_diff=1, coint_rank=1, deterministic=det).fit()
        np.testing.assert_allclose(a_v.beta, b_v.beta, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(a_v.alpha, b_v.alpha, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(a_v.gamma, b_v.gamma, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(a_v.sigma_u, b_v.sigma_u, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(a_v.forecast(steps=5), b_v.predict(steps=5), rtol=1e-8, atol=1e-8)




