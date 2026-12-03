"""Places 31 and below of the conformal forecasting study: the same intervals
as the study's code on a stored stream, plus behaviour checks.

``tests/data/places31_reference.npz`` holds the study's intervals at levels
0.05, 0.1 and 0.5 (outcomes revealed in batches of 10) on the stream stored in
``places21_30_reference.npz``, and the Ridge split residuals and forecasts the
study used (calibration on the last 20% or 50% of the training rows).
"""
import math
import pathlib

import numpy as np
import pytest

import pyconformal as pc

DATA = pathlib.Path(__file__).parent / "data"
S = np.load(DATA / "places21_30_reference.npz")
REF = np.load(DATA / "places31_reference.npz")
A = [float(a) for a in REF["alphas"]]
Xtr, ytr, Xte, yte = S["Xtr"], S["ytr"], S["Xte"], S["yte"]
B = 10


def _check(name, lo, hi, pt=None, tol=1e-12):
    rl, rh = REF[f"{name}/lower"], REF[f"{name}/upper"]
    fin = np.isfinite(rl) & np.isfinite(rh)
    assert np.array_equal(np.isfinite(lo), np.isfinite(rl)) and np.array_equal(np.isfinite(hi), np.isfinite(rh))
    w = float(np.max((rh - rl)[fin]))
    assert np.max(np.abs(lo - rl)[fin]) <= tol * w
    assert np.max(np.abs(hi - rh)[fin]) <= tol * w
    if pt is not None:
        assert np.max(np.abs(pt - REF[f"{name}/point"])) <= tol * w


def _split(res):
    iv = res.intervals
    return iv[:, 0, :].T, iv[:, 1, :].T, getattr(res, "predictions", None)


def _tracker(make, key="cal20", signed=False):
    cal, p = REF[f"{key}/resid"], REF[f"{key}/pred"]
    lo, hi = [], []
    for a in A:
        t = make(a)
        if signed:
            r = t.calibrate(residuals=cal).run(residuals=yte - p, batch_size=B)
        else:
            r = t.calibrate(scores=np.abs(cal)).run(scores=np.abs(yte - p), batch_size=B)
        sh = getattr(r, "shifts", 0.0)
        lo.append(p - r.thresholds + sh)
        hi.append(p + r.thresholds + sh)
    return np.array(lo), np.array(hi), p


# ----------------------------------------------------------------- exactness

TRACKERS = {
    "DDCI": lambda a: pc.DDCI(alpha=a),
    "ECI": lambda a: pc.ECI(alpha=a),
    "ECI_cutoff": lambda a: pc.ECI(alpha=a, variant="cutoff"),
    "ECI_integral": lambda a: pc.ECI(alpha=a, variant="integral"),
    "UPOCP": lambda a: pc.UPOCP(alpha=a),
}


@pytest.mark.parametrize("name", sorted(TRACKERS))
def test_trackers_match_study(name):
    _check(name, *_tracker(TRACKERS[name]), tol=1e-11)


def _pid_csat():
    T = 1000
    return 2 / math.pi * (math.ceil(math.log(T) * 0.01) - 1 / math.log(T))


def test_quantile_tracker_matches_study():
    _check("QuantileTracker", *_tracker(lambda a: pc.ConformalPID(alpha=a, KI=0.0, Csat=1.0, unit_free=True)), tol=1e-11)


def test_conformal_pi_matches_study():
    ki = float(np.max(np.abs(REF["cal20/resid"])))
    make = lambda a: pc.ConformalPID(alpha=a, KI=ki, Csat=_pid_csat(), unit_free=True)
    _check("ConformalPI", *_tracker(make), tol=1e-11)


def test_wang_hyndman_clip_matches_study():
    cal, p = REF["cal20/resid"], REF["cal20/pred"]
    lo, hi = [], []
    for a in A:
        r = pc.WangHyndmanACP(alpha=a, clip=True).calibrate(residuals=cal).run(residuals=yte - p, batch_size=B)
        lo.append(p - r.lower_margins)
        hi.append(p + r.upper_margins)
    _check("WH_ACP_clip", np.array(lo), np.array(hi), tol=1e-12)


WH = {
    "WH_SCP": lambda a: pc.WangHyndmanSCP(alpha=a),
    "WH_WCP": lambda a: pc.WangHyndmanSCP(alpha=a, weighted=True),
    "WH_PID": lambda a: pc.WangHyndmanPID(alpha=a),
    "WH_ACP": lambda a: pc.WangHyndmanACP(alpha=a),
}


@pytest.mark.parametrize("compiled", [True, False])
@pytest.mark.parametrize("name", sorted(WH))
def test_wang_hyndman_family_matches_study(name, compiled, monkeypatch):
    import pyconformal.trackers as T

    if not compiled:
        monkeypatch.setattr(T, "_HAVE_NUMBA", False)
    elif not T._HAVE_NUMBA:
        pytest.skip("numba not installed")
    cal, p = REF["cal20/resid"], REF["cal20/pred"]
    lo, hi = [], []
    for a in A:
        r = WH[name](a).calibrate(residuals=cal).run(residuals=yte - p, batch_size=B)
        lo.append(p - r.lower_margins)
        hi.append(p + r.upper_margins)
    _check(name, np.array(lo), np.array(hi), tol=1e-12)


def test_wang_hyndman_steps_equal_run():
    cal, p = REF["cal20/resid"], REF["cal20/pred"]
    r = yte - p
    for make in (lambda: pc.WangHyndmanACP(alpha=0.1, clip=True), lambda: pc.WangHyndmanSCP(alpha=0.1, weighted=True),
                 lambda: pc.WangHyndmanPID(alpha=0.1)):
        full = make().calibrate(residuals=cal).run(residuals=r)
        t = make().calibrate(residuals=cal)
        lo, up = [], []
        for v in r:
            iv = t.predict_interval(y_pred=np.zeros(1))[0]
            lo.append(-iv[0])
            up.append(iv[1])
            t.update(residual=v)
        assert np.allclose(lo, full.lower_margins, rtol=1e-12, atol=0)
        assert np.allclose(up, full.upper_margins, rtol=1e-12, atol=0)


def test_hqr_waci_matches_study():
    pytest.importorskip("sklearn")
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor

    est = [Ridge(alpha=1.0), KNeighborsRegressor(n_neighbors=10),
           ExtraTreesRegressor(n_estimators=50, max_depth=8, random_state=42, n_jobs=1)]
    m = pc.HQRWACI(alpha=A[0], estimators=est, solver="statsmodels", study=True).fit(Xtr, ytr)
    # scikit-learn's models and the iterated quantile regressions amplify last-digit differences
    # between machines and library versions: 2e-15 where the fixture was made, ~1e-8 elsewhere
    _check("HQR_WACI", *_split(m.run(Xte, yte, A, B)), tol=1e-6)


@pytest.mark.parametrize("name", ["ResCP", "ResCP_tuned"])
def test_rescp_matches_study(name):
    cal, p = REF["cal20/resid"], REF["cal20/pred"]
    m = pc.ResCP(temperature="tune" if name.endswith("tuned") else 0.1)
    _check(name, *_split(m.calibrate(residuals=cal).run(y_pred=p, y=yte, alpha=A, batch_size=B)), tol=1e-12)


def test_cqacp_matches_study():
    qf = pytest.importorskip("quantile_forest")
    qm = qf.RandomForestQuantileRegressor(n_estimators=20, min_samples_leaf=5, max_samples_leaf=None)
    m = pc.CQACP(quantile_model=qm, random_state=42).calibrate(residuals=REF["cal50/resid"])
    # the study's constrained fits stop at SLSQP's tolerance; the exact fit agrees to ~1e-8 of the widest interval
    _check("CQACP", *_split(m.run(y_pred=REF["cal50/pred"], y=yte, alpha=A, batch_size=B)), tol=1e-6)


def test_cptc_matches_study():
    _check("CPTC", *_split(pc.CPTC(random_state=42).fit(Xtr, ytr).run(Xte, yte, A, B)), tol=1e-12)


def test_encqr_matches_study():
    qf = pytest.importorskip("quantile_forest")
    est = qf.RandomForestQuantileRegressor(n_estimators=100, min_samples_leaf=5, max_samples_leaf=None)
    _check("EnCQR", *_split(pc.EnCQR(est, random_state=42).fit(Xtr, ytr).run(Xte, yte, A, B)), tol=1e-12)


def test_enscqr_matches_study():
    qf = pytest.importorskip("quantile_forest")
    est = qf.RandomForestQuantileRegressor(n_estimators=20, min_samples_leaf=5, max_samples_leaf=None)
    _check("EnsCQR", *_split(pc.EnsCQR(est, random_state=42).fit(Xtr, ytr).run(Xte, yte, A, B)), tol=1e-12)


@pytest.mark.parametrize("name,mode", [("SMCI", "static"), ("RMCI", "rolling"), ("SeMCI", "seasonal")])
def test_marginal_matches_study(name, mode):
    _check(name, *_split(pc.MarginalInterval(mode=mode, season=12, study=True).fit(ytr).run(yte, A, B)), tol=1e-12)


def test_naive_matches_study():
    _check("NaiveInterval", *_split(pc.NaiveInterval().fit(ytr).run(yte, A, B)), tol=1e-12)


def test_seasonal_naive_matches_study():
    _check("SeasonalNaiveInterval", *_split(pc.SeasonalNaiveInterval(season=12).fit(ytr).run(yte, A, B)), tol=1e-12)


# ----------------------------------------------------------------- behaviour


def test_online_steps_equal_run():
    cal, p = REF["cal20/resid"], REF["cal20/pred"]
    s = np.abs(yte - p)
    for make in (lambda: pc.DDCI(alpha=0.1), lambda: pc.ECI(alpha=0.1, variant="integral"), lambda: pc.UPOCP(alpha=0.1)):
        r = make().calibrate(scores=np.abs(cal)).run(scores=s)
        t = make().calibrate(scores=np.abs(cal))
        q = []
        for v in s:
            q.append(t.threshold())
            t.update(score=v)
        assert np.allclose(q, r.thresholds, rtol=1e-12, atol=0)


def test_wang_hyndman_clip_is_finite_and_unclipped_can_be_infinite():
    cal, p = REF["cal20/resid"], REF["cal20/pred"]
    r0 = pc.WangHyndmanACP(alpha=0.02).calibrate(residuals=cal[:20]).run(residuals=yte - p)
    r1 = pc.WangHyndmanACP(alpha=0.02, clip=True).calibrate(residuals=cal[:20]).run(residuals=yte - p)
    assert np.isinf(np.r_[r0.lower_margins, r0.upper_margins]).any()
    assert np.isfinite(np.r_[r1.lower_margins, r1.upper_margins]).all()


def test_cptc_levels_and_errors():
    m = pc.CPTC(alpha=0.2, levels=(0.1,), random_state=0).fit(Xtr, ytr)
    assert 0.2 in m.levels_
    with pytest.raises(ValueError):
        m.predict_interval(Xte[:3], alpha=0.3)
    with pytest.raises(ValueError):
        pc.CPTC(order="other")
    with pytest.raises(ValueError):
        pc.CPTC().fit(Xtr[:20], ytr[:20])
    iv = m.predict_interval(Xte[:3], alpha=0.1)
    assert iv.shape == (3, 2) and np.all(iv[:, 1] >= iv[:, 0])
    before = m.predict_interval(Xte[3:4], alpha=0.1)
    m.update(Xte[:3], yte[:3])
    assert m.predict_interval(Xte[3:4], alpha=0.1).shape == before.shape


def test_markov_switching_ar_filters():
    m = pc.MarkovSwitchingAR().fit(Xtr, ytr)
    p, mu, point = m.predict(Xte[:5])
    assert p.shape == (5, m.K) and np.allclose(p.sum(axis=1), 1)
    assert np.allclose(point, (p * mu).sum(axis=1))
    m.update(Xte[:5], yte[:5])
    assert np.isclose(m.state.sum(), 1)


def test_rescp_and_marginal_coverage_reasonable():
    cal, p = REF["cal20/resid"], REF["cal20/pred"]
    r = pc.ResCP().calibrate(residuals=cal).run(y_pred=p, y=yte, alpha=[0.1], batch_size=1)
    cov = np.mean((yte >= r.intervals[:, 0, 0]) & (yte <= r.intervals[:, 1, 0]))
    assert 0.7 <= cov <= 1.0
    r = pc.MarginalInterval(alpha=0.1).fit(ytr).run(yte, [0.1], 1)
    assert np.all(r.intervals[:, 1, 0] >= r.intervals[:, 0, 0])


def test_cptc_without_numba_matches_study(monkeypatch):
    import pyconformal.regimes as R

    monkeypatch.setattr(R, "_recursions_fast", None)
    _check("CPTC", *_split(pc.CPTC(random_state=42).fit(Xtr, ytr).run(Xte, yte, A, B)), tol=1e-11)


def test_quantreg_iterations_match_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    from pyconformal.online_quantile import _quantreg, _quantreg_many

    rng = np.random.default_rng(3)
    Z = np.column_stack([np.ones(300), rng.normal(size=300), np.abs(rng.normal(size=300))])
    y = Z[:, 1] + rng.standard_t(3, size=300) * (1 + Z[:, 2])
    qs = [0.05, 0.25, 0.5, 0.9]
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = np.stack([np.asarray(sm.QuantReg(y, Z).fit(q=q, max_iter=2000).params) for q in qs])
    assert np.array_equal(np.stack([_quantreg(Z, y, q) for q in qs]), ref)
    assert np.array_equal(_quantreg_many(Z, y, qs), ref)


def test_hqr_waci_basic():
    pytest.importorskip("numba")
    m = pc.HQRWACI(alpha=0.1).fit(Xtr, ytr)
    iv = m.predict_interval(Xte[:4])
    assert iv.shape == (4, 2) and np.all(iv[:, 1] >= iv[:, 0])
    res = m.run(Xte, yte, [0.1, 0.2], batch_size=10)
    assert res.intervals.shape == (len(yte), 2, 2)
    with pytest.raises(ValueError):
        pc.HQRWACI().fit(Xtr[:20], ytr[:20])


def test_hqr_waci_own_models_score_like_the_study():
    pytest.importorskip("numba")
    r = pc.HQRWACI(alpha=A[0], study=True).fit(Xtr, ytr).run(Xte, yte, A, B)
    lo, hi = REF["HQR_WACI/lower"], REF["HQR_WACI/upper"]
    for j in range(len(A)):
        ref_cov = np.mean((yte >= lo[j]) & (yte <= hi[j]))
        cov = np.mean((yte >= r.intervals[:, 0, j]) & (yte <= r.intervals[:, 1, j]))
        assert abs(cov - ref_cov) <= 0.05
