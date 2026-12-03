"""Places 21 to 30 of the conformal forecasting study: the same intervals as the
study's code on a stored stream, plus behaviour checks.

``tests/data/places21_30_reference.npz`` holds the stream (AR(1) errors with
drifting scale plus a 12-step cycle, 12 lags, 600 training rows, 148 test
rows), the study's intervals at levels 0.05, 0.1 and 0.5 with outcomes
revealed in batches of 10, and the bootstrap ensembles the study trained.
"""
import copy
import importlib.util
import pathlib

import numpy as np
import pytest

import pyconformal as pc

REF = np.load(pathlib.Path(__file__).parent / "data" / "places21_30_reference.npz")
A = [float(a) for a in REF["alphas"]]
Xtr, ytr, Xte, yte = REF["Xtr"], REF["ytr"], REF["Xte"], REF["yte"]
B = 10


def _check(name, lo, hi, pt=None, tol=1e-12):
    rl, rh = REF[f"{name}/lower"], REF[f"{name}/upper"]
    w = float(np.max(rh - rl))
    assert np.max(np.abs(lo - rl)) <= tol * w
    assert np.max(np.abs(hi - rh)) <= tol * w
    if pt is not None:
        assert np.max(np.abs(pt - REF[f"{name}/point"])) <= tol * w


def _split(res):
    iv = res.intervals
    return iv[:, 0, :].T, iv[:, 1, :].T, res.predictions


# ----------------------------------------------------------------- exactness


def test_naive_diff_matches_study():
    _check("NaiveDiffInterval", *_split(pc.NaiveDiffInterval().fit(ytr).run(yte, A, B)))


def test_cptsd_matches_study():
    m = pc.CPTSD().fit(np.concatenate([Xtr[0][::-1], ytr]), warmup=Xtr.shape[1])
    _check("CP_TSD", *_split(m.run(yte, A, B)), tol=1e-9)


def test_laplace_matches_study():
    pytest.importorskip("skaters")
    _check("Laplace_skaters", *_split(pc.LaplaceSkater().fit(ytr).run(yte, A, B)), tol=1e-10)


def test_quantile_regression_matches_study():
    qf = pytest.importorskip("quantile_forest")
    est = qf.RandomForestQuantileRegressor(n_estimators=20, min_samples_leaf=5, max_samples_leaf=None)
    r = pc.QuantileRegressionInterval(est, random_state=42).fit(Xtr, ytr).run(Xte, yte, A, B)
    _check("QuantileRegression", *_split(r), tol=0)


def test_adaptive_enb_cqr_matches_study():
    qf = pytest.importorskip("quantile_forest")
    est = qf.RandomForestQuantileRegressor(n_estimators=20, min_samples_leaf=5, max_samples_leaf=None, n_jobs=1)
    r = pc.AdaptiveEnbCQR(est, random_state=42, study=True).fit(Xtr, ytr).run(Xte, yte, A, B)
    _check("AdaptiveEnbMIMOCQR", *_split(r))


def test_sfogd_matches_study():
    cal, p = REF["SFOGD/cal"], REF["SFOGD/pred"]
    lo, hi = [], []
    for a in A:
        res = pc.SFOGD(alpha=a).calibrate(scores=np.abs(cal)).run(scores=np.abs(yte - p), batch_size=B)
        lo.append(p - res.thresholds)
        hi.append(p + res.thresholds)
    _check("SFOGD", np.array(lo), np.array(hi))


def test_enbpi_rf_matches_study_with_its_ensemble():
    base = pc.EnbPI(alpha=0.1, batch_size=B, quantile="empirical").calibrate(
        y_pred=REF["enb_rf/train_pred"], y=ytr, in_bag=REF["enb_rf/in_bag"])
    lo, hi = [], []
    for a in A:
        m = copy.deepcopy(base)
        m.alpha = a
        r = m.run(y_pred=REF["enb_rf/test_pred"], y=yte)
        lo.append(r.intervals[:, 0])
        hi.append(r.intervals[:, 1])
    _check("EnbPI_RF", np.array(lo), np.array(hi), r.predictions)


STUDY = dict(n_bootstraps=20, past_window=100, refit_every=1000, random_state=42, batch_size=B, conformalize=True,
             beta_grid="closed", quantile="empirical")


def _ridge_ensemble(m):
    return m.calibrate(y_pred=REF["enb_ridge/train_pred"], y=ytr, in_bag=REF["enb_ridge/in_bag"])


def test_kowcpi_matches_study():
    r = _ridge_ensemble(pc.KOWCPI(**STUDY)).run(y_pred=REF["enb_ridge/test_pred"], y=yte, alpha=A)
    _check("KOWCPI", *_split(r))


def test_spci_study_variant_matches_study():
    qf = pytest.importorskip("quantile_forest")
    est = qf.RandomForestQuantileRegressor(n_estimators=5, min_samples_leaf=5, max_samples_leaf=None)
    r = _ridge_ensemble(pc.SPCI(n_estimators=5, quantile_model=est, **STUDY)).run(
        y_pred=REF["enb_ridge/test_pred"], y=yte, alpha=A)
    _check("SPCI_Ridge", *_split(r))


# ---------------------------------------------------------------- behaviour


def test_naive_diff_formula_and_window():
    y = np.cumsum(np.random.default_rng(0).normal(size=300))
    m = pc.NaiveDiffInterval(alpha=0.2, window=50).fit(y)
    d = np.diff(y)[-50:]
    assert np.allclose(m.predict_interval(), y[-1] + np.quantile(d, [0.1, 0.9]), rtol=0, atol=1e-12)
    assert m.predict() == pytest.approx(y[-1] + np.median(d))


@pytest.mark.parametrize("make", [
    lambda: pc.NaiveDiffInterval(alpha=0.1),
    lambda: pc.CPTSD(alpha=0.1),
])
def test_univariate_run_equals_step_by_step(make):
    y = np.sin(np.arange(400) / 4.0) + np.random.default_rng(1).normal(0, 0.2, 400)
    r = make().fit(y[:300]).run(y[300:], batch_size=1)
    m = make().fit(y[:300])
    for t in range(100):
        assert np.allclose(m.predict_interval(), r.intervals[t], rtol=0, atol=1e-12)
        m.update(y[300 + t: 301 + t])


def test_cptsd_stl_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.tsa.seasonal")
    from pyconformal.univariate import _stl3

    y = np.sin(np.arange(300) * 2 * np.pi / 24) + np.random.default_rng(3).normal(0, 0.3, 300)
    for p in (None, 2, 7, 24):
        mine = _stl3(y, p)
        f = sm.STL(y, period=p or 2, robust=False).fit()
        ref = (np.vstack([f.trend + f.seasonal, np.zeros(300), f.resid]) if p is None
               else np.vstack([f.trend, f.seasonal, f.resid]))
        assert np.max(np.abs(mine - ref)) < 1e-11


def test_cptsd_full_history_inside_batches():
    """Each step of a batch decomposes every value before it (the study's
    rows saw at most as many as they had lags)."""
    y = np.sin(np.arange(500) / 3.0) + np.random.default_rng(4).normal(0, 0.1, 500)
    m = pc.CPTSD().fit(y[:400])
    r = m.run(y[400:410], batch_size=10)
    one = pc.CPTSD().fit(y[:400])
    one._learn = lambda v: None              # freeze the scores, keep the forecasts
    seq = []
    for t in range(10):
        seq.append(one._forecast(y[400:400 + t + 1], (0.1,), t + 1)[2][t])
    assert np.allclose(r.predictions, seq, rtol=0, atol=1e-12)


@pytest.mark.skipif(importlib.util.find_spec("numba") is None, reason="the default quantile forest needs numba")
def test_quantile_regression_refits_on_schedule():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(400, 3))
    y = X[:, 0] + rng.normal(size=400)
    m = pc.QuantileRegressionInterval(refit_every=50, random_state=0).fit(X[:200], y[:200])
    first = m.model_
    m.update(X[200:240], y[200:240])
    assert m.model_ is first
    m.update(X[240:250], y[240:250])
    assert m.model_ is not first and len(m._yb) == 200
    iv = m.predict_interval(X[250:260], alpha=[0.1, 0.5])
    assert iv.shape == (10, 2, 2) and np.all(iv[:, 0, 0] <= iv[:, 0, 1]) and np.all(iv[:, 1, 0] >= iv[:, 1, 1])


class _Shifted:
    """Quantile model whose quantiles are fixed offsets: lets the ACI step be checked by hand."""

    def __init__(self, random_state=None):
        self.random_state = random_state

    def fit(self, X, y):
        return self

    def predict(self, X, quantiles):
        return np.tile(np.array([q - 0.5 for q in quantiles]), (len(X), 1))


def test_adaptive_enb_cqr_aci_step():
    rng = np.random.default_rng(6)
    X, y = rng.normal(size=(200, 2)), rng.normal(size=200)
    m = pc.AdaptiveEnbCQR(_Shifted(), alpha=0.2, n_bootstraps=5, random_state=0).fit(X, y)
    iv0 = m.predict_interval(X[:1])
    lvl = m._levels[0.2]
    a0, n = lvl.a, len(lvl.win)
    m.update(X[:1], np.array([100.0]))      # a miss: alpha_t falls by (1 - alpha) / n
    assert lvl.a == pytest.approx(a0 + (0.2 - 1) / n)
    assert len(lvl.win) == n and iv0.shape == (1, 2)


def test_enbpi_empirical_quantile():
    rng = np.random.default_rng(7)
    P, bag = rng.normal(size=(300, 5)), rng.random((300, 5)) < 0.5
    bag[:, 0] = False
    y = rng.normal(size=300)
    m = pc.EnbPI(quantile="empirical").calibrate(y_pred=P, y=y, in_bag=bag)
    q = np.quantile(m.residuals_, 0.9)
    iv = m.predict_interval(y_pred=np.zeros((1, 5)))
    assert np.allclose(iv, [[-q, q]])
    with pytest.raises(ValueError):
        pc.EnbPI(quantile="other")


def test_nw_quantile_without_tilt_is_kernel_weighted_quantile():
    rng = np.random.default_rng(8)
    X, y = rng.normal(size=(150, 3)), rng.normal(size=150)
    m = pc.NadarayaWatsonQuantile(bandwidth=1.5, tilt=False).fit(X, y)
    x = rng.normal(size=(1, 3))
    z = np.linalg.norm(X - x, axis=1) / 1.5
    w = np.where(z <= 1, 0.75 * (1 - z * z), 0.0)
    o = np.argsort(y)
    cdf = np.cumsum(w[o] / w.sum())
    for q in (0.1, 0.5, 0.9):
        assert m.predict(x, quantiles=[q])[0, 0] == y[o][min(np.searchsorted(cdf, q), 149)]


def test_nw_quantile_chooses_bandwidth_on_grid():
    rng = np.random.default_rng(9)
    X = rng.normal(size=(120, 2))
    y = X[:, 0] + 0.1 * rng.normal(size=120)
    m = pc.NadarayaWatsonQuantile().fit(X, y)
    assert m.bandwidth_ in np.linspace(0.1, 3.0, 30) and np.isfinite(m.aic_).any()


@pytest.mark.skipif(importlib.util.find_spec("numba") is None, reason="the default quantile forest needs numba")
def test_spci_batches_use_one_model_per_step():
    rng = np.random.default_rng(10)
    P, bag = rng.normal(size=(400, 4)), rng.random((400, 4)) < 0.5
    bag[:, 0] = False
    y = rng.normal(size=400)
    m = pc.SPCI(past_window=20, batch_size=5, refit_every=1000, random_state=0).calibrate(y_pred=P, y=y, in_bag=bag)
    r = m.run(y_pred=rng.normal(size=(20, 4)), y=rng.normal(size=20), alpha=[0.1, 0.3])
    assert len(m._models) == 5 and r.intervals.shape == (20, 2, 2)
    assert np.all(r.intervals[:, 0, 0] <= r.intervals[:, 1, 0])


@pytest.mark.skipif(importlib.util.find_spec("numba") is None, reason="the default quantile forest needs numba")
def test_spci_paper_defaults_unchanged():
    """batch_size=1 and no CQR step: one model, refitted every step."""
    rng = np.random.default_rng(12)
    P, bag = rng.normal(size=(300, 4)), rng.random((300, 4)) < 0.5
    bag[:, 0] = False
    m = pc.SPCI(random_state=0).calibrate(y_pred=P, y=rng.normal(size=300), in_bag=bag)
    m.run(y_pred=rng.normal(size=(5, 4)), y=rng.normal(size=5))
    assert len(m._models) == 1 and m._since_fit == 1
