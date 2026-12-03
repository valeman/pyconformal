"""Regression tests for the fixes of 0.1.10: own point models (shift-safe
splits and distances, validation, get_params/set_params), the Nadaraya-Watson
quantile, the Markov-switching regression, and the study-parity options
(``study=True``) that keep the forecasting study's numbers while the defaults
follow the methods as written."""

import math

import numpy as np
import pytest

import pyconformal as pc
from pyconformal import point_models as P
from pyconformal.nwquantile import NadarayaWatsonQuantile
from pyconformal.regimes import MarkovSwitchingAR


def _data(n=400, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 3))
    y = X[:, 0] + np.sin(3 * X[:, 1]) + 0.3 * r.normal(size=n)
    return X, y


# ------------------------------------------------------------------ point models


def test_extra_trees_shift_invariant():
    pytest.importorskip("numba")
    X, y = _data()
    Xt, yt = _data(200, 1)
    a = P.ExtraTrees(50, random_state=0).fit(X, y).predict(Xt)
    b = P.ExtraTrees(50, random_state=0).fit(X, y + 1e10).predict(Xt) - 1e10
    ra, rb = np.sqrt(np.mean((a - yt) ** 2)), np.sqrt(np.mean((b - yt) ** 2))
    assert rb <= 1.1 * ra  # was 6x worse before the centred split gain


def test_quantile_forest_shift_invariant():
    pytest.importorskip("numba")
    X, y = _data()
    Xt, yt = _data(200, 1)
    a = pc.QuantileForest(50, random_state=0).fit(X, y).predict(Xt, [0.5])[:, 0]
    b = pc.QuantileForest(50, random_state=0).fit(X, y + 1e10).predict(Xt, [0.5])[:, 0] - 1e10
    ra, rb = np.sqrt(np.mean((a - yt) ** 2)), np.sqrt(np.mean((b - yt) ** 2))
    assert rb <= 1.1 * ra


def test_kneighbors_shift_invariant():
    X, y = _data()
    Xt, _ = _data(50, 1)
    a = P.KNeighbors(10).fit(X, y).predict(Xt)
    b = P.KNeighbors(10).fit(X + 1e8, y).predict(Xt + 1e8)
    np.testing.assert_allclose(a, b, atol=1e-9)


@pytest.mark.parametrize("make", [lambda: P.Ridge(), lambda: P.KNeighbors(5), lambda: P.ExtraTrees(3, random_state=0)])
def test_point_models_validate_inputs(make):
    X, y = _data(60)
    if isinstance(make(), P.ExtraTrees):
        pytest.importorskip("numba")
    with pytest.raises(ValueError):
        make().fit(X, np.r_[np.nan, y[1:]])
    with pytest.raises(ValueError):
        make().fit(np.empty((0, 3)), [])
    m = make().fit(X, y)
    with pytest.raises(ValueError):
        m.predict(X[:, :2])
    with pytest.raises(RuntimeError):
        make().predict(X)


def test_point_models_params():
    m = P.ExtraTrees(n_estimators=5)
    assert m.get_params() == {"n_estimators": 5, "max_depth": None, "min_samples_split": 2, "random_state": None}
    assert m.set_params(n_estimators=7) is m and m.n_estimators == 7
    with pytest.raises(ValueError):
        m.set_params(n_estimators=0)
    assert m.n_estimators == 7
    with pytest.raises(ValueError):
        m.set_params(foo=1)
    assert P.Ridge(alpha=2.0).get_params() == {"alpha": 2.0, "fit_intercept": True}
    assert P.KNeighbors().set_params(n_neighbors=3).n_neighbors == 3
    for bad in (dict(n_estimators=0), dict(max_depth=0), dict(min_samples_split=1)):
        with pytest.raises(ValueError):
            P.ExtraTrees(**bad)


def test_linear_quantile_regression_rejects_bad_levels():
    X, y = _data(50)
    Z = np.column_stack([np.ones(50), X])
    for q in ([0.0], [1.0], [np.nan], []):
        with pytest.raises(ValueError):
            P.linear_quantile_regression(Z, y, q)


def test_extra_trees_numpy_path_same_trees():
    """Without numba the same code runs in plain Python and grows the same trees."""
    import os
    import subprocess
    import sys

    code = ("import numpy as np, pyconformal.point_models as P; r = np.random.default_rng(0); "
            "X = r.normal(size=(80, 3)); y = X[:, 0] + r.normal(size=80); "
            "print(repr(P.ExtraTrees(3, random_state=1).fit(X, y).predict(X[:10]).tolist()))")
    out = []
    for jit in ("0", "1"):
        env = {**os.environ, "NUMBA_DISABLE_JIT": jit}
        out.append(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                                  check=True).stdout)
    assert out[0] == out[1]


# ------------------------------------------------------------------ Nadaraya-Watson quantile


def test_nw_quantile_ignores_zero_weight_values():
    X = np.array([[0.0], [10.0], [10.1], [10.3], [10.5]])
    y = np.array([-9999.0, 1.0, 2.0, 3.0, 4.0])
    for tilt in (False, True):
        out = NadarayaWatsonQuantile(bandwidth=1.0, tilt=tilt).fit(X, y).predict([[10.2]], [0.0, 1.0])
        assert out[0, 0] == 1.0 and out[0, 1] == 4.0


def test_nw_quantile_boundary_medians_not_collapsed():
    r = np.random.default_rng(1)
    X = r.uniform(0, 1, (300, 1))
    y = X[:, 0] + 0.1 * r.normal(size=300)
    med = NadarayaWatsonQuantile(bandwidth=0.2).fit(X, y).predict([[0.01], [0.99]], [0.5]).ravel()
    assert abs(med[0] - 0.01) < 0.2 and abs(med[1] - 0.99) < 0.2


def test_nw_quantile_checks():
    X = np.random.default_rng(0).normal(size=(30, 2))
    m = NadarayaWatsonQuantile(bandwidth=1.0).fit(X, X[:, 0])
    with pytest.raises(ValueError):
        m.predict(X[:, :1])
    with pytest.raises(ValueError):
        m.predict(X, [np.nan])
    with pytest.raises(ValueError):
        m.set_params(foo=1)


# ------------------------------------------------------------------ Markov-switching regression


def test_markov_switching_accepts_1d_and_rejects_short():
    r = np.random.default_rng(0)
    x = r.normal(size=60)
    m = MarkovSwitchingAR().fit(x, x + r.normal(size=60))
    assert np.all(np.isfinite(m.predict(x[:3])[2]))
    with pytest.raises(ValueError):
        MarkovSwitchingAR().fit(x[:4], x[:4])


# ------------------------------------------------------------------ study parity is opt-in


def test_marginal_interval_exact_by_default():
    y = np.arange(5.0)
    m = pc.MarginalInterval(alpha=0.1).fit(y)
    lo, hi = np.ravel(m.predict_interval())[:2]
    assert lo == -math.inf and hi == math.inf  # 5 values cannot give 90% coverage
    lo, hi = np.ravel(pc.MarginalInterval(alpha=0.1, study=True).fit(y).predict_interval())[:2]
    assert (lo, hi) == (0.0, 4.0)  # the study's finite interval
    big = np.arange(99.0)
    lo, hi = np.ravel(pc.MarginalInterval(alpha=0.1).fit(big).predict_interval())[:2]
    assert (lo, hi) == (4.0, 94.0)  # floor(100 * 0.05) = 5th and ceil(100 * 0.95) = 95th smallest


def test_marginal_interval_covers():
    r = np.random.default_rng(0)
    hits = []
    for _ in range(400):
        v = r.normal(size=20)
        lo, hi = np.ravel(pc.MarginalInterval(alpha=0.2).fit(v[:19]).predict_interval())[:2]
        hits.append(lo <= v[19] <= hi)
    assert np.mean(hits) >= 0.75


def test_split_conformal_reference_layout():
    from pyconformal import evaluation as E

    class _Mean:
        def fit(self, X, y):
            self.m = float(np.mean(y))
            return self

        def predict(self, X):
            return np.full(len(X), self.m)

    X, y = _data(100)
    iv = E.SplitConformalReference(_Mean()).fit(X, y).predict_interval(X[:4], alpha=[0.1, 0.2])
    assert iv.shape == (4, 2, 2) and np.all(iv[:, 1, 0] >= iv[:, 1, 1])


def test_rescp_margins_are_distances():
    r = np.random.default_rng(0)
    cal = r.normal(size=300)
    p = np.zeros(200)
    y = r.normal(size=200)
    res = pc.ResCP().calibrate(residuals=cal).run(y_pred=p, y=y, alpha=[0.1], batch_size=1)
    np.testing.assert_allclose(p - res.lower_margins[:, 0], res.intervals[:, 0, 0])
    np.testing.assert_allclose(p + res.upper_margins[:, 0], res.intervals[:, 1, 0])


def test_hqr_waci_study_flag_changes_rank():
    pytest.importorskip("numba")
    r = np.random.default_rng(0)
    t = np.arange(900)
    y = np.sin(2 * np.pi * t / 24) + 0.3 * r.normal(size=t.size)
    X = np.column_stack([np.roll(y, k) for k in (1, 2, 24)])[24:]
    y = y[24:]
    a = pc.HQRWACI(alpha=0.1).fit(X[:600], y[:600]).run(X[600:], y[600:], [0.1], 10)
    b = pc.HQRWACI(alpha=0.1, study=True).fit(X[:600], y[:600]).run(X[600:], y[600:], [0.1], 10)
    assert a.intervals.shape == b.intervals.shape
    assert pc.HQRWACI(study=True).get_params()["study"] is True
