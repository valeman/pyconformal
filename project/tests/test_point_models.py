"""pyconformal.point_models against scikit-learn and statsmodels."""
import numpy as np
import pytest

from pyconformal.point_models import HAVE_NUMBA, ExtraTrees, KNeighbors, Ridge, linear_quantile_regression

rng = np.random.default_rng(7)
X = rng.normal(size=(600, 6))
y = X @ np.array([1.0, -2.0, 0.5, 0.0, 0.0, 3.0]) + np.sin(X[:, 0]) + rng.normal(0, 0.5, 600)
Xt = rng.normal(size=(150, 6))


def test_ridge_matches_sklearn():
    sk = pytest.importorskip("sklearn.linear_model")
    for a in (0.0, 1.0, 25.0):
        ref = sk.Ridge(alpha=a).fit(X, y).predict(Xt)
        assert np.allclose(Ridge(alpha=a).fit(X, y).predict(Xt), ref, rtol=0, atol=1e-10)
    ref = sk.Ridge(alpha=1.0, fit_intercept=False).fit(X, y).predict(Xt)
    assert np.allclose(Ridge(alpha=1.0, fit_intercept=False).fit(X, y).predict(Xt), ref, rtol=0, atol=1e-10)


@pytest.mark.parametrize("use_numba", [True, False])
def test_kneighbors_matches_sklearn(use_numba, monkeypatch):
    sk = pytest.importorskip("sklearn.neighbors")
    import pyconformal.point_models as P

    if not use_numba:
        monkeypatch.setattr(P, "HAVE_NUMBA", False)
    elif not HAVE_NUMBA:
        pytest.skip("numba not installed")
    for k in (1, 10, 600):
        ref = sk.KNeighborsRegressor(n_neighbors=k).fit(X, y).predict(Xt)
        assert np.allclose(KNeighbors(n_neighbors=k, block=64).fit(X, y).predict(Xt), ref, rtol=0, atol=1e-12)


@pytest.mark.skipif(not HAVE_NUMBA, reason="numba not installed")
def test_extra_trees_fit_well_and_repeat():
    m = ExtraTrees(n_estimators=50, max_depth=8, random_state=0).fit(X, y)
    p = m.predict(Xt)
    yt = Xt @ np.array([1.0, -2.0, 0.5, 0.0, 0.0, 3.0]) + np.sin(Xt[:, 0])
    assert np.sqrt(np.mean((p - yt) ** 2)) < 0.6 * np.std(yt)
    assert np.array_equal(p, ExtraTrees(n_estimators=50, max_depth=8, random_state=0).fit(X, y).predict(Xt))
    full = ExtraTrees(n_estimators=5, random_state=1).fit(X, y)
    assert np.allclose(full.predict(X), y)            # unlimited depth: every leaf pure


def test_quantile_regression_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    import warnings

    Z = np.column_stack([np.ones(400), X[:400, :2]])
    yy = y[:400]
    qs = [0.05, 0.25, 0.5, 0.75, 0.95]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = np.stack([np.asarray(sm.QuantReg(yy, Z).fit(q=q, max_iter=2000).params) for q in qs])
    assert np.allclose(linear_quantile_regression(Z, yy, qs), ref, rtol=0, atol=1e-4)
