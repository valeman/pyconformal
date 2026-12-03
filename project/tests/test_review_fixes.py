"""Regression tests for the review of 3 Dec 2026: class docstrings, exact
conformal ranks at a level just below a rank boundary, QuantileForest's
``max_samples`` check, ``set_params`` on fitted point models, and absolute
links in the README (which PyPI renders without the repository)."""

import inspect
import math
import pathlib
import re

import numpy as np
import pytest

import pyconformal as pc
from pyconformal import point_models as P
from pyconformal._quantile import _rank
from pyconformal.forest import QuantileForest

ALPHA_BELOW = math.nextafter(0.1, 0.0)  # 0.09999999999999999


def test_every_public_class_has_its_own_docstring():
    missing = [n for n in pc.__all__
               if inspect.isclass(getattr(pc, n)) and not (getattr(pc, n).__dict__.get("__doc__") or "").strip()]
    assert missing == []


@pytest.mark.parametrize("name", ["SplitConformalClassifier", "ConformalPredictiveSystem", "VennAbers"])
def test_calibration_attrs_kept(name):
    assert getattr(pc, name).__doc__.strip()
    assert getattr(pc, name)._calibration_attrs


def test_rank_exact():
    from fractions import Fraction

    # (19 + 1) * (1 - 0.09999999999999999) is just above 18: the ceiling is 19
    assert _rank(20, 1 - Fraction(repr(ALPHA_BELOW)), upper=True) == 19
    assert _rank(20, 1 - Fraction("0.1"), upper=True) == 18
    # (49 + 1) * (1 - 0.58) is exactly 21 in decimals, 21.000000000000004 in floats
    assert _rank(50, 1 - Fraction("0.58"), upper=True) == 21
    assert _rank(20, Fraction(repr(ALPHA_BELOW)) / 2, upper=False) == 0
    assert _rank(20, Fraction("0.1") / 2, upper=False) == 1


def test_marginal_interval_exact_rank():
    y = np.arange(19.0)
    lo, hi = pc.MarginalInterval(alpha=ALPHA_BELOW).fit(y).predict_interval()
    assert np.all(np.isneginf(lo)) and np.all(np.isposinf(hi))
    lo, hi = pc.MarginalInterval(alpha=0.1).fit(y).predict_interval()
    assert np.all(lo == 0.0) and np.all(hi == 18.0)


def test_hqrwaci_exact_rank():
    h = pc.HQRWACI()
    srt = list(np.arange(19.0))

    class _Scores:
        pass

    class _Level:
        def __init__(self, at):
            self.at = at

        def level_at(self, _):
            return self.at

    s = _Scores()
    s.srt = srt
    h._scores = {0: s}
    h.scale_ = 1.0
    F = np.zeros((1, 1))
    zero = np.zeros(1)
    for at, expect in [(ALPHA_BELOW, 18.0), (0.1, 17.0)]:
        h._level = lambda k, at=at: _Level(at)
        lo, hi = h._one(0, F, zero, zero)
        assert hi[0] == expect and lo[0] == -expect


@pytest.mark.parametrize("max_samples", [0, -3])
def test_quantile_forest_rejects_empty_draw_with_bootstrap(max_samples):
    X = np.random.default_rng(0).normal(size=(50, 2))
    y = X[:, 0]
    with pytest.raises(ValueError, match="max_samples"):
        QuantileForest(n_estimators=3, bootstrap=True, max_samples=max_samples).fit(X, y)


def test_quantile_forest_bootstrap_allows_more_draws_than_rows():
    X = np.random.default_rng(0).normal(size=(50, 2))
    y = X[:, 0]
    QuantileForest(n_estimators=3, bootstrap=True, max_samples=80, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="max_samples"):
        QuantileForest(n_estimators=3, bootstrap=False, max_samples=80).fit(X, y)


@pytest.mark.parametrize("model, param", [
    (P.Ridge(), {"alpha": 5.0}),
    (P.KNeighbors(n_neighbors=3), {"n_neighbors": 5}),
    (P.ExtraTrees(n_estimators=5, random_state=0), {"n_estimators": 7}),
])
def test_set_params_clears_fitted_state(model, param):
    r = np.random.default_rng(0)
    X = r.normal(size=(40, 2))
    y = X[:, 0] + 0.1 * r.normal(size=40)
    model.fit(X, y)
    model.predict(X)
    model.set_params(**param)
    with pytest.raises(RuntimeError, match="fit"):
        model.predict(X)
    assert not [k for k in vars(model) if k not in model.get_params()]
    model.fit(X, y)
    assert model.predict(X).shape == (40,)
    for k, v in param.items():
        assert getattr(model, k) == v


def test_set_params_bad_value_keeps_fitted_state():
    X = np.arange(20.0).reshape(10, 2)
    m = P.Ridge().fit(X, X[:, 0])
    with pytest.raises(ValueError):
        m.set_params(alpha=-1.0)
    m.predict(X)


def test_readme_links_are_absolute():
    readme = pathlib.Path(__file__).resolve().parents[2] / "README.md"
    if not readme.exists():
        pytest.skip("README.md not found")
    targets = re.findall(r"\]\(([^)\s]+)\)", readme.read_text(encoding="utf-8"))
    relative = [t for t in targets if not t.startswith(("http://", "https://", "#", "mailto:"))]
    assert relative == []
