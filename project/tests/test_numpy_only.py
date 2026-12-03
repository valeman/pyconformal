"""pyconformal runs on NumPy alone: no import outside the allowed set, every
module imports with SciPy, scikit-learn and statsmodels hidden, and CQACP's
own normal quantile and constrained fit are exact."""
import ast
import math
import pathlib
import statistics
import subprocess
import sys

import numpy as np
import pytest

import pyconformal as pc
from pyconformal import residual_quantile as rq

SRC = pathlib.Path(pc.__file__).parent
# optional adapters for the user's own libraries, each allowed in one module only
OPTIONAL = {"catboost": "booster.py", "xgboost": "booster.py", "lightgbm": "booster.py", "skaters": "univariate.py"}


def _imports(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            yield node.module.split(".")[0]


def test_no_forbidden_imports():
    allowed = set(sys.stdlib_module_names) | {"numpy", "numba", "pyconformal"}
    bad = [(p.name, m) for p in sorted(SRC.glob("*.py")) for m in _imports(p)
           if m not in allowed and OPTIONAL.get(m) != p.name]
    assert not bad, bad


def test_every_module_imports_without_scipy_sklearn_statsmodels():
    names = sorted(p.stem for p in SRC.glob("*.py") if p.stem != "__init__")
    code = ("import sys\n"
            "for m in ('scipy', 'sklearn', 'statsmodels', 'pandas'):\n"
            "    sys.modules[m] = None\n"
            "import importlib, numpy as np, pyconformal as pc\n"
            f"for n in {names!r}:\n"
            "    importlib.import_module('pyconformal.' + n)\n"
            "e = np.random.default_rng(0).standard_normal(200)\n"
            "r = pc.CQACP(K=6).calibrate(residuals=e[:120]).run(residuals=e[120:], batch_size=10)\n"
            "assert np.isfinite(r.lower_margins).all()\n")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_norm_ppf_matches_stdlib():
    p = np.concatenate([np.linspace(0, 1, 100001)[1:-1], 10.0 ** -np.arange(1, 300), 1 - 10.0 ** -np.arange(1, 16)])
    nd = statistics.NormalDist()
    ref = np.array([nd.inv_cdf(float(v)) for v in p])
    assert np.max(np.abs(rq.norm_ppf(p) - ref) / np.maximum(1, np.abs(ref))) <= 1e-15
    out = rq.norm_ppf([0.0, 1.0, -0.1, 1.1, np.nan])
    assert out[0] == -math.inf and out[1] == math.inf and np.isnan(out[2:]).all()


def test_norm_ppf_matches_scipy():
    special = pytest.importorskip("scipy.special")
    p = np.concatenate([np.linspace(0, 1, 100001)[1:-1], 10.0 ** -np.arange(1, 300)])
    ref = special.ndtri(p)
    assert np.max(np.abs(rq.norm_ppf(p) - ref) / np.maximum(1, np.abs(ref))) <= 2e-15


def _curves(seed, n):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        k = int(rng.integers(3, 11))
        s = np.concatenate([rng.standard_t(int(rng.integers(1, 6)), int(rng.integers(5, 60))),
                            rng.normal(rng.normal() * 5, 0.1, int(rng.integers(1, 10)))])
        yield k, np.quantile(s, rq.GRID) + rng.normal(0, rng.choice([0, 0.01, 0.1]), len(rq.GRID))


def test_constrained_fit_solves_kkt():
    seen = 0
    for k, q in _curves(0, 400):
        c = rq._Curve(k).fit(q)
        if not c.constrained:
            continue
        seen += 1
        scale = float(np.std(q))
        slack = c.D @ c.theta
        assert slack.min() >= -1e-10 * scale
        # gradient = D' lambda with lambda >= 0 supported on the active constraints
        grad = 2 * c.Z.T @ (c.Z @ c.theta - q)
        act = np.flatnonzero(slack <= 1e-8 * scale)
        lam = np.linalg.lstsq(c.D[act].T, grad, rcond=None)[0] if act.size else np.zeros(0)
        resid = grad - c.D[act].T @ lam
        assert np.linalg.norm(resid) <= 1e-7 * (1 + np.linalg.norm(grad) + np.linalg.norm(c.Z.T @ q))
        assert lam.size == 0 or lam.min() >= -1e-6 * np.abs(lam).max()
    assert seen > 100


def test_constrained_fit_no_worse_than_slsqp():
    opt = pytest.importorskip("scipy.optimize")
    for k, q in _curves(1, 300):
        c = rq._Curve(k).fit(q)
        if not c.constrained:
            continue
        scale = float(np.std(q))
        qs, Z, D = q / scale, c.Z, c.D
        H, g = Z.T @ Z, Z.T @ qs
        x0 = np.zeros(k)
        x0[0], x0[1] = np.mean(qs), max(np.std(qs), 1e-8)
        res = opt.minimize(lambda t: t @ H @ t - 2 * g @ t, x0, jac=lambda t: 2 * (H @ t - g), method="SLSQP",
                           constraints=[{"type": "ineq", "fun": lambda t: D @ t, "jac": lambda t: D}],
                           options={"maxiter": 200, "ftol": 1e-12})
        if np.any(D @ res.x < -1e-7):
            continue
        f = lambda t: float(np.sum((Z @ t - qs) ** 2))  # noqa: E731
        assert f(c.theta / scale) <= f(res.x) * (1 + 2e-7)


def test_cqacp_runs_without_scipy(monkeypatch):
    for m in ("scipy", "scipy.optimize", "scipy.stats"):
        monkeypatch.setitem(sys.modules, m, None)
    e = np.random.default_rng(3).standard_t(3, 300)
    r = pc.CQACP().calibrate(residuals=e[:200]).run(residuals=e[200:], alpha=[0.1, 0.5], batch_size=10)
    assert np.all(r.lower_margins[:, 0] >= r.lower_margins[:, 1] - 1e-12)
    assert np.all(r.upper_margins[:, 0] >= r.upper_margins[:, 1] - 1e-12)


def test_hqrwaci_rejects_string_estimators():
    X = np.random.default_rng(0).standard_normal((60, 2))
    with pytest.raises(ValueError, match="estimators"):
        pc.HQRWACI(estimators="study").fit(X, X[:, 0])
