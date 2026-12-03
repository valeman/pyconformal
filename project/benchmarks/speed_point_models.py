"""pyconformal.point_models against scikit-learn and statsmodels: wall time
(best of several runs, fit and predict) and the largest difference in the
predictions or coefficients.

Usage: python speed_point_models.py
"""
import time
import warnings

import numpy as np

from pyconformal.point_models import ExtraTrees, KNeighbors, Ridge, linear_quantile_regression

warnings.filterwarnings("ignore")


def best(f, repeat=5):
    f()
    t = np.inf
    for _ in range(repeat):
        t0 = time.perf_counter()
        f()
        t = min(t, time.perf_counter() - t0)
    return t


def row(name, size, t_own, t_ref, diff):
    print(f"{name:28s} {size:18s} {t_own * 1000:9.2f} ms {t_ref * 1000:9.2f} ms {t_ref / t_own:7.1f}x   {diff}")


rng = np.random.default_rng(20261203)
print(f"{'model':28s} {'rows x features':18s} {'pyconformal':>12s} {'reference':>12s} {'speed-up':>8s}   difference")

from sklearn.ensemble import ExtraTreesRegressor                                  # noqa: E402
from sklearn.linear_model import Ridge as SkRidge                                 # noqa: E402
from sklearn.neighbors import KNeighborsRegressor                                 # noqa: E402

for n, p in [(600, 12), (2500, 24), (3500, 48)]:
    X = rng.normal(size=(n, p))
    y = X @ rng.normal(size=p) + np.sin(X[:, 0]) + rng.normal(0, 0.5, n)
    Xt = rng.normal(size=(400, p))
    size = f"{n} x {p}"
    a, b = Ridge(1.0).fit(X, y).predict(Xt), SkRidge(1.0).fit(X, y).predict(Xt)
    row("Ridge vs scikit-learn", size, best(lambda: Ridge(1.0).fit(X, y).predict(Xt)),
        best(lambda: SkRidge(1.0).fit(X, y).predict(Xt)), f"{np.max(np.abs(a - b)):.1e}")
    a, b = KNeighbors(10).fit(X, y).predict(Xt), KNeighborsRegressor(10).fit(X, y).predict(Xt)
    row("KNeighbors vs scikit-learn", size, best(lambda: KNeighbors(10).fit(X, y).predict(Xt)),
        best(lambda: KNeighborsRegressor(10).fit(X, y).predict(Xt)), f"{np.max(np.abs(a - b)):.1e}")
    yt = Xt @ np.zeros(p)
    a = ExtraTrees(50, max_depth=8, random_state=0).fit(X, y).predict(Xt)
    b = ExtraTreesRegressor(50, max_depth=8, random_state=0, n_jobs=1).fit(X, y).predict(Xt)
    row("ExtraTrees vs scikit-learn", size, best(lambda: ExtraTrees(50, max_depth=8, random_state=0).fit(X, y).predict(Xt), 2),
        best(lambda: ExtraTreesRegressor(50, max_depth=8, random_state=0, n_jobs=1).fit(X, y).predict(Xt), 2),
        f"own random draws; mean |difference| {np.mean(np.abs(a - b)):.3f} (sd of y {np.std(y):.2f})")
    b2 = best(lambda: ExtraTreesRegressor(50, max_depth=8, random_state=0, n_jobs=-1).fit(X, y).predict(Xt), 2)
    row("  scikit-learn, all cores", size, best(lambda: ExtraTrees(50, max_depth=8, random_state=0).fit(X, y).predict(Xt), 2),
        b2, "")

import statsmodels.api as sm                                                       # noqa: E402

qs = [0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95,
      0.975, 0.99]
for n in (200, 500):
    F = rng.normal(size=(n, 2))
    Z = np.column_stack([np.ones(n), F])
    yq = F[:, 0] + rng.standard_t(3, n) * (1 + np.abs(F[:, 1]))
    ref = np.stack([sm.QuantReg(yq, Z).fit(q=q, max_iter=2000).params for q in qs])
    own = linear_quantile_regression(Z, yq, qs)
    row("quantile regression x22", f"{n} x 3", best(lambda: linear_quantile_regression(Z, yq, qs)),
        best(lambda: [sm.QuantReg(yq, Z).fit(q=q, max_iter=2000) for q in qs], 2), f"{np.max(np.abs(own - ref)):.1e} (vs statsmodels)")

from sklearn.linear_model import QuantileRegressor                                 # noqa: E402

for n in (200, 500, 2000):
    F = rng.normal(size=(n, 2))
    Z = np.column_stack([np.ones(n), F])
    yq = F[:, 0] + rng.standard_t(3, n) * (1 + np.abs(F[:, 1]))
    sk = np.stack([np.r_[m.intercept_, m.coef_] for m in
                   [QuantileRegressor(quantile=q, alpha=0, solver="highs").fit(F, yq) for q in qs]])
    own = linear_quantile_regression(Z, yq, qs)
    row("quantile regression x22", f"{n} x 3", best(lambda: linear_quantile_regression(Z, yq, qs)),
        best(lambda: [QuantileRegressor(quantile=q, alpha=0, solver="highs").fit(F, yq) for q in qs], 1),
        f"{np.max(np.abs(own - sk)):.1e} (vs scikit-learn's exact LP solution)")
