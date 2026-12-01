"""Places 21 to 30 of the conformal forecasting study: wall time of the full
protocol (11 levels, outcomes revealed in batches of 10) on one series.

Usage: python speed_places21_30.py

pyconformal against what the public packages give for the same rule:

* LaplaceSkater against a plain loop over ``skaters.laplace`` (the package's
  own quantiles, the state stepped once per value): the same intervals.
* QuantileRegressionInterval and AdaptiveEnbCQR with
  ``quantile_forest.RandomForestQuantileRegressor`` (the study's model) and
  with pyconformal's own quantile forest.
* CPTSD with pyconformal's STL against the same method on statsmodels' STL.
* SPCI with quantile-forest's forest against pyconformal's forest.

Packages that are not installed are skipped.
"""
import time
import warnings

import numpy as np

import pyconformal as pc

warnings.filterwarnings("ignore")
ALPHAS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
B = 10
rng = np.random.default_rng(20261201)
n = 3000
t = np.arange(n)
y = 10 + 3 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 1, n)
L = 24
X = np.column_stack([y[L - k - 1: n - k - 1] for k in range(L)])
yy = y[L:]
h = 2700
Xtr, ytr, Xte, yte = X[:h], yy[:h], X[h:], yy[h:]


def timed(f, repeat=1):
    best = np.inf
    for _ in range(repeat):
        t0 = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - t0)
    return best


def show(name, a, ref=None, ref_name=""):
    if ref is None:
        print(f"{name:48s} {a:8.2f} s")
    else:
        print(f"{name:48s} {a:8.2f} s   {ref_name:34s} {ref:8.2f} s   {ref / a:6.1f}x")


print(f"series of {n} values, {len(yte)} test steps, {len(ALPHAS)} levels, batches of {B}\n")
show("NaiveDiffInterval", timed(lambda: pc.NaiveDiffInterval().fit(ytr).run(yte, ALPHAS, B)))
show("SFOGD", timed(lambda: [pc.SFOGD(alpha=a).calibrate(residuals=rng.normal(size=500)).run(
    residuals=rng.normal(size=len(yte)), batch_size=B) for a in ALPHAS]))

# ---- CP-TSD: pyconformal's STL against statsmodels'
pc.CPTSD().fit(ytr[:300]).run(yte[:10], ALPHAS, B)          # compile
t_pc = timed(lambda: pc.CPTSD().fit(ytr).run(yte, ALPHAS, B))
try:
    from statsmodels.tsa.seasonal import STL
    import pyconformal.univariate as U

    def sm_stl3(w, p):
        if p is None or p < 2 or w.size < 2 * p + 1:
            f = STL(w, period=2, robust=False).fit()
            return np.vstack([f.trend + f.seasonal, np.zeros(w.size), f.resid])
        f = STL(w, period=p, robust=False).fit()
        return np.vstack([f.trend, f.seasonal, f.resid])

    mine = U._stl3
    U._stl3 = sm_stl3
    try:
        t_sm = timed(lambda: pc.CPTSD().fit(ytr).run(yte, ALPHAS, B))
    finally:
        U._stl3 = mine
    show("CPTSD", t_pc, t_sm, "the same on statsmodels' STL")
except ImportError:
    show("CPTSD", t_pc)

# ---- Laplace
try:
    import skaters

    def plain():
        f = skaters.laplace(k=1)
        st = None
        for v in ytr[-1000:]:
            nxt, st = f(float(v), st)
        for s in range(0, len(yte), B):
            for v in yte[s: s + B]:
                d = nxt[0]
                [d.quantile(q) for a in ALPHAS for q in (a / 2, 1 - a / 2)]
                d.mean
                nxt, st = f(float(v), st)

    show("LaplaceSkater", timed(lambda: pc.LaplaceSkater().fit(ytr[-1000:]).run(yte, ALPHAS, B)),
         timed(plain), "skaters.laplace, plain loop")
except ImportError:
    print("skaters not installed: LaplaceSkater skipped")

# ---- quantile models
try:
    from quantile_forest import RandomForestQuantileRegressor as QRF

    qrf = QRF(n_estimators=20, min_samples_leaf=5, max_samples_leaf=None)
    show("QuantileRegressionInterval (pyconformal forest)",
         timed(lambda: pc.QuantileRegressionInterval(random_state=0).fit(Xtr, ytr).run(Xte, yte, ALPHAS, B)),
         timed(lambda: pc.QuantileRegressionInterval(qrf, random_state=0).fit(Xtr, ytr).run(Xte, yte, ALPHAS, B)),
         "with quantile-forest's forest")
    show("AdaptiveEnbCQR (pyconformal forest)",
         timed(lambda: pc.AdaptiveEnbCQR(random_state=0).fit(Xtr, ytr).run(Xte, yte, ALPHAS, B)),
         timed(lambda: pc.AdaptiveEnbCQR(QRF(n_estimators=20, min_samples_leaf=5, max_samples_leaf=None, n_jobs=1),
                                         random_state=0).fit(Xtr, ytr).run(Xte, yte, ALPHAS, B)),
         "with quantile-forest's forest")
except ImportError:
    print("quantile-forest not installed: model comparisons skipped")

# ---- EnbPI, SPCI, KOWCPI (study settings)
try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge

    study = dict(n_bootstraps=20, batch_size=B, refit_every=1000, conformalize=True, beta_grid="closed",
                 quantile="empirical", random_state=0)
    enb = dict(n_bootstraps=20, batch_size=B, quantile="empirical", random_state=0)
    show("EnbPI, forest members (pyconformal forest)", timed(lambda: pc.EnbPI(
        pc.QuantileForest(30, min_samples_leaf=1, max_features=1.0), **enb).fit(Xtr, ytr).run(Xte, yte, alpha=ALPHAS)),
        timed(lambda: pc.EnbPI(RandomForestRegressor(n_estimators=30), **enb).fit(Xtr, ytr).run(Xte, yte, alpha=ALPHAS)),
        "with scikit-learn's random forest")
    pc.KOWCPI(Ridge(1.0), **study).fit(Xtr[:400], ytr[:400]).run(Xte[:10], yte[:10], alpha=ALPHAS)   # compile
    show("KOWCPI", timed(lambda: pc.KOWCPI(Ridge(1.0), **study).fit(Xtr, ytr).run(Xte, yte, alpha=ALPHAS)))
    t_spci = timed(lambda: pc.SPCI(Ridge(1.0), n_estimators=5, **study).fit(Xtr, ytr).run(Xte, yte, alpha=ALPHAS))
    try:
        from quantile_forest import RandomForestQuantileRegressor as QRF

        show("SPCI (pyconformal forest)", t_spci, timed(lambda: pc.SPCI(
            Ridge(1.0), quantile_model=QRF(n_estimators=5, min_samples_leaf=5, max_samples_leaf=None),
            **study).fit(Xtr, ytr).run(Xte, yte, alpha=ALPHAS)), "with quantile-forest's forest")
    except ImportError:
        show("SPCI", t_spci)
except ImportError:
    print("scikit-learn not installed: EnbPI, SPCI and KOWCPI skipped")
