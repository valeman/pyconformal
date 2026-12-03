"""Places 31 and below of the conformal forecasting study: wall time of the
full protocol (11 levels, outcomes revealed in batches of 10) on one series,
and the comparisons that public code allows.

Usage: python speed_places31.py

* CPTC with numba (compiled forward-backward passes) against the plain
  NumPy path: the same intervals.
* WangHyndmanSCP(weighted=True), compiled against NumPy: the same intervals.
* HQRWACI with pyconformal's own point models and compiled quantile
  regression against scikit-learn's models and statsmodels' QuantReg.
* CQACP, EnCQR and EnsCQR with quantile-forest's forest (the study's model)
  and with pyconformal's own quantile forest.

Packages that are not installed are skipped.
"""
import time
import warnings

import numpy as np

import pyconformal as pc

warnings.filterwarnings("ignore")
ALPHAS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
B = 10
rng = np.random.default_rng(20261202)
n = 2000
t = np.arange(n)
scale = np.where((t // 500) % 2 == 0, 0.6, 1.4)
y = 10 + 3 * np.sin(2 * np.pi * t / 24) + scale * rng.normal(0, 1, n)
L = 24
X = np.column_stack([y[L - k - 1: n - k - 1] for k in range(L)])
yy = y[L:]
h = 1700
Xtr, ytr, Xte, yte = X[:h], yy[:h], X[h:], yy[h:]
n_cal = int(np.ceil(0.2 * h))
coef = np.linalg.lstsq(np.column_stack([np.ones(h - n_cal), Xtr[:-n_cal]]), ytr[:-n_cal], rcond=None)[0]
pred = lambda Z: coef[0] + Z @ coef[1:]                                   # noqa: E731
cal, p = ytr[-n_cal:] - pred(Xtr[-n_cal:]), pred(Xte)


def timed(f, repeat=3):
    f()
    best = np.inf
    for _ in range(repeat):
        t0 = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - t0)
    return best


def show(name, a, ref=None, ref_name=""):
    if ref is None:
        print(f"{name:44s} {a * 1000:9.1f} ms")
    else:
        print(f"{name:44s} {a * 1000:9.1f} ms   {ref_name:36s} {ref * 1000:9.1f} ms   {ref / a:6.1f}x")


def per_level(make, signed=False):
    def f():
        for a in ALPHAS:
            m = make(a)
            if signed:
                m.calibrate(residuals=cal).run(residuals=yte - p, batch_size=B)
            else:
                m.calibrate(scores=np.abs(cal)).run(scores=np.abs(yte - p), batch_size=B)
    return f


print(f"series of {n} values, {len(yte)} test steps, {len(ALPHAS)} levels, batches of {B}\n")
for name, make, signed in [
    ("DDCI", lambda a: pc.DDCI(alpha=a), False),
    ("ECI", lambda a: pc.ECI(alpha=a), False),
    ("ECI, cutoff", lambda a: pc.ECI(alpha=a, variant="cutoff"), False),
    ("ECI, integral", lambda a: pc.ECI(alpha=a, variant="integral"), False),
    ("UPOCP", lambda a: pc.UPOCP(alpha=a), False),
    ("quantile tracker (ConformalPID, KI=0)", lambda a: pc.ConformalPID(alpha=a, unit_free=True), False),
    ("WangHyndmanACP(clip=True)", lambda a: pc.WangHyndmanACP(alpha=a, clip=True), True),
    ("WangHyndmanSCP", lambda a: pc.WangHyndmanSCP(alpha=a), True),
    ("WangHyndmanPID", lambda a: pc.WangHyndmanPID(alpha=a), True),
]:
    show(name, timed(per_level(make, signed)))

import pyconformal.trackers as T                                         # noqa: E402

wcp = per_level(lambda a: pc.WangHyndmanSCP(alpha=a, weighted=True), True)
if T._HAVE_NUMBA:
    t_c = timed(wcp)
    T._HAVE_NUMBA = False
    try:
        show("WangHyndmanSCP(weighted=True)", t_c, timed(wcp, 1), "the same, NumPy path")
    finally:
        T._HAVE_NUMBA = True
else:
    show("WangHyndmanSCP(weighted=True)", timed(wcp, 1))

show("ResCP", timed(lambda: pc.ResCP().calibrate(residuals=cal).run(y_pred=p, y=yte, alpha=ALPHAS, batch_size=B)))
show("ResCP, tuned temperature", timed(lambda: pc.ResCP(temperature="tune").calibrate(residuals=cal).run(
    y_pred=p, y=yte, alpha=ALPHAS, batch_size=B), 1))
for name, m in [("NaiveInterval", pc.NaiveInterval), ("SeasonalNaiveInterval", lambda: pc.SeasonalNaiveInterval(season=24)),
                ("MarginalInterval, static", pc.MarginalInterval),
                ("MarginalInterval, rolling", lambda: pc.MarginalInterval(mode="rolling")),
                ("MarginalInterval, seasonal", lambda: pc.MarginalInterval(mode="seasonal", season=24))]:
    show(name, timed(lambda m=m: m().fit(ytr).run(yte, ALPHAS, B)))

# ---- CPTC: compiled recursions against NumPy
import pyconformal.regimes as R                                          # noqa: E402

cptc = lambda: pc.CPTC(random_state=0).fit(Xtr, ytr).run(Xte, yte, ALPHAS, B)   # noqa: E731
if R._recursions_fast is not None:
    t_c = timed(cptc, 1)
    fast, R._recursions_fast = R._recursions_fast, None
    try:
        show("CPTC", t_c, timed(cptc, 1), "the same, NumPy path")
    finally:
        R._recursions_fast = fast
else:
    show("CPTC", timed(cptc, 1))

# ---- HQR-WACI: quantile regressions against statsmodels
try:
    import statsmodels.api as sm

    import pyconformal.online_quantile as OQ

    hqr = lambda: pc.HQRWACI(alpha=0.02).fit(Xtr, ytr).run(Xte, yte, ALPHAS, B)    # noqa: E731
    hqr_ref = lambda: pc.HQRWACI(alpha=0.02, estimators="study", solver="statsmodels").fit(  # noqa: E731
        Xtr, ytr).run(Xte, yte, ALPHAS, B)
    t_pc = timed(hqr, 1)
    many, one = OQ._quantreg_many, OQ._quantreg

    def sm_one(Z, yv, q, **kw):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return np.asarray(sm.QuantReg(yv, Z).fit(q=q, max_iter=2000).params, dtype=np.float64)
        except Exception:  # noqa: BLE001
            return one(Z, yv, q)

    OQ._quantreg = sm_one
    OQ._quantreg_many = lambda Z, yv, qs, **kw: np.stack([sm_one(Z, yv, q) for q in qs])
    try:
        show("HQRWACI (own models, compiled QR)", t_pc, timed(hqr_ref, 1), "scikit-learn models + statsmodels")
    finally:
        OQ._quantreg, OQ._quantreg_many = one, many
except ImportError:
    print("statsmodels not installed: HQRWACI comparison skipped")

# ---- quantile models: quantile-forest against pyconformal's forest
try:
    from quantile_forest import RandomForestQuantileRegressor as QRF

    half = int(np.ceil(0.5 * h))
    c2 = np.linalg.lstsq(np.column_stack([np.ones(h - half), Xtr[:-half]]), ytr[:-half], rcond=None)[0]
    cal2, p2 = ytr[-half:] - (c2[0] + Xtr[-half:] @ c2[1:]), c2[0] + Xte @ c2[1:]
    show("CQACP (pyconformal forest)",
         timed(lambda: pc.CQACP(random_state=0).calibrate(residuals=cal2).run(y_pred=p2, y=yte, alpha=ALPHAS, batch_size=B), 1),
         timed(lambda: pc.CQACP(quantile_model=QRF(n_estimators=20, min_samples_leaf=5, max_samples_leaf=None),
                                random_state=0).calibrate(residuals=cal2).run(y_pred=p2, y=yte, alpha=ALPHAS, batch_size=B), 1),
         "with quantile-forest's forest")
    show("EnCQR (pyconformal forest)",
         timed(lambda: pc.EnCQR(random_state=0).fit(Xtr, ytr).run(Xte, yte, ALPHAS, B), 1),
         timed(lambda: pc.EnCQR(QRF(n_estimators=100, min_samples_leaf=5, max_samples_leaf=None),
                                random_state=0).fit(Xtr, ytr).run(Xte, yte, ALPHAS, B), 1),
         "with quantile-forest's forest")
    show("EnsCQR (pyconformal forest)",
         timed(lambda: pc.EnsCQR(random_state=0).fit(Xtr, ytr).run(Xte, yte, ALPHAS, B), 1),
         timed(lambda: pc.EnsCQR(QRF(n_estimators=20, min_samples_leaf=5, max_samples_leaf=None),
                                 random_state=0).fit(Xtr, ytr).run(Xte, yte, ALPHAS, B), 1),
         "with quantile-forest's forest")
except ImportError:
    print("quantile-forest not installed: forest comparisons skipped")
