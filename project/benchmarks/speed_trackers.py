"""Online score trackers: time per step against the authors' own code.

Usage: python speed_trackers.py [folder holding a clone of salesforce/online_conformal]

Same stream for every package: 5,000 calibration residuals, then online steps
(interval, observe, update), one at a time. pyconformal runs the stream with
``run``; the authors' code runs its own per-step loop. Calibration and
tuning are left out of the timing in both.

* SAOCP and FACI (DtACI): salesforce/online_conformal (Bhatnagar et al. 2023),
  imported from a clone; merlion is replaced by an empty stub, since only the
  conformal update is timed. Skipped when no clone is given.
* LinearQuantileTracker: conformalopt (Angelopoulos, Barber and Bates 2025),
  ``pip install conformalopt``; skipped when not installed.

The remaining trackers (BellmanCI, BCACI, RollingOriginCP, DriftOCP, DecayOCP,
ACIBet, RCI, WeightedQuantileConformal) have no public Python release by their
authors; their own time per step is printed for reference.
"""
import os, sys, time, types, warnings, logging, io, contextlib
warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)
import numpy as np
import pyconformal as pc
from pyconformal._tracker_kernel import HAVE_NUMBA

REF = sys.argv[1] if len(sys.argv) > 1 else ""
A, NC = 0.1, 5000
rng = np.random.default_rng(0)
cal = rng.standard_t(5, NC)
E = rng.standard_t(5, 20000) * np.exp(np.cumsum(rng.normal(0, 0.01, 20000)))
print("numba available:", HAVE_NUMBA)


def per_step(setup, steps, n, repeat=3):
    """Best of ``repeat``: time ``steps(state, n)`` after an untimed ``setup()``."""
    best = np.inf
    for _ in range(repeat):
        st = setup()
        t0 = time.perf_counter(); steps(st, n); best = min(best, time.perf_counter() - t0)
    return 1e6 * best / n


def ours(make, n, repeat=3):
    return per_step(lambda: make().calibrate(residuals=cal), lambda m, k: m.run(residuals=E[:k]), n, repeat)


rows = []


def show(name, t_ours, ref_name=None, t_ref=None):
    if t_ref is None:
        print(f"{name:34s} {t_ours:9.1f} us/step")
    else:
        print(f"{name:34s} {t_ours:9.1f} us/step   {ref_name:34s} {t_ref:9.1f} us/step   {t_ref / t_ours:7.1f}x")
    rows.append((name, t_ours, ref_name, t_ref))


# ---- salesforce/online_conformal
sf = None
if REF and os.path.isdir(os.path.join(REF, "online_conformal", "online_conformal")):
    import importlib.abc, importlib.machinery

    class _Any:  # stands in for every merlion name
        def __init__(self, *a, **k): pass

    class _Stub(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, name, path, target=None):
            if name == "merlion" or name.startswith("merlion."):
                return importlib.machinery.ModuleSpec(name, self, is_package=True)
        def create_module(self, spec):
            m = types.ModuleType(spec.name); m.__path__ = []
            m.__getattr__ = lambda attr: (_ for _ in ()).throw(AttributeError(attr)) if attr.startswith("__") else _Any
            return m
        def exec_module(self, module): pass
    sys.meta_path.insert(0, _Stub())
    sys.path.insert(0, os.path.join(REF, "online_conformal"))
    import pandas as pd
    from online_conformal.saocp import SAOCP as SF_SAOCP
    from online_conformal.faci import FACI as SF_FACI
    from online_conformal.utils import Residuals
    sf = (pd, SF_SAOCP, SF_FACI, Residuals)
else:
    print("salesforce/online_conformal clone not given: SAOCP and FACI comparisons skipped")


def sf_setup(cls):
    pd, _, _, Residuals = sf
    r = Residuals(1); r.extend(1, list(np.abs(cal)))
    return cls(None, None, coverage=1 - A, calib_residuals=r)


def sf_steps(m, n):
    pd = sf[0]
    zero = pd.Series([0.0])
    for e in E[:n]:
        m.predict(1)
        m.update(pd.Series([float(e)]), zero, 1)


pc.SAOCP(alpha=A).calibrate(residuals=cal[:50]).run(residuals=E[:5])  # compile once
n = 2000
t = ours(lambda: pc.SAOCP(alpha=A), n)
if sf:
    show("SAOCP", t, "salesforce SAOCP", per_step(lambda: sf_setup(sf[1]), sf_steps, 500, repeat=1))
else:
    show("SAOCP", t)
t = ours(lambda: pc.DtACI(alpha=A, interval=100, clip=True), n)
if sf:
    show("DtACI(clip=True)", t, "salesforce FACI", per_step(lambda: sf_setup(sf[2]), sf_steps, 1000, repeat=1))
else:
    show("DtACI(clip=True)", t)

# ---- conformalopt
t = ours(lambda: pc.LinearQuantileTracker(alpha=A), n)
try:
    import conformalopt as co
    SC = np.abs(cal).mean()

    def co_setup():
        cp = co.ConformalPredictor(alpha=A, lr_type="decaying", quantile_tracker="linear")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            cp.fit(list(np.abs(cal) / SC))
        return cp

    def co_steps(cp, k):
        for v in np.abs(E[:k]) / SC:
            p = cp.predict(); cp.step(p, float(v))
    show("LinearQuantileTracker", t, "conformalopt", per_step(co_setup, co_steps, 2000, repeat=1))
except ImportError:
    print("conformalopt not installed: LinearQuantileTracker comparison skipped")
    show("LinearQuantileTracker", t)

# ---- the rest
for name, make in (
    ("BellmanCI", lambda: pc.BellmanCI(alpha=A)),
    ("BCACI(clip=True)", lambda: pc.BCACI(alpha=A, clip=True)),
    ("RollingOriginCP", lambda: pc.RollingOriginCP(alpha=A)),
    ("DriftOCP", lambda: pc.DriftOCP(alpha=A)),
    ("DecayOCP", lambda: pc.DecayOCP(alpha=A)),
    ("ACIBet", lambda: pc.ACIBet(alpha=A)),
    ("RCI", lambda: pc.RCI(alpha=A)),
    ("WeightedQuantileConformal", lambda: pc.WeightedQuantileConformal(alpha=A, decay=0.99, window="calibration")),
    ("ACI(clip=True)", lambda: pc.AdaptiveConformalInference(alpha=A, gamma=0.05, window=NC, clip=True)),
    ("AgACI(clip=True)", lambda: pc.AgACI(alpha=A, window=NC, clip=True)),
):
    show(name, ours(make, n))
