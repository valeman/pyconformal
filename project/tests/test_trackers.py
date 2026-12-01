"""Online trackers (pyconformal.trackers).

The reference radii in ``data/trackers_reference.npz`` were produced by the
independent implementation used in the large-scale study of conformal
forecasting (Manokhin et al. 2026), on one heteroscedastic AR(1) stream with
a ridge point forecast, at batch sizes 1 and 10. Each array holds the
calibration errors, the test errors and the radius (and centre shift) the
study's code issued at every test step.
"""

from pathlib import Path

import numpy as np
import pytest

import pyconformal as pc
from pyconformal import trackers as TR

REF = np.load(Path(__file__).parent / "data" / "trackers_reference.npz")
ALPHAS = [float(a) for a in REF["alphas"]]

MAKERS = {
    "SAOCP": lambda a: TR.SAOCP(alpha=a),
    "DecayOCP": lambda a: TR.DecayOCP(alpha=a),
    "LQT_decay": lambda a: TR.LinearQuantileTracker(alpha=a, lr_type="decaying"),
    "LQT_fixed": lambda a: TR.LinearQuantileTracker(alpha=a, lr_type="fixed"),
    "ACIBet": lambda a: TR.ACIBet(alpha=a),
    "BellmanCI": lambda a: TR.BellmanCI(alpha=a),
    "BCACI_clip": lambda a: TR.BCACI(alpha=a, clip=True),
    "BCACI": lambda a: TR.BCACI(alpha=a),
    "RollingOriginCP": lambda a: TR.RollingOriginCP(alpha=a),
    "DriftOCP": lambda a: TR.DriftOCP(alpha=a),
    "RCI": lambda a: TR.RCI(alpha=a),
    "DtACI": lambda a: pc.DtACI(alpha=a, interval=100, clip=True),
    "NexCP": lambda a: TR.WeightedQuantileConformal(alpha=a, decay=0.99, window="calibration"),
    "WeightedConformal": lambda a: TR.WeightedQuantileConformal(alpha=a, decay=0.95),
    "ACI_EnbPI": None,
    "AgACI_EnbPI": None,
}


def _make(name, a, cal):
    if name == "ACI_EnbPI":
        return pc.AdaptiveConformalInference(alpha=a, gamma=0.05, window=len(cal), clip=True)
    if name == "AgACI_EnbPI":
        return pc.AgACI(alpha=a, window=len(cal), clip=True)
    return MAKERS[name](a)


def _signed(t):
    eng = getattr(t, "_clipped", None) or t
    return getattr(eng, "_signed", False)


def _replay(name, a, batch):
    cal = REF[f"{name}/cal"]
    e = REF[f"{name}/b{batch}/test_resid"]
    t = _make(name, a, cal)
    if _signed(t):
        t.calibrate(residuals=cal)
        return t.run(residuals=e, batch_size=batch)
    t.calibrate(scores=np.abs(cal))
    return t.run(scores=np.abs(e), batch_size=batch)


EXACT = [k for k in MAKERS if k != "AgACI_EnbPI"]


@pytest.mark.parametrize("batch", [1, 10])
@pytest.mark.parametrize("name", EXACT)
def test_same_radii_as_the_study(name, batch):
    for j, a in enumerate(ALPHAS):
        res = _replay(name, a, batch)
        want = REF[f"{name}/b{batch}/radius"][j]
        scale = float(np.max(np.abs(want[np.isfinite(want)])))
        assert np.array_equal(np.isinf(res.thresholds), np.isinf(want))
        fin = np.isfinite(want)
        np.testing.assert_allclose(res.thresholds[fin], want[fin], rtol=0, atol=1e-10 * scale)
        np.testing.assert_allclose(res.shifts, REF[f"{name}/b{batch}/shift"][j], rtol=0, atol=1e-10 * scale)


@pytest.mark.parametrize("batch", [1, 10])
def test_agaci_close_to_the_study(batch):
    # The study's code forms each expert's regret as a difference of two bounds near the series level, which
    # loses digits when the experts nearly agree; here it is formed from the radii. Same rule, small differences.
    for j, a in enumerate(ALPHAS):
        res = _replay("AgACI_EnbPI", a, batch)
        lo_w = REF[f"AgACI_EnbPI/b{batch}/radius"][j] - REF[f"AgACI_EnbPI/b{batch}/shift"][j]
        hi_w = REF[f"AgACI_EnbPI/b{batch}/radius"][j] + REF[f"AgACI_EnbPI/b{batch}/shift"][j]
        lo_p = res.thresholds - res.shifts
        hi_p = res.thresholds + res.shifts
        rel = np.maximum(np.abs(lo_p - lo_w), np.abs(hi_p - hi_w)) / (lo_w + hi_w)
        assert np.median(rel) < 1e-6 and rel.max() < 0.1


@pytest.mark.parametrize("name", [k for k in MAKERS])
def test_run_equals_step_by_step(name):
    cal = REF[f"{name}/cal"]
    e = REF[f"{name}/b1/test_resid"][:120]
    a = 0.1
    t1 = _make(name, a, cal)
    t2 = _make(name, a, cal)
    signed = _signed(t1)
    kw = {"residuals": cal} if signed else {"scores": np.abs(cal)}
    t1.calibrate(**kw)
    t2.calibrate(**kw)
    res = t1.run(**({"residuals": e} if signed else {"scores": np.abs(e)}))
    q, miss = [], []
    for v in e:
        q.append(t2.threshold())
        miss.append(t2.update(**({"residual": v} if signed else {"score": abs(v)})))
    np.testing.assert_array_equal(res.thresholds, q)
    np.testing.assert_array_equal(res.errors, miss)
    assert t1.threshold() == t2.threshold()


def test_predictions_and_outcomes_give_the_same_as_errors():
    r = np.random.default_rng(0)
    p = r.normal(size=300)
    y = p + r.normal(size=300)
    cal = r.normal(size=200)
    a = TR.DecayOCP(alpha=0.1).calibrate(scores=np.abs(cal)).run(y_pred=p, y=y)
    b = TR.DecayOCP(alpha=0.1).calibrate(scores=np.abs(cal)).run(scores=np.abs(y - p))
    np.testing.assert_array_equal(a.thresholds, b.thresholds)
    lo, hi = a.intervals[:, 0], a.intervals[:, 1]
    ok = np.isfinite(lo)
    np.testing.assert_allclose(hi[ok] - lo[ok], 2 * a.thresholds[ok])
    inside = (y >= lo) & (y <= hi)
    np.testing.assert_array_equal(~inside[ok], a.errors[ok])


def test_signed_method_refuses_absolute_errors():
    with pytest.raises(TypeError, match="signed"):
        TR.BCACI().calibrate(scores=[1.0, 2.0])
    with pytest.raises(RuntimeError, match="calibrate"):
        TR.SAOCP().threshold()


def test_bcaci_recentres_on_a_persistent_bias():
    r = np.random.default_rng(3)
    cal = r.normal(size=300) + 2.0
    t = TR.BCACI(alpha=0.1).calibrate(residuals=cal)
    assert t.shift > 1.5          # the interval centre follows the bias
    res = t.run(residuals=r.normal(size=500) + 2.0)
    assert abs(res.errors.mean() - 0.1) < 0.04


def test_unclipped_aci_family_can_issue_the_whole_line():
    # BCACI without the clip follows the algorithm: a working level at or below 0 gives the whole line
    t = TR.BCACI(alpha=0.02, gamma=0.5).calibrate(residuals=np.zeros(60))
    res = t.run(residuals=np.full(5, 10.0))
    assert np.isinf(res.thresholds).any()
    c = TR.BCACI(alpha=0.02, gamma=0.5, clip=True).calibrate(residuals=np.zeros(60))
    assert np.isfinite(c.run(residuals=np.full(5, 10.0)).thresholds).all()


@pytest.mark.parametrize("make", [lambda: pc.AdaptiveConformalInference(alpha=0.1, clip=True),
                                  lambda: pc.DtACI(alpha=0.1, clip=True),
                                  lambda: TR.WeightedQuantileConformal(alpha=0.1),
                                  lambda: TR.RollingOriginCP(alpha=0.1)])
def test_long_run_coverage_on_iid_errors(make):
    r = np.random.default_rng(11)
    t = make().calibrate(scores=np.abs(r.normal(size=500)))
    res = t.run(scores=np.abs(r.normal(size=4000)))
    assert abs(res.errors.mean() - 0.1) < 0.02


def test_unit_free_trackers_scale_with_the_data():
    r = np.random.default_rng(5)
    cal, e = r.normal(size=300), r.normal(size=300)
    for make in (lambda: TR.DecayOCP(alpha=0.1), lambda: TR.ACIBet(alpha=0.1), lambda: TR.RCI(alpha=0.1),
                 lambda: TR.LinearQuantileTracker(alpha=0.1)):
        a = make().calibrate(scores=np.abs(cal)).run(scores=np.abs(e)).thresholds
        b = make().calibrate(scores=np.abs(cal) * 1e-4).run(scores=np.abs(e) * 1e-4).thresholds
        np.testing.assert_allclose(b, a * 1e-4, rtol=1e-9, atol=1e-18)


def test_exported_at_top_level():
    for name in TR.__all__:
        assert getattr(pc, name) is getattr(TR, name)


def test_saocp_is_scale_free_in_coverage_but_not_digit_for_digit():
    # SAOCP is scale-free in exact arithmetic, but its experts switch on and off at w = 0, so rounding-level
    # changes (scaling the data, predicting in batches instead of all at once) move later radii by up to ~20%.
    r = np.random.default_rng(5)
    cal, e = np.abs(r.normal(size=300)), np.abs(r.normal(size=3000))
    a = TR.SAOCP(alpha=0.1).calibrate(scores=cal).run(scores=e)
    b = TR.SAOCP(alpha=0.1).calibrate(scores=cal * 1e-4).run(scores=e * 1e-4)
    assert abs(a.errors.mean() - b.errors.mean()) < 0.02
    assert abs(a.errors.mean() - 0.1) < 0.03


def test_clip_options_keep_intervals_finite_where_the_exact_methods_do_not():
    # a long run of large errors pushes ACI's working level below 0: the exact method issues the whole line
    cal = np.abs(np.random.default_rng(0).normal(size=200))
    e = np.full(60, 50.0)
    exact = pc.AdaptiveConformalInference(alpha=0.05, gamma=0.05).calibrate(scores=cal).run(scores=e)
    clipped = pc.AdaptiveConformalInference(alpha=0.05, gamma=0.05, clip=True).calibrate(scores=cal).run(scores=e)
    assert np.isinf(exact.thresholds).any()
    assert np.isfinite(clipped.thresholds).all()
    assert pc.AgACI(alpha=0.1, clip=True).get_params()["clip"] is True
    with pytest.raises(TypeError, match="signed"):
        pc.AgACI(alpha=0.1, clip=True).calibrate(scores=cal)
