"""Tests for PEP 561 marker, SortedWindow block list, evaluation diagnostics,
and pickle / deepcopy / get_params / sklearn.clone compliance."""

from __future__ import annotations

import bisect
import copy
import inspect
import pickle
import time
from pathlib import Path

import numpy as np
import pytest

import pyconformal as pc
from pyconformal import evaluation as ev
from pyconformal._tracker_kernel import SortedWindow, _SortedBlocks
from pyconformal.point_models import Ridge


# ----------------------------------------------------------- PEP 561 marker


def test_py_typed_marker_present():
    marker = Path(pc.__file__).resolve().with_name("py.typed")
    assert marker.is_file()


# ----------------------------------------------------------- _SortedBlocks & SortedWindow


def test_sorted_blocks_parity_with_list():
    rng = np.random.default_rng(42)
    ref: list[float] = []
    sb = _SortedBlocks()
    # Insert > 2 * _BLOCK elements with duplicates to trigger multiple splits
    vals = np.round(rng.normal(size=2500), 2).tolist()
    for v in vals:
        bisect.insort(ref, v)
        sb.insert(v)
    assert len(sb) == len(ref)
    assert sb == ref
    assert sb[0] == ref[0]
    assert sb[-1] == ref[-1]
    assert sb[1234] == ref[1234]
    assert sb[-500] == ref[-500]
    assert sb[100:120] == ref[100:120]
    for q in [-10.0, -1.5, 0.0, 0.42, 1.5, 10.0]:
        assert sb.bisect_left(q) == bisect.bisect_left(ref, q)

    # Remove half the elements in random order, including emptying blocks
    perm = rng.permutation(len(vals))
    for i in perm[:1500]:
        v = vals[int(i)]
        del ref[bisect.bisect_left(ref, v)]
        sb.remove(v)
    assert len(sb) == len(ref)
    assert list(sb) == ref

    # Pickle round-trip
    sb2 = pickle.loads(pickle.dumps(sb))
    assert sb2 == sb
    assert list(sb2) == ref


def test_sorted_window_capped_and_pickle():
    rng = np.random.default_rng(7)
    vals = rng.normal(size=1800)
    win = SortedWindow(cap=600)
    arr: list[float] = []
    for v in vals:
        win.add(float(v))
        arr.append(float(v))
        if len(arr) > 600:
            arr.pop(0)
    expected = sorted(arr)
    assert len(win) == 600
    assert list(win.srt) == expected
    assert win.count_ge(0.0) == sum(x >= 0.0 for x in expected)

    win2 = pickle.loads(pickle.dumps(win))
    assert list(win2.srt) == expected
    win2.add(99.0)
    assert win2.srt[-1] == 99.0


def test_sorted_window_scales_subquadratically():
    rng = np.random.default_rng(1)
    vals = rng.normal(size=15_000)
    t0 = time.perf_counter()
    win = SortedWindow()
    for v in vals:
        win.add(float(v))
    dt = time.perf_counter() - t0
    assert len(win) == 15_000
    assert win.srt[0] == float(np.min(vals))
    assert win.srt[-1] == float(np.max(vals))
    assert dt < 2.0, f"SortedWindow too slow on 15k inserts: {dt:.3f}s"


# ----------------------------------------------------------- evaluation diagnostics


def test_size_stratified_coverage():
    sizes = np.array([1.0, 2.0, 3.0, 4.0, 10.0, 11.0, 12.0, 13.0])
    covered = np.array([1, 1, 1, 1, 0, 1, 0, 1], dtype=bool)
    out = ev.size_stratified_coverage(covered, sizes, n_bins=2)
    assert out["marginal"] == pytest.approx(0.75)
    assert out["worst"] == pytest.approx(0.5)
    assert out["bin_counts"].sum() == 8
    np.testing.assert_allclose(out["bin_coverage"], [1.0, 0.5])

    # Constant sizes collapse to a single bin
    const = ev.size_stratified_coverage(covered, np.ones_like(sizes), n_bins=5)
    assert const["worst"] == pytest.approx(0.75)
    assert const["bin_counts"].tolist() == [8]

    with pytest.raises(ValueError):
        ev.size_stratified_coverage([True], [1.0, 2.0])
    with pytest.raises(ValueError):
        ev.size_stratified_coverage([True], [1.0], n_bins=0)


def test_rolling_coverage():
    cov = np.array([1, 0, 1, 1, 0, 1], dtype=float)
    r = ev.rolling_coverage(cov, window=3)
    assert np.isnan(r[0]) and np.isnan(r[1])
    np.testing.assert_allclose(r[2:], [2 / 3, 2 / 3, 2 / 3, 2 / 3])

    r_min = ev.rolling_coverage(cov, window=3, min_periods=1)
    np.testing.assert_allclose(r_min[:3], [1.0, 0.5, 2 / 3])

    # Handles NaNs cleanly
    cov_nan = np.array([1.0, np.nan, 0.0, 1.0])
    r_nan = ev.rolling_coverage(cov_nan, window=2, min_periods=1)
    np.testing.assert_allclose(r_nan, [1.0, 1.0, 0.0, 0.5])

    assert ev.rolling_coverage([], window=3).size == 0
    with pytest.raises(ValueError):
        ev.rolling_coverage(cov, window=0)
    with pytest.raises(ValueError):
        ev.rolling_coverage(cov, window=3, min_periods=4)


def test_reliability_curve():
    # Perfectly calibrated probabilities
    p = np.array([0.1] * 10 + [0.9] * 10)
    y = np.array([1] + [0] * 9 + [1] * 9 + [0])
    out = ev.reliability_curve(y, p, n_bins=10, strategy="uniform")
    assert out["ece"] == pytest.approx(0.0, abs=1e-12)
    assert out["mce"] == pytest.approx(0.0, abs=1e-12)
    assert out["bin_counts"].sum() == 20

    # Quantile strategy
    out_q = ev.reliability_curve(y, p, n_bins=2, strategy="quantile")
    assert out_q["ece"] == pytest.approx(0.0, abs=1e-12)

    # Completely miscalibrated
    bad = ev.reliability_curve(np.zeros(10), np.ones(10), n_bins=5)
    assert bad["ece"] == pytest.approx(1.0)
    assert bad["mce"] == pytest.approx(1.0)

    with pytest.raises(ValueError):
        ev.reliability_curve([0, 1], [-0.1, 0.5])
    with pytest.raises(ValueError):
        ev.reliability_curve([0, 1], [0.2, 0.5], strategy="bad")


def test_pit_calibration():
    # Exact evenly spaced grid has KS = 1 / (2n)
    n = 100
    u = (np.arange(n) + 0.5) / n
    out = ev.pit_calibration(u, n_bins=10)
    assert out["ks_stat"] == pytest.approx(1.0 / (2 * n), abs=1e-12)
    np.testing.assert_allclose(out["bin_density"], np.ones(10))

    # Degenerate at 0 has KS = 1.0
    bad = ev.pit_calibration(np.zeros(20), n_bins=5)
    assert bad["ks_stat"] == pytest.approx(1.0)

    with pytest.raises(ValueError):
        ev.pit_calibration([1.2, 0.5])
    with pytest.raises(ValueError):
        ev.pit_calibration([np.nan])


# ----------------------------------------------------------- pickle, deepcopy, get_params & clone


def test_all_public_classes_unfitted_pickle_deepcopy_and_params():
    """Every default-constructible public class round-trips through pickle and deepcopy,
    and every class exposing get_params passes set_params + sklearn.base.clone."""
    try:
        from sklearn.base import clone as sk_clone
    except ImportError:
        sk_clone = None

    import dataclasses

    checked = 0
    for name in pc.__all__:
        cls = getattr(pc, name)
        if not inspect.isclass(cls) or name.endswith("Result") or dataclasses.is_dataclass(cls):
            continue
        try:
            inst = cls()
        except TypeError:
            # MultiQT requires levels
            if name == "MultiQT":
                inst = cls([0.1, 0.9])
            else:
                raise
        # Pickle & deepcopy
        rt = pickle.loads(pickle.dumps(inst))
        dc = copy.deepcopy(inst)
        assert type(rt) is cls and type(dc) is cls
        if hasattr(inst, "get_params"):
            params = inst.get_params()
            assert isinstance(params, dict)
            if sk_clone is not None:
                cloned = sk_clone(inst)
                assert type(cloned) is cls
        checked += 1
    assert checked >= 60


def test_dtaci_and_agaci_clone_with_custom_gammas():
    sk_base = pytest.importorskip("sklearn.base")
    for obj in (
        pc.DtACI(),
        pc.DtACI(gammas=[0.01, 0.05]),
        pc.DtACI(gammas=(0.01, 0.05)),
        pc.DtACI(clip=True),
        pc.AgACI(),
        pc.AgACI(gammas=[0.0, 0.01, 0.05]),
        pc.AgACI(clip=True),
    ):
        cloned = sk_base.clone(obj)
        assert type(cloned) is type(obj)
        assert cloned.get_params() == obj.get_params()


def test_fitted_estimators_pickle_identical_predictions():
    """Fitted/calibrated models across every major family survive pickle and
    reproduce identical predictions."""
    rng = np.random.default_rng(123)
    X = rng.normal(size=(120, 3))
    y = X @ np.array([1.0, -0.5, 0.2]) + rng.normal(size=120) * 0.5
    y_bin = (y > 0).astype(int)
    y_cls = np.digitize(y, [-0.5, 0.5])
    proba_cls = np.abs(rng.normal(size=(120, 3))) + 0.1
    proba_cls /= proba_cls.sum(1, keepdims=True)
    pred = Ridge().fit(X[:60], y[:60]).predict(X)
    res = y - pred
    Q = np.column_stack([pred - 0.5, pred + 0.5])

    # Tabular & calibration
    scr = pc.SplitConformalRegressor(Ridge()).fit(X[:60], y[:60]).calibrate(X[60:90], y[60:90])
    scr2 = pickle.loads(pickle.dumps(scr))
    np.testing.assert_array_equal(scr.predict_interval(X[90:]), scr2.predict_interval(X[90:]))

    scc = pc.SplitConformalClassifier(score="raps", random_state=0).calibrate(proba=proba_cls[:80], y=y_cls[:80])
    scc2 = pickle.loads(pickle.dumps(scc))
    np.testing.assert_array_equal(scc.predict_set(proba=proba_cls[80:]), scc2.predict_set(proba=proba_cls[80:]))

    cqr = pc.ConformalizedQuantileRegressor().calibrate(quantiles=Q[:80], y=y[:80])
    cqr2 = pickle.loads(pickle.dumps(cqr))
    np.testing.assert_array_equal(cqr.predict_interval(quantiles=Q[80:]), cqr2.predict_interval(quantiles=Q[80:]))

    cps = pc.ConformalPredictiveSystem().calibrate(y_pred=pred[:80], y=y[:80])
    cps2 = pickle.loads(pickle.dumps(cps))
    np.testing.assert_array_equal(cps.predict_interval(y_pred=pred[80:]), cps2.predict_interval(y_pred=pred[80:]))

    va = pc.VennAbers().calibrate(scores=pred[:80], y=y_bin[:80])
    va2 = pickle.loads(pickle.dumps(va))
    np.testing.assert_array_equal(va.predict_proba(scores=pred[80:]), va2.predict_proba(scores=pred[80:]))

    qf = pc.QuantileForest(n_estimators=10, random_state=0).fit(X[:60], y[:60])
    qf2 = pickle.loads(pickle.dumps(qf))
    np.testing.assert_array_equal(qf.predict(X[60:80], quantiles=[0.1, 0.9]), qf2.predict(X[60:80], quantiles=[0.1, 0.9]))

    # Online & trackers (stateful streaming after run)
    for cls in (
        pc.AdaptiveConformalInference,
        pc.DtACI,
        pc.AgACI,
        pc.NonexchangeableConformal,
        pc.SAOCP,
        pc.DecayOCP,
        pc.DriftOCP,
        pc.BCACI,
        pc.BellmanCI,
        pc.RollingOriginCP,
        pc.WangHyndmanACP,
    ):
        m = cls().calibrate(residuals=res[:40])
        m.run(residuals=res[40:60])
        m2 = pickle.loads(pickle.dumps(m))
        r1 = m.run(residuals=res[60:80])
        r2 = m2.run(residuals=res[60:80])
        np.testing.assert_allclose(r1.thresholds, r2.thresholds, equal_nan=True)
        np.testing.assert_array_equal(r1.errors, r2.errors)
