"""Tests for pyconformal.ets (ConformalAutoETS and all 9 Hyndman ES replacers)."""

from __future__ import annotations

import copy
import pickle

import numpy as np
import pytest

import pyconformal as pc
from pyconformal.ets import (
    ConformalAutoETS,
    ConformalDampedHolt,
    ConformalHolt,
    ConformalHoltWinters,
    ConformalMultHoltWinters,
    ConformalSES,
    ConformalSTLF,
    ConformalMSTL,
    ConformalTBATS,
    ConformalTheta,
    ConformalTSB,
    ForecastResult,
)

ALL_CLASSES = [
    ConformalAutoETS,
    ConformalSES,
    ConformalHolt,
    ConformalDampedHolt,
    ConformalHoltWinters,
    ConformalMultHoltWinters,
    ConformalSTLF,
    ConformalMSTL,
    ConformalTheta,
    ConformalTBATS,
    ConformalTSB,
]


def _seasonal_series(n: int = 160, m: int = 12, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    trend = 50.0 + 0.15 * t
    seas = 8.0 * np.sin(2.0 * np.pi * t / m) + 3.0 * np.cos(4.0 * np.pi * t / m)
    noise = rng.normal(0.0, 1.5, size=n)
    return trend + seas + noise


def _intermittent_series(n: int = 120, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    active = rng.random(n) < 0.35
    sizes = rng.gamma(2.0, 4.0, size=n)
    return np.where(active, sizes, 0.0)


@pytest.mark.parametrize("cls", ALL_CLASSES)
def test_all_classes_strict_causality(cls):
    """Perturbing future y[k:] must produce 0.0e+00 change in predictions before k."""
    y = _intermittent_series(120, seed=7) if cls is ConformalTSB else _seasonal_series(140, m=12, seed=3)
    y_train = y[:90]
    y_test = y[90:].copy()
    y_pert = y_test.copy()
    k = 20
    y_pert[k:] += 1e4

    kwargs = {"seasonal_period": 12} if cls in (ConformalAutoETS, ConformalHoltWinters, ConformalMultHoltWinters, ConformalSTLF, ConformalTBATS) else {}
    r1 = cls(**kwargs).fit(y_train).run(y_test, alpha=[0.05, 0.1, 0.2, 0.5], batch_size=5)
    r2 = cls(**kwargs).fit(y_train).run(y_pert, alpha=[0.05, 0.1, 0.2, 0.5], batch_size=5)

    assert np.all(np.isfinite(r1.intervals))
    assert np.all(np.isfinite(r1.predictions))
    np.testing.assert_array_equal(r1.intervals[:k], r2.intervals[:k])
    np.testing.assert_array_equal(r1.predictions[:k], r2.predictions[:k])


@pytest.mark.parametrize("cls", ALL_CLASSES)
def test_non_crossing_and_unsorted_alphas(cls):
    """Intervals must be nested (non-crossing) and invariant to alpha ordering."""
    y = _intermittent_series(110, seed=2) if cls is ConformalTSB else _seasonal_series(130, m=12, seed=4)
    kwargs = {"seasonal_period": 12} if cls in (ConformalAutoETS, ConformalHoltWinters, ConformalMultHoltWinters, ConformalSTLF, ConformalTBATS) else {}
    m_asc = cls(**kwargs).fit(y[:90])
    m_desc = cls(**kwargs).fit(y[:90])

    r_asc = m_asc.run(y[90:110], alpha=[0.05, 0.1, 0.2, 0.5], batch_size=4)
    r_desc = m_desc.run(y[90:110], alpha=[0.5, 0.1, 0.2, 0.05], batch_size=4)

    # Nested: lower increases with alpha, upper decreases with alpha, lower <= point <= upper
    lo = r_asc.intervals[:, 0, :]
    hi = r_asc.intervals[:, 1, :]
    assert np.all(lo[:, :-1] <= lo[:, 1:] + 1e-12)
    assert np.all(hi[:, :-1] >= hi[:, 1:] - 1e-12)
    assert np.all(lo <= r_asc.predictions[:, None] + 1e-12)
    assert np.all(hi >= r_asc.predictions[:, None] - 1e-12)

    # Exact parity regardless of alpha ordering
    np.testing.assert_allclose(r_desc.intervals[:, :, 3], r_asc.intervals[:, :, 0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(r_desc.intervals[:, :, 1], r_asc.intervals[:, :, 1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(r_desc.intervals[:, :, 2], r_asc.intervals[:, :, 2], rtol=0, atol=1e-12)
    np.testing.assert_allclose(r_desc.intervals[:, :, 0], r_asc.intervals[:, :, 3], rtol=0, atol=1e-12)


@pytest.mark.parametrize("cls", ALL_CLASSES)
def test_forecast_multistep_non_mutating(cls):
    """forecast(h, level=...) returns valid non-crossing intervals without mutating state."""
    y = _intermittent_series(110, seed=5) if cls is ConformalTSB else _seasonal_series(130, m=12, seed=6)
    kwargs = {"seasonal_period": 12} if cls in (ConformalAutoETS, ConformalHoltWinters, ConformalMultHoltWinters, ConformalSTLF, ConformalTBATS) else {}
    m1 = cls(**kwargs).fit(y[:100])
    m2 = cls(**kwargs).fit(y[:100])

    fc = m1.forecast(h=12, level=(80, 95))
    assert isinstance(fc, ForecastResult)
    assert fc.predictions.shape == (12,)
    assert fc.intervals.shape == (12, 2, 2)
    assert np.all(np.isfinite(fc.predictions))
    assert np.all(np.isfinite(fc.intervals))
    # 95% interval (col 1) must contain 80% interval (col 0)
    assert np.all(fc.lower[:, 1] <= fc.lower[:, 0] + 1e-12)
    assert np.all(fc.upper[:, 1] >= fc.upper[:, 0] - 1e-12)

    # Zero state mutation: subsequent run() matches untouched model bit-for-bit
    r1 = m1.run(y[100:110], alpha=0.1, batch_size=2)
    r2 = m2.run(y[100:110], alpha=0.1, batch_size=2)
    np.testing.assert_array_equal(r1.intervals, r2.intervals)
    np.testing.assert_array_equal(r1.predictions, r2.predictions)

    # h=1 matches predict_interval and predict
    fc1 = m2.forecast(h=1, alpha=0.1)
    np.testing.assert_allclose(fc1.intervals[0], m2.predict_interval(alpha=0.1), rtol=0, atol=1e-12)
    assert fc1.predictions[0] == pytest.approx(m2.predict(), abs=1e-12)


def test_conformal_mstl_double_seasonality():
    """ConformalMSTL handles explicit double seasonal periods (24, 168) strictly causally."""
    rng = np.random.default_rng(12)
    n = 460
    t = np.arange(n, dtype=np.float64)
    y = 100.0 + 18.0 * np.sin(2.0 * np.pi * t / 24.0) + 10.0 * np.cos(2.0 * np.pi * t / 168.0) + rng.normal(0.0, 2.0, n)
    y_tr, y_te = y[:380], y[380:]
    y_pert = y_te.copy()
    y_pert[30:] += 5000.0

    r1 = ConformalMSTL(seasonal_periods=(24, 168)).fit(y_tr).run(y_te, alpha=[0.05, 0.1, 0.5], batch_size=8)
    r2 = ConformalMSTL(seasonal_periods=(24, 168)).fit(y_tr).run(y_pert, alpha=[0.05, 0.1, 0.5], batch_size=8)
    np.testing.assert_array_equal(r1.intervals[:30], r2.intervals[:30])
    np.testing.assert_array_equal(r1.predictions[:30], r2.predictions[:30])
    assert float(np.mean(np.abs(y_te - r1.predictions))) < 4.0
    assert 0.75 <= r1.coverage[1] <= 1.0


def test_edge_cases_constant_short_negative_and_spikes():
    """Constant, ultra-short, negative, and spike series produce finite valid intervals."""
    # Constant series
    y_const = np.full(50, 42.0)
    r_c = ConformalAutoETS().fit(y_const[:35]).run(y_const[35:], alpha=0.1, batch_size=3)
    np.testing.assert_allclose(r_c.predictions, 42.0, atol=1e-10)
    np.testing.assert_allclose(r_c.intervals[:, 0], 42.0, atol=1e-10)
    np.testing.assert_allclose(r_c.intervals[:, 1], 42.0, atol=1e-10)

    # Ultra-short series (n = 3)
    r_s = ConformalAutoETS().fit([10.0, 11.0, 12.0]).run([13.0, 14.0], alpha=0.1)
    assert np.all(np.isfinite(r_s.intervals))
    assert np.all(r_s.intervals[:, 0] <= r_s.intervals[:, 1])

    # Negative values & positivity relaxation
    y_neg = np.linspace(-20.0, 20.0, 80) + np.sin(np.arange(80))
    r_n = ConformalAutoETS().fit(y_neg[:60]).run(y_neg[60:], alpha=0.1)
    assert np.all(np.isfinite(r_n.intervals))
    assert np.all(r_n.intervals[:, 0] <= r_n.intervals[:, 1])

    # Massive isolated spike
    y_sp = _seasonal_series(120, m=12, seed=9)
    y_sp[60] = 5000.0
    r_sp = ConformalAutoETS(seasonal_period=12).fit(y_sp[:80]).run(y_sp[80:], alpha=0.1, batch_size=4)
    assert np.all(np.isfinite(r_sp.intervals))
    assert np.all(r_sp.intervals[:, 0] <= r_sp.intervals[:, 1])


def test_empirical_coverage_and_accuracy_on_seasonal_stream():
    """ConformalAutoETS achieves calibrated ~90% coverage and beats NaiveDiffInterval MAE."""
    y = _seasonal_series(320, m=12, seed=42)
    m_ets = ConformalAutoETS(seasonal_period=12).fit(y[:120])
    r_ets = m_ets.run(y[120:], alpha=0.1, batch_size=6)

    m_naive = pc.NaiveDiffInterval().fit(y[:120])
    r_naive = m_naive.run(y[120:], alpha=0.1, batch_size=6)

    mae_ets = float(np.mean(np.abs(y[120:] - r_ets.predictions)))
    mae_naive = float(np.mean(np.abs(y[120:] - r_naive.predictions)))
    assert 0.80 <= r_ets.coverage <= 0.99
    assert mae_ets < 0.7 * mae_naive
    assert m_ets.n_experts_ >= 10


def test_pickle_deepcopy_and_set_params():
    """Fitted ConformalAutoETS survives pickle/deepcopy identically and validates params."""
    y = _seasonal_series(120, m=12, seed=11)
    m = ConformalAutoETS(seasonal_period=12).fit(y[:80])
    m.update(y[80:90])

    m_pkl = pickle.loads(pickle.dumps(m))
    m_dc = copy.deepcopy(m)
    r1 = m.run(y[90:105], alpha=[0.1, 0.2], batch_size=3)
    r2 = m_pkl.run(y[90:105], alpha=[0.1, 0.2], batch_size=3)
    r3 = m_dc.run(y[90:105], alpha=[0.1, 0.2], batch_size=3)
    np.testing.assert_array_equal(r1.intervals, r2.intervals)
    np.testing.assert_array_equal(r1.intervals, r3.intervals)

    m.set_params(seasonal_period=4)
    assert m.seasonal_period == 4
    with pytest.raises(RuntimeError):
        m.predict()
    with pytest.raises(ValueError):
        m.set_params(not_a_param=1)
    with pytest.raises(ValueError):
        m.fit(y[:40]).forecast(h=0)
    with pytest.raises(ValueError):
        m.fit(y[:40]).forecast(h=4, alpha=0.1, level=90)
