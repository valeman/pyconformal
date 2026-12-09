"""Tests for pyconformal.intermittent (all 6 intermittent replacers + ConformalAutoIntermittent)."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import pyconformal as pc
from pyconformal.intermittent import (
    ConformalADIDA,
    ConformalAutoIntermittent,
    ConformalCrostonClassic,
    ConformalCrostonOptimized,
    ConformalCrostonSBA,
    ConformalIMAPA,
    ForecastResult,
)

INTERMITTENT_CLASSES = [
    ConformalCrostonClassic,
    ConformalCrostonOptimized,
    ConformalCrostonSBA,
    ConformalADIDA,
    ConformalIMAPA,
    ConformalAutoIntermittent,
]


def _intermittent_sku(n: int = 240, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    # Weekend-heavy intermittent demand with a 60-day out-of-stock stretch
    p = np.where((t % 7) >= 5, 0.45, 0.18)
    y = np.where(rng.random(n) < p, rng.poisson(2.5, size=n) + 1.0, 0.0)
    y[80:140] = 0.0
    return y.astype(np.float64)


def test_top_level_exports():
    for cls in INTERMITTENT_CLASSES:
        assert getattr(pc, cls.__name__) is cls
        assert cls.__name__ in pc.__all__


@pytest.mark.parametrize("cls", INTERMITTENT_CLASSES)
def test_hurdle_quantiles_nonnegative_and_non_crossing(cls):
    y = _intermittent_sku(220, seed=1)
    m = cls(season_length=7).fit(y)

    fc = m.forecast(h=28, level=[50, 80, 95])
    assert isinstance(fc, ForecastResult)
    assert fc.predictions.shape == (28,)
    assert fc.intervals.shape == (28, 2, 3)
    assert np.all(np.isfinite(fc.predictions))
    assert np.all(np.isfinite(fc.intervals))
    assert np.all(fc.predictions >= 0.0)
    assert np.all(fc.intervals >= 0.0)
    # Non-crossing across nested confidence levels
    assert np.all(fc.intervals[:, 0, 2] <= fc.intervals[:, 0, 1] + 1e-9)
    assert np.all(fc.intervals[:, 0, 1] <= fc.intervals[:, 0, 0] + 1e-9)
    assert np.all(fc.intervals[:, 1, 0] <= fc.intervals[:, 1, 1] + 1e-9)
    assert np.all(fc.intervals[:, 1, 1] <= fc.intervals[:, 1, 2] + 1e-9)

    # Full 9-quantile grid (M5 convention)
    m5_qs = (0.005, 0.025, 0.165, 0.25, 0.5, 0.75, 0.835, 0.975, 0.995)
    pt, Q = m.forecast_quantiles(h=28, quantiles=m5_qs)
    assert Q.shape == (28, 9)
    assert np.all(np.diff(Q, axis=1) >= -1e-9)
    assert float(Q.max()) < 25.0 * float(y.max())


@pytest.mark.parametrize("cls", INTERMITTENT_CLASSES)
def test_strict_causality_and_all_zero_edge_case(cls):
    y = _intermittent_sku(180, seed=2)
    y_train = y[:172]
    y_test = y[172:].copy()
    y_pert = y_test.copy()
    y_pert[4:] += 500.0

    r1 = cls(season_length=7).fit(y_train).run(y_test, alpha=0.1, batch_size=2)
    r2 = cls(season_length=7).fit(y_train).run(y_pert, alpha=0.1, batch_size=2)
    np.testing.assert_array_equal(r1.predictions[:4], r2.predictions[:4])
    np.testing.assert_array_equal(r1.intervals[:4], r2.intervals[:4])

    # All-zero series must return clean zeros without NaNs
    fc0 = cls(season_length=7).fit(np.zeros(40)).forecast(h=7, alpha=0.1)
    np.testing.assert_array_equal(fc0.predictions, np.zeros(7))
    np.testing.assert_array_equal(fc0.intervals, np.zeros((7, 2)))

    # Pickle + predict/update
    m2 = pickle.loads(pickle.dumps(cls(seasonal_period=7).fit(y_train)))
    assert np.isfinite(m2.predict())
    m2.update(np.array([0.0, 2.0]))
    assert np.isfinite(m2.predict())
