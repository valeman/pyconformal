"""Tests for pyconformal.auto (ConformalAutoARIMA, AutoTheta, AutoMFLES, AutoTBATS)."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import pyconformal as pc
from pyconformal.auto import (
    ConformalAutoARIMA,
    ConformalAutoForecast,
    ConformalAutoMFLES,
    ConformalAutoTBATS,
    ConformalAutoTheta,
    ForecastResult,
)

AUTO_CLASSES = [
    ConformalAutoARIMA,
    ConformalAutoTheta,
    ConformalAutoMFLES,
    ConformalAutoTBATS,
    ConformalAutoForecast,
]


def _seasonal_series(n: int = 180, m: int = 12, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    trend = 80.0 + 0.25 * t
    seas = 12.0 * np.sin(2.0 * np.pi * t / m) + 4.0 * np.cos(4.0 * np.pi * t / m)
    noise = rng.normal(0.0, 2.0, size=n)
    return trend + seas + noise


def _double_seasonal_series(n: int = 420, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    return (
        100.0
        + 0.04 * t
        + 14.0 * np.sin(2.0 * np.pi * t / 24.0)
        + 9.0 * np.sin(2.0 * np.pi * t / 168.0)
        + rng.normal(0.0, 2.5, size=n)
    )


def _intermittent_out_of_stock_series(n: int = 240, seed: int = 2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = np.zeros(n, dtype=np.float64)
    y[:40] = rng.poisson(2.0, size=40)
    # 150-day out-of-stock zero stretch, then restock
    y[190:] = rng.poisson(3.0, size=n - 190)
    return y


def test_top_level_exports():
    for cls in AUTO_CLASSES:
        assert getattr(pc, cls.__name__) is cls
        assert cls.__name__ in pc.__all__


@pytest.mark.parametrize("cls", AUTO_CLASSES)
def test_forecast_api_shapes_and_non_crossing(cls):
    y = _seasonal_series(160, m=12, seed=10)
    model = cls(season_length=12).fit(y)

    # Single alpha
    fc1 = model.forecast(h=12, alpha=0.1)
    assert isinstance(fc1, ForecastResult)
    assert fc1.predictions.shape == (12,)
    assert fc1.intervals.shape == (12, 2)
    assert fc1.mean.shape == (12,)
    assert np.all(np.isfinite(fc1.predictions))
    assert np.all(np.isfinite(fc1.intervals))
    assert np.all(fc1.lower <= fc1.predictions + 1e-9)
    assert np.all(fc1.predictions <= fc1.upper + 1e-9)

    # Multiple levels (Hyndman / statsforecast convention)
    fc_lv = model.forecast(h=12, level=[50, 80, 95])
    assert fc_lv.intervals.shape == (12, 2, 3)
    # Nested intervals: 50% inside 80% inside 95%
    assert np.all(fc_lv.intervals[:, 0, 2] <= fc_lv.intervals[:, 0, 1] + 1e-9)
    assert np.all(fc_lv.intervals[:, 0, 1] <= fc_lv.intervals[:, 0, 0] + 1e-9)
    assert np.all(fc_lv.intervals[:, 1, 0] <= fc_lv.intervals[:, 1, 1] + 1e-9)
    assert np.all(fc_lv.intervals[:, 1, 1] <= fc_lv.intervals[:, 1, 2] + 1e-9)

    # Unsorted quantile grid invariance & monotonicity
    qs = (0.95, 0.05, 0.5, 0.25, 0.75)
    pt, Q = model.forecast_quantiles(h=12, quantiles=qs)
    assert pt.shape == (12,)
    assert Q.shape == (12, 5)
    assert np.all(Q[:, 1] <= Q[:, 3] + 1e-9)
    assert np.all(Q[:, 3] <= Q[:, 2] + 1e-9)
    assert np.all(Q[:, 2] <= Q[:, 4] + 1e-9)
    assert np.all(Q[:, 4] <= Q[:, 0] + 1e-9)

    # forecast() must not mutate state
    fc_again = model.forecast(h=12, alpha=0.1)
    np.testing.assert_array_equal(fc1.predictions, fc_again.predictions)
    np.testing.assert_array_equal(fc1.intervals, fc_again.intervals)


@pytest.mark.parametrize("cls", AUTO_CLASSES)
def test_strict_causality_streaming(cls):
    """Perturbing future y[k:] must cause 0.0 change in predictions before k."""
    y = _seasonal_series(120, m=12, seed=4)
    y_train = y[:112]
    y_test = y[112:].copy()
    y_pert = y_test.copy()
    k = 4
    y_pert[k:] += 1e4

    r1 = cls(season_length=12).fit(y_train).run(y_test, alpha=[0.1, 0.2], batch_size=2)
    r2 = cls(season_length=12).fit(y_train).run(y_pert, alpha=[0.1, 0.2], batch_size=2)

    assert np.all(np.isfinite(r1.predictions))
    assert np.all(np.isfinite(r1.intervals))
    np.testing.assert_array_equal(r1.predictions[:k], r2.predictions[:k])
    np.testing.assert_array_equal(r1.intervals[:k], r2.intervals[:k])


@pytest.mark.parametrize("cls", AUTO_CLASSES)
def test_intermittent_out_of_stock_no_explosion(cls):
    """Long zero-stretches followed by restocking must never explode upper quantiles."""
    y = _intermittent_out_of_stock_series(240, seed=5)
    pt, Q = cls(season_length=7, nonnegative=True).fit(y).forecast_quantiles(
        h=14, quantiles=(0.005, 0.025, 0.5, 0.975, 0.995)
    )
    assert np.all(np.isfinite(pt))
    assert np.all(np.isfinite(Q))
    assert np.all(pt >= 0.0)
    assert np.all(Q >= 0.0)
    # Must stay bounded (well below 100x historical max!)
    assert float(Q.max()) < 50.0 * max(1.0, float(y.max()))


@pytest.mark.parametrize("cls", [ConformalAutoMFLES, ConformalAutoTBATS])
def test_multi_seasonal_support(cls):
    y = _double_seasonal_series(420, seed=3)
    fc = cls(season_length=[24, 168]).fit(y[:396]).forecast(h=24, alpha=0.1)
    assert fc.predictions.shape == (24,)
    assert fc.intervals.shape == (24, 2)
    assert np.all(np.isfinite(fc.predictions))
    assert np.all(np.isfinite(fc.intervals))
    mae = float(np.mean(np.abs(y[396:] - fc.predictions)))
    assert mae < 8.0, f"{cls.__name__} multi-seasonal MAE unexpectedly high: {mae:.2f}"


@pytest.mark.parametrize("cls", AUTO_CLASSES)
def test_short_series_negative_values_and_pickle(cls):
    # Short series & negative values
    rng = np.random.default_rng(9)
    y_short = rng.normal(-20.0, 5.0, size=18)
    m = cls(season_length=1).fit(y_short)
    fc = m.forecast(h=4, alpha=0.1)
    assert fc.predictions.shape == (4,)
    assert np.all(np.isfinite(fc.predictions))
    assert np.all(np.isfinite(fc.intervals))

    # Pickle roundtrip + seasonal_period alias + predict / predict_interval / update
    m2 = pickle.loads(pickle.dumps(cls(seasonal_period=7).fit(_seasonal_series(90, m=7, seed=8))))
    p1 = m2.predict()
    iv1 = m2.predict_interval(0.1)
    assert np.isfinite(p1)
    assert iv1.shape == (2,)
    assert iv1[0] <= p1 <= iv1[1]
    m2.update(np.array([100.0, 102.0]))
    assert np.isfinite(m2.predict())


@pytest.mark.parametrize("cls", AUTO_CLASSES)
def test_validation_errors(cls):
    with pytest.raises(RuntimeError):
        cls().forecast(h=4)
    m = cls().fit(np.arange(30, dtype=float))
    with pytest.raises(ValueError):
        m.forecast(h=0)
    with pytest.raises(ValueError):
        m.forecast(h=4, level=[105])
    with pytest.raises(ValueError):
        m.forecast_quantiles(h=4, quantiles=[0.0, 0.5])


def test_exogenous_regressors_lift_accuracy():
    """Exogenous event/promo indicator X must be learned causally and improve forecast accuracy."""
    rng = np.random.default_rng(123)
    T, H = 200, 14
    t = np.arange(T + H, dtype=np.float64)
    promo = ((t % 15) == 0).astype(np.float64)
    X = promo[:, None]
    y = (100.0 + 10.0 * np.sin(2.0 * np.pi * t / 7.0)) * np.exp(0.35 * promo) + rng.normal(0.0, 2.0, T + H)

    fc_no_x = ConformalAutoForecast(season_length=7, nonnegative=True).fit(y[:T]).forecast(h=H, alpha=0.1)
    fc_with_x = ConformalAutoForecast(season_length=7, nonnegative=True).fit(y[:T], X=X[:T]).forecast(h=H, alpha=0.1, X_future=X[T:])
    assert np.all(np.isfinite(fc_with_x.predictions))
    assert np.all(np.isfinite(fc_with_x.intervals))
    mae_no_x = float(np.mean(np.abs(y[T:] - fc_no_x.predictions)))
    mae_with_x = float(np.mean(np.abs(y[T:] - fc_with_x.predictions)))
    assert mae_with_x < mae_no_x, f"Expected exogenous X to lower MAE: {mae_with_x:.2f} vs {mae_no_x:.2f}"
