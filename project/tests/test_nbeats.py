"""Tests for ConformalNBEATS & ConformalNHITS in pyconformal."""
from __future__ import annotations

import numpy as np

import pyconformal as pc
from pyconformal import (
    ConformalNBEATS,
    ConformalNBEATSConfig,
    ConformalNHITS,
    ConformalNHITSConfig,
    ForecastResult,
)


def _synthetic_series(n: int = 220, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    return 25.0 + 0.05 * t + 4.0 * np.sin(2.0 * np.pi * t / 24.0) + rng.normal(0.0, 0.7, n)


def test_exports_and_causality() -> None:
    for name in ("ConformalNBEATS", "ConformalNBEATSConfig", "ConformalNHITS", "ConformalNHITSConfig"):
        assert name in pc.__all__
        assert hasattr(pc, name)

    y = _synthetic_series()
    y_corrupt = y.copy()
    y_corrupt[160:] += 1e6

    for cls in (ConformalNBEATS, ConformalNHITS):
        o1 = cls().fit(y[:160]).predict_quantiles(horizon=12)
        o2 = cls().fit(y_corrupt[:160]).predict_quantiles(horizon=12)
        assert np.max(np.abs(o1["quantiles"] - o2["quantiles"])) == 0.0
        assert np.all(np.isfinite(o1["point"]))
        assert np.all(np.isfinite(o1["quantiles"]))
        assert np.all(np.diff(o1["quantiles"], axis=1) >= -1e-12)


def test_forecast_result_and_streaming() -> None:
    y = _synthetic_series()
    for cls in (ConformalNBEATS, ConformalNHITS):
        res = cls().fit(y[:180]).forecast(h=12, level=[80, 95])
        assert isinstance(res, ForecastResult)
        assert res.predictions.shape == (12,)
        assert res.intervals.shape == (12, 2, 2)
        assert np.all(res.intervals[:, 0, :] <= res.intervals[:, 1, :] + 1e-12)

        m = cls().fit(y[:180])
        for v in y[180:190]:
            pt = m.predict()
            lo, hi = m.predict_interval(alpha=0.05)
            assert np.isfinite(pt) and np.isfinite(lo) and np.isfinite(hi)
            assert lo <= hi + 1e-12
            m.update(float(v))


def test_edge_cases() -> None:
    for cls, cfg_cls in ((ConformalNBEATS, ConformalNBEATSConfig), (ConformalNHITS, ConformalNHITSConfig)):
        assert isinstance(cfg_cls(), cfg_cls)
        for y in (np.zeros(40), np.full(50, 7.5), np.arange(15, dtype=float)):
            res = cls().fit(y).forecast(h=4, alpha=0.05)
            assert np.all(np.isfinite(res.predictions))
            assert np.all(np.isfinite(res.intervals))
            assert np.all(res.intervals[:, 0] <= res.intervals[:, 1] + 1e-12)
