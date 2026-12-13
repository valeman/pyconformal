"""Full 3-tier CSP v1.1.0 (CSP, CSP+, CSP-Ultra) integration tests inside pyconformal."""

from __future__ import annotations

import numpy as np
import pytest

import pyconformal as pc
from pyconformal import CSP, CSPForecaster, CSPPlus, CSPUltra, PredictionInterval

pytestmark = pytest.mark.filterwarnings("error")


def test_top_level_and_submodule_exports():
    assert pc.CSPForecaster is CSPForecaster
    assert pc.CSP is CSP
    assert pc.CSPPlus is CSPPlus
    assert pc.CSPUltra is CSPUltra
    assert pc.PredictionInterval is PredictionInterval


@pytest.mark.parametrize("mode,cls", [("fast", CSP), ("plus", CSPPlus), ("ultra", CSPUltra)])
def test_three_tier_h1_and_direct_multistep(mode, cls):
    rng = np.random.default_rng(101)
    t = np.arange(260, dtype=np.float64)
    y = 40.0 + 12.0 * np.sin(2.0 * np.pi * t / 24.0) + np.cumsum(rng.normal(0.0, 0.4, size=260))

    mdl = cls(seasonal_period=24, alpha=0.1, random_state=42).fit(y[:-20])
    assert mdl.mode == mode
    pi1 = mdl.predict(alpha=0.05)
    assert isinstance(pi1, PredictionInterval)
    assert np.all(np.isfinite(pi1.lower)) and np.all(pi1.lower <= pi1.point) and np.all(pi1.point <= pi1.upper)

    # Multi-step H > 1 direct calibration
    pi12 = mdl.forecast(h=12, alpha=0.05)
    assert pi12.lower.shape == (12,)
    assert np.all(np.isfinite(pi12.lower)) and np.all(pi12.lower <= pi12.point + 1e-12) and np.all(pi12.point <= pi12.upper + 1e-12)

    qs = (0.025, 0.1, 0.5, 0.9, 0.975)
    grid = mdl.forecast_quantiles(h=12, quantiles=qs)
    mat = np.vstack([grid[q] for q in qs])
    assert np.all(np.diff(mat, axis=0) >= -1e-12)

    # Strictly causal online rollout
    res = mdl.run(y[-20:], alpha=0.1, batch_size=5)
    assert res.lower.shape == (20,)
    assert np.all(np.isfinite(res.lower)) and np.all(res.lower <= res.upper + 1e-12)


def test_ultra_positivity_guard_late_zero():
    rng = np.random.default_rng(7)
    n = 300
    t = np.arange(n, dtype=np.float64)
    y = np.exp(0.015 * t + rng.normal(0.0, 0.05, size=n)) * 10.0
    y[-25:] = 0.0

    mdl = CSPUltra(seasonal_period=12, alpha=0.05, random_state=42).fit(y)
    pi1 = mdl.predict()
    assert np.all(np.isfinite(pi1.lower)) and float(pi1.lower[0]) <= float(pi1.upper[0])
    assert mdl.choice_.get("mode") != "lh"


def test_multistep_widens_on_random_walk():
    rng = np.random.default_rng(123)
    y = np.cumsum(rng.normal(0.0, 1.0, size=300))
    mdl = CSPPlus(seasonal_period=1, alpha=0.05, random_state=42).fit(y)
    pi = mdl.forecast(h=24, alpha=0.05)
    widths = pi.upper - pi.lower
    assert float(np.mean(widths[-5:])) > 1.8 * float(np.mean(widths[:3]))
