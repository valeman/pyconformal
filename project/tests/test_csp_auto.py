"""CSPAuto: Conformal Seasonal Pools with the target and period chosen on
the history."""

import numpy as np
import pytest

import pyconformal as pc
from pyconformal.csp import acf_peak, auto_candidates


def test_candidates():
    assert auto_candidates(1) == [1]
    assert auto_candidates(24) == [1, 24]
    assert auto_candidates(288) == [1, 12, 288]
    assert auto_candidates(1440) == [1, 60, 1440]
    assert auto_candidates(96) == [1, 4, 96]


def test_acf_peak_finds_a_short_cycle():
    t = np.arange(3000)
    y = np.sin(2 * np.pi * t / 6) + 0.1 * np.random.default_rng(0).normal(size=t.size)
    assert acf_peak(y) == 6
    assert acf_peak(np.random.default_rng(1).normal(size=3000)) is None


def test_season_found_and_used():
    t = np.arange(1500)
    y = 3 * np.sin(2 * np.pi * t / 24) + np.random.default_rng(2).normal(size=t.size)
    m = pc.CSPAuto(random_state=0, max_origins=150).fit(y, seasonal_period=24)
    assert (m.target_, m.seasonal_period_) == ("level", 24)
    assert set(m.choice_["scores"]) == {"level_1", "level_24", "change_1", "change_24"}


def test_random_walk_is_anchored_on_the_last_value():
    # plain CSP with no season and CSP on changes both anchor on the last value; a daily period does not
    y = np.cumsum(np.random.default_rng(3).normal(size=1500)) + 100
    m = pc.CSPAuto(random_state=0, max_origins=150).fit(y, seasonal_period=24)
    assert m.seasonal_period_ == 1
    s = m.choice_["scores"]
    assert min(s["level_1"], s["change_1"]) < 0.5 * s["level_24"]
    r = m.predict(1, alpha=0.1, quantile_levels=[0.05, 0.5, 0.95], n_samples=2000)
    # anchored on the last value
    assert abs(r.quantiles[0.5][0] - y[-1]) < 0.3
    assert r.lower[0] < y[-1] < r.upper[0]


def test_acf_option_adds_the_peak():
    t = np.arange(3000)
    y = np.sin(2 * np.pi * t / 6) + 0.2 * np.random.default_rng(4).normal(size=t.size)
    m = pc.CSPAuto(acf_peak=True, random_state=0, max_origins=100).fit(y, seasonal_period=24)
    assert m.choice_["acf_peak"] % 6 == 0          # the cycle or a multiple of it
    assert f"level_{m.choice_['acf_peak']}" in m.choice_["scores"]
    assert m.seasonal_period_ % 6 == 0                 # a period that fits the cycle wins


def test_short_history_falls_back_to_plain_csp():
    y = np.random.default_rng(5).normal(size=60)
    m = pc.CSPAuto(random_state=0).fit(y, seasonal_period=12)
    assert (m.target_, m.seasonal_period_) == ("level", 12) and m.choice_["scores"] == {}


def test_update_extends_the_history_and_keeps_the_choice():
    y = np.cumsum(np.random.default_rng(6).normal(size=800))
    m = pc.CSPAuto(random_state=0, max_origins=80).fit(y[:700], seasonal_period=7)
    choice = (m.target_, m.seasonal_period_)
    m.update(y[700:])
    assert (m.target_, m.seasonal_period_) == choice
    assert m.history.size == 800
    r = m.predict(1, alpha=0.2, n_samples=500)
    assert r.lower[0] < r.upper[0]


def test_reproducible_with_a_seed():
    y = np.random.default_rng(7).normal(size=600).cumsum()
    a = pc.CSPAuto(random_state=3, max_origins=60).fit(y, 7)
    b = pc.CSPAuto(random_state=3, max_origins=60).fit(y, 7)
    assert a.choice_ == b.choice_


def test_bad_targets():
    with pytest.raises(ValueError):
        pc.CSPAuto(targets=("levels",))
