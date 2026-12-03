"""pyconformal.evaluation: the protocol, reference and metrics of the
large-scale study of conformal forecasting (Manokhin et al. 2026)."""

import math

import numpy as np
import pytest

from pyconformal import evaluation as E


def test_frequency_parameters():
    assert E.frequency_params("H") == (48, 24)
    assert E.frequency_params("QE-DEC") == (8, 4)
    assert E.frequency_params("30min") == (48, 48)
    assert E.frequency_params("W-SUN") == (8, 52)
    assert E.frequency_params("2H") == (48, 12)
    assert E.n_lags(1) == 24 and E.n_lags(4) == 7 and E.n_lags(288) == 48


def test_design_matches_the_protocol():
    y = np.arange(1000.0) + np.sin(np.arange(1000))
    d = E.rolling_origin_design(y, "H")
    L, T = d["lags"], d["y_test"].shape[0]
    assert L == 24 and T == 100
    assert d["X_train"].shape == (1000 - T - L, L)
    # column k is the value k + 1 steps before the target
    np.testing.assert_array_equal(d["X_test"][:, 0], y[-T - 1 : -1])
    np.testing.assert_array_equal(d["X_test"][:, 3], y[-T - 4 : -4])
    np.testing.assert_array_equal(d["y_test"], y[-T:])
    assert E.rolling_origin_design(np.ones(50), "H") is None
    assert E.rolling_origin_design(np.arange(25.0), "H") is None      # fewer than 20 training rows
    short = E.rolling_origin_design(np.arange(30.0), "H")              # shortened test part, as in the study
    assert short["y_test"].shape[0] == 4 and short["X_train"].shape[0] == 20


class _Mean:
    def fit(self, X, y):
        self.m = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.m)


def test_split_conformal_reference_uses_the_plain_quantile():
    r = np.random.default_rng(0)
    X = r.normal(size=(200, 2))
    y = r.normal(size=200)
    ref = E.SplitConformalReference(_Mean()).fit(X, y)
    m = float(np.mean(y[:100]))
    res = np.abs(y[100:] - m)
    b = ref.predict_interval(X[:3], alpha=0.1)
    np.testing.assert_allclose(b[:, 1] - m, np.quantile(res, 0.9))
    assert ref.predict_interval(X[:3]).shape == (3, 2, 11)


def test_interval_metrics_failure_rules():
    y = np.array([0.0, 0.0, 0.0, 0.0, 5.0])
    lo = np.array([-1.0, 1.0, -np.inf, np.nan, -1.0])
    hi = np.array([1.0, -1.0, np.inf, 1.0, 1.0])
    m = E.interval_metrics(y, lo, hi, 0.1, scale=2.0)
    assert m["coverage"] == pytest.approx(2 / 5)       # step 2 is inverted, step 4 is missing
    assert m["share_inverted"] == pytest.approx(1 / 5)
    assert m["share_infinite"] == pytest.approx(1 / 5)
    assert m["share_nan"] == pytest.approx(1 / 5)
    assert math.isinf(m["winkler"])
    w = E.interval_metrics(y[[0, 4]], lo[[0, 4]], hi[[0, 4]], 0.1, scale=2.0)
    assert w["winkler"] == pytest.approx((2 + (2 + 20 * 4)) / 2)
    assert w["msis"] == pytest.approx(w["winkler"] / 2)


def test_wis_by_hand():
    y = np.array([1.0])
    p = np.array([0.0])
    alphas = (0.2, 0.5)
    lo = np.array([[-1.0], [-0.5]])
    hi = np.array([[0.5], [0.25]])
    d = E.distribution_metrics(y, p, lo, hi, alphas)
    is1 = 1.5 + (2 / 0.2) * 0.5
    is2 = 0.75 + (2 / 0.5) * 0.75
    want = (0.5 * 1.0 + 0.1 * is1 + 0.25 * is2) / 2.5
    assert d["wis"] == pytest.approx(want)


def test_declined_level_rules():
    y = np.zeros(4)
    p = np.zeros(4)
    lo = np.array([[-1.0] * 4, [np.nan, -0.5, -0.5, -0.5]])
    hi = np.array([[1.0] * 4, [np.nan, 0.5, 0.5, 0.5]])
    h = E.distribution_metrics(y, p, lo, hi, (0.1, 0.5), declined="infinite")
    g = E.distribution_metrics(y, p, lo, hi, (0.1, 0.5), declined="given")
    assert math.isinf(h["wis"]) and math.isfinite(g["wis"]) and g["n_declined"] == 1


def test_point_metrics():
    y = np.array([1.0, 2.0, 4.0])
    p = np.array([1.0, 1.0, 5.0])
    m = E.point_metrics(y, p, snaive_mae=0.5, snaive_mse=0.25)
    assert m["mae"] == pytest.approx(2 / 3)
    assert m["mase"] == pytest.approx(4 / 3)
    assert m["rmsse"] == pytest.approx(np.sqrt((2 / 3) / 0.25))
    assert math.isinf(E.point_metrics(y, np.array([1.0, np.nan, 5.0]))["mae"])


def test_scales():
    y = np.array([0.0, 1.0, 3.0, 6.0, 10.0])
    s = E.scales(y, season=2)
    assert s["naive_mae"] == pytest.approx(2.5)
    assert s["snaive_mae"] == pytest.approx(np.mean([3.0, 5.0, 7.0]))
    assert E.scales(y, season=1)["snaive_mae"] == s["naive_mae"]


def test_rcwis_rules_and_geometric_mean():
    ref = np.array([1.0, 1.0, 1.0, 0.0, 2.0, np.inf])
    m = np.array([0.5, 2.0, np.inf, 0.0, 1e-6, 1.0])
    out = E.rcwis(m, ref, n_boot=0)
    np.testing.assert_allclose(out["ratios"], [0.5, 2.0, 100.0, 1.0, 0.01, 0.01])
    assert out["rcwis"] == pytest.approx(np.exp(np.mean(np.log(out["ratios"]))))
    assert out["pfva"] == pytest.approx(1 - out["rcwis"])


def test_rcwis_weights_groups():
    ref = np.ones(13)
    m = np.r_[np.full(12, 0.5), 2.0]
    g = np.r_[np.zeros(12, int), 1]
    out = E.rcwis(m, ref, groups=g, n_boot=200)
    # group weights min(12, 10) and min(1, 10): (10 log 0.5 + log 2) / 11
    assert out["rcwis"] == pytest.approx(np.exp((10 * np.log(0.5) + np.log(2.0)) / 11))
    assert out["lo95"] <= out["rcwis"] <= out["hi95"]
    again = E.rcwis(m, ref, groups=g, n_boot=200)
    assert (again["lo95"], again["hi95"]) == (out["lo95"], out["hi95"])
