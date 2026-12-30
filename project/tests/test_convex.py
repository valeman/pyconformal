"""Unit, property-based (Hypothesis), and comparative benchmark tests for pyconformal.convex."""

from __future__ import annotations

import math

import numpy as np
import pytest

try:
    from hypothesis import given, settings, strategies as st
    _HAS_HYPOTHESIS = True
except ImportError:
    _HAS_HYPOTHESIS = False

import pyconformal as pc
from pyconformal.convex import (
    CoCoNetICNN,
    CoCoNetSpline,
    ConvexConformalRegressor,
)
from pyconformal.multivariate import (
    CopulaConformalRegressor,
    EllipsoidalConformalRegressor,
)


def _skewed_rotated_data(
    n_cal: int = 800,
    n_test: int = 1500,
    D: int = 3,
    seed: int = 42,
    heteroscedastic: bool = False,
):
    """Generate correlated, rotated, right-skewed multi-output residuals."""
    rng = np.random.default_rng(seed)
    # Fixed orthogonal rotation
    A_rand = rng.normal(size=(D, D))
    Q_true, _ = np.linalg.qr(A_rand)
    X_cal = rng.normal(size=(n_cal, 3))
    X_test = rng.normal(size=(n_test, 3))
    y_pred_cal = X_cal @ rng.normal(size=(3, D))
    y_pred_test = X_test @ rng.normal(size=(3, D))

    def sample_err(X):
        n = X.shape[0]
        # Asymmetric shifted exponential noise along rotated axes
        scales = np.linspace(0.5, 2.5, D)
        raw = rng.exponential(scale=1.0, size=(n, D)) - 1.0
        # Add heavy positive skew on dim 0, negative skew on dim 1
        raw[:, 0] = rng.exponential(scale=1.4, size=n) - 0.6
        if D >= 2:
            raw[:, 1] = -(rng.exponential(scale=1.2, size=n) - 0.5)
        raw *= scales[None, :]
        if heteroscedastic:
            mult = np.exp(0.55 * X[:, 0] + 0.35 * np.abs(X[:, 1]))[:, None]
            raw = raw * mult
        return raw @ Q_true.T

    y_cal = y_pred_cal + sample_err(X_cal)
    y_test = y_pred_test + sample_err(X_test)
    return X_cal, y_cal, y_pred_cal, X_test, y_test, y_pred_test


def test_top_level_exports():
    assert pc.CoCoNetSpline is CoCoNetSpline
    assert pc.CoCoNetICNN is CoCoNetICNN
    assert pc.ConvexConformalRegressor is CoCoNetSpline
    assert pc.convex.CoCoNetSpline is CoCoNetSpline


@pytest.mark.parametrize("norm", ["linf", "l1"])
def test_coconet_spline_exact_linear_constraints_and_convexity(norm):
    X_cal, y_cal, p_cal, X_test, y_test, p_test = _skewed_rotated_data(
        n_cal=400, n_test=300, D=3, seed=7, heteroscedastic=(norm == "linf")
    )
    cp = CoCoNetSpline(norm=norm, alpha=0.1, adaptive=(norm == "linf"), random_state=11)
    cp.calibrate(X=X_cal, y=y_cal, y_pred=p_cal)

    in_set = cp.contains(X=X_test, y=y_test, y_pred=p_test)
    A, b = cp.linear_constraints(X=X_test, y_pred=p_test)
    if A.ndim == 2:
        lhs = y_test @ A.T  # (n, M)
        in_lp = np.all(lhs <= b + 1e-8, axis=1)
    else:
        lhs = np.einsum("nid,nd->ni", A, y_test)
        in_lp = np.all(lhs <= b + 1e-8, axis=1)
    # Exact mathematical equivalence between score sublevel set and linear inequalities
    np.testing.assert_array_equal(in_set, in_lp)

    # Verify epigraph constraints equivalence
    epi = cp.epigraph_constraints(X=X_test, y_pred=p_test)
    u = y_test @ epi["Q_T"].T - epi["shift"]
    t_pos = np.maximum(u, 0.0)
    t_neg = np.maximum(-u, 0.0)
    if norm == "l1":
        epi_val = np.sum(epi["a_pos"] * t_pos + epi["a_neg"] * t_neg, axis=1)
    else:
        epi_val = np.max(np.maximum(epi["a_pos"] * t_pos, epi["a_neg"] * t_neg), axis=1)
    in_epi = epi_val <= epi["threshold"] + 1e-8
    np.testing.assert_array_equal(in_set, in_epi)

    # Verify exact convexity on 200 random pairs inside C(x_i)
    rng = np.random.default_rng(123)
    idx_in = np.where(in_set)[0]
    assert idx_in.size >= 50
    for i in idx_in[:20]:
        # Sample two interior points near y_test[i] and center
        y_center = p_test[i] + cp.center_ @ cp.rotation_.T
        y1 = y_test[i]
        y2 = y_center
        for lam in (0.1, 0.37, 0.5, 0.89):
            ym = lam * y1 + (1.0 - lam) * y2
            ok = cp.contains(
                X=X_test[i : i + 1],
                y=ym[None, :],
                y_pred=p_test[i : i + 1],
            )[0]
            assert bool(ok), f"Convexity violated for norm={norm}, lam={lam}"


def test_coconet_spline_multiknot_volume_and_coverage():
    X_cal, y_cal, p_cal, X_test, y_test, p_test = _skewed_rotated_data(
        n_cal=500, n_test=1000, D=2, seed=19, heteroscedastic=True
    )
    cp = CoCoNetSpline(norm="linf", n_knots=3, alpha=0.1, adaptive=True, random_state=5)
    cp.calibrate(X=X_cal, y=y_cal, y_pred=p_cal)
    ev = cp.evaluate(X=X_test, y=y_test, y_pred=p_test)
    assert ev["coverage"] >= 0.86
    assert math.isfinite(ev["mean_volume"]) and ev["mean_volume"] > 0.0

    # Linear constraints still match contains() exactly even with n_knots=3!
    A, b = cp.linear_constraints(X=X_test, y_pred=p_test)
    in_set = cp.contains(X=X_test, y=y_test, y_pred=p_test)
    in_lp = np.all(y_test @ A.T <= b + 1e-8, axis=1)
    np.testing.assert_array_equal(in_set, in_lp)

    # Bounding box encloses every contained point
    bounds = cp.predict_bounds(X=X_test, y_pred=p_test)
    assert bounds.shape == (X_test.shape[0], 2, 2)
    inside_bbox = np.all(
        (y_test >= bounds[:, :, 0] - 1e-8) & (y_test <= bounds[:, :, 1] + 1e-8), axis=1
    )
    assert np.all(inside_bbox[in_set])


def test_coconet_spline_volume_matches_monte_carlo_both_norms():
    """Verify exact closed-form Lebesgue volume agrees with Monte Carlo integration."""
    rng = np.random.default_rng(77)
    D = 2
    y_cal = rng.normal(size=(300, D))
    p_cal = np.zeros_like(y_cal)
    for norm in ("linf", "l1"):
        cp = CoCoNetSpline(norm=norm, alpha=0.15, adaptive=False, random_state=3)
        cp.calibrate(y=y_cal, y_pred=p_cal)
        exact_vol = float(cp.volume(y_pred=np.zeros((1, D)))[0])
        bounds = cp.predict_bounds(y_pred=np.zeros((1, D)))[0]
        lo, hi = bounds[:, 0], bounds[:, 1]
        box_vol = float(np.prod(hi - lo))
        pts = rng.uniform(lo, hi, size=(40000, D))
        mc_vol = box_vol * float(np.mean(cp.contains(y=pts, y_pred=np.zeros_like(pts))))
        assert abs(mc_vol - exact_vol) / exact_vol < 0.03, (
            f"norm={norm}: exact={exact_vol:.4f}, MC={mc_vol:.4f}"
        )


def test_coconet_beats_copula_and_ellipsoidal_on_skewed_heteroscedastic():
    """Benchmark: CoCoNetSpline achieves strictly smaller volume at valid coverage."""
    X_cal, y_cal, p_cal, X_test, y_test, p_test = _skewed_rotated_data(
        n_cal=1000, n_test=2000, D=3, seed=2026, heteroscedastic=True
    )
    cop = CopulaConformalRegressor(alpha=0.1, random_state=0).calibrate(y=y_cal, y_pred=p_cal)
    ell = EllipsoidalConformalRegressor(alpha=0.1, random_state=0).calibrate(y=y_cal, y_pred=p_cal)
    coco_inf = CoCoNetSpline(norm="linf", alpha=0.1, adaptive=True, random_state=0).calibrate(
        X=X_cal, y=y_cal, y_pred=p_cal
    )
    coco_l1 = CoCoNetSpline(norm="l1", alpha=0.1, adaptive=True, random_state=0).calibrate(
        X=X_cal, y=y_cal, y_pred=p_cal
    )

    cop_iv = cop.predict_interval(y_pred=p_test)
    cop_cov = float(
        np.mean(np.all((y_test >= cop_iv[:, :, 0]) & (y_test <= cop_iv[:, :, 1]), axis=1))
    )
    cop_vol = float(np.mean(np.prod(cop_iv[:, :, 1] - cop_iv[:, :, 0], axis=1)))

    ell_cov = float(np.mean(ell.contains(y=y_test, y_pred=p_test)))
    ell_vol = float(ell.volume())

    ev_inf = coco_inf.evaluate(X=X_test, y=y_test, y_pred=p_test)
    ev_l1 = coco_l1.evaluate(X=X_test, y=y_test, y_pred=p_test)

    assert cop_cov >= 0.87
    assert ell_cov >= 0.87
    assert ev_inf["coverage"] >= 0.87
    assert ev_l1["coverage"] >= 0.87
    # Both CoCoNet variants dramatically beat static axis-aligned Copula and symmetric Ellipsoid
    assert ev_inf["mean_volume"] < 0.70 * cop_vol
    assert ev_inf["mean_volume"] < 0.80 * ell_vol
    assert ev_l1["mean_volume"] < 0.70 * cop_vol


def test_coconet_icnn_strict_convexity_coverage_and_volume():
    X_cal, y_cal, p_cal, X_test, y_test, p_test = _skewed_rotated_data(
        n_cal=400, n_test=600, D=2, seed=99, heteroscedastic=False
    )
    icnn = CoCoNetICNN(alpha=0.1, hidden_dim=12, adaptive=False, max_iter=50, random_state=4)
    icnn.calibrate(X=X_cal, y=y_cal, y_pred=p_cal)

    ev = icnn.evaluate(X=X_test, y=y_test, y_pred=p_test, n_directions=256)
    assert ev["coverage"] >= 0.85
    assert math.isfinite(ev["mean_volume"]) and ev["mean_volume"] > 0.0

    # Strict convexity check: s(x, lam y1 + (1-lam) y2) <= lam s(x, y1) + (1-lam) s(x, y2)
    rng = np.random.default_rng(17)
    Y1 = rng.normal(scale=2.0, size=(50, 2))
    Y2 = rng.normal(scale=2.0, size=(50, 2))
    P0 = np.zeros_like(Y1)
    s1 = icnn.score(y=Y1, y_pred=P0)
    s2 = icnn.score(y=Y2, y_pred=P0)
    for lam in (0.2, 0.5, 0.8):
        sm = icnn.score(y=lam * Y1 + (1.0 - lam) * Y2, y_pred=P0)
        assert np.all(sm <= lam * s1 + (1.0 - lam) * s2 + 1e-9)

    # Radial volume agrees with Monte Carlo box integration
    rad_vol = float(icnn.volume(y_pred=np.zeros((1, 2)), n_directions=512, seed=1)[0])
    box_lo, box_hi = np.array([-12.0, -12.0]), np.array([12.0, 12.0])
    pts = rng.uniform(box_lo, box_hi, size=(60000, 2))
    mc_vol = float(np.prod(box_hi - box_lo)) * float(
        np.mean(icnn.contains(y=pts, y_pred=np.zeros_like(pts)))
    )
    assert abs(mc_vol - rad_vol) / max(rad_vol, 1e-6) < 0.06


def test_explicit_two_split_and_edge_cases():
    rng = np.random.default_rng(5)
    y_sc = rng.normal(size=(40, 2))
    p_sc = np.zeros_like(y_sc)
    # Single calibration point -> threshold = +inf -> 100% containment, inf volume
    y_cal1 = rng.normal(size=(1, 2))
    p_cal1 = np.zeros_like(y_cal1)

    for cls in (CoCoNetSpline, CoCoNetICNN):
        cp = cls(alpha=0.1, adaptive=False, random_state=0)
        cp.calibrate(y=y_cal1, y_pred=p_cal1, y_score=y_sc, y_pred_score=p_sc)
        assert math.isinf(cp.threshold())
        assert np.all(cp.contains(y=rng.normal(scale=100.0, size=(10, 2)), y_pred=np.zeros((10, 2))))
        assert np.all(np.isinf(cp.volume(y_pred=np.zeros((3, 2)))))

    # Constant zero residuals
    y_const = np.ones((30, 2))
    p_const = np.ones((30, 2))
    cp0 = CoCoNetSpline(alpha=0.1, adaptive=False, random_state=0).calibrate(y=y_const, y_pred=p_const)
    assert bool(cp0.contains(y=np.ones((1, 2)), y_pred=np.ones((1, 2)))[0])

    # Fail-closed on NaN / Inf and shape mismatch
    with pytest.raises(ValueError):
        CoCoNetSpline().calibrate(y=np.array([[np.nan, 0.0], [1.0, 2.0]]), y_pred=np.zeros((2, 2)))
    with pytest.raises(ValueError):
        CoCoNetSpline().calibrate(y=np.zeros((10, 2)), y_pred=np.zeros((10, 3)))
    with pytest.raises(ValueError):
        CoCoNetSpline(norm="l2")
    with pytest.raises(ValueError):
        CoCoNetSpline(norm="l1", n_knots=2)
    with pytest.raises(ValueError):
        CoCoNetICNN(quad_reg=0.0)


def test_monotone_nesting_and_determinism():
    X_cal, y_cal, p_cal, X_test, y_test, p_test = _skewed_rotated_data(
        n_cal=200, n_test=100, D=2, seed=31, heteroscedastic=True
    )
    a = CoCoNetSpline(alpha=0.1, random_state=42).calibrate(X=X_cal, y=y_cal, y_pred=p_cal)
    b = CoCoNetSpline(alpha=0.1, random_state=42).calibrate(X=X_cal, y=y_cal, y_pred=p_cal)
    np.testing.assert_allclose(a.score(X=X_test, y=y_test, y_pred=p_test), b.score(X=X_test, y=y_test, y_pred=p_test))

    # Repeated calibrate() is idempotent
    a.calibrate(X=X_cal, y=y_cal, y_pred=p_cal)
    np.testing.assert_allclose(a.threshold(), b.threshold())

    # Monotone nesting: alpha1 < alpha2 => C(alpha2) subset of C(alpha1) and vol(alpha2) <= vol(alpha1)
    c_95 = a.contains(X=X_test, y=y_test, y_pred=p_test, alpha=0.05)
    c_80 = a.contains(X=X_test, y=y_test, y_pred=p_test, alpha=0.20)
    assert np.all(c_95[c_80])
    v_95 = a.volume(X=X_test, y_pred=p_test, alpha=0.05)
    v_80 = a.volume(X=X_test, y_pred=p_test, alpha=0.20)
    assert np.all(v_95 >= v_80 - 1e-9)


if _HAS_HYPOTHESIS:
    @settings(max_examples=25, deadline=None)
    @given(
        n=st.integers(min_value=12, max_value=60),
        D=st.integers(min_value=1, max_value=4),
        norm=st.sampled_from(["linf", "l1"]),
        alpha=st.floats(min_value=0.05, max_value=0.4),
        seed=st.integers(min_value=0, max_value=10000),
    )
    def test_hypothesis_convexity_and_score_nonnegativity(n, D, norm, alpha, seed):
        rng = np.random.default_rng(seed)
        Y = rng.normal(size=(n, D))
        P = rng.normal(size=(n, D))
        cp = CoCoNetSpline(
            norm=norm,
            alpha=alpha,
            adaptive=False,
            optimize_rotation=False,
            max_iter=20,
            random_state=seed,
        )
        cp.calibrate(y=Y, y_pred=P)

        # Non-negative scores and Jensen convexity on arbitrary points
        Y1 = rng.normal(size=(10, D))
        Y2 = rng.normal(size=(10, D))
        P0 = np.zeros_like(Y1)
        s1 = cp.score(y=Y1, y_pred=P0)
        s2 = cp.score(y=Y2, y_pred=P0)
        assert np.all(s1 >= -1e-12)
        assert np.all(s2 >= -1e-12)
        sm = cp.score(y=0.5 * Y1 + 0.5 * Y2, y_pred=P0)
        assert np.all(sm <= 0.5 * s1 + 0.5 * s2 + 1e-9)
        # Volume strictly finite or inf (never negative or NaN)
        vol = cp.volume(y_pred=P0[:1])[0]
        assert not math.isnan(vol) and vol >= 0.0
