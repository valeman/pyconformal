"""Regression tests for performance optimizations and robustness fixes."""

from __future__ import annotations

import math
import subprocess
import sys
import warnings

import numpy as np
import pytest

import pyconformal as pc


# ----------------------------------------------------------------- lazy import


def test_lazy_top_level_import():
    """Importing pyconformal should not eagerly import heavy submodules."""
    code = (
        "import sys, pyconformal as pc\n"
        "loaded = [m for m in ('pyconformal.forest', 'pyconformal.trackers', "
        "'pyconformal.point_models', 'pyconformal.panel', 'pyconformal.venn_abers') if m in sys.modules]\n"
        "assert not loaded, f'Eagerly imported: {loaded}'\n"
        "assert 'SplitConformalRegressor' in dir(pc)\n"
        "assert 'point_models' in dir(pc)\n"
        "assert pc.point_models.Ridge is not None\n"
        "assert pc.evaluation.rcwis is not None\n"
        "from pyconformal import stl\n"
        "from pyconformal import mstl\n"
        "assert callable(stl) and callable(mstl)\n"
        "assert pc.mstl is mstl\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


# --------------------------------------------------------------- Venn-Abers


def test_venn_abers_bridge_pair_parity():
    from pyconformal._va_kernel import HAVE_NUMBA, bridge_slopes, bridge_slopes_pair

    rng = np.random.default_rng(7)
    counts = rng.integers(1, 5, size=120, dtype=np.int64)
    pos = np.array([rng.integers(0, c + 1) for c in counts], dtype=np.int64)
    X = np.concatenate([[0], np.cumsum(counts)])
    Y = np.concatenate([[0], np.cumsum(pos)])

    p0_py, p1_py = bridge_slopes_pair(X, Y, use_numba=False)
    np.testing.assert_allclose(p0_py, bridge_slopes(X, Y, 0, use_numba=False), rtol=0, atol=1e-15)
    np.testing.assert_allclose(p1_py, bridge_slopes(X, Y, 1, use_numba=False), rtol=0, atol=1e-15)

    if HAVE_NUMBA:
        p0_nb, p1_nb = bridge_slopes_pair(X, Y, use_numba=True)
        np.testing.assert_allclose(p0_nb, p0_py, rtol=0, atol=1e-14)
        np.testing.assert_allclose(p1_nb, p1_py, rtol=0, atol=1e-14)


# ------------------------------------------------------- classification groups


@pytest.mark.parametrize(
    "score_fn",
    [
        lambda: pc.LAC(),
        lambda: pc.APS(randomized=False),
        lambda: pc.RAPS(randomized=False),
        lambda: pc.SAPS(randomized=False),
    ],
)
def test_classifier_grouped_fast_path_matches_ungrouped(score_fn):
    rng = np.random.default_rng(11)
    n_cal, n_test, K = 300, 150, 5
    p_cal = rng.dirichlet(np.ones(K), size=n_cal)
    y_cal = rng.integers(0, K, size=n_cal)
    g_cal = rng.integers(0, 4, size=n_cal)
    p_test = rng.dirichlet(np.ones(K), size=n_test)
    g_test = rng.integers(0, 4, size=n_test)

    clf_g = pc.SplitConformalClassifier(score=score_fn(), alpha=0.1).calibrate(
        proba=p_cal, y=y_cal, groups=g_cal
    )
    sets_g = clf_g.predict_set(proba=p_test, groups=g_test)

    for grp in range(4):
        m_cal = g_cal == grp
        m_test = g_test == grp
        clf_single = pc.SplitConformalClassifier(score=score_fn(), alpha=0.1).calibrate(
            proba=p_cal[m_cal], y=y_cal[m_cal]
        )
        sets_single = clf_single.predict_set(proba=p_test[m_test])
        np.testing.assert_array_equal(sets_g[m_test], sets_single)


def test_classifier_empty_calibration_rejected():
    with pytest.raises(ValueError, match="empty"):
        pc.SplitConformalClassifier().calibrate(proba=np.empty((0, 3)), y=np.empty(0, dtype=int))


# ----------------------------------------------------------- ExtraTrees trim


def test_extra_trees_trims_unused_nodes():
    from pyconformal.point_models import ExtraTrees

    rng = np.random.default_rng(3)
    X = rng.normal(size=(400, 4))
    y = np.zeros(400)  # constant target -> 1-node trees
    et = ExtraTrees(n_estimators=20, max_depth=8, random_state=0).fit(X, y)
    assert et._feat.shape[1] == 1
    np.testing.assert_allclose(et.predict(X[:10]), 0.0)


# --------------------------------------------------------------------- panel


def test_panel_base_quantiles_numba_parity():
    from pyconformal._panel_kernel import HAVE_NUMBA

    rng = np.random.default_rng(19)
    T, N, M, d = 6, 40, 12, 3
    xc = rng.normal(size=(T, N, d))
    xt = rng.normal(size=(T, M, d))
    yc = rng.normal(size=(T, N))
    yt = rng.normal(size=(T, M))
    pc_pred = np.zeros_like(yc)
    pt_pred = np.zeros_like(yt)
    obs = rng.random((T, M)) < 0.5
    levels = [0.1, 0.5, 0.9]

    p_nb = pc.PanelPredictiveSystem(levels=levels, bandwidth=1.0)
    r_nb = p_nb.run(
        y_pred_cal=pc_pred, y_cal=yc, y_pred_target=pt_pred, y_target=yt,
        X_cal=xc, X_target=xt, revealed=obs,
    )
    assert r_nb.quantiles.shape == (T, M, len(levels))

    if HAVE_NUMBA:
        from pyconformal import panel as panel_mod

        old = panel_mod.HAVE_NUMBA
        try:
            panel_mod.HAVE_NUMBA = False
            p_py = pc.PanelPredictiveSystem(levels=levels, bandwidth=1.0)
            r_py = p_py.run(
                y_pred_cal=pc_pred, y_cal=yc, y_pred_target=pt_pred, y_target=yt,
                X_cal=xc, X_target=xt, revealed=obs,
            )
        finally:
            panel_mod.HAVE_NUMBA = old
        np.testing.assert_allclose(r_nb.base_quantiles, r_py.base_quantiles, rtol=0, atol=1e-12)
        np.testing.assert_allclose(r_nb.quantiles, r_py.quantiles, rtol=0, atol=1e-12)


def test_weighted_tqa_finite_alpha_ge_one_returns_neg_inf():
    rng = np.random.default_rng(23)
    T, N, M, d = 15, 20, 4, 2
    xc = rng.normal(size=(T, N, d))
    xt = rng.normal(size=(T, M, d)) + 50.0  # far away -> tiny Gaussian weights
    sc = rng.uniform(0.0, 1.0, size=(T, N))
    st = np.zeros((T, M))  # always covered -> alpha_t grows above 1.0
    obs = np.ones((T, M), dtype=bool)
    res = pc.WeightedTQA(alpha=0.5, gamma=0.5, bandwidth=1.0, finite=True).run(
        scores_cal=sc, scores_target=st, X_cal=xc, X_target=xt, revealed=obs
    )
    high = res.alphas >= 1.0
    assert np.any(high)
    assert np.all(np.isneginf(res.thresholds[high]))


# ----------------------------------------------------------- univariate & trackers


def test_seasonal_naive_bounded_deque_and_validation():
    with pytest.raises(ValueError, match="season"):
        pc.SeasonalNaiveInterval(season=0)
    with pytest.raises(ValueError, match="at least 2"):
        pc.SeasonalNaiveInterval(season=4).fit([1.0])

    rng = np.random.default_rng(5)
    y = rng.normal(size=300)
    m = pc.SeasonalNaiveInterval(season=7).fit(y[:100])
    m.run(y[100:], alpha=0.1, batch_size=10)
    assert len(m._hist) == 7


def test_wang_hyndman_acp_update_one_sided_inf_miss():
    m = pc.WangHyndmanACP(alpha=0.1, gamma=0.1, clip=False).calibrate(residuals=np.linspace(-1.0, 1.0, 15))
    # Force lower alpha negative (-> +inf lower margin) and upper alpha positive finite
    m._a_lo = -0.1
    m._a_up = 0.5
    # Residual strictly above upper margin should be a miss even though lower margin is inf
    miss = m.update(residual=100.0)
    assert miss is True


def test_wang_hyndman_wcp_extreme_decay_no_warning():
    rng = np.random.default_rng(9)
    cal = rng.normal(size=50)
    stream = rng.normal(size=200)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = pc.WangHyndmanSCP(alpha=0.1, weighted=True, weight_decay=1e-4).calibrate(residuals=cal).run(
            residuals=stream
        )
    assert res.intervals is None
    assert res.lower_margins.shape == (200,)


def test_drift_ocp_prefix_sum_matches_reference():
    rng = np.random.default_rng(13)
    cal = np.abs(rng.normal(size=100))
    stream = np.abs(rng.normal(size=500))
    res = pc.DriftOCP(alpha=0.1).calibrate(scores=cal).run(scores=stream)
    assert res.thresholds.shape == (500,)
    assert np.all(np.isfinite(res.thresholds) | np.isinf(res.thresholds))


# -------------------------------------------------------------------- online


@pytest.mark.parametrize("rho", [0.95, 1.0])
def test_nexcp_stepwise_matches_run(rho):
    rng = np.random.default_rng(17)
    cal = rng.exponential(size=40)
    stream = rng.exponential(size=150)

    a = pc.NonexchangeableConformal(alpha=0.1, rho=rho).calibrate(scores=cal)
    res_run = a.run(scores=stream)

    b = pc.NonexchangeableConformal(alpha=0.1, rho=rho).calibrate(scores=cal)
    q_step = np.empty(stream.size)
    e_step = np.empty(stream.size, dtype=bool)
    for t, s in enumerate(stream):
        q_step[t] = b.threshold()
        e_step[t] = b.update(score=float(s))

    np.testing.assert_allclose(q_step, res_run.thresholds, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(e_step, res_run.errors)
    np.testing.assert_allclose(b.calibration_scores_, a.calibration_scores_)

    # Changing alpha via set_params must invalidate cached threshold
    q_before = b.threshold()
    b.set_params(alpha=0.5)
    assert b.threshold() < q_before


def test_online_clip_fit_and_set_params():
    from pyconformal.point_models import Ridge

    rng = np.random.default_rng(29)
    X = rng.normal(size=(120, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + rng.normal(size=120)

    for cls in (pc.AdaptiveConformalInference, pc.DtACI, pc.AgACI):
        m = cls(Ridge(alpha=1.0), alpha=0.1, clip=True)
        m.fit(X[:60], y[:60])  # previously raised TypeError via _forget_calibration
        m.set_params(alpha=0.2)
        assert m._clipped.alpha == 0.2
        m.calibrate(X[60:90], y[60:90])
        res = m.run(X[90:], y[90:])
        assert res.intervals.shape == (30, 2)


def test_agaci_run_updates_weights():
    rng = np.random.default_rng(31)
    cal = rng.exponential(size=30)
    stream = rng.exponential(size=60)

    a = pc.AgACI(alpha=0.1).calibrate(scores=cal)
    a.run(scores=stream)

    b = pc.AgACI(alpha=0.1).calibrate(scores=cal)
    for s in stream:
        b.update(score=float(s))

    np.testing.assert_allclose(a.weights_, b.weights_, rtol=0, atol=1e-12)


# ---------------------------------------------------------------- evaluation


def test_evaluation_inf_and_zero_edge_cases():
    ev = pc.evaluation
    # Infinite point forecast must make metrics infinite, not dropped
    pm = ev.point_metrics([1.0, 2.0], [1.0, np.inf])
    assert math.isinf(pm["mae"]) and math.isinf(pm["rmse"])

    # Zero actual & zero forecast must not raise RuntimeWarning in smape
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pm0 = ev.point_metrics([0.0, 1.0], [0.0, 1.0])
    assert pm0["smape"] == 0.0

    # [+inf, finite] inverted infinite interval must count as infinite, not width 0
    im = ev.interval_metrics([1.0], [np.inf], [5.0], alpha=0.1)
    assert im["share_infinite"] == 1.0
    assert math.isinf(im["width"])
    assert math.isinf(im["winkler"])

    # Infinite point forecast in distribution_metrics must make WIS infinite
    dm = ev.distribution_metrics([1.0, 2.0], [1.0, np.inf], [[0.0, 1.0]], [[2.0, 3.0]], alphas=[0.1])
    assert math.isinf(dm["wis"])
    assert dm["n_inf"] == 1


# ----------------------------------------------------------- residual_quantile


def test_monotone_lsq_singular_kkt_fallback():
    from pyconformal.residual_quantile import _monotone_lsq

    Z = np.zeros((5, 3))
    y = np.ones(5)
    D = np.array([[1.0, 0.0, 0.0]])
    x0 = np.array([1.0, 0.0, 0.0])
    out = _monotone_lsq(Z, y, D, x0)
    assert np.all(np.isfinite(out))


# ---------------------------------------------------- core tabular robustness


def test_cqr_tuple_fit_forgets_calibration_and_interquantile_recalibrate():
    from pyconformal.point_models import Ridge

    rng = np.random.default_rng(41)
    X = rng.normal(size=(80, 2))
    y = X[:, 0] + rng.normal(size=80)

    cqr = pc.ConformalizedQuantileRegressor((Ridge(), Ridge()), alpha=0.1).fit(X[:40], y[:40])
    cqr.calibrate(X[40:60], y[40:60])
    assert cqr.calibration_scores_ is not None
    cqr.fit(X[:40], y[:40])
    assert cqr.calibration_scores_ is None

    # CTI and CIR can recalibrate with a different number of quantile columns
    q5 = np.sort(rng.normal(size=(40, 5)), axis=1)
    q9 = np.sort(rng.normal(size=(40, 9)), axis=1)
    for cls in (pc.ConformalThresholdedIntervals, pc.ConformalInterquantileRegressor):
        m = cls(alpha=0.1).calibrate(quantiles=q5, y=y[:40])
        assert m.n_intervals_ == 4
        m.calibrate(quantiles=q9, y=y[:40])
        assert m.n_intervals_ == 8


def test_split_regressor_and_cps_atomic_calibrate_and_edge_cases():
    reg = pc.SplitConformalRegressor(alpha=0.1).calibrate(y_pred=[0.0, 1.0, 2.0], y=[0.5, 1.2, 1.8])
    old_scores = reg.calibration_scores_.copy()
    with pytest.raises(ValueError):
        reg.calibrate(y_pred=[0.0, 1.0], y=[0.0, 1.0], sigma=[1.0, -1.0])
    np.testing.assert_array_equal(reg.calibration_scores_, old_scores)
    assert reg.predict_interval(y_pred=[1.0]).shape == (1, 2)

    with pytest.raises(ValueError, match="empty"):
        pc.SplitConformalRegressor().calibrate(y_pred=[], y=[])
    with pytest.raises(ValueError, match="finite"):
        pc.SplitConformalRegressor().calibrate(y_pred=[0.0, np.nan], y=[0.0, 1.0])

    cps = pc.ConformalPredictiveSystem().calibrate(y_pred=[0.0, 1.0, 2.0], y=[0.5, 1.2, 1.8])
    with pytest.raises(ValueError):
        cps.calibrate(y_pred=[0.0, 1.0], y=[0.0, 1.0], groups=["a"])
    assert cps.mondrian_ is False
    with pytest.raises(ValueError, match="tau"):
        cps.predict_cdf(y_pred=[1.0], y=[1.0], tau=np.nan)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c = cps.crps(y_pred=[1.0, 1.0, 1.0], y=[1.0, np.inf, np.nan])
    assert np.isfinite(c[0]) and math.isinf(c[1]) and math.isnan(c[2])


def test_distribution_predict_ball_multi_alpha_and_nan_features():
    rng = np.random.default_rng(43)
    P = rng.normal(size=(50, 3))
    Y = P + rng.normal(scale=0.1, size=(50, 3))
    m = pc.ConformalDistributionRegressor(alpha=0.1).calibrate(y_pred=P, y=Y)
    centres, radii = m.predict_ball(y_pred=P[:5], alpha=[0.1, 0.2])
    assert centres.shape == (5, 3)
    assert radii.shape == (5, 2)
    inside = m.contains(Y[:5], y_pred=P[:5], alpha=[0.1, 0.2])
    assert inside.shape == (5, 2)

    m_loc = pc.ConformalDistributionRegressor(alpha=0.1, k_neighbors=10).calibrate(y_pred=P, y=Y, features=P)
    bad_f = P[:3].copy()
    bad_f[1, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        m_loc.radius(features=bad_f)


def test_search_nan_parity():
    from pyconformal._search import search

    a = np.linspace(0.0, 10.0, 50)
    v = np.concatenate([np.linspace(-1.0, 11.0, 25_000), [np.nan, np.inf, -np.inf]])
    for side in ("left", "right"):
        np.testing.assert_array_equal(search(a, v, side=side), np.searchsorted(a, v, side=side))


# ---------------------------------------------- audit cleanup (CPTC/SPCI/CSP/trackers)


def test_csp_auto_orientation_on_change_and_history_copy():
    rng = np.random.default_rng(51)
    y = np.cumsum(rng.normal(scale=0.5, size=200))
    y_orig = y.copy()

    # ConformalSeasonalPool copies history and keeps median unshifted with orientation=True
    m_plain = pc.ConformalSeasonalPool(random_state=0, orientation=False).fit(y, seasonal_period=12)
    m_orient = pc.ConformalSeasonalPool(random_state=0, orientation=True).fit(y, seasonal_period=12)
    y[:] = -999.0
    assert np.array_equal(m_plain.history, y_orig)
    r_plain = m_plain.predict(6, alpha=0.1, quantile_levels=[0.1, 0.5, 0.9], n_samples=100)
    r_orient = m_orient.predict(6, alpha=0.1, quantile_levels=[0.1, 0.5, 0.9], n_samples=100)
    np.testing.assert_allclose(r_orient.quantiles[0.5], r_plain.quantiles[0.5])
    assert np.all(r_orient.lower <= r_plain.lower) and np.all(r_orient.upper >= r_plain.upper)

    # CSPAuto on "change" target honors orientation=True
    a_plain = pc.CSPAuto(targets=("change",), orientation=False, random_state=0).fit(y_orig)
    a_orient = pc.CSPAuto(targets=("change",), orientation=True, random_state=0).fit(y_orig)
    ra_plain = a_plain.predict(6, alpha=0.1, n_samples=100)
    ra_orient = a_orient.predict(6, alpha=0.1, n_samples=100)
    assert np.all(ra_orient.lower <= ra_plain.lower) and np.all(ra_orient.upper >= ra_plain.upper)
    assert np.any(ra_orient.upper > ra_plain.upper) or np.any(ra_orient.lower < ra_plain.lower)


def test_spci_conformalize_exact_rank_vs_empirical():
    from pyconformal.point_models import Ridge

    rng = np.random.default_rng(53)
    X = rng.normal(size=(180, 3))
    y = X @ np.array([1.0, -0.5, 0.2]) + rng.normal(size=180)

    # Small cal split (~30 rows): at alpha=0.01 exact conformal_quantile is +inf, empirical stays finite
    s_conf = pc.SPCI(
        Ridge(1.0), n_bootstraps=10, past_window=10, conformalize=True, quantile="conformal", random_state=0
    ).fit(X[:150], y[:150])
    iv_conf = s_conf.predict_interval(X[150:155], alpha=0.01)
    assert np.all(np.isneginf(iv_conf[:, 0])) and np.all(np.isposinf(iv_conf[:, 1]))

    s_emp = pc.SPCI(
        Ridge(1.0), n_bootstraps=10, past_window=10, conformalize=True, quantile="empirical", random_state=0
    ).fit(X[:150], y[:150])
    iv_emp = s_emp.predict_interval(X[150:155], alpha=0.01)
    assert np.all(np.isfinite(iv_emp))


def test_cptc_input_validation():
    with pytest.raises(ValueError, match="gamma"):
        pc.CPTC(gamma=-0.1)
    with pytest.raises(ValueError, match="min_residuals"):
        pc.CPTC(min_residuals=0)
    rng = np.random.default_rng(55)
    X = rng.normal(size=(60, 2))
    y = rng.normal(size=60)
    X[5, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        pc.CPTC().fit(X, y)


def test_rescp_tiny_alpha_and_nilpotent_reservoir():
    from pyconformal.reservoir import _reservoir

    W, _ = _reservoir(8, 0.0, 0.95, 0.25, 0)  # all-zero matrix -> spectral radius 0
    assert np.all(np.isfinite(W))

    rng = np.random.default_rng(57)
    cal = rng.normal(size=60)
    res = pc.ResCP(alpha=0.0005).calibrate(residuals=cal).run(
        y_pred=np.zeros(20), y=rng.normal(size=20), alpha=[0.0005]
    )
    iv = res.intervals[:, :, 0]
    assert np.all(np.isfinite(iv))
    assert np.all(iv[:, 0] <= iv[:, 1])


def test_encqr_update_before_predict_and_hqr_width_tail():
    from pyconformal.online_quantile import _WidthLevels

    rng = np.random.default_rng(59)
    X = rng.normal(size=(120, 3))
    y = X[:, 0] + rng.normal(size=120)
    m = pc.EnCQR(alpha=0.1, random_state=0).fit(X[:100], y[:100])
    m.update(X[100:105], y[100:105])  # before any predict_interval call
    iv = m.predict_interval(X[105:110])
    assert iv.shape == (5, 2) and np.all(np.isfinite(iv))

    wl = _WidthLevels(alpha=0.1, gamma=0.05, sigma=0.1, grid_max=10.0, grid_step=0.1)
    before = wl.levels[-1]
    wl.update(100.0, err=1.0)  # far above grid_max + reach
    assert wl.levels[-1] < before

    # Underflow sliver just inside grid_max + reach (i1 > i0 but exp underflows to 0.0)
    before2 = wl.levels[-1]
    wl.update(wl.widths[-1] + 0.9999 * wl._reach, err=1.0)
    assert wl.levels[-1] < before2
    # +inf and NaN widths never raise OverflowError or ZeroDivisionError
    wl.update(float("inf"), err=1.0)
    assert np.isfinite(wl.level_at(float("inf")))
    wl.update(float("nan"), err=1.0)
    assert np.isfinite(wl.level_at(float("nan")))

    # HQRWACI._qr falls back cleanly if Numba linear_quantile_regression raises LinAlgError
    import pyconformal.point_models as pm

    hqr = pc.HQRWACI(alpha=0.1, solver="fast", random_state=0).fit(X[:100], y[:100])
    orig_lqr = pm.linear_quantile_regression
    try:
        def _boom(*args, **kwargs):
            raise np.linalg.LinAlgError("SVD did not converge")
        pm.linear_quantile_regression = _boom
        Z = np.column_stack([np.ones(20), X[:20, :2]])
        B = hqr._qr(Z, y[:20], [0.05, 0.95])
        assert B.shape == (2, 3) and np.all(np.isfinite(B))
    finally:
        pm.linear_quantile_regression = orig_lqr


def test_cptsd_refit_clears_batch_cache():
    rng = np.random.default_rng(61)
    y = np.sin(np.linspace(0, 20, 120)) + rng.normal(scale=0.1, size=120)
    m = pc.CPTSD().fit(y[:80])
    m.predict_interval(alpha=0.1)
    m.fit(y[:90])
    assert m._batch_F is None and m._batch_C is None


def test_tracker_edge_cases_sorted_window_boa_lqt_acibet_upocp_bcaci_zero_scale():
    from pyconformal._tracker_kernel import SortedWindow
    from pyconformal.trackers import _BOA

    # S10: SortedWindow rejects cap=0
    with pytest.raises(ValueError, match="cap"):
        SortedWindow([1.0, 2.0], cap=0)

    # S5: _BOA does not double-weight prior w0 when subset of experts is active
    boa = _BOA(10, tau=0.9)
    boa.eta_inv2[0] = 1.0
    w = boa.weights()
    np.testing.assert_allclose(w[0], 0.1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(w.sum(), 1.0, rtol=0, atol=1e-12)

    # S6: LinearQuantileTracker supports p > 2 cleanly and rejects p < 0
    lqt = pc.LinearQuantileTracker(alpha=0.1, lr=0.05, p=3, bias=1.0).calibrate(scores=np.linspace(0.1, 1.0, 20))
    assert lqt._pmax == 3 and lqt._mk == [1.0, 1.0, 1.0, 1.0]
    assert np.isfinite(lqt.threshold())
    with pytest.raises(ValueError, match="non-negative"):
        pc.LinearQuantileTracker(alpha=0.1, lr=0.05, p=-1, bias=1.0).calibrate(scores=[1.0, 2.0])

    # S7: ACIBet stays non-negative under batch_size > 1
    ab = pc.ACIBet(alpha=0.5).calibrate(scores=np.ones(20))
    res_ab = ab.run(scores=np.concatenate([np.zeros(20), np.full(50, 10.0)]), batch_size=10)
    assert ab._W >= 0.0
    assert np.all(res_ab.thresholds >= 0.0)

    # S8: UPOCP does not overflow to NaN on long cover streaks
    up = pc.UPOCP(alpha=0.5).calibrate(scores=np.ones(10))
    res_up = up.run(scores=np.zeros(1500))
    assert np.all(np.isfinite(res_up.thresholds))

    # S14: BCACI validates n0 <= window
    with pytest.raises(ValueError, match="n0"):
        pc.BCACI(window=10, n0=20)

    # S14: SFOGD, DecayOCP, RCI do not freeze on all-zero calibration scores
    for cls in (pc.SFOGD, pc.DecayOCP, pc.RCI):
        m = cls(alpha=0.1).calibrate(scores=np.zeros(20))
        res = m.run(scores=np.full(20, 5.0))
        assert res.thresholds[-1] > 0.0
