"""Tests for ConformalizedMultiQuantileRegressor (Multi-Quantile CQR)."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import pyconformal as pc
import pyconformal.quantile as q_mod


def _make_heteroscedastic_data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2.0, 2.0, size=(n, 3))
    mu = np.sin(X[:, 0]) + 0.5 * X[:, 1]
    sigma = 0.25 + 0.75 * np.abs(X[:, 0])
    y = mu + sigma * rng.normal(size=n)
    return X, y


def test_multiquantile_cqr_matches_per_level_loop_exactly():
    """With enforce_monotonicity=False, matches a manual loop over
    ConformalizedQuantileRegressor to floating-point precision."""
    rng = np.random.default_rng(42)
    n_cal, n_te = 1200, 1200
    alphas = [0.05, 0.10, 0.20, 0.40, 0.60]
    levels = np.array(sorted({round(a / 2, 12) for a in alphas} | {round(1 - a / 2, 12) for a in alphas}))
    # Deliberately under-dispersed synthetic quantiles (so CQR must widen them)
    z = np.array([-1.2, -1.0, -0.8, -0.5, -0.3, 0.3, 0.5, 0.8, 1.0, 1.2])
    y_all = rng.normal(0.0, 2.0, size=n_cal + n_te)
    Q_all = np.tile(z, (n_cal + n_te, 1)) + rng.normal(0.0, 0.1, size=(n_cal + n_te, len(levels)))

    for sym in (True, False):
        mq = pc.ConformalizedMultiQuantileRegressor(
            alpha=alphas, symmetric=sym, enforce_monotonicity=False
        ).calibrate(multiquantiles=Q_all[:n_cal], y=y_all[:n_cal])
        iv_mq = mq.predict_interval(multiquantiles=Q_all[n_cal:])
        iv_dict = mq.predict_interval(multiquantiles=Q_all[n_cal:], as_dict=True)
        assert iv_mq.shape == (n_te, 2, len(alphas))

        for k, a in enumerate(alphas):
            i_lo = int(np.argmin(np.abs(levels - a / 2)))
            i_hi = int(np.argmin(np.abs(levels - (1 - a / 2))))
            cqr = pc.ConformalizedQuantileRegressor(alpha=a, symmetric=sym).calibrate(
                quantiles=Q_all[:n_cal, [i_lo, i_hi]], y=y_all[:n_cal]
            )
            iv_ref = cqr.predict_interval(quantiles=Q_all[n_cal:, [i_lo, i_hi]])
            np.testing.assert_allclose(iv_mq[:, :, k], iv_ref, atol=1e-12)
            np.testing.assert_allclose(iv_dict[a], iv_ref, atol=1e-12)
            cov = ((y_all[n_cal:] >= iv_mq[:, 0, k]) & (y_all[n_cal:] <= iv_mq[:, 1, k])).mean()
            assert cov >= (1.0 - a) - 0.04


def test_multiquantile_cqr_dict_input_and_monotonicity():
    """Supports Stephane Degeye's competition dict {alpha: (n, 2)} input & output
    and guarantees non-crossing quantiles when enforce_monotonicity=True."""
    rng = np.random.default_rng(7)
    n_cal, n_te = 600, 300
    alphas = [0.1, 0.2, 0.5]
    y_cal = rng.normal(size=n_cal)
    # Create intentionally noisy/crossing raw intervals
    d_cal = {
        0.1: np.column_stack([rng.normal(-0.8, 0.3, n_cal), rng.normal(0.8, 0.3, n_cal)]),
        0.2: np.column_stack([rng.normal(-0.9, 0.3, n_cal), rng.normal(0.7, 0.3, n_cal)]),
        0.5: np.column_stack([rng.normal(-0.3, 0.3, n_cal), rng.normal(0.3, 0.3, n_cal)]),
    }
    d_te = {
        0.1: np.column_stack([rng.normal(-0.8, 0.3, n_te), rng.normal(0.8, 0.3, n_te)]),
        0.2: np.column_stack([rng.normal(-0.9, 0.3, n_te), rng.normal(0.7, 0.3, n_te)]),
        0.5: np.column_stack([rng.normal(-0.3, 0.3, n_te), rng.normal(0.3, 0.3, n_te)]),
    }

    mq = pc.ConformalizedMultiQuantileRegressor(alpha=alphas, enforce_monotonicity=True)
    mq.calibrate(multiquantiles=d_cal, y=y_cal)
    Q_te = mq.predict_quantiles(multiquantiles=d_te)
    assert Q_te.shape == (n_te, 6)
    # Strict non-crossing across all columns
    assert np.all(np.diff(Q_te, axis=1) >= -1e-12)
    out_dict = mq.predict_interval(multiquantiles=d_te, as_dict=True)
    assert set(out_dict.keys()) == set(alphas)
    # Nested intervals: wider nominal coverage (smaller alpha) contains narrower interval
    assert np.all(out_dict[0.1][:, 0] <= out_dict[0.2][:, 0] + 1e-12)
    assert np.all(out_dict[0.1][:, 1] >= out_dict[0.2][:, 1] - 1e-12)


def test_multiquantile_cqr_with_quantile_forest_and_median():
    """End-to-end fit + calibrate + predict_quantiles with built-in QuantileForest
    and an explicit 9-quantile grid including the 0.5 median."""
    X, y = _make_heteroscedastic_data(n=1800, seed=11)
    alphas = [0.1, 0.2, 0.4, 0.6, 0.8]
    qlevels = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    qf = pc.QuantileForest(n_estimators=40, min_samples_leaf=8, random_state=0)
    mq = pc.ConformalizedMultiQuantileRegressor(
        qf, alpha=alphas, quantile_levels=qlevels, enforce_monotonicity=True
    )
    mq.fit(X[:600], y[:600]).calibrate(X[600:1200], y[600:1200])
    Q_cal = mq.predict_quantiles(X[1200:])
    assert Q_cal.shape == (600, len(qlevels))
    assert np.all(np.diff(Q_cal, axis=1) >= -1e-12)

    iv = mq.predict_interval(X[1200:])
    assert iv.shape == (600, 2, len(alphas))
    for k, a in enumerate(alphas):
        cov = ((y[1200:] >= iv[:, 0, k]) & (y[1200:] <= iv[:, 1, k])).mean()
        assert abs(cov - (1.0 - a)) < 0.06

    # Pickle round-trip
    rt = pickle.loads(pickle.dumps(mq))
    np.testing.assert_allclose(rt.predict_quantiles(X[1200:1250]), Q_cal[:50], atol=1e-12)


def test_multiquantile_cqr_numba_numpy_parity():
    rng = np.random.default_rng(5)
    n_cal, n_te = 2000, 1500
    alphas = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
    K = 2 * len(alphas)
    Q_cal = np.sort(rng.normal(size=(n_cal, K)), axis=1)
    y_cal = rng.normal(0.0, 1.5, size=n_cal)
    Q_te = np.sort(rng.normal(size=(n_te, K)), axis=1)

    orig = q_mod.HAVE_NUMBA
    try:
        m1 = pc.ConformalizedMultiQuantileRegressor(alpha=alphas, enforce_monotonicity=True).calibrate(
            multiquantiles=Q_cal, y=y_cal
        )
        q1 = m1.predict_quantiles(multiquantiles=Q_te)
        q_mod.HAVE_NUMBA = False
        m2 = pc.ConformalizedMultiQuantileRegressor(alpha=alphas, enforce_monotonicity=True).calibrate(
            multiquantiles=Q_cal, y=y_cal
        )
        q2 = m2.predict_quantiles(multiquantiles=Q_te)
        np.testing.assert_allclose(q1, q2, atol=1e-12)
    finally:
        q_mod.HAVE_NUMBA = orig


def test_multiquantile_cqr_scale_modes_and_iqr_collapse():
    """All scale modes produce valid non-crossing quantiles; adaptive AS-MQCQR
    beats pure multiplicative CQR-r when predicted IQRs collapse on a subset."""
    rng = np.random.default_rng(17)
    n_cal, n_te = 1000, 2000
    n = n_cal + n_te
    x = rng.normal(size=(n, 3))
    mu = 1.2 * np.sin(x[:, 0]) + 0.5 * x[:, 1]
    sigma = 0.3 + 2.0 * np.abs(x[:, 0])
    y = mu + sigma * rng.normal(size=n)
    # Base model pinches predicted width to 0.02 on ~20% of points
    pred_sig = np.where(np.abs(x[:, 0]) < 0.25, 0.02, 0.55 * sigma)
    qlevels = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    z = np.array([-1.645, -1.282, -0.674, 0.0, 0.674, 1.282, 1.645])
    Q = mu[:, None] + pred_sig[:, None] * z[None, :]
    Q_cal, y_cal = Q[:n_cal], y[:n_cal]
    Q_te, y_te = Q[n_cal:], y[n_cal:]
    alphas = (0.1, 0.2, 0.5)

    widths = {}
    for mode in ("additive", "multiplicative", "soft_fixed", "adaptive", "adaptive_full"):
        mq = pc.ConformalizedMultiQuantileRegressor(
            alpha=alphas,
            quantile_levels=qlevels,
            scale_mode=mode,
            scale_rho=0.5,
            enforce_monotonicity=True,
        ).calibrate(multiquantiles=Q_cal, y=y_cal)
        Q_hat = mq.predict_quantiles(multiquantiles=Q_te)
        assert Q_hat.shape == Q_te.shape
        assert np.all(np.isfinite(Q_hat))
        assert np.all(np.diff(Q_hat, axis=1) >= -1e-12)
        assert mq.scale_rhos_.shape == (len(alphas),)
        assert mq.scale_w_med_.shape == (len(alphas),)
        cov90 = float(np.mean((y_te >= Q_hat[:, 0]) & (y_te <= Q_hat[:, -1])))
        assert abs(cov90 - 0.90) < 0.04, f"{mode}: cov90={cov90}"
        widths[mode] = float(np.mean(Q_hat[:, -1] - Q_hat[:, 0]))

    # Adaptive AS-MQCQR avoids the catastrophic width explosion of raw CQR-r
    assert widths["adaptive"] < widths["multiplicative"]
    assert widths["adaptive_full"] < widths["multiplicative"]


def test_as_mqcqr_exact_finite_sample_coverage():
    """Monte Carlo verification of exact finite-sample marginal coverage >= 1 - alpha
    for split-tuned scale_mode='adaptive' (AS-MQCQR)."""
    rng = np.random.default_rng(123)
    alphas = (0.1, 0.2, 0.5)
    qlevels = np.array([0.05, 0.10, 0.25, 0.75, 0.90, 0.95])
    z = np.array([-1.645, -1.282, -0.674, 0.674, 1.282, 1.645])
    hits = np.zeros((150, len(alphas)), dtype=float)
    for trial in range(150):
        x = rng.normal(size=121)
        sig = 0.4 + 1.5 * np.abs(x)
        y = sig * rng.normal(size=121)
        Q = (0.6 * sig)[:, None] * z[None, :]
        mq = pc.ConformalizedMultiQuantileRegressor(
            alpha=alphas,
            quantile_levels=qlevels,
            scale_mode="adaptive",
            tune_frac=0.3,
        ).calibrate(multiquantiles=Q[:120], y=y[:120])
        iv = mq.predict_interval(multiquantiles=Q[120:])
        for k in range(len(alphas)):
            hits[trial, k] = float((y[120] >= iv[0, 0, k]) and (y[120] <= iv[0, 1, k]))
    for k, a in enumerate(alphas):
        # 150 trials: SE <= 0.04; mean must be near or above 1 - a
        assert hits[:, k].mean() >= (1.0 - a) - 0.07


def test_multiquantile_cqr_scale_validation():
    with pytest.raises(ValueError, match="scale_mode"):
        pc.ConformalizedMultiQuantileRegressor(scale_mode="invalid")
    with pytest.raises(ValueError, match="scale_rho"):
        pc.ConformalizedMultiQuantileRegressor(scale_mode="soft_fixed", scale_rho=1.5)
    with pytest.raises(ValueError, match="tune_frac"):
        pc.ConformalizedMultiQuantileRegressor(scale_mode="adaptive", tune_frac=0.9)
    with pytest.raises(ValueError, match="rho_grid"):
        pc.ConformalizedMultiQuantileRegressor(scale_mode="adaptive", rho_grid=())
    with pytest.raises(ValueError, match="n_spread_bins"):
        pc.ConformalizedMultiQuantileRegressor(n_spread_bins=0)
    with pytest.raises(ValueError, match="kernel_bandwidth"):
        pc.ConformalizedMultiQuantileRegressor(scale_mode="spread_kernel", kernel_bandwidth=0.0)


def test_ms_mqcqr_and_spread_kernel_conditional_coverage_and_pickle():
    """Verify Spread-Stratified Mondrian (n_spread_bins=3) and SpreadKernel
    improve conditional coverage across low/high uncertainty strata and survive pickle."""
    rng = np.random.default_rng(99)
    n_cal, n_te = 1200, 2000
    n = n_cal + n_te
    x = rng.normal(size=n)
    sig = 0.25 + 2.2 * np.abs(x)
    y = np.sin(x) + sig * rng.normal(size=n)
    pred_sig = 0.4 + 0.7 * np.abs(x)
    qlevels = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    z = np.array([-1.645, -1.282, -0.674, 0.0, 0.674, 1.282, 1.645])
    Q = np.sin(x)[:, None] + pred_sig[:, None] * z[None, :]
    Q_c, y_c, Q_t, y_t = Q[:n_cal], y[:n_cal], Q[n_cal:], y[n_cal:]
    alphas = (0.1, 0.2, 0.5)

    def _cond_ce90(Qh):
        sp = Qh[:, -1] - Qh[:, 0]
        ord_i = np.argsort(sp)
        h = ord_i.size // 2
        c1 = float(np.mean((y_t[ord_i[:h]] >= Qh[ord_i[:h], 0]) & (y_t[ord_i[:h]] <= Qh[ord_i[:h], -1])))
        c2 = float(np.mean((y_t[ord_i[h:]] >= Qh[ord_i[h:], 0]) & (y_t[ord_i[h:]] <= Qh[ord_i[h:], -1])))
        return 0.5 * (abs(c1 - 0.90) + abs(c2 - 0.90))

    add = pc.ConformalizedMultiQuantileRegressor(alpha=alphas, quantile_levels=qlevels).calibrate(multiquantiles=Q_c, y=y_c)
    ms3 = pc.ConformalizedMultiQuantileRegressor(
        alpha=alphas, quantile_levels=qlevels, scale_mode="adaptive", n_spread_bins=3
    ).calibrate(multiquantiles=Q_c, y=y_c)
    sk = pc.ConformalizedMultiQuantileRegressor(
        alpha=alphas, quantile_levels=qlevels, scale_mode="spread_kernel", kernel_bandwidth=0.22
    ).calibrate(multiquantiles=Q_c, y=y_c)

    q_add = add.predict_quantiles(multiquantiles=Q_t)
    q_ms3 = ms3.predict_quantiles(multiquantiles=Q_t)
    q_sk = sk.predict_quantiles(multiquantiles=Q_t)

    for Qh in (q_ms3, q_sk):
        assert Qh.shape == Q_t.shape
        assert np.all(np.isfinite(Qh))
        assert np.all(np.diff(Qh, axis=1) >= -1e-12)
        cov90 = float(np.mean((y_t >= Qh[:, 0]) & (y_t <= Qh[:, -1])))
        assert abs(cov90 - 0.90) < 0.035

    # Both MS-MQCQR and SpreadKernel improve conditional coverage over plain additive CQR
    assert _cond_ce90(q_ms3) < _cond_ce90(q_add)
    assert _cond_ce90(q_sk) < _cond_ce90(q_add)
    assert ms3.spread_cuts_.size == 2

    # Pickle round-trip parity
    np.testing.assert_allclose(pickle.loads(pickle.dumps(ms3)).predict_quantiles(multiquantiles=Q_t[:50]), q_ms3[:50], atol=1e-12)
    np.testing.assert_allclose(pickle.loads(pickle.dumps(sk)).predict_quantiles(multiquantiles=Q_t[:50]), q_sk[:50], atol=1e-12)


def test_oof_external_tuning_keeps_full_calibration_set_and_validity():
    """Passing external OOF tuning predictions keeps 100% of D_cal untouched
    for split conformal calibration while preserving finite-sample validity."""
    rng = np.random.default_rng(123)
    qlevels = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    z = np.array([-1.645, -1.282, -0.674, 0.0, 0.674, 1.282, 1.645])
    alphas = (0.1, 0.2, 0.5)

    def _draw(n_pts):
        x = rng.normal(size=n_pts)
        sig = 0.3 + 1.5 * np.abs(x)
        y = np.sin(x) + sig * rng.normal(size=n_pts)
        Q = np.sin(x)[:, None] + (0.5 + 0.6 * np.abs(x))[:, None] * z[None, :]
        return Q, y

    Q_oof, y_oof = _draw(400)
    Q_cal, y_cal = _draw(200)
    Q_te, y_te = _draw(1000)

    mq_oof = pc.ConformalizedMultiQuantileRegressor(
        alpha=alphas, quantile_levels=qlevels, scale_mode="adaptive", monotonicity_mode="envelope"
    ).calibrate(multiquantiles=Q_cal, y=y_cal, tune_multiquantiles=Q_oof, tune_y=y_oof)

    # 100% of calibration set retained (no 30% split loss)
    assert mq_oof.calibration_scores_.shape == (200, len(alphas))
    Q_pred = mq_oof.predict_quantiles(multiquantiles=Q_te)
    assert np.all(np.diff(Q_pred, axis=1) >= -1e-12)
    cov90 = float(np.mean((y_te >= Q_pred[:, 0]) & (y_te <= Q_pred[:, -1])))
    assert cov90 >= 0.87

    # Validation guard: must pass both tune_multiquantiles and tune_y
    with pytest.raises(ValueError, match="tune_multiquantiles"):
        pc.ConformalizedMultiQuantileRegressor(
            alpha=alphas, quantile_levels=qlevels, scale_mode="adaptive"
        ).calibrate(multiquantiles=Q_cal, y=y_cal, tune_multiquantiles=Q_oof)


def test_strict_mondrian_and_cqr_m_and_postprocessing_containment():
    """Verify strict_mondrian returns +inf on under-populated strata, CQR-m runs cleanly,
    and envelope/rearrangement post-processing containment theorems hold pointwise."""
    rng = np.random.default_rng(7)
    qlevels = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    z = np.array([-1.645, -1.282, -0.674, 0.0, 0.674, 1.282, 1.645])
    alphas = (0.1, 0.2, 0.5)

    # 1. Strict Mondrian: tiny stratum (n_b < 1/0.1 - 1 = 9) must yield +inf correction
    Q_tune = rng.normal(size=(100, 7))
    Q_tune.sort(axis=1)
    y_tune = rng.normal(size=100)
    Q_cal = rng.normal(size=(15, 7))
    Q_cal.sort(axis=1)
    y_cal = rng.normal(size=15)
    ms_strict = pc.ConformalizedMultiQuantileRegressor(
        alpha=(0.1,),
        quantile_levels=qlevels,
        scale_mode="adaptive",
        n_spread_bins=3,
        strict_mondrian=True,
    ).calibrate(multiquantiles=Q_cal, y=y_cal, tune_multiquantiles=Q_tune, tune_y=y_tune)
    assert any(np.isinf(bp["corr_lo"][0]) for bp in ms_strict._bin_params)

    # 2. CQR-m mode produces valid non-crossing predictions
    n_c, n_t = 400, 600
    x = rng.normal(size=n_c + n_t)
    sig = 0.5 + np.abs(x)
    y = x + sig * rng.normal(size=n_c + n_t)
    Q = x[:, None] + (0.5 + 0.5 * np.abs(x))[:, None] * z[None, :]
    cqrm = pc.ConformalizedMultiQuantileRegressor(
        alpha=alphas, quantile_levels=qlevels, scale_mode="cqr_m", monotonicity_mode="envelope"
    ).calibrate(multiquantiles=Q[:n_c], y=y[:n_c])
    Q_m = cqrm.predict_quantiles(multiquantiles=Q[n_c:])
    assert np.all(np.isfinite(Q_m))
    assert np.all(np.diff(Q_m, axis=1) >= -1e-12)
    assert float(np.mean((y[n_c:] >= Q_m[:, 0]) & (y[n_c:] <= Q_m[:, -1]))) >= 0.87

    # 3. Pointwise containment: envelope encloses EVERY level; rearrange encloses OUTERMOST level
    raw_adj = pc.ConformalizedMultiQuantileRegressor(
        alpha=alphas, quantile_levels=qlevels, enforce_monotonicity=False
    ).calibrate(multiquantiles=Q[:n_c], y=y[:n_c]).predict_quantiles(multiquantiles=Q[n_c:])
    env_q = pc.ConformalizedMultiQuantileRegressor(
        alpha=alphas, quantile_levels=qlevels, enforce_monotonicity=True, monotonicity_mode="envelope"
    ).calibrate(multiquantiles=Q[:n_c], y=y[:n_c]).predict_quantiles(multiquantiles=Q[n_c:])
    sort_q = pc.ConformalizedMultiQuantileRegressor(
        alpha=alphas, quantile_levels=qlevels, enforce_monotonicity=True, monotonicity_mode="rearrange"
    ).calibrate(multiquantiles=Q[:n_c], y=y[:n_c]).predict_quantiles(multiquantiles=Q[n_c:])

    for lo_i, hi_i in ((0, 6), (1, 5), (2, 4)):
        assert np.all(env_q[:, lo_i] <= raw_adj[:, lo_i] + 1e-12)
        assert np.all(env_q[:, hi_i] >= raw_adj[:, hi_i] - 1e-12)
    assert np.all(sort_q[:, 0] <= raw_adj[:, 0] + 1e-12)
    assert np.all(sort_q[:, 6] >= raw_adj[:, 6] - 1e-12)

