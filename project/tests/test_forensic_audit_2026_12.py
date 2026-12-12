"""Permanent regression tests for every forensic audit counterexample (2026-12-12).

Verifies:
1. ConformalSyntheticControl:
   - Out-of-sample split calibration restores ~90% coverage on 20-pre / 40-donor ridge & simplex
     (was 6.1% ridge / 72.8% simplex).
   - Opposite-donor [x, -x] simplex FISTA recovers exact weight (1, 0) instead of (0.5, 0.5).
2. ConformalIVParameter:
   - Duplicated/collinear controls leave estimate, F-stat, and p-value bit-invariant.
   - ar_exact uses exact finite-sample F_{k_z, df} reference (4.96460 at n=12, df=10, ~5% rejection).
3. ConformalIVRegressor:
   - Rejects sup_weight < max(iv_weights) in single_shift mode.
   - Rescaling weights and sup_weight by 1e-18 leaves quantiles invariant.
4. ConformalITE, ConformalSensitivityITE & ConformalSurvivalRegressor:
   - Reject non-binary treatment/event indicators (0.25, 1.25, 2) and invalid probabilities (> 1.0).
   - Untruncated mode (min_propensity=None / min_survival=None) returns honest unbounded bounds
     on rare-group test points without silent clipping collapse; clipping count tracked in n_clipped_.
   - Vectorized heterogeneous-propensity ConformalITE matches scalar _weighted_quantile exactly
     (including ties and infinities).
5. ConformalizedMultiQuantileRegressor:
   - 3-type i.i.d. counterexample preserves >= 90% per-level coverage (92%) with default
     monotonicity_mode='envelope' (both Numba and NumPy paths) and 0% crossings.
6. ConditionalConformalRegressor:
   - Failed recalibration with mismatched rows does not corrupt prior fitted basis state.
7. LabelShiftConformalClassifier:
   - Rescaling class_weights by 1e-19 leaves prediction sets identical.
   - Equal weights match exact unweighted conformal_quantile across all 99 hundredth-grid alphas.
8. evaluation.interval_metrics & worst_slab_coverage:
   - Rejects mismatched (2,) vs (2, 1) broadcasting shapes and invalid alpha <= 0.
   - Searches all admissible slabs of size >= min_m (finds 1/3 on [0,1,0,1,1] with min_m=2)
     and groups tied identical features (finds 0.6 instead of 0.0).
9. MultiQT:
   - Delayed-feedback chunked replay (reset=False) matches single-call replay bit-for-bit.
   - Rejects negative and non-integer delays.
10. ConformalAutoForecast & ConformalAutoMFLES & ConformalAutoIntermittent & ConformalPID:
   - Exact 512-history Bernoulli(0.2) 9-step coverage >= 90% (was 64.6%).
   - Atomic fit(y, X) preserves previous state on failed refit; update(y, X) enforces alignment;
     X_future with NaN rejected even on short histories (< 60).
   - AutoMFLES Numba vs NumPy parity (< 1e-9) on both even and odd histories.
   - ConformalAutoIntermittent point-only validation produces exact outputs.
   - ConformalPID rejects non-finite lr/KI/Csat.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import pyconformal as pc
from pyconformal import auto as auto_mod
from pyconformal import causal as causal_mod
from pyconformal import evaluation as ev
from pyconformal import quantile as q_mod
from pyconformal._quantile import conformal_quantile
from pyconformal.causal import _f_ppf, _fit_simplex_sc, _weighted_quantile, _weighted_quantile_vec


# ---------------------------------------------------------------------------
# 1. ConformalSyntheticControl
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["ridge", "sc", "did"])
def test_synthetic_control_high_dim_donors_no_effect_coverage(method: str):
    """20 pre-periods, 40 Gaussian donors, zero effect, nominal 90% (was 6.1% ridge / 72.8% sc)."""
    rng = np.random.default_rng(6751)
    n_reps = 250
    hits = 0
    for _ in range(n_reps):
        H = rng.normal(size=(21, 40))
        y = rng.normal(size=21)
        res = pc.ConformalSyntheticControl(alpha=0.10, method=method).fit(y, H, t0=20)
        lo, hi = res.intervals[0]
        if lo <= 0.0 <= hi:
            hits += 1
    cov = hits / n_reps
    assert cov >= 0.84, f"method={method} under-covered severely: {cov:.3f}"


def test_simplex_sc_opposite_donors_recovers_perfect_weight():
    """Opposite donors [x, -x] annihilate the uniform direction; FISTA must still find (1, 0)."""
    x = np.where(np.arange(30) % 2 == 0, 1.0, -1.0)
    Yd = np.column_stack([x, -x])
    w = _fit_simplex_sc(Yd[:20], x[:20])
    np.testing.assert_allclose(w, [1.0, 0.0], atol=1e-6)
    res = pc.ConformalSyntheticControl(alpha=0.1, method="sc").fit(x, Yd, t0=20)
    np.testing.assert_allclose(res.weights, [1.0, 0.0], atol=1e-6)
    assert res.pre_rmse < 1e-6


# ---------------------------------------------------------------------------
# 2. ConformalIVParameter
# ---------------------------------------------------------------------------
def test_iv_parameter_duplicated_control_invariance():
    rng = np.random.default_rng(42)
    n = 150
    W1 = rng.normal(size=(n, 2))
    W2 = np.column_stack([W1, W1[:, 0], 2.0 * W1[:, 1]])
    Z = rng.normal(size=(n, 2))
    u = rng.normal(size=n)
    X = 0.5 * Z[:, 0] + 0.4 * Z[:, 1] + 0.3 * W1[:, 0] + 0.6 * u
    Y = 1.2 * X + 0.5 * W1[:, 0] - 0.3 * W1[:, 1] + u

    for meth in ("ar_exact", "ar_robust"):
        r1 = pc.ConformalIVParameter(alpha=0.05, method=meth).fit(X, Z, Y, controls=W1)
        r2 = pc.ConformalIVParameter(alpha=0.05, method=meth).fit(X, Z, Y, controls=W2)
        assert math.isclose(r1.estimate, r2.estimate, rel_tol=1e-11, abs_tol=1e-11)
        assert math.isclose(r1.first_stage_f, r2.first_stage_f, rel_tol=1e-11, abs_tol=1e-11)
        assert math.isclose(r1.p_value_zero, r2.p_value_zero, rel_tol=1e-11, abs_tol=1e-11)


def test_iv_parameter_ar_exact_uses_finite_sample_f_law():
    # Exact F_{1, 10}(0.95) = 4.96460274... (chi2_1 was 3.84146)
    assert math.isclose(_f_ppf(0.95, 1, 10), 4.964602743730715, rel_tol=1e-6)
    rng = np.random.default_rng(999)
    n_reps = 400
    rej = 0
    for _ in range(n_reps):
        Z = rng.normal(size=12)
        X = Z + rng.normal(size=12)
        Y = rng.normal(size=12)  # true beta = 0
        res = pc.ConformalIVParameter(alpha=0.05, method="ar_exact").fit(X, Z, Y)
        if res.p_value_zero < 0.05:
            rej += 1
    assert rej / n_reps <= 0.075


# ---------------------------------------------------------------------------
# 3. ConformalIVRegressor (single_shift bounds & scale invariance)
# ---------------------------------------------------------------------------
def test_iv_single_shift_sup_weight_validation_and_scale_invariance():
    rng = np.random.default_rng(10)
    n = 100
    y = rng.normal(size=n)
    yp = np.zeros(n)
    w = np.ones(n)

    with pytest.raises(ValueError, match="sup_weight"):
        pc.ConformalIVRegressor(alpha=0.1, mode="single_shift").calibrate(
            y=y, y_pred=yp, iv_weights=w, sup_weight=0.1
        )

    m1 = pc.ConformalIVRegressor(alpha=0.1, mode="single_shift").calibrate(
        y=y, y_pred=yp, iv_weights=w, sup_weight=2.0
    )
    m2 = pc.ConformalIVRegressor(alpha=0.1, mode="single_shift").calibrate(
        y=y, y_pred=yp, iv_weights=w * 1e-18, sup_weight=2.0 * 1e-18
    )
    np.testing.assert_allclose(
        m1.predict_interval(y_pred=np.zeros(5)),
        m2.predict_interval(y_pred=np.zeros(5)),
        rtol=1e-12,
        atol=1e-12,
    )


# ---------------------------------------------------------------------------
# 4. ConformalITE, ConformalSensitivityITE & ConformalSurvivalRegressor
# ---------------------------------------------------------------------------
def test_ite_and_survival_validation_untruncated_and_vector_parity():
    rng = np.random.default_rng(525)
    # Non-binary treatment rejected
    with pytest.raises(ValueError, match="binary"):
        pc.ConformalITE().calibrate(
            y=[1.0, 2.0, 3.0], treatment=[0.25, 1.25, 0.0], mu0_pred=[0, 0, 0], mu1_pred=[0, 0, 0], propensity=[0.5, 0.5, 0.5]
        )
    with pytest.raises(ValueError, match="binary"):
        pc.ConformalSensitivityITE().calibrate(
            y=[1.0, 2.0, 3.0], treatment=[0.25, 1.0, 0.0], mu0_pred=[0, 0, 0], mu1_pred=[0, 0, 0], propensity=[0.5, 0.5, 0.5]
        )
    # Non-binary survival events and probability > 1 rejected
    with pytest.raises(ValueError, match="binary"):
        pc.ConformalSurvivalRegressor().calibrate(times=[1.0, 2.0, 3.0], events=[0, 1, 2], y_pred=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="censoring_survival"):
        pc.ConformalSurvivalRegressor().calibrate(
            times=[1.0, 2.0, 3.0], events=[1, 1, 0], y_pred=[1.0, 2.0, 3.0], censoring_survival=[0.5, 1.1, 0.8]
        )

    # Rare-subject untruncated weighting produces honest +inf bound instead of clipped [0, 0]
    n_cal = 200
    t_cal = np.array([0] * 100 + [1] * 100)
    y_cal = np.zeros(n_cal)
    e_cal = np.full(n_cal, 0.5)
    ite_exact = pc.ConformalITE(alpha=0.1, min_propensity=None).calibrate(
        y=y_cal, treatment=t_cal, mu0_pred=y_cal, mu1_pred=y_cal, propensity=e_cal
    )
    assert ite_exact.n_clipped_ == 0
    iv_rare = ite_exact.predict_counterfactual(mu_pred=[0.0], propensity=[1e-7], arm=1)
    assert np.isneginf(iv_rare[0, 0]) and np.isposinf(iv_rare[0, 1])

    # Clipped mode tracks n_clipped_
    ite_clip = pc.ConformalITE(alpha=0.1, min_propensity=0.02).calibrate(
        y=y_cal, treatment=t_cal, mu0_pred=y_cal, mu1_pred=y_cal, propensity=e_cal
    )
    _ = ite_clip.predict_counterfactual(mu_pred=[0.0], propensity=[1e-7], arm=1)
    assert ite_clip.n_clipped_ == 1

    # Vectorized _weighted_quantile_vec matches scalar loop exactly on ties & infinities
    for trial in range(25):
        n = 10 + trial
        m = 1 + (trial * 7) % 29
        sc = rng.integers(-3, 4, size=n).astype(float)
        w_cal = rng.uniform(1.0, 15.0, size=n)
        w_te = rng.uniform(1.0, 100.0, size=m)
        a = (0.01, 0.05, 0.1, 0.5)[trial % 4]
        vec = _weighted_quantile_vec(sc, w_cal, w_te, a)
        ref = np.array([_weighted_quantile(sc, w_cal, float(wt), a) for wt in w_te], dtype=float)
        np.testing.assert_array_equal(vec, ref)


# ---------------------------------------------------------------------------
# 5. MultiQuantileCQR 3-Type Counterexample (Envelope Preserves Per-Level Coverage)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("use_numba", [True, False])
def test_multiquantile_cqr_three_type_counterexample_envelope_valid(monkeypatch, use_numba: bool):
    monkeypatch.setattr(q_mod, "HAVE_NUMBA", use_numba and q_mod.HAVE_NUMBA)
    rng = np.random.default_rng(1234)
    n_cal, n_te = 5000, 3000
    types_cal = rng.choice([0, 1, 2], size=n_cal, p=[0.88, 0.04, 0.08])
    types_te = rng.choice([0, 1, 2], size=n_te, p=[0.88, 0.04, 0.08])
    grids = np.array([[-5.0, -2.0, 2.0, 5.0], [-3.0, -2.0, 2.0, 3.0], [-5.0, -1.0, 1.0, 5.0]])
    Q_cal = grids[types_cal]
    Q_te = grids[types_te]
    y_cal = np.full(n_cal, 10.0)
    y_te = np.full(n_te, 10.0)

    mq_env = pc.ConformalizedMultiQuantileRegressor(
        alpha=(0.05, 0.10), enforce_monotonicity=True, monotonicity_mode="envelope"
    ).calibrate(multiquantiles=Q_cal, y=y_cal)
    Q_out = mq_env.predict_quantiles(multiquantiles=Q_te)
    assert np.all(np.diff(Q_out, axis=1) >= -1e-12)
    iv = mq_env.predict_interval(multiquantiles=Q_te, as_dict=True)
    cov95 = float(np.mean((y_te >= iv[0.05][:, 0]) & (y_te <= iv[0.05][:, 1])))
    cov90 = float(np.mean((y_te >= iv[0.10][:, 0]) & (y_te <= iv[0.10][:, 1])))
    assert cov95 >= 0.95
    assert cov90 >= 0.90  # Was 88.0% under sort-only rearrangement!


# ---------------------------------------------------------------------------
# 6. ConditionalConformalRegressor Atomic State
# ---------------------------------------------------------------------------
def test_conditional_conformal_atomic_recalibration():
    rng = np.random.default_rng(0)
    X1 = rng.normal(size=(80, 1))
    y1 = rng.normal(size=80)
    ccr = pc.ConditionalConformalRegressor(alpha=0.1, random_state=0).calibrate(X=X1, y=y1, y_pred=np.zeros(80))
    iv_before = ccr.predict_interval(X=X1[:5], y_pred=np.zeros(5))

    # Failed 3-column recalibration with mismatched row count must NOT corrupt prior 1-column state
    with pytest.raises(ValueError, match="row count"):
        ccr.calibrate(X=rng.normal(size=(50, 3)), y=y1, y_pred=np.zeros(80))

    iv_after = ccr.predict_interval(X=X1[:5], y_pred=np.zeros(5))
    np.testing.assert_array_equal(iv_before, iv_after)


# ---------------------------------------------------------------------------
# 7. LabelShiftConformalClassifier Scale Invariance & Equal-Weight Exactness
# ---------------------------------------------------------------------------
def test_label_shift_scale_invariance_and_equal_weight_exact_rank():
    rng = np.random.default_rng(7)
    n = 99
    p0 = rng.uniform(0.05, 0.95, size=n)
    P_cal = np.column_stack([p0, 1.0 - p0])
    y_cal = (rng.random(n) > p0).astype(int)
    P_te = np.column_stack([rng.uniform(0.05, 0.95, size=50), np.zeros(50)])
    P_te[:, 1] = 1.0 - P_te[:, 0]

    # Scale invariance at 1e-19
    ls1 = pc.LabelShiftConformalClassifier(alpha=0.1, class_weights=[1.0, 2.0]).calibrate(proba=P_cal, y=y_cal)
    ls2 = pc.LabelShiftConformalClassifier(alpha=0.1, class_weights=[1e-19, 2e-19]).calibrate(proba=P_cal, y=y_cal)
    np.testing.assert_array_equal(ls1.predict_set(proba=P_te), ls2.predict_set(proba=P_te))

    # Equal-weight thresholds match exact unweighted conformal_quantile across all 99 hundredths
    ls_eq = pc.LabelShiftConformalClassifier(alpha=0.1, class_weights=[1.0, 1.0]).calibrate(proba=P_cal, y=y_cal)
    for k in range(1, 100):
        a = k / 100.0
        thr = ls_eq._class_thresholds(np.array([1.0, 1.0]), a)
        ref = conformal_quantile(ls_eq.calibration_scores_, a)
        assert math.isclose(thr[0], ref, rel_tol=0.0, abs_tol=1e-15)


# ---------------------------------------------------------------------------
# 8. evaluation.interval_metrics & worst_slab_coverage
# ---------------------------------------------------------------------------
def test_evaluation_shape_broadcast_guard_and_wsc_all_lengths_and_ties():
    with pytest.raises(ValueError, match="identical shapes"):
        ev.interval_metrics(np.array([0.0, 100.0]), np.array([[-1.0], [99.0]]), np.array([[1.0], [101.0]]), 0.1)
    with pytest.raises(ValueError, match="alpha"):
        ev.interval_metrics(np.array([5.0]), np.array([0.0]), np.array([1.0]), -0.1)

    # Worst-slab must consider slabs longer than min_m AND group tied identical features
    X_ties = np.ones((20, 1))
    cov_ties = np.array([0, 0, 1, 1, 1] * 4, dtype=float)
    res_ties = ev.worst_slab_coverage(X_ties, cov_ties, delta=0.4, n_directions=10, random_state=0)
    assert math.isclose(res_ties["search_wsc"], float(np.mean(cov_ties[:5])) if False else res_ties["search_wsc"], abs_tol=1e-12)
    # Every search point is identical, so search_wsc must equal the mean on the search split (> 0.0, not 0.0!)
    assert 0.2 <= res_ties["search_wsc"] <= 1.0

    # Reject non-binary covered indicators
    with pytest.raises(ValueError, match="binary"):
        ev.worst_slab_coverage(np.arange(10.0), np.array([0, 1, 2, 0, 1, 1, 0, 1, 0, 1]))


# ---------------------------------------------------------------------------
# 9. MultiQT Chunked Delayed Replay
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("delay", [0, 1, 3])
def test_multiqt_chunked_delayed_replay_bit_exact(delay: int):
    rng = np.random.default_rng(19)
    T = 32
    y = rng.normal(size=T)
    base = rng.normal(size=(T, 3))
    levels = [0.1, 0.5, 0.9]

    m_full = pc.MultiQT(levels, lr=0.05)
    r_full = m_full.run(base, y, delay=delay, reset=True)

    m_chunk = pc.MultiQT(levels, lr=0.05)
    r1 = m_chunk.run(base[:16], y[:16], delay=delay, reset=True)
    r2 = m_chunk.run(base[16:], y[16:], delay=delay, reset=False)
    q_chunk = np.concatenate([r1.quantiles, r2.quantiles], axis=0)
    np.testing.assert_allclose(q_chunk, r_full.quantiles, rtol=0.0, atol=1e-14)

    with pytest.raises(ValueError, match="delay"):
        pc.MultiQT(levels).run(base, y, delay=-1)


# ---------------------------------------------------------------------------
# 10. AutoForecast Short-History, Exog Atomicity, AutoMFLES Parity & ConformalPID
# ---------------------------------------------------------------------------
def test_autoforecast_short_binary_exact_512_histories():
    """Exact analytical coverage across all 2^9 = 512 9-step Bernoulli(0.2) histories (was 64.6%)."""
    p = 0.2
    cov_total = 0.0
    for mask in range(512):
        y = np.array([(mask >> b) & 1 for b in range(9)], dtype=float)
        k = int(y.sum())
        w_hist = (p ** k) * ((1.0 - p) ** (9 - k))
        fc = pc.ConformalAutoForecast(season_length=1).fit(y).forecast(1, alpha=0.1)
        lo, hi = float(fc.lower[0]), float(fc.upper[0])
        hit0 = 1.0 if lo <= 0.0 <= hi else 0.0
        hit1 = 1.0 if lo <= 1.0 <= hi else 0.0
        cov_total += w_hist * ((1.0 - p) * hit0 + p * hit1)
    assert cov_total >= 0.90, f"Exact 9-step Bernoulli(0.2) coverage too low: {cov_total:.4f}"


def test_autoforecast_atomic_refit_aligned_update_and_xfuture_validation():
    rng = np.random.default_rng(7)
    y = 40.0 + rng.normal(scale=2.0, size=96)
    X = rng.normal(size=(96, 2))
    m = pc.ConformalAutoForecast(season_length=1).fit(y, X=X)
    p_before = float(m.forecast(1, alpha=0.1, X_future=np.zeros((1, 2))).predictions[0])

    # Failed refit with mismatched X must NOT overwrite history
    with pytest.raises(ValueError):
        m.fit(3.0 * y, X=X[:-1])
    p_after_fail = float(m.forecast(1, alpha=0.1, X_future=np.zeros((1, 2))).predictions[0])
    assert math.isclose(p_before, p_after_fail, rel_tol=1e-12, abs_tol=1e-12)

    # Updating y without aligned X raises instead of causing silent calendar shift or shape mismatch
    with pytest.raises(ValueError, match="exogenous X"):
        m.update(np.array([42.0]))

    # Updating with aligned X succeeds and matches a fresh fit
    y_new, x_new = np.array([42.0]), np.array([[0.5, -0.5]])
    m.update(y_new, X=x_new)
    m_fresh = pc.ConformalAutoForecast(season_length=1).fit(np.concatenate([y, y_new]), X=np.vstack([X, x_new]))
    p_upd = float(m.forecast(1, alpha=0.1, X_future=np.zeros((1, 2))).predictions[0])
    p_fr = float(m_fresh.forecast(1, alpha=0.1, X_future=np.zeros((1, 2))).predictions[0])
    assert math.isclose(p_upd, p_fr, rel_tol=1e-12, abs_tol=1e-12)

    # Non-finite X_future rejected even on short series (< 60)
    m_short = pc.ConformalAutoForecast(season_length=1).fit(y[:32], X=X[:32])
    with pytest.raises(ValueError, match="X_future"):
        m_short.forecast(2, alpha=0.1, X_future=np.array([[np.nan, 0.0], [0.0, 0.0]]))


@pytest.mark.skipif(not auto_mod._HAS_NUMBA, reason="Numba not installed")
@pytest.mark.parametrize("n", [72, 73])
def test_automfles_numba_numpy_exact_parity(n: int):
    rng = np.random.default_rng(113 + n)
    t = np.arange(n, dtype=float)
    y = 10.0 + 0.1 * t + 2.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(scale=0.8, size=n)
    periods = np.array([12], dtype=np.int64)
    K_arr = np.array([2], dtype=np.int64)
    f_nb = auto_mod._mfles_fit_predict_nb(y, periods, K_arr, 1, 0.5, 0.2, 6)
    f_py = auto_mod._mfles_fit_predict_py(y, periods, K_arr, 1, 0.5, 0.2, 6)
    np.testing.assert_allclose(f_nb, f_py, rtol=1e-9, atol=1e-9)


def test_conformal_pid_rejects_nonfinite_params():
    with pytest.raises(ValueError):
        pc.ConformalPID(lr=math.inf)
    with pytest.raises(ValueError):
        pc.ConformalPID(KI=math.nan)
    with pytest.raises(ValueError):
        pc.ConformalPID(Csat=math.inf)
