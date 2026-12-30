"""Unit & Hypothesis property-based tests for pyconformal.multiview.

Covers:
- MultiviewConformalRegressor: all agg/sigma_mode variants ("none", "std",
  "iqr", "tuned_frozen_gap"), finite-sample marginal coverage >= 1 - alpha
  under exchangeability, monotone width in alpha, zero-variance / single-view
  eps guard (zero NaN/Inf), n=1 boundary (+inf interval), constant targets,
  tied scores, repeated fit() idempotency, atomic rollback on failed fit(),
  view_weights, and pyconformal.scoring evaluate() integration.
- MultiviewConformalClassifier: arithmetic & geometric pooling, LAC/APS/RAPS/SAPS,
  difficulty weighting ("none", "entropy", "jsd", "tuned_frozen_jsd"),
  inductive Venn-Abers calibration (binary K=2 and OvR multiclass K>2),
  finite-sample set coverage >= 1 - alpha, monotone set nesting in alpha,
  fixed-seed determinism, repeated fit() idempotency, and fail-closed validation.
- embedding_shift_diagnostic: exact permutation null (AUC ~ 0.50, high p-value,
  shift_detected=False) on exchangeable embeddings vs. AUC > 0.80 & low p-value
  on shifted halves (both low-dim primal and high-dim dual d > n), constant
  embeddings zero-NaN guard, fixed-seed determinism, and fail-closed validation.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

try:
    from hypothesis import given, settings
    from hypothesis import strategies as st
    _HAS_HYPOTHESIS = True
except ImportError:
    _HAS_HYPOTHESIS = False

import pyconformal
from pyconformal import (
    MultiviewConformalClassifier,
    MultiviewConformalRegressor,
    embedding_shift_diagnostic,
)
from pyconformal.scores import APS, LAC, RAPS


# ---------------------------------------------------------------------------
# MultiviewConformalRegressor tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("agg", ["mean", "median"])
@pytest.mark.parametrize("sigma_mode", ["none", "std", "iqr", "tuned_frozen_gap"])
def test_regressor_finite_sample_coverage_and_evaluate(agg, sigma_mode):
    rng = np.random.default_rng(101)
    n_cal, n_test, n_views = 400, 600, 8
    tuned_mask = np.array([True, True, True, True, False, False, False, False])

    # Heteroscedastic multiview synthetic DGP where disagreement tracks noise scale
    x_all = rng.uniform(0.0, 2.0, size=n_cal + n_test)
    noise_scale = 0.2 + 1.2 * x_all
    y_all = np.sin(2.0 * x_all) + rng.normal(0.0, noise_scale)

    # Tuned views overfit slightly differently from frozen views on hard points
    Y_views = np.empty((n_cal + n_test, n_views), dtype=np.float64)
    for v in range(n_views):
        bias = (0.35 * x_all) if tuned_mask[v] else (-0.25 * x_all)
        Y_views[:, v] = np.sin(2.0 * x_all) + bias + rng.normal(0.0, 0.4 * noise_scale)

    Yv_cal, y_cal = Y_views[:n_cal], y_all[:n_cal]
    Yv_te, y_te = Y_views[n_cal:], y_all[n_cal:]

    reg = MultiviewConformalRegressor(alpha=0.10, agg=agg, sigma_mode=sigma_mode, beta=1.0)
    reg.fit(Yv_cal, y_cal, tuned_mask=tuned_mask if sigma_mode == "tuned_frozen_gap" else None)

    lo, hi = reg.predict_interval(Yv_te)
    assert lo.shape == (n_test,) and hi.shape == (n_test,)
    assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))
    assert np.all(lo <= hi)

    cov = float(np.mean((y_te >= lo) & (y_te <= hi)))
    # Finite-sample guarantee >= 0.90; allow modest Monte Carlo margin for n_test=600
    assert cov >= 0.86, f"Coverage {cov:.3f} unexpectedly low for agg={agg}, sigma_mode={sigma_mode}"

    # Monotone width with decreasing alpha
    lo_50, hi_50 = reg.predict_interval(Yv_te, alpha=0.50)
    lo_95, hi_95 = reg.predict_interval(Yv_te, alpha=0.05)
    assert np.all((hi_50 - lo_50) <= (hi - lo) + 1e-12)
    assert np.all((hi - lo) <= (hi_95 - lo_95) + 1e-12)

    # Integrated pyconformal.scoring evaluate() check
    metrics = reg.evaluate(Yv_te, y_te, alpha=0.10)
    for key in ("coverage", "mean_width", "rmse", "mae", "crps", "wis", "mcb", "dsc", "uncertainty", "amce", "wsc"):
        assert key in metrics and np.isfinite(metrics[key]), f"Non-finite {key}: {metrics}"
    assert np.isclose(
        metrics["crps"],
        metrics["uncertainty"] + metrics["mcb"] - metrics["dsc"],
        atol=1e-9,
    )


def test_regressor_tuned_frozen_gap_tightens_heteroscedastic_intervals():
    """Verify tuned_frozen_gap adapts interval width and rescues hard-stratum conditional coverage."""
    rng = np.random.default_rng(2026)
    n_cal, n_test = 600, 600
    tuned_mask = np.array([True, True, True, True, False, False, False, False])
    hard = rng.binomial(1, 0.25, size=n_cal + n_test).astype(bool)
    sigma_true = np.where(hard, 3.0, 0.25)
    y = rng.normal(0.0, sigma_true)

    Y_views = np.zeros((n_cal + n_test, 8), dtype=np.float64)
    # On hard points tuned and frozen views diverge sharply; on easy points views have small dispersion
    for v in range(8):
        shift = np.where(hard, 1.5 if tuned_mask[v] else -1.5, 0.0)
        Y_views[:, v] = shift + rng.normal(0.0, 0.25, size=n_cal + n_test)

    cp_none = MultiviewConformalRegressor(alpha=0.1, sigma_mode="none").fit(Y_views[:n_cal], y[:n_cal])
    cp_gap = MultiviewConformalRegressor(alpha=0.1, sigma_mode="tuned_frozen_gap", beta=0.5, eps=0.05).fit(
        Y_views[:n_cal], y[:n_cal], tuned_mask=tuned_mask
    )

    lo_n, hi_n = cp_none.predict_interval(Y_views[n_cal:])
    lo_g, hi_g = cp_gap.predict_interval(Y_views[n_cal:])
    y_te = y[n_cal:]
    hard_te = hard[n_cal:]

    w_none = float(np.mean(hi_n - lo_n))
    w_gap = float(np.mean(hi_g - lo_g))
    cov_gap = float(np.mean((y_te >= lo_g) & (y_te <= hi_g)))
    cov_hard_none = float(np.mean((y_te[hard_te] >= lo_n[hard_te]) & (y_te[hard_te] <= hi_n[hard_te])))
    cov_hard_gap = float(np.mean((y_te[hard_te] >= lo_g[hard_te]) & (y_te[hard_te] <= hi_g[hard_te])))

    assert cov_gap >= 0.87
    assert cov_hard_none < 0.72, f"Baseline constant CP should undercover hard stratum ({cov_hard_none:.3f})"
    assert cov_hard_gap >= 0.84, f"tuned_frozen_gap should rescue hard-stratum coverage ({cov_hard_gap:.3f})"
    assert w_gap < w_none, f"Expected tuned_frozen_gap width ({w_gap:.3f}) < constant ({w_none:.3f})"


def test_regressor_edge_cases_n1_constant_zero_var_idempotent_and_fail_closed():
    # 1. n=1 -> finite-sample quantile for alpha=0.1 is +inf
    reg1 = MultiviewConformalRegressor(alpha=0.1, sigma_mode="std").fit([[1.0, 1.0, 1.0]], [1.5])
    lo1, hi1 = reg1.predict_interval([[2.0, 2.0, 2.0]])
    assert np.isneginf(lo1[0]) and np.isposinf(hi1[0])
    # For alpha=0.6 at n=1, ceil(2 * 0.4) = 1 <= 1 -> finite!
    lo1_f, hi1_f = reg1.predict_interval([[2.0, 2.0, 2.0]], alpha=0.6)
    assert np.isfinite(lo1_f[0]) and np.isfinite(hi1_f[0])

    # 2. Zero-variance identical views & single view (eps guard -> zero NaN/Inf)
    Yv_const = np.full((30, 4), 5.0)
    y_const = np.full(30, 5.0)
    for mode in ("none", "std", "iqr", "tuned_frozen_gap"):
        mask = np.array([True, True, False, False]) if mode == "tuned_frozen_gap" else None
        r = MultiviewConformalRegressor(alpha=0.1, sigma_mode=mode, eps=1e-6).fit(Yv_const, y_const, tuned_mask=mask)
        lo, hi = r.predict_interval(Yv_const)
        assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))
        np.testing.assert_allclose(lo, 5.0)
        np.testing.assert_allclose(hi, 5.0)

    # Single-view (n_views=1) with std/iqr
    r_single = MultiviewConformalRegressor(alpha=0.1, sigma_mode="std").fit(np.ones((25, 1)), np.ones(25))
    lo_s, hi_s = r_single.predict_interval(np.ones((5, 1)))
    assert np.all(np.isfinite(lo_s)) and np.all(np.isfinite(hi_s))

    # 3. Repeated fit() idempotency & atomic rollback on invalid fit()
    rng = np.random.default_rng(7)
    Yv = rng.normal(size=(40, 3))
    y = rng.normal(size=40)
    r = MultiviewConformalRegressor(alpha=0.1, sigma_mode="std", view_weights=[0.5, 0.3, 0.2])
    r.fit(Yv, y)
    q_first = r.q_hat_
    lo_first, hi_first = r.predict_interval(Yv)
    r.fit(Yv, y)
    assert r.q_hat_ == q_first
    lo_second, hi_second = r.predict_interval(Yv)
    np.testing.assert_array_equal(lo_first, lo_second)
    np.testing.assert_array_equal(hi_first, hi_second)

    # Failed refit must NOT corrupt fitted state
    Yv_bad = Yv.copy()
    Yv_bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        r.fit(Yv_bad, y)
    assert r.q_hat_ == q_first

    # 4. Fail-closed errors
    with pytest.raises(ValueError):
        MultiviewConformalRegressor(alpha=0.0)
    with pytest.raises(ValueError):
        MultiviewConformalRegressor(alpha=1.0)
    with pytest.raises(ValueError):
        MultiviewConformalRegressor(agg="harmonic")
    with pytest.raises(ValueError):
        MultiviewConformalRegressor(sigma_mode="bogus")
    with pytest.raises(ValueError):
        MultiviewConformalRegressor(eps=0.0)
    with pytest.raises(ValueError):
        MultiviewConformalRegressor(beta=-0.1)
    with pytest.raises(ValueError):
        MultiviewConformalRegressor(sigma_mode="tuned_frozen_gap").fit(Yv, y)  # missing tuned_mask
    with pytest.raises(ValueError):
        MultiviewConformalRegressor(sigma_mode="tuned_frozen_gap").fit(Yv, y, tuned_mask=[True, True, True])
    with pytest.raises(RuntimeError):
        MultiviewConformalRegressor().predict_interval(Yv)
    with pytest.raises(ValueError):
        r.predict_interval(rng.normal(size=(5, 4)))  # wrong n_views


# ---------------------------------------------------------------------------
# MultiviewConformalClassifier tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pooling", ["arithmetic", "geometric"])
@pytest.mark.parametrize("score_obj", [LAC(), APS(randomized=False), RAPS(penalty=0.05, k_reg=1, randomized=False)])
@pytest.mark.parametrize("diff_mode", ["none", "entropy", "jsd", "tuned_frozen_jsd"])
def test_classifier_multiview_coverage_and_nesting(pooling, score_obj, diff_mode):
    rng = np.random.default_rng(303)
    n_cal, n_test, n_views, n_classes = 300, 400, 6, 4
    tuned_mask = np.array([True, True, True, False, False, False])

    # Exchangeable synthetic logits -> multiview softmax probabilities
    logits_base = rng.normal(0.0, 1.8, size=(n_cal + n_test, n_classes))
    exp_b = np.exp(logits_base - np.max(logits_base, axis=1, keepdims=True))
    true_p = exp_b / exp_b.sum(axis=1, keepdims=True)
    y_all = np.array([rng.choice(n_classes, p=row) for row in true_p], dtype=np.int64)

    P_views = np.empty((n_cal + n_test, n_views, n_classes), dtype=np.float64)
    for v in range(n_views):
        l_v = logits_base + rng.normal(0.0, 0.35, size=(n_cal + n_test, n_classes))
        e_v = np.exp(l_v - np.max(l_v, axis=1, keepdims=True))
        P_views[:, v, :] = e_v / e_v.sum(axis=1, keepdims=True)

    clf = MultiviewConformalClassifier(
        alpha=0.10,
        pooling=pooling,
        score=score_obj,
        difficulty_weighting=diff_mode,
        difficulty_gamma=0.8,
        random_state=17,
    )
    mask = tuned_mask if diff_mode == "tuned_frozen_jsd" else None
    clf.fit(P_views[:n_cal], y_all[:n_cal], tuned_mask=mask)

    sets_90 = clf.predict_set(P_views[n_cal:], alpha=0.10)
    sets_50 = clf.predict_set(P_views[n_cal:], alpha=0.50)
    sets_95 = clf.predict_set(P_views[n_cal:], alpha=0.05)

    assert sets_90.shape == (n_test, n_classes) and sets_90.dtype == bool
    # Non-randomized scores guarantee strict nesting as alpha decreases
    assert np.all(sets_50 <= sets_90)
    assert np.all(sets_90 <= sets_95)

    cov = float(np.mean(sets_90[np.arange(n_test), y_all[n_cal:]]))
    assert cov >= 0.85, f"Coverage {cov:.3f} unexpectedly low ({pooling}, {score_obj}, {diff_mode})"

    ev = clf.evaluate(P_views[n_cal:], y_all[n_cal:])
    assert np.isfinite(ev["log_loss"]) and np.isfinite(ev["brier"])
    assert 0.0 <= ev["mean_disagreement"] <= 1.0 + 1e-12


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("va_merge", ["log", "brier"])
def test_classifier_venn_abers_calibration(n_classes, va_merge):
    rng = np.random.default_rng(404 + n_classes)
    n_cal, n_test, n_views = 250, 200, 4
    logits = rng.normal(0.0, 2.0, size=(n_cal + n_test, n_classes))
    e = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    true_p = e / e.sum(axis=1, keepdims=True)
    y = np.array([rng.choice(n_classes, p=row) for row in true_p], dtype=np.int64)

    # Deliberately overconfident view probabilities (temperature 0.3)
    P_views = np.empty((n_cal + n_test, n_views, n_classes), dtype=np.float64)
    for v in range(n_views):
        lv = (logits + rng.normal(0.0, 0.25, size=logits.shape)) / 0.3
        ev = np.exp(lv - np.max(lv, axis=1, keepdims=True))
        P_views[:, v, :] = ev / ev.sum(axis=1, keepdims=True)

    clf_raw = MultiviewConformalClassifier(alpha=0.1, score="lac", calibrate_proba="none").fit(
        P_views[:n_cal], y[:n_cal]
    )
    clf_va = MultiviewConformalClassifier(
        alpha=0.1, score="lac", calibrate_proba="venn_abers", va_merge=va_merge
    ).fit(P_views[:n_cal], y[:n_cal])

    p0, p1 = clf_va.predict_p0_p1(P_views[n_cal:])
    assert np.all(p0 <= p1 + 1e-12)
    assert np.all(p0 >= -1e-12) and np.all(p1 <= 1.0 + 1e-12)

    probs_va = clf_va.predict_proba(P_views[n_cal:])
    assert probs_va.shape == (n_test, n_classes)
    assert np.all(np.isfinite(probs_va))
    np.testing.assert_allclose(probs_va.sum(axis=1), 1.0, atol=1e-6)

    # Venn-Abers should substantially improve log loss on overconfident probabilities
    ev_raw = clf_raw.evaluate(P_views[n_cal:], y[n_cal:])
    ev_va = clf_va.evaluate(P_views[n_cal:], y[n_cal:])
    assert ev_va["log_loss"] < ev_raw["log_loss"]


def test_classifier_edge_cases_and_fail_closed():
    # n=1 -> all-True set for alpha=0.1
    P1 = np.array([[[0.7, 0.3], [0.6, 0.4]]])
    clf = MultiviewConformalClassifier(alpha=0.1, score=APS(randomized=False), classes=["cat", "dog"]).fit(P1, ["cat"])
    s1 = clf.predict_set(P1)
    assert np.all(s1)
    labels = clf.predict_labels(P1)
    assert list(labels[0]) == ["cat", "dog"]

    # Deterministic repeated fit() with integer random_state
    rng = np.random.default_rng(12)
    raw = rng.dirichlet([1.0, 1.0, 1.0], size=(40, 3))
    y = rng.integers(0, 3, size=40)
    c_a = MultiviewConformalClassifier(alpha=0.1, score="aps", random_state=99).fit(raw, y)
    s_a = c_a.predict_set(raw[:10])
    c_b = MultiviewConformalClassifier(alpha=0.1, score="aps", random_state=99).fit(raw, y)
    s_b = c_b.predict_set(raw[:10])
    np.testing.assert_array_equal(s_a, s_b)

    # Fail-closed validation
    with pytest.raises(ValueError):
        MultiviewConformalClassifier(pooling="bad")
    with pytest.raises(ValueError):
        MultiviewConformalClassifier(difficulty_weighting="bad")
    with pytest.raises(ValueError):
        MultiviewConformalClassifier(calibrate_proba="platt")
    with pytest.raises(RuntimeError):
        c_a.predict_p0_p1(raw[:5])  # calibrate_proba='none'
    bad_p = raw.copy()
    bad_p[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        c_a.fit(bad_p, y)
    bad_sum = raw.copy()
    bad_sum[0, 0, :] = [0.5, 0.5, 0.5]
    with pytest.raises(ValueError, match="sum to 1"):
        c_a.fit(bad_sum, y)


# ---------------------------------------------------------------------------
# embedding_shift_diagnostic tests
# ---------------------------------------------------------------------------


def test_embedding_shift_diagnostic_null_vs_shifted_primal_and_dual():
    rng = np.random.default_rng(20261226)

    # 1. Exchangeable null (primal d < n) -> AUC ~ 0.50, not shifted
    X_cal = rng.normal(0.0, 1.0, size=(120, 16))
    X_test_null = rng.normal(0.0, 1.0, size=(120, 16))
    res_null = embedding_shift_diagnostic(X_cal, X_test_null, n_splits=5, n_permutations=200, random_state=42)
    assert 0.35 <= res_null["auc"] <= 0.65
    assert 0.0 < res_null["p_value"] <= 1.0
    assert res_null["shift_detected"] is False
    assert res_null["warning"] is None
    assert 0.45 <= res_null["null_auc_mean"] <= 0.55

    # 2. Shifted halves (primal d < n) -> AUC > 0.80, p < 0.05, shift_detected=True
    shift = np.zeros(16)
    shift[:4] = 0.9
    X_test_shift = rng.normal(0.0, 1.0, size=(120, 16)) + shift
    res_shift = embedding_shift_diagnostic(X_cal, X_test_shift, n_splits=5, n_permutations=200, random_state=42)
    assert res_shift["auc"] > 0.80
    assert res_shift["p_value"] < 0.02
    assert res_shift["shift_detected"] is True
    assert isinstance(res_shift["warning"], str) and "shift" in res_shift["warning"].lower()

    # 3. High-dimensional dual Woodbury path (d = 512 > n = 120)
    Xc_hi = rng.normal(0.0, 1.0, size=(60, 512))
    Xt_hi_null = rng.normal(0.0, 1.0, size=(60, 512))
    res_hi_null = embedding_shift_diagnostic(Xc_hi, Xt_hi_null, n_splits=5, n_permutations=100, random_state=7)
    assert res_hi_null["shift_detected"] is False

    Xt_hi_shift = rng.normal(0.0, 1.0, size=(60, 512))
    Xt_hi_shift[:, :20] += 0.75
    res_hi_shift = embedding_shift_diagnostic(Xc_hi, Xt_hi_shift, n_splits=5, n_permutations=100, random_state=7)
    assert res_hi_shift["auc"] > 0.80
    assert res_hi_shift["p_value"] < 0.05
    assert res_hi_shift["shift_detected"] is True

    # 4. Fixed-seed determinism
    res_dup = embedding_shift_diagnostic(X_cal, X_test_shift, n_splits=5, n_permutations=200, random_state=42)
    assert res_dup == res_shift


def test_embedding_shift_diagnostic_edge_cases_and_fail_closed():
    # Constant embeddings -> zero NaN, AUC == 0.5, p == 1.0
    Z_c = np.ones((20, 8))
    Z_t = np.ones((20, 8))
    res_const = embedding_shift_diagnostic(Z_c, Z_t, n_splits=4, n_permutations=50, random_state=0)
    assert res_const["auc"] == 0.5
    assert res_const["p_value"] == 1.0
    assert res_const["shift_detected"] is False
    assert res_const["warning"] is None

    # Fail-closed errors
    rng = np.random.default_rng(1)
    A = rng.normal(size=(10, 4))
    B = rng.normal(size=(10, 4))
    with pytest.raises(ValueError, match="feature counts"):
        embedding_shift_diagnostic(A, rng.normal(size=(10, 5)))
    with pytest.raises(ValueError, match="at least 2"):
        embedding_shift_diagnostic(A[:1], B)
    with pytest.raises(ValueError, match="n_splits"):
        embedding_shift_diagnostic(A, B, n_splits=1)
    with pytest.raises(ValueError, match="exceed total"):
        embedding_shift_diagnostic(A, B, n_splits=25)
    bad = A.copy()
    bad[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        embedding_shift_diagnostic(bad, B)


# ---------------------------------------------------------------------------
# Hypothesis property-based fuzzing & exact finite-sample invariants
# ---------------------------------------------------------------------------


if _HAS_HYPOTHESIS:
    @settings(max_examples=40, deadline=None)
    @given(
        n_cal=st.integers(min_value=1, max_value=60),
        n_views=st.integers(min_value=2, max_value=8),
        alpha=st.floats(min_value=0.02, max_value=0.95, allow_nan=False, allow_infinity=False),
        agg=st.sampled_from(["mean", "median"]),
        sigma_mode=st.sampled_from(["none", "std", "iqr", "tuned_frozen_gap"]),
        seed=st.integers(min_value=0, max_value=10_000),
    )
    def test_hypothesis_regressor_invariants(n_cal, n_views, alpha, agg, sigma_mode, seed):
        rng = np.random.default_rng(seed)
        Yv_cal = rng.normal(0.0, 5.0, size=(n_cal, n_views))
        y_cal = rng.normal(0.0, 5.0, size=n_cal)
        Yv_te = rng.normal(0.0, 5.0, size=(10, n_views))
        mask = np.zeros(n_views, dtype=bool)
        mask[: max(1, n_views // 2)] = True

        reg = MultiviewConformalRegressor(alpha=alpha, agg=agg, sigma_mode=sigma_mode, eps=1e-6)
        reg.fit(Yv_cal, y_cal, tuned_mask=mask if sigma_mode == "tuned_frozen_gap" else None)
        lo, hi = reg.predict_interval(Yv_te)

        assert not np.any(np.isnan(lo)) and not np.any(np.isnan(hi))
        assert np.all(lo <= hi)

        alpha2 = max(0.005, alpha * 0.5)
        lo2, hi2 = reg.predict_interval(Yv_te, alpha=alpha2)
        assert np.all(lo2 <= lo + 1e-11)
        assert np.all(hi2 >= hi - 1e-11)

        lo_c, hi_c = reg.predict_interval(Yv_cal)
        cal_cov = float(np.mean((y_cal >= lo_c - 1e-11) & (y_cal <= hi_c + 1e-11)))
        if math.isfinite(reg.q_hat_):
            assert cal_cov >= (1.0 - alpha) - (1.0 / n_cal) - 1e-12
        else:
            assert cal_cov == 1.0

    @settings(max_examples=35, deadline=None)
    @given(
        n_cal=st.integers(min_value=1, max_value=50),
        n_views=st.integers(min_value=2, max_value=6),
        n_classes=st.integers(min_value=2, max_value=5),
        alpha=st.floats(min_value=0.05, max_value=0.90, allow_nan=False, allow_infinity=False),
        pooling=st.sampled_from(["arithmetic", "geometric"]),
        diff_mode=st.sampled_from(["none", "entropy", "jsd", "tuned_frozen_jsd"]),
        seed=st.integers(min_value=0, max_value=10_000),
    )
    def test_hypothesis_classifier_invariants(n_cal, n_views, n_classes, alpha, pooling, diff_mode, seed):
        rng = np.random.default_rng(seed)
        P_cal = rng.dirichlet(np.ones(n_classes), size=(n_cal, n_views))
        y_cal = rng.integers(0, n_classes, size=n_cal)
        P_te = rng.dirichlet(np.ones(n_classes), size=(8, n_views))
        mask = np.zeros(n_views, dtype=bool)
        mask[: max(1, n_views // 2)] = True

        clf = MultiviewConformalClassifier(
            alpha=alpha,
            pooling=pooling,
            score=APS(randomized=False),
            difficulty_weighting=diff_mode,
            random_state=seed,
        )
        clf.fit(P_cal, y_cal, tuned_mask=mask if diff_mode == "tuned_frozen_jsd" else None)
        sets = clf.predict_set(P_te)
        assert sets.shape == (8, n_classes) and sets.dtype == bool

        alpha_tight = max(0.01, alpha * 0.5)
        sets_tight = clf.predict_set(P_te, alpha=alpha_tight)
        assert np.all(sets <= sets_tight)

        probs = clf.predict_proba(P_te)
        assert np.all(np.isfinite(probs)) and np.all(probs >= -1e-12) and np.all(probs <= 1.0 + 1e-12)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)

    @settings(max_examples=25, deadline=None)
    @given(
        n_cal=st.integers(min_value=6, max_value=40),
        n_test=st.integers(min_value=6, max_value=40),
        d=st.integers(min_value=1, max_value=24),
        n_splits=st.integers(min_value=2, max_value=5),
        seed=st.integers(min_value=0, max_value=10_000),
    )
    def test_hypothesis_embedding_shift_invariants(n_cal, n_test, d, n_splits, seed):
        rng = np.random.default_rng(seed)
        Xc = rng.normal(0.0, 1.0, size=(n_cal, d))
        Xt = rng.normal(0.0, 1.0, size=(n_test, d))
        res = embedding_shift_diagnostic(Xc, Xt, n_splits=n_splits, n_permutations=25, random_state=seed)
        assert 0.0 <= res["auc"] <= 1.0
        assert (1.0 / 26.0) - 1e-12 <= res["p_value"] <= 1.0
        assert isinstance(res["shift_detected"], bool)
        assert (res["warning"] is not None) == res["shift_detected"]
        assert res["n_cal"] == n_cal and res["n_test"] == n_test and res["n_features"] == d


def test_embedding_shift_score_memorization_and_score_only():
    """Verify score-memorization check catches P(Y|Z) shift when marginal P(Z) is identical."""
    rng = np.random.default_rng(42)
    # Identical marginal embeddings (zero P(Z) shift)
    X_cal = rng.normal(0.0, 1.0, size=(300, 16))
    X_test = rng.normal(0.0, 1.0, size=(300, 16))
    # Memorized calibration scores are smaller than held-out test scores
    s_cal = rng.exponential(scale=0.6, size=300)
    s_test = rng.exponential(scale=1.1, size=300)

    res = embedding_shift_diagnostic(
        X_cal, X_test, scores_cal=s_cal, scores_test=s_test, n_permutations=100, random_state=7
    )
    assert not res["embedding_shift_detected"]
    assert res["score_shift_detected"]
    assert res["shift_detected"]
    assert res["shift_type"] == "score_memorization"
    assert res["score_shift_auc"] > 0.60
    assert res["score_shift_p_value"] < 0.05
    assert res["warning"] is not None and "memorization" in res["warning"].lower()

    # Score-only mode (X_cal=None, X_test=None)
    res_only = embedding_shift_diagnostic(
        scores_cal=s_cal, scores_test=s_test, n_permutations=100, random_state=7
    )
    assert res_only["score_shift_detected"] and res_only["shift_detected"]
    assert res_only["n_features"] == 0

    # Null case: exchangeable scores should not flag
    s_null_c = rng.exponential(scale=1.0, size=150)
    s_null_t = rng.exponential(scale=1.0, size=150)
    res_null = embedding_shift_diagnostic(
        scores_cal=s_null_c, scores_test=s_null_t, n_permutations=100, random_state=9
    )
    assert not res_null["score_shift_detected"]
    assert res_null["shift_type"] == "none"

    # Fail-closed validation
    with pytest.raises(ValueError):
        embedding_shift_diagnostic()
    with pytest.raises(ValueError):
        embedding_shift_diagnostic(X_cal, X_test, scores_cal=s_cal)
    with pytest.raises(ValueError):
        embedding_shift_diagnostic(X_cal, X_test, scores_cal=s_cal[:10], scores_test=s_test)


def test_top_level_package_exports():
    assert pyconformal.MultiviewConformalRegressor is MultiviewConformalRegressor
    assert pyconformal.MultiviewConformalClassifier is MultiviewConformalClassifier
    assert pyconformal.embedding_shift_diagnostic is embedding_shift_diagnostic
