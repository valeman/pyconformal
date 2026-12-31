"""Unit & Hypothesis tests for multiview/scale-normalized panel and online multiview forecasting.

Covers:
- WeightedTQA & PanelPredictiveSystem with sigma_cal/sigma_target and y_views_cal/y_views_target:
  * Exact identity with unit scales vs unnormalized baseline
  * Proposition 5.5 revealed-round guarantee preserved in standardized space
  * Non-crossing quantiles & exact lower-bound clamping/freezing under scaling
  * Heteroscedastic panel improvement over raw unnormalized panel
  * All agg ("median", "mean", "trimmed_mean") and sigma_mode variants
  * Fail-closed validation (non-positive/NaN sigma, shape mismatches, missing tuned_mask)
- OnlineMultiviewConformalRegressor:
  * Strict horizon-h counterfactual causality (mutating y[t:] cannot alter predictions at <= t + h - 1)
  * Divergent/exploding-view immunity for median, trimmed_mean, hedge, top_k_hedge
  * Streaming (start/predict_step/update_step) vs batch run() bitwise identity
  * All agg, sigma_mode, method, signed variants + coverage & evaluate()
  * Edge cases (T=1, V=1, constant views, repeated run idempotency) & Hypothesis fuzzing
"""

from __future__ import annotations

import numpy as np
import pytest

try:
    from hypothesis import given, settings
    from hypothesis import strategies as st

    _HAS_HYPOTHESIS = True
except ImportError:
    _HAS_HYPOTHESIS = False

from pyconformal import (
    OnlineMultiviewConformalRegressor,
    OnlineMultiviewResult,
    PanelPredictiveSystem,
    WeightedTQA,
)


# ---------------------------------------------------------------------------
# Panel scale-normalization & multiview tests
# ---------------------------------------------------------------------------


def test_panel_unit_scales_match_unnormalized_exactly():
    rng = np.random.default_rng(7)
    T, N, M, d = 30, 40, 8, 3
    Pc = rng.normal(size=(T, N))
    Yc = Pc + rng.normal(size=(T, N))
    Pt = rng.normal(size=(T, M))
    Yt = Pt + rng.normal(size=(T, M))
    Xc = rng.normal(size=(T, N, d))
    Xt = rng.normal(size=(T, M, d))
    R = rng.random((T, M)) < 0.6

    # WeightedTQA identity
    r_raw = WeightedTQA(alpha=0.1, bandwidth=0.6, gamma=0.02, finite=True).run(
        y_pred_cal=Pc, y_cal=Yc, y_pred_target=Pt, y_target=Yt, X_cal=Xc, X_target=Xt, revealed=R
    )
    r_unit = WeightedTQA(alpha=0.1, bandwidth=0.6, gamma=0.02, finite=True).run(
        y_pred_cal=Pc,
        y_cal=Yc,
        y_pred_target=Pt,
        y_target=Yt,
        X_cal=Xc,
        X_target=Xt,
        revealed=R,
        sigma_cal=np.ones((T, N)),
        sigma_target=np.ones((T, M)),
    )
    assert np.allclose(r_raw.thresholds, r_unit.thresholds, atol=1e-12)
    assert np.allclose(r_raw.intervals, r_unit.intervals, atol=1e-12)
    assert np.array_equal(r_raw.covered, r_unit.covered)

    # PanelPredictiveSystem identity (with lower=0.0)
    Pc_pos = np.abs(Pc) + 1.0
    Yc_pos = np.maximum(Pc_pos + rng.normal(size=(T, N)), 0.0)
    Pt_pos = np.abs(Pt) + 1.0
    Yt_pos = np.maximum(Pt_pos + rng.normal(size=(T, M)), 0.0)

    p_raw = PanelPredictiveSystem(bandwidth=0.6).run(
        y_pred_cal=Pc_pos,
        y_cal=Yc_pos,
        y_pred_target=Pt_pos,
        y_target=Yt_pos,
        X_cal=Xc,
        X_target=Xt,
        revealed=R,
        lower=0.0,
    )
    p_unit = PanelPredictiveSystem(bandwidth=0.6).run(
        y_pred_cal=Pc_pos,
        y_cal=Yc_pos,
        y_pred_target=Pt_pos,
        y_target=Yt_pos,
        X_cal=Xc,
        X_target=Xt,
        revealed=R,
        lower=0.0,
        sigma_cal=np.ones((T, N)),
        sigma_target=np.ones((T, M)),
    )
    assert np.allclose(p_raw.quantiles, p_unit.quantiles, atol=1e-12)
    assert np.allclose(p_raw.base_quantiles, p_unit.base_quantiles, atol=1e-12)


def test_panel_normalized_preserves_proposition_55_and_beats_raw_on_heteroscedastic():
    rng = np.random.default_rng(42)
    T, N, M, V = 80, 120, 40, 5
    # Strongly heteroscedastic units spanning 20x scale spread
    unit_scale_c = np.exp(rng.uniform(0.0, 3.0, size=N))
    unit_scale_t = np.exp(rng.uniform(0.0, 3.0, size=M))

    true_c = 10.0 * unit_scale_c[None, :] + rng.normal(size=(T, N)) * unit_scale_c[None, :]
    true_t = 10.0 * unit_scale_t[None, :] + rng.normal(size=(T, M)) * unit_scale_t[None, :]
    Yc = np.maximum(true_c, 0.0)
    Yt = np.maximum(true_t, 0.0)

    # Views whose disagreement scales proportionally with unit noise scale
    Vc = 10.0 * unit_scale_c[None, :, None] + rng.normal(size=(T, N, V)) * (0.4 * unit_scale_c[None, :, None])
    Vt = 10.0 * unit_scale_t[None, :, None] + rng.normal(size=(T, M, V)) * (0.4 * unit_scale_t[None, :, None])
    R = rng.random((T, M)) < 0.7

    # 1. Proposition 5.5 exact identity under finite=False with multiview normalization
    tqa = WeightedTQA(alpha=0.1, bandwidth=np.inf, gamma=0.02, finite=False)
    res_tqa = tqa.run(
        y_cal=Yc,
        y_target=Yt,
        y_views_cal=Vc,
        y_views_target=Vt,
        sigma_mode="hybrid_mad",
        revealed=R,
    )
    n_rev = R.sum(axis=0)
    miss = (~res_tqa.covered & R).sum(axis=0) / n_rev
    assert np.allclose(miss - 0.1, (0.1 - tqa.alpha_t_) / (0.02 * n_rev), atol=1e-10)
    assert res_tqa.scales is not None and res_tqa.scales.shape == (T, M)
    assert np.all(res_tqa.scales > 0.0)

    # 2. Heteroscedastic PanelPredictiveSystem: normalized beats raw on IS90 and keeps lower=0 & monotonicity
    Pc = np.median(Vc, axis=-1)
    Pt = np.median(Vt, axis=-1)
    p_raw = PanelPredictiveSystem(bandwidth=np.inf).run(
        y_pred_cal=Pc, y_cal=Yc, y_pred_target=Pt, y_target=Yt, revealed=R, lower=0.0
    )
    p_norm = PanelPredictiveSystem(bandwidth=np.inf).run(
        y_cal=Yc,
        y_target=Yt,
        y_views_cal=Vc,
        y_views_target=Vt,
        sigma_cal=unit_scale_c,
        sigma_target=unit_scale_t,
        sigma_mode="hybrid_mad",
        revealed=R,
        lower=0.0,
    )
    # Non-crossing quantiles & lower bound
    assert np.all(np.diff(p_norm.quantiles, axis=-1) >= -1e-9)
    assert np.all(p_norm.quantiles >= -1e-9)

    def _is90(res):
        iv = res.interval(0.10)
        lo, hi = iv[:, :, 0], iv[:, :, 1]
        return float(np.mean((hi - lo) + 20.0 * np.maximum(lo - Yt, 0.0) + 20.0 * np.maximum(Yt - hi, 0.0)))

    assert _is90(p_norm) < _is90(p_raw) * 0.85


@pytest.mark.parametrize("agg", ["median", "mean", "trimmed_mean"])
@pytest.mark.parametrize("sigma_mode", ["none", "std", "mad", "iqr", "hybrid_mad", "hybrid_std", "tuned_frozen_gap"])
def test_panel_all_agg_and_sigma_modes(agg, sigma_mode):
    rng = np.random.default_rng(11)
    T, N, M, V = 15, 25, 5, 6
    Vc = rng.normal(size=(T, N, V))
    Vt = rng.normal(size=(T, M, V))
    Yc = np.median(Vc, axis=-1) + rng.normal(size=(T, N))
    Yt = np.median(Vt, axis=-1) + rng.normal(size=(T, M))
    mask = np.array([True, True, True, False, False, False]) if sigma_mode == "tuned_frozen_gap" else None

    res_w = WeightedTQA(alpha=0.1, finite=True).run(
        y_cal=Yc,
        y_target=Yt,
        y_views_cal=Vc,
        y_views_target=Vt,
        agg=agg,
        sigma_mode=sigma_mode,
        tuned_mask=mask,
    )
    assert res_w.intervals is not None and np.all(np.isfinite(res_w.intervals))
    assert np.all(res_w.intervals[:, :, 0] <= res_w.intervals[:, :, 1])

    res_p = PanelPredictiveSystem().run(
        y_cal=Yc,
        y_target=Yt,
        y_views_cal=Vc,
        y_views_target=Vt,
        agg=agg,
        sigma_mode=sigma_mode,
        tuned_mask=mask,
    )
    assert np.all(np.isfinite(res_p.quantiles))
    assert np.all(np.diff(res_p.quantiles, axis=-1) >= -1e-9)


def test_panel_fail_closed_validation():
    T, N, M, V = 10, 12, 4, 4
    Yc = np.zeros((T, N))
    Yt = np.zeros((T, M))
    Pc = np.zeros((T, N))
    Pt = np.zeros((T, M))
    Vc = np.zeros((T, N, V))
    Vt = np.zeros((T, M, V))

    with pytest.raises(ValueError, match="strictly positive"):
        WeightedTQA().run(
            y_pred_cal=Pc, y_cal=Yc, y_pred_target=Pt, y_target=Yt, sigma_cal=np.zeros((T, N)), sigma_target=np.ones((T, M))
        )
    with pytest.raises(ValueError, match="tuned_mask"):
        PanelPredictiveSystem().run(
            y_cal=Yc, y_target=Yt, y_views_cal=Vc, y_views_target=Vt, sigma_mode="tuned_frozen_gap"
        )
    with pytest.raises(ValueError, match="together"):
        WeightedTQA().run(y_pred_cal=Pc, y_cal=Yc, y_pred_target=Pt, y_target=Yt, sigma_cal=np.ones((T, N)))
    with pytest.raises(ValueError, match="agg"):
        PanelPredictiveSystem().run(y_cal=Yc, y_target=Yt, y_views_cal=Vc, y_views_target=Vt, agg="bad")


# ---------------------------------------------------------------------------
# OnlineMultiviewConformalRegressor tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("horizon", [1, 4])
@pytest.mark.parametrize("method", ["nexcp_aci", "nexcp", "aci", "agaci", "split", "view_cqr"])
def test_online_multiview_strict_causality(horizon, method):
    """Mutating future y[t_cut:] by +1e6 must NOT alter any prediction at index <= t_cut + horizon - 1."""
    rng = np.random.default_rng(123)
    T, V = 80, 5
    y = np.cumsum(rng.normal(0.0, 0.3, size=T))
    Yv = y[:, None] + rng.normal(0.0, 0.5, size=(T, V))

    t_cut = 45
    y_mod = y.copy()
    y_mod[t_cut:] += 1e6

    reg1 = OnlineMultiviewConformalRegressor(alpha=0.1, horizon=horizon, agg="hedge", method=method)
    reg2 = OnlineMultiviewConformalRegressor(alpha=0.1, horizon=horizon, agg="hedge", method=method)
    r1 = reg1.run(Yv, y)
    r2 = reg2.run(Yv, y_mod)

    # Label y[t_cut] only enters state AFTER predicting step t_cut + horizon - 1!
    upto = t_cut + horizon
    assert np.array_equal(r1.point[:upto], r2.point[:upto])
    assert np.array_equal(r1.lower[:upto], r2.lower[:upto])
    assert np.array_equal(r1.upper[:upto], r2.upper[:upto])
    assert np.array_equal(r1.sigma[:upto], r2.sigma[:upto])


@pytest.mark.parametrize("agg", ["median", "trimmed_mean", "hedge", "top_k_hedge"])
def test_online_multiview_immune_to_exploding_view(agg):
    """A single rogue model exploding to 1e8 must not destroy robust aggregators or intervals."""
    rng = np.random.default_rng(55)
    T, V = 120, 5
    y = np.sin(np.linspace(0, 8, T)) + rng.normal(0.0, 0.25, size=T)
    Yv = y[:, None] + rng.normal(0.0, 0.2, size=(T, V))
    Yv[30:, 0] = 1e8  # rogue view explodes!

    reg = OnlineMultiviewConformalRegressor(
        alpha=0.1, agg=agg, sigma_mode="epistemic_aleatoric", method="nexcp_aci", warmup=20
    )
    res = reg.run(Yv, y)
    assert isinstance(res, OnlineMultiviewResult)
    assert np.all(np.isfinite(res.lower)) and np.all(np.isfinite(res.upper))
    assert np.all(res.lower <= res.upper)
    # Post-explosion width remains O(1), nowhere near 1e8!
    assert float(np.median(res.upper[50:] - res.lower[50:])) < 20.0
    assert res.coverage >= 0.78


def test_online_multiview_streaming_matches_batch_exactly():
    rng = np.random.default_rng(99)
    T, V = 60, 4
    y = rng.normal(size=T)
    Yv = y[:, None] + rng.normal(0.0, 0.4, size=(T, V))

    kw = dict(alpha=0.1, horizon=2, agg="top_k_hedge", sigma_mode="hybrid_mad", method="nexcp_aci", signed=True)
    batch = OnlineMultiviewConformalRegressor(**kw).run(Yv, y)

    stream = OnlineMultiviewConformalRegressor(**kw).start(V)
    lo_s, hi_s, pt_s = [], [], []
    for t in range(T):
        rec = stream.predict_step(Yv[t])
        pt_s.append(rec["y_hat"])
        lo_s.append(rec["lo"])
        hi_s.append(rec["hi"])
        if t - 2 + 1 >= 0:
            stream.update_step(float(y[t - 2 + 1]))

    assert np.array_equal(batch.point, np.asarray(pt_s))
    assert np.array_equal(batch.lower, np.asarray(lo_s))
    assert np.array_equal(batch.upper, np.asarray(hi_s))


@pytest.mark.parametrize("sigma_mode", [
    "epistemic_aleatoric", "hybrid_mad", "hybrid_std", "ewma", "mad", "std", "iqr", "tuned_frozen_gap", "none"
])
@pytest.mark.parametrize("signed", [False, True])
def test_online_multiview_all_sigma_modes_and_evaluate(sigma_mode, signed):
    rng = np.random.default_rng(77)
    T, V = 160, 6
    vol = 0.2 + 1.5 * (np.arange(T) % 40 >= 25)
    y = rng.normal(0.0, vol)
    Yv = rng.normal(0.0, 0.4 * vol[:, None], size=(T, V))
    mask = np.array([True, True, True, False, False, False]) if sigma_mode == "tuned_frozen_gap" else None

    reg = OnlineMultiviewConformalRegressor(
        alpha=0.1, agg="hedge", sigma_mode=sigma_mode, method="nexcp_aci", signed=signed, warmup=25
    )
    res = reg.run(Yv, y, tuned_mask=mask)
    ev = res.evaluate()
    for k in ("coverage", "hi_vol_coverage", "mean_width", "interval_score", "rmse", "mae"):
        assert np.isfinite(ev[k]), f"Non-finite {k} for {sigma_mode}/{signed}"
    assert 0.78 <= ev["coverage"] <= 1.0
    assert np.all(res.lower <= res.upper)


def test_online_multiview_edge_cases_and_validation():
    # T=1, V=1, constant series
    res = OnlineMultiviewConformalRegressor(alpha=0.1, warmup=1).run(np.array([[3.0]]), np.array([3.0]))
    assert np.all(np.isfinite(res.lower)) and np.all(np.isfinite(res.upper))
    assert res.lower[0] <= res.upper[0]

    # Constant views (zero dispersion)
    Yv = np.full((40, 4), 2.5)
    y = np.full(40, 2.5)
    res_c = OnlineMultiviewConformalRegressor(alpha=0.1, sigma_mode="epistemic_aleatoric").run(Yv, y)
    assert np.all(np.isfinite(res_c.lower)) and np.all(np.isfinite(res_c.upper))
    assert res_c.coverage == 1.0

    # Idempotency across repeated run() calls
    rng = np.random.default_rng(5)
    Yv2 = rng.normal(size=(40, 4))
    y2 = rng.normal(size=40)
    reg = OnlineMultiviewConformalRegressor(alpha=0.1)
    r1 = reg.run(Yv2, y2)
    r2 = reg.run(Yv2, y2)
    assert np.array_equal(r1.lower, r2.lower) and np.array_equal(r1.upper, r2.upper)

    # Fail-closed validation
    with pytest.raises(ValueError, match="horizon"):
        OnlineMultiviewConformalRegressor(horizon=0)
    with pytest.raises(ValueError, match="agg"):
        OnlineMultiviewConformalRegressor(agg="unknown")
    with pytest.raises(ValueError, match="finite"):
        OnlineMultiviewConformalRegressor().run(np.array([[1.0, np.nan], [2.0, 3.0]]), np.array([1.0, 2.0]))
    with pytest.raises(RuntimeError, match="start"):
        OnlineMultiviewConformalRegressor().predict_step(np.array([1.0, 2.0]))


if _HAS_HYPOTHESIS:

    @settings(max_examples=25, deadline=None)
    @given(
        T=st.integers(min_value=5, max_value=40),
        V=st.integers(min_value=1, max_value=6),
        horizon=st.integers(min_value=1, max_value=4),
        alpha=st.floats(min_value=0.02, max_value=0.5),
        seed=st.integers(min_value=0, max_value=10000),
    )
    def test_hypothesis_online_multiview_invariants(T, V, horizon, alpha, seed):
        rng = np.random.default_rng(seed)
        y = rng.normal(size=T)
        Yv = y[:, None] + rng.normal(0.0, 0.5, size=(T, V))
        res = OnlineMultiviewConformalRegressor(
            alpha=alpha, horizon=horizon, agg="hedge", sigma_mode="epistemic_aleatoric", warmup=min(5, T - 1)
        ).run(Yv, y)
        assert np.all(np.isfinite(res.lower))
        assert np.all(np.isfinite(res.upper))
        assert np.all(res.lower <= res.upper + 1e-12)
        assert np.all(res.sigma > 0.0)
