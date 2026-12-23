"""Causal Conformal Forecasting certification and temporal leakage audit suite.

Provides black-box, zero-dependency verification tests for strict
:math:`\\mathcal{F}_t`-filtration causality in probabilistic time-series
forecasters, batch foundation-model pipelines, and sequential conformal
calibration wrappers:

1. :func:`audit_prefix_causality` -- Future-tail perturbation and NaN prefix
   poisoning test (catches global scaling, two-sided smoothing/STL, and
   retrospective calibration pooling).
2. :func:`audit_batch_counterfactual` -- Two-row counterfactual batch audit
   (catches cross-batch origin leakage such as bidirectional cross-learning
   attention or batch normalization across rolling origins).
3. :func:`audit_martingale_impossibility` -- Gaussian random-walk martingale
   impossibility test (catches statistical or memorized future leakage that
   beats the Bayes-optimal MAE :math:`\\sqrt{2/\\pi}`).
4. :func:`audit_calibration_causality` -- Sequential conformal interval prefix
   invariance and structural validity audit (non-crossing, finiteness, and
   finite-sample coverage diagnostics).
5. :func:`certify_causal_conformal` -- Unified entry point returning a
   JSON-serializable :class:`CausalConformalCertificate`.

Copyright (c) 2026 Valery Manokhin.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

__all__ = [
    "CausalAuditCheck",
    "CausalConformalCertificate",
    "audit_prefix_causality",
    "audit_batch_counterfactual",
    "audit_martingale_impossibility",
    "audit_calibration_causality",
    "certify_causal_conformal",
]

_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


@dataclass(frozen=True)
class CausalAuditCheck:
    """Single check outcome inside a :class:`CausalConformalCertificate`."""

    name: str
    passed: bool
    statistic: float
    threshold: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": bool(self.passed),
            "statistic": float(self.statistic) if math.isfinite(self.statistic) else str(self.statistic),
            "threshold": float(self.threshold) if math.isfinite(self.threshold) else str(self.threshold),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class CausalConformalCertificate:
    """Black-box temporal causality and conformal validity certificate."""

    certified: bool
    checks: Mapping[str, CausalAuditCheck] = field(default_factory=dict)
    max_prefix_diff: float | None = None
    max_batch_diff: float | None = None
    martingale_mae: float | None = None
    martingale_naive_mae: float | None = None
    martingale_corr: float | None = None
    martingale_p_value: float | None = None
    calibration_max_diff: float | None = None
    calibration_coverage: float | None = None

    def summary(self) -> str:
        status = "CERTIFIED CAUSAL" if self.certified else "LEAKAGE / FAILURE DETECTED"
        lines = [f"CausalConformalCertificate: {status}"]
        for key, chk in self.checks.items():
            mark = "PASS" if chk.passed else "FAIL"
            lines.append(
                f"  [{mark}] {key}: stat={chk.statistic:.3e} (tol={chk.threshold:.3e}) -- {chk.detail}"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "certified": bool(self.certified),
            "max_prefix_diff": self.max_prefix_diff,
            "max_batch_diff": self.max_batch_diff,
            "martingale_mae": self.martingale_mae,
            "martingale_naive_mae": self.martingale_naive_mae,
            "martingale_corr": self.martingale_corr,
            "martingale_p_value": self.martingale_p_value,
            "calibration_max_diff": self.calibration_max_diff,
            "calibration_coverage": self.calibration_coverage,
            "checks": {k: v.to_dict() for k, v in self.checks.items()},
        }


def _to_flat_float_array(obj: Any) -> np.ndarray:
    """Flatten arbitrary numeric forecast outputs (scalar, tuple, dict, array, ForecastResult)."""
    if obj is None:
        return np.empty(0, dtype=np.float64)
    if isinstance(obj, (int, float, np.number)):
        return np.array([float(obj)], dtype=np.float64)
    if isinstance(obj, np.ndarray):
        return np.asarray(obj, dtype=np.float64).ravel()
    if isinstance(obj, Mapping):
        parts = [_to_flat_float_array(obj[k]) for k in sorted(obj.keys())]
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)
    if isinstance(obj, (list, tuple)):
        parts = [_to_flat_float_array(x) for x in obj]
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)
    # Support ForecastResult / UnivariateResult / MSSAForecastResult style objects
    parts_obj: list[np.ndarray] = []
    for attr in ("mean", "point", "median", "lower", "upper", "lo", "hi", "quantiles"):
        if hasattr(obj, attr):
            val = getattr(obj, attr)
            if val is not None:
                parts_obj.append(_to_flat_float_array(val))
    if parts_obj:
        return np.concatenate(parts_obj)
    return np.asarray(obj, dtype=np.float64).ravel()


def _max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return float("inf")
    if a.size == 0:
        return 0.0
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return float("inf")
    return float(np.max(np.abs(a - b)))


def _normal_sf(z: float) -> float:
    """Upper-tail standard normal survival function P(Z >= z) via math.erfc."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _default_test_series(length: int = 240, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float64)
    seasonal = 3.0 * np.sin(2.0 * math.pi * t / 12.0) + 1.2 * np.cos(2.0 * math.pi * t / 24.0)
    trend = 0.04 * t
    noise = rng.normal(0.0, 1.0, size=length)
    y = np.empty(length, dtype=np.float64)
    state = 0.0
    for i in range(length):
        state = 0.55 * state + noise[i]
        y[i] = 20.0 + trend[i] + seasonal[i] + state
    return y


def audit_prefix_causality(
    predict_series: Callable[[np.ndarray, int], Any],
    *,
    y: np.ndarray | None = None,
    origins: Sequence[int] | None = None,
    perturb_scale: float = 1e4,
    check_nan_tail: bool = True,
    tol: float = 1e-12,
    seed: int = 2026,
) -> CausalAuditCheck:
    """Verify strict :math:`\\mathcal{F}_t` prefix invariance under future-tail poisoning.

    Calls ``predict_series(y_full, origin_t)`` on the unmodified series and on
    counterfactual copies where ``y_full[origin_t:]`` is replaced by extreme
    positive/negative shocks (and optionally ``NaN``). A strictly causal
    forecaster must produce identical forecasts at ``origin_t`` regardless of
    any mutation strictly after ``origin_t - 1``.

    Parameters
    ----------
    predict_series : callable
        Function with signature ``predict_series(y_full, origin_t)`` returning
        point forecasts, intervals, quantiles, or a result object for origin
        ``origin_t`` (predicting ``y_full[origin_t]`` and beyond).
    y : np.ndarray, optional
        1D series to audit. If omitted, a deterministic seasonal AR(1) series
        of length 240 is generated.
    origins : sequence of int, optional
        Origin indices ``t`` to test. Defaults to three interior split points
        at 50%, 70%, and 85% of series length.
    perturb_scale : float, default=1e4
        Additive/multiplicative shock magnitude injected into ``y[t:]``.
    check_nan_tail : bool, default=True
        Also test poisoning ``y[t:]`` with ``np.nan``; if the callable raises
        on NaN tail (indicating it reads ``y[t:]``), the test flags leakage.
    tol : float, default=1e-12
        Maximum allowed absolute deviation ``max |f(y) - f(y_perturbed)|``.
    seed : int, default=2026
        Random seed used when generating the default test series.
    """
    y_arr = _default_test_series(240, seed=seed) if y is None else np.asarray(y, dtype=np.float64).ravel()
    n = len(y_arr)
    if n < 20:
        raise ValueError("Series length must be at least 20 for prefix causality audit.")

    if origins is None:
        origins_list = sorted({max(10, int(0.50 * n)), max(12, int(0.70 * n)), max(14, int(0.85 * n))})
    else:
        origins_list = [int(t) for t in origins]

    max_diff = 0.0
    worst_mode = "none"
    worst_origin = origins_list[0]
    nan_leaked = False

    for t in origins_list:
        if not (1 <= t < n):
            raise ValueError(f"Origin {t} out of valid range [1, {n - 1}].")

        base_out = _to_flat_float_array(predict_series(y_arr.copy(), t))
        if base_out.size == 0 or not np.all(np.isfinite(base_out)):
            return CausalAuditCheck(
                name="prefix_poisoning",
                passed=False,
                statistic=float("inf"),
                threshold=tol,
                detail=f"Baseline output at origin t={t} was empty or non-finite.",
            )

        y_plus = y_arr.copy()
        y_plus[t:] = y_plus[t:] + perturb_scale
        y_minus = y_arr.copy()
        y_minus[t:] = y_minus[t:] - perturb_scale
        y_flip = y_arr.copy()
        y_flip[t:] = -10.0 * y_flip[t:] + 0.5 * perturb_scale

        for label, y_pert in (("future_plus", y_plus), ("future_minus", y_minus), ("future_flip", y_flip)):
            pert_out = _to_flat_float_array(predict_series(y_pert, t))
            diff = _max_abs_diff(base_out, pert_out)
            if diff > max_diff:
                max_diff = diff
                worst_mode = label
                worst_origin = t

        if check_nan_tail:
            y_nan = y_arr.copy()
            y_nan[t:] = np.nan
            try:
                nan_out = _to_flat_float_array(predict_series(y_nan, t))
                diff_nan = _max_abs_diff(base_out, nan_out)
                if diff_nan > max_diff:
                    max_diff = diff_nan
                    worst_mode = "future_nan"
                    worst_origin = t
            except Exception as exc:  # noqa: BLE001
                nan_leaked = True
                max_diff = float("inf")
                worst_mode = f"future_nan_exception({type(exc).__name__})"
                worst_origin = t

    passed = (not nan_leaked) and math.isfinite(max_diff) and (max_diff <= tol)
    detail = (
        f"Tested {len(origins_list)} origins (max_abs_diff={max_diff:.3e}, worst={worst_mode} at t={worst_origin})."
    )
    return CausalAuditCheck(
        name="prefix_poisoning",
        passed=passed,
        statistic=max_diff,
        threshold=tol,
        detail=detail,
    )


def audit_batch_counterfactual(
    predict_batch: Callable[[list[np.ndarray]], Any],
    *,
    context_length: int = 80,
    delta: float = 50.0,
    check_single_row_reference: bool = True,
    tol: float = 1e-6,
    seed: int = 42,
) -> CausalAuditCheck:
    """Two-row counterfactual batch-causality audit.

    Constructs two 2-row batches:
      * ``batch_plus  = [h, append(h, h[-1] + delta)]``
      * ``batch_minus = [h, append(h, h[-1] - delta)]``

    Row 0's input history ``h`` is bit-for-bit identical in both calls; only
    the future observation ``y[t]`` inside Row 1 is perturbed. Any cross-batch
    attention (e.g., ``cross_learning=True``) or batch normalization across
    rolling origins shifts Row 0's prediction and fails this audit.

    Parameters
    ----------
    predict_batch : callable
        Function taking ``list[np.ndarray]`` of 1D context arrays and returning
        a sequence/array indexed by batch row (``out[0]`` is Row 0's forecast).
    context_length : int, default=80
        Length of Row 0's history vector ``h``.
    delta : float, default=50.0
        Counterfactual perturbation injected at the end of Row 1.
    check_single_row_reference : bool, default=True
        Also compare Row 0 in the 2-row batch against a 1-row batch ``[h]``.
    tol : float, default=1e-6
        Maximum allowed absolute deviation on Row 0 outputs.
    seed : int, default=42
        Random seed for constructing ``h``.
    """
    rng = np.random.default_rng(seed)
    h = np.cumsum(rng.normal(0.0, 1.0, size=context_length)).astype(np.float64)

    batch_plus = [h.copy(), np.append(h, h[-1] + delta)]
    batch_minus = [h.copy(), np.append(h, h[-1] - delta)]

    out_plus = predict_batch(batch_plus)
    out_minus = predict_batch(batch_minus)
    row0_plus = _to_flat_float_array(out_plus[0])
    row0_minus = _to_flat_float_array(out_minus[0])

    pair_diff = _max_abs_diff(row0_plus, row0_minus)
    max_diff = pair_diff
    ref_diff = 0.0

    if check_single_row_reference:
        out_single = predict_batch([h.copy()])
        row0_single = _to_flat_float_array(out_single[0])
        ref_diff = max(_max_abs_diff(row0_plus, row0_single), _max_abs_diff(row0_minus, row0_single))
        max_diff = max(max_diff, ref_diff)

    passed = math.isfinite(max_diff) and (max_diff <= tol)
    detail = (
        f"2-row counterfactual Row-0 shift={pair_diff:.3e}, "
        f"vs-single-row diff={ref_diff:.3e} (delta=+/-{delta:g})."
    )
    return CausalAuditCheck(
        name="batch_counterfactual",
        passed=passed,
        statistic=max_diff,
        threshold=tol,
        detail=detail,
    )


def audit_martingale_impossibility(
    predict_origins: Callable[[list[np.ndarray]], Sequence[float] | np.ndarray],
    *,
    n_origins: int = 128,
    min_context: int = 150,
    alpha_test: float = 1e-3,
    seed: int = 2026,
) -> tuple[CausalAuditCheck, dict[str, float]]:
    """Martingale impossibility test on an exact Gaussian random walk.

    Generates :math:`y_t = y_{t-1} + \\varepsilon_t` with
    :math:`\\varepsilon_t \\stackrel{\\text{i.i.d.}}{\\sim} \\mathcal{N}(0, 1)`.
    Under strict :math:`\\mathcal{F}_{t-1}`-causality, the predicted increment
    :math:`\\hat{\\Delta}_t = \\hat{y}_t - y_{t-1}` is independent of
    :math:`\\varepsilon_t`, so:
      1. ``Corr(pred_inc, eps) = 0`` in expectation, and
      2. No causal forecaster can systematically beat the Bayes-optimal naive
         random-walk MAE :math:`\\mathbb{E}[|\\varepsilon_t|] = \\sqrt{2/\\pi} \\approx 0.7979`.

    Flags leakage when either the one-sided innovation correlation test or the
    one-sided paired MAE improvement test rejects causality at ``alpha_test``.
    """
    if n_origins < 30:
        raise ValueError("n_origins must be at least 30 for reliable martingale inference.")

    rng = np.random.default_rng(seed)
    total_len = min_context + n_origins + 2
    eps = rng.normal(0.0, 1.0, size=total_len)
    rw = np.cumsum(eps)

    origins = [rw[:t].copy() for t in range(min_context, min_context + n_origins)]
    y_true = np.array([rw[t] for t in range(min_context, min_context + n_origins)], dtype=np.float64)
    y_prev = np.array([rw[t - 1] for t in range(min_context, min_context + n_origins)], dtype=np.float64)
    true_inc = y_true - y_prev

    raw_preds = predict_origins(origins)
    preds = np.asarray(raw_preds, dtype=np.float64).ravel()
    if preds.size != n_origins or not np.all(np.isfinite(preds)):
        chk = CausalAuditCheck(
            name="martingale_impossibility",
            passed=False,
            statistic=float("inf"),
            threshold=alpha_test,
            detail=f"Expected {n_origins} finite 1-step point forecasts, got shape {preds.shape}.",
        )
        return chk, {"mae": float("nan"), "naive_mae": float("nan"), "corr": float("nan"), "p_value": 0.0}

    pred_inc = preds - y_prev
    mae_model = float(np.mean(np.abs(y_true - preds)))
    mae_naive = float(np.mean(np.abs(y_true - y_prev)))

    # 1) One-sided correlation test between predicted increment and future innovation
    std_pred = float(np.std(pred_inc))
    std_true = float(np.std(true_inc))
    if std_pred < 1e-12 or std_true < 1e-12:
        corr = 0.0
        p_corr = 1.0
    else:
        corr = float(np.corrcoef(pred_inc, true_inc)[0, 1])
        corr_clip = max(-0.999999, min(0.999999, corr))
        z_corr = corr_clip * math.sqrt(n_origins - 2) / math.sqrt(max(1e-12, 1.0 - corr_clip * corr_clip))
        p_corr = _normal_sf(z_corr) if corr > 0.0 else 1.0

    # 2) One-sided paired MAE improvement over Bayes-optimal naive walk: d_t = |e_naive| - |e_model|
    diff_ae = np.abs(y_true - y_prev) - np.abs(y_true - preds)
    mean_gain = float(np.mean(diff_ae))
    sd_gain = float(np.std(diff_ae, ddof=1))
    if sd_gain < 1e-12:
        p_mae = 1.0 if mean_gain <= 0.0 else 0.0
    else:
        t_gain = mean_gain / (sd_gain / math.sqrt(n_origins))
        p_mae = _normal_sf(t_gain) if mean_gain > 0.0 else 1.0

    # Bonferroni combination across the two one-sided impossibility signals
    p_combined = min(1.0, 2.0 * min(p_corr, p_mae))
    passed = p_combined >= alpha_test

    dir_acc = float(np.mean(np.sign(pred_inc) == np.sign(true_inc)) * 100.0) if std_pred >= 1e-12 else 50.0
    detail = (
        f"MAE={mae_model:.4f} vs naive={mae_naive:.4f} (Bayes={_SQRT_2_OVER_PI:.4f}), "
        f"corr={corr:+.4f}, DirAcc={dir_acc:.1f}%, p={p_combined:.3e}."
    )
    chk = CausalAuditCheck(
        name="martingale_impossibility",
        passed=passed,
        statistic=p_combined,
        threshold=alpha_test,
        detail=detail,
    )
    return chk, {
        "mae": mae_model,
        "naive_mae": mae_naive,
        "corr": corr,
        "p_value": p_combined,
        "dir_acc": dir_acc,
    }


def audit_calibration_causality(
    predict_intervals: Callable[[np.ndarray, int], tuple[np.ndarray, np.ndarray]],
    *,
    y: np.ndarray | None = None,
    start_idx: int | None = None,
    alpha: float = 0.05,
    perturb_scale: float = 1e4,
    tol: float = 1e-12,
    seed: int = 2026,
) -> tuple[CausalAuditCheck, dict[str, float]]:
    """Audit sequential conformal interval calibration for lookahead and structural validity.

    Given ``predict_intervals(y_full, start_idx) -> (lower, upper)`` returning
    rolling 1-step intervals for ``t = start_idx, ..., len(y_full) - 1``:
      1. Verifies finite, non-crossing intervals (``lower[i] <= upper[i]``).
      2. Tests prefix invariance at multiple interior checkpoints ``c`` by
         perturbing ``y_full[c:]`` by ``+/- perturb_scale`` and checking that
         every interval produced for indices ``t <= c`` (which predict
         ``y_full[t]`` using only ``y_full[:t]``) is invariant.
      3. Reports empirical coverage over ``[start_idx, T)``.
    """
    y_arr = _default_test_series(220, seed=seed) if y is None else np.asarray(y, dtype=np.float64).ravel()
    n = len(y_arr)
    t0 = max(40, n // 3) if start_idx is None else int(start_idx)
    if not (10 <= t0 < n - 10):
        raise ValueError(f"start_idx={t0} must satisfy 10 <= start_idx < len(y) - 10.")

    lo_base, hi_base = predict_intervals(y_arr.copy(), t0)
    lo_base = np.asarray(lo_base, dtype=np.float64).ravel()
    hi_base = np.asarray(hi_base, dtype=np.float64).ravel()
    m = n - t0
    if lo_base.size != m or hi_base.size != m:
        chk = CausalAuditCheck(
            name="calibration_causality",
            passed=False,
            statistic=float("inf"),
            threshold=tol,
            detail=f"Expected interval length {m}, got lower={lo_base.size}, upper={hi_base.size}.",
        )
        return chk, {"max_diff": float("inf"), "coverage": float("nan"), "crossing_rate": float("nan")}

    finite_ok = bool(np.all(np.isfinite(lo_base)) and np.all(np.isfinite(hi_base)))
    crossing_rate = float(np.mean(lo_base > hi_base + 1e-12)) if finite_ok else 1.0
    y_eval = y_arr[t0:]
    emp_cov = float(np.mean((y_eval >= lo_base) & (y_eval <= hi_base))) if finite_ok else float("nan")

    # Check prefix invariance of rolling intervals at 3 interior checkpoints
    checkpoints = sorted({t0 + m // 4, t0 + m // 2, t0 + (3 * m) // 4})
    max_diff = 0.0
    worst_cp = checkpoints[0]
    for cp in checkpoints:
        prefix_len = cp - t0 + 1  # intervals predicting y[t0 .. cp] depend only on y[:cp]
        tail_len = n - cp
        alt = np.where((np.arange(tail_len) % 2) == 0, 1.0, -1.0)
        for sign in (+1.0, -1.0):
            y_pert = y_arr.copy()
            y_pert[cp:] = y_pert[cp:] + sign * perturb_scale * alt
            lo_p, hi_p = predict_intervals(y_pert, t0)
            lo_p = np.asarray(lo_p, dtype=np.float64).ravel()
            hi_p = np.asarray(hi_p, dtype=np.float64).ravel()
            d_lo = _max_abs_diff(lo_base[:prefix_len], lo_p[:prefix_len])
            d_hi = _max_abs_diff(hi_base[:prefix_len], hi_p[:prefix_len])
            d = max(d_lo, d_hi)
            if d > max_diff:
                max_diff = d
                worst_cp = cp

    passed = finite_ok and (crossing_rate == 0.0) and math.isfinite(max_diff) and (max_diff <= tol)
    detail = (
        f"prefix_max_diff={max_diff:.3e} (worst_cp={worst_cp}), "
        f"crossing_rate={crossing_rate:.1%}, emp_cov={emp_cov:.1%} (nominal={1.0 - alpha:.1%})."
    )
    chk = CausalAuditCheck(
        name="calibration_causality",
        passed=passed,
        statistic=max_diff,
        threshold=tol,
        detail=detail,
    )
    return chk, {
        "max_diff": max_diff,
        "coverage": emp_cov,
        "crossing_rate": crossing_rate,
    }


def _invoke_estimator_step(est: Any, h: int, level: Sequence[int]) -> Any:
    """Invoke ``forecast`` or ``predict`` on a fitted estimator with graceful signature handling."""
    fn = getattr(est, "forecast", None)
    if fn is None:
        fn = getattr(est, "predict", None)
    if fn is None:
        raise AttributeError(f"Estimator {type(est).__name__} exposes neither 'forecast' nor 'predict'.")
    for kwargs in (
        {"h": h, "level": list(level)},
        {"h": h, "levels": list(level)},
        {"h": h},
        {"horizon": h},
    ):
        try:
            return fn(**kwargs)
        except TypeError:
            continue
    return fn(h)


def _adapt_fit_forecast_estimator(
    estimator_factory: Callable[[], Any],
    h: int = 1,
    level: Sequence[int] = (95,),
) -> tuple[
    Callable[[np.ndarray, int], Any],
    Callable[[list[np.ndarray]], np.ndarray],
]:
    """Adapt any ``fit(y).forecast/predict(h=..., level=...)`` estimator for causal audits."""

    def _predict_series(y_full: np.ndarray, origin_t: int) -> Any:
        est = estimator_factory()
        est.fit(y_full[:origin_t])
        return _invoke_estimator_step(est, h=h, level=level)

    def _predict_origins(contexts: list[np.ndarray]) -> np.ndarray:
        out = np.empty(len(contexts), dtype=np.float64)
        for i, ctx in enumerate(contexts):
            est = estimator_factory()
            est.fit(ctx)
            res = _invoke_estimator_step(est, h=1, level=level)
            if hasattr(res, "mean") and res.mean is not None:
                out[i] = float(np.asarray(res.mean, dtype=np.float64).ravel()[0])
            elif hasattr(res, "point") and res.point is not None:
                out[i] = float(np.asarray(res.point, dtype=np.float64).ravel()[0])
            else:
                out[i] = float(_to_flat_float_array(res)[0])
        return out

    return _predict_series, _predict_origins


def certify_causal_conformal(
    *,
    estimator_factory: Callable[[], Any] | None = None,
    predict_series: Callable[[np.ndarray, int], Any] | None = None,
    predict_batch: Callable[[list[np.ndarray]], Any] | None = None,
    predict_origins: Callable[[list[np.ndarray]], Sequence[float] | np.ndarray] | None = None,
    predict_intervals: Callable[[np.ndarray, int], tuple[np.ndarray, np.ndarray]] | None = None,
    y: np.ndarray | None = None,
    prefix_tol: float = 1e-12,
    batch_tol: float = 1e-6,
    martingale_origins: int = 128,
    martingale_alpha: float = 1e-3,
    calibration_alpha: float = 0.05,
    seed: int = 2026,
) -> CausalConformalCertificate:
    """Run the Causal Conformal Forecasting certification suite.

    Provide one or more of ``estimator_factory``, ``predict_series``,
    ``predict_batch``, ``predict_origins``, or ``predict_intervals``. Every
    applicable audit is executed and aggregated into an immutable
    :class:`CausalConformalCertificate`.

    Examples
    --------
    Certify a batched foundation model pipeline::

        cert = certify_causal_conformal(
            predict_batch=lambda batch: my_fm.predict_quantiles(batch, cross_learning=False)[0],
            predict_origins=lambda batch: [float(m[0, 0]) for m in my_fm.predict_quantiles(batch, cross_learning=False)[1]],
        )
        assert cert.certified, cert.summary()

    Certify an estimator with ``fit(y).forecast(h=1, level=[95])``::

        cert = certify_causal_conformal(
            estimator_factory=lambda: ConformalAutoETS(season_length=12),
        )
        assert cert.certified, cert.summary()
    """
    if estimator_factory is not None:
        est_series, est_origins = _adapt_fit_forecast_estimator(estimator_factory)
        if predict_series is None:
            predict_series = est_series
        if predict_origins is None:
            predict_origins = est_origins

    if (
        predict_series is None
        and predict_batch is None
        and predict_origins is None
        and predict_intervals is None
    ):
        raise ValueError(
            "Provide at least one of estimator_factory, predict_series, "
            "predict_batch, predict_origins, or predict_intervals."
        )

    checks: dict[str, CausalAuditCheck] = {}
    max_prefix_diff: float | None = None
    max_batch_diff: float | None = None
    mart_mae: float | None = None
    mart_naive_mae: float | None = None
    mart_corr: float | None = None
    mart_p: float | None = None
    cal_max_diff: float | None = None
    cal_cov: float | None = None

    if predict_series is not None:
        chk = audit_prefix_causality(predict_series, y=y, tol=prefix_tol, seed=seed)
        checks[chk.name] = chk
        max_prefix_diff = chk.statistic

    if predict_batch is not None:
        chk = audit_batch_counterfactual(predict_batch, tol=batch_tol, seed=seed)
        checks[chk.name] = chk
        max_batch_diff = chk.statistic

    if predict_origins is not None:
        chk, stats = audit_martingale_impossibility(
            predict_origins,
            n_origins=martingale_origins,
            alpha_test=martingale_alpha,
            seed=seed,
        )
        checks[chk.name] = chk
        mart_mae = stats["mae"]
        mart_naive_mae = stats["naive_mae"]
        mart_corr = stats["corr"]
        mart_p = stats["p_value"]

    if predict_intervals is not None:
        chk, stats = audit_calibration_causality(
            predict_intervals,
            y=y,
            alpha=calibration_alpha,
            tol=prefix_tol,
            seed=seed,
        )
        checks[chk.name] = chk
        cal_max_diff = stats["max_diff"]
        cal_cov = stats["coverage"]

    certified = all(c.passed for c in checks.values())
    return CausalConformalCertificate(
        certified=certified,
        checks=checks,
        max_prefix_diff=max_prefix_diff,
        max_batch_diff=max_batch_diff,
        martingale_mae=mart_mae,
        martingale_naive_mae=mart_naive_mae,
        martingale_corr=mart_corr,
        martingale_p_value=mart_p,
        calibration_max_diff=cal_max_diff,
        calibration_coverage=cal_cov,
    )
