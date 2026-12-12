"""Conformalized survival analysis for right-censored time-to-event data
(Candes, Lei and Ren, JRSS-B 2023; Gui, Hore, Ren and Barber, Biometrika 2024).

Produces distribution-free lower predictive bounds (LPBs) ``L(x)`` satisfying::

    P( T_{n+1} >= L(X_{n+1}) ) >= 1 - alpha

when calibration event times are right-censored ``(T_obs = min(T, C), event = 1{T <= C})``.
Includes a pure-NumPy Kaplan-Meier censoring survival estimator ``kaplan_meier``.
"""

from __future__ import annotations

import math

import numpy as np

from pyconformal._base import _Conformal
from pyconformal._quantile import _check_alpha

__all__ = ["ConformalSurvivalRegressor", "kaplan_meier"]


def _validate_binary_events(events) -> np.ndarray:
    """Validate strictly binary {0, 1} (or bool) event indicators before boolean casting."""
    raw = np.asarray(events)
    if raw.dtype == np.bool_:
        return raw.ravel()
    flt = np.asarray(raw, dtype=float).ravel()
    if not np.all(np.isfinite(flt)) or not np.all((flt == 0.0) | (flt == 1.0)):
        raise ValueError("events must contain only binary 0/1 (or boolean) values.")
    return flt == 1.0


def kaplan_meier(times, events) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy Kaplan-Meier survival function estimator ``S(t) = P(T > t)``.

    Parameters
    ----------
    times : array-like of float, shape (n,)
        Observed event/censoring times.
    events : array-like of bool or {0, 1}, shape (n,)
        1 / True if the event occurred, 0 / False if right-censored.

    Returns
    -------
    unique_times : ndarray of shape (m,)
        Sorted unique event times where the survival function steps.
    survival : ndarray of shape (m,)
        Right-continuous Kaplan-Meier survival probabilities at ``unique_times``.
    """
    t = np.asarray(times, dtype=float).ravel()
    e = _validate_binary_events(events)
    if t.shape != e.shape or t.size == 0:
        raise ValueError("times and events must be non-empty 1-D arrays of the same length.")
    if not np.all(np.isfinite(t)):
        raise ValueError("times must be finite.")
    order = np.argsort(t, kind="mergesort")
    ts = t[order]
    es = e[order]
    uniq, first_idx = np.unique(ts, return_index=True)
    d = np.add.reduceat(es.astype(np.int64), first_idx)
    n_at_risk = t.size - first_idx
    with np.errstate(divide="ignore", invalid="ignore"):
        factors = np.where(n_at_risk > 0, 1.0 - d / n_at_risk, 1.0)
    surv = np.cumprod(factors)
    return uniq, surv


def _eval_km(uniq: np.ndarray, surv: np.ndarray, t_query: np.ndarray, *, left_limit: bool = True) -> np.ndarray:
    """Evaluate Kaplan-Meier survival at ``t_query`` (``left_limit=True`` gives ``S(t-)``)."""
    side = "left" if left_limit else "right"
    idx = np.searchsorted(uniq, t_query, side=side) - 1
    out = np.ones(t_query.shape, dtype=float)
    pos = idx >= 0
    out[pos] = surv[idx[pos]]
    return out


def _weighted_conformal_quantile_vec(
    scores: np.ndarray,
    weights: np.ndarray,
    test_weights: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Scale-invariant vectorized weighted conformal quantile with exact +inf test mass."""
    w_te = np.asarray(test_weights, dtype=float)
    order = np.argsort(scores, kind="mergesort")
    s_ord = scores[order]
    w_ord = np.asarray(weights, dtype=float)[order]
    total_cal = float(w_ord.sum())
    if total_cal <= 0.0:
        return np.full(w_te.shape, math.inf, dtype=float)
    w_norm = w_ord / total_cal
    w_te_norm = w_te / total_cal
    cum = np.cumsum(w_norm)
    rhs = (1.0 - alpha) * (1.0 + w_te_norm) - 1e-15
    pos = np.searchsorted(cum, rhs, side="left")
    out = np.full(w_te.shape, math.inf, dtype=float)
    ok = (rhs <= 1.0) & (pos < s_ord.size)
    out[ok] = s_ord[pos[ok]]
    return out


def _weighted_conformal_quantile(scores: np.ndarray, weights: np.ndarray, test_weight: float, alpha: float) -> float:
    """Weighted conformal quantile with exact finite-sample +inf test mass."""
    return float(_weighted_conformal_quantile_vec(scores, weights, np.array([float(test_weight)], dtype=float), alpha)[0])


class ConformalSurvivalRegressor(_Conformal):
    """Conformalized survival analysis for right-censored outcomes
    (Candes, Lei and Ren, JRSS-B 2023; Gui, Hore, Ren and Barber, Biometrika 2024).

    Wraps any survival predictor (returning a predicted survival quantile or
    median/expected time ``y_pred``) and outputs distribution-free **Lower
    Prediction Bounds (LPBs)** ``L(x)`` satisfying::

        P( T_{n+1} >= L(X_{n+1}) ) >= 1 - alpha

    Two right-censoring calibration modes are supported:

    * ``method="cutoff"`` (default, Candes, Lei & Ren JRSS-B 2023): selects a
      censoring cutoff ``c0`` (user-supplied or adaptive quantile of observed
      times), calibrates on subjects informative for ``min(T_i, c0)``
      weighted by inverse censoring probability ``w_i = 1 / G(min(T_i, c0)-)``,
      and outputs ``min(y_pred - q, c0)``.
    * ``method="ipcw"``: weights all uncensored calibration events
      (``event == 1``) by inverse probability of censoring
      ``w_i = 1 / max(G(T_i- | X_i), min_survival)`` using either a
      user-supplied ``censoring_survival`` array or a built-in pure-NumPy
      Kaplan-Meier estimate of ``G(t) = P(C >= t)``.

    Parameters
    ----------
    estimator : object or None, default=None
        Optional survival model whose ``predict(X)`` returns a 1-D predicted
        survival time or lower quantile. None when passing ``y_pred=``.
    alpha : float, default=0.1
        Default miscoverage level; 0.1 gives 90% lower survival bounds.
    method : {"cutoff", "ipcw"}, default="cutoff"
        Right-censoring conformal calibration scheme.
    cutoff : float or None, default=None
        Cutoff ``c0`` for ``method="cutoff"``. If None, defaults to the
        median of uncensored calibration event times (or observed times if
        fewer than 5 events).
    min_survival : float or None, default=0.05
        Lower floor on censoring survival ``G(t)`` to regularize extreme
        inverse-probability weights. Set to ``None`` or ``0.0`` for exact
        untruncated inverse-probability weighting (required for exact
        finite-sample guarantees under known censoring probabilities near 0).
        The number of clipped survival probabilities is recorded in
        ``self.n_clipped_``.
    nonnegative : bool, default=True
        Clamp output lower bounds at 0.0 (for non-negative survival times).

    References
    ----------
    Candes, Lei and Ren (2023). Conformalized survival analysis. JRSS-B 85(1),
    24-45. arXiv:2103.09763.

    Gui, Hore, Ren and Barber (2024). Conformalized survival analysis with
    adaptive cutoffs. Biometrika 111(2), 459-477.
    """

    _calibration_attrs = ("calibration_scores_", "_weights", "_cutoff", "_km_t", "_km_s", "n_clipped_")

    def __init__(
        self,
        estimator=None,
        alpha: float = 0.1,
        method: str = "cutoff",
        cutoff: float | None = None,
        min_survival: float | None = 0.05,
        nonnegative: bool = True,
    ):
        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        if method not in ("cutoff", "ipcw"):
            raise ValueError("method must be 'cutoff' or 'ipcw'.")
        self.method = method
        if cutoff is not None:
            c0 = float(cutoff)
            if not math.isfinite(c0):
                raise ValueError("cutoff must be finite or None.")
            self.cutoff = c0
        else:
            self.cutoff = None
        if min_survival is None:
            self.min_survival: float | None = None
        else:
            ms = float(min_survival)
            if not (0.0 <= ms <= 1.0):
                raise ValueError("min_survival must lie in [0, 1] or be None.")
            self.min_survival = None if ms == 0.0 else ms
        self.nonnegative = bool(nonnegative)
        self.calibration_scores_ = None
        self._weights = None
        self._cutoff = None
        self._km_t = None
        self._km_s = None
        self.n_clipped_ = 0
        self._cache: dict = {}

    def _apply_survival_floor(self, g: np.ndarray) -> tuple[np.ndarray, int]:
        if self.min_survival is None:
            if np.any(g <= 0.0):
                raise ValueError("Encountered zero censoring survival probability with min_survival=None.")
            return g, 0
        clipped = np.maximum(g, self.min_survival)
        return clipped, int(np.sum(clipped != g))

    def calibrate(
        self,
        X=None,
        times=None,
        events=None,
        *,
        y_pred=None,
        censoring_survival=None,
    ):
        """Calibrate survival lower prediction bounds on right-censored data."""
        if times is None or events is None:
            raise TypeError("calibrate() needs observed times and event indicators (1=event, 0=censored).")
        t = np.asarray(times, dtype=float).ravel()
        e = _validate_binary_events(events)
        yhat = self._output(X, y_pred).ravel()
        n = t.shape[0]
        if n == 0 or e.shape != t.shape or yhat.shape != t.shape:
            raise ValueError("times, events, and predictions must be non-empty 1-D arrays of equal length.")
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(yhat))):
            raise ValueError("times and predictions must be finite.")

        km_t, km_s = kaplan_meier(t, ~e)

        if censoring_survival is not None:
            g_cal = np.asarray(censoring_survival, dtype=float).ravel()
            if (
                g_cal.shape != t.shape
                or not np.all(np.isfinite(g_cal))
                or np.any(g_cal <= 0.0)
                or np.any(g_cal > 1.0)
            ):
                raise ValueError("censoring_survival must lie in (0, 1], be finite, and match calibration length.")
        else:
            g_cal = None

        if self.method == "cutoff":
            if self.cutoff is not None:
                c0 = float(self.cutoff)
            else:
                ev_t = t[e]
                c0 = float(np.median(ev_t)) if ev_t.size >= 5 else float(np.median(t))
            keep = e | (t >= c0)
            if not np.any(keep):
                raise ValueError("No informative calibration subjects at the chosen cutoff.")
            t_trunc = np.minimum(t[keep], c0)
            scores = yhat[keep] - t_trunc
            raw_g = g_cal[keep] if g_cal is not None else _eval_km(km_t, km_s, t_trunc, left_limit=True)
            g_used, n_clip = self._apply_survival_floor(raw_g)
            weights = 1.0 / g_used
            cutoff_eff = c0
        else:
            if not np.any(e):
                raise ValueError("method='ipcw' requires at least one uncensored event (events == 1).")
            scores = yhat[e] - t[e]
            raw_g = g_cal[e] if g_cal is not None else _eval_km(km_t, km_s, t[e], left_limit=True)
            g_used, n_clip = self._apply_survival_floor(raw_g)
            weights = 1.0 / g_used
            cutoff_eff = None

        self._km_t = km_t
        self._km_s = km_s
        self._cutoff = cutoff_eff
        self._weights = weights
        self.calibration_scores_ = scores
        self.n_clipped_ = n_clip
        self._cache = {}
        return self

    def predict_lower_bound(
        self,
        X=None,
        *,
        y_pred=None,
        alpha=None,
        censoring_survival=None,
    ) -> np.ndarray:
        """Distribution-free lower prediction bounds of shape ``(n,)`` (or
        ``(n, A)`` for multiple alphas)."""
        if self.calibration_scores_ is None:
            raise RuntimeError("Call calibrate() before predict_lower_bound().")
        yhat = self._output(X, y_pred).ravel()
        n = yhat.shape[0]
        if n == 0 or not np.all(np.isfinite(yhat)):
            raise ValueError("Predictions must be non-empty and finite.")
        if censoring_survival is not None:
            g_te = np.asarray(censoring_survival, dtype=float).ravel()
            if (
                g_te.shape[0] != n
                or not np.all(np.isfinite(g_te))
                or np.any(g_te <= 0.0)
                or np.any(g_te > 1.0)
            ):
                raise ValueError("censoring_survival must lie in (0, 1], be finite, and match test length.")
            g_te_used, n_clip = self._apply_survival_floor(g_te)
            self.n_clipped_ = int(self.n_clipped_) + n_clip
            w_te = 1.0 / g_te_used
        else:
            w_te = np.full(n, float(np.median(self._weights)), dtype=float)

        alphas, single = self._alphas(alpha)
        outs = []
        uniform_w = bool(np.all(w_te == w_te[0]))
        for a in alphas:
            if uniform_w:
                key = (a, float(w_te[0]))
                q = self._cache.get(key)
                if q is None:
                    q = _weighted_conformal_quantile(self.calibration_scores_, self._weights, float(w_te[0]), a)
                    self._cache[key] = q
                lpb = yhat - q
            else:
                qs = _weighted_conformal_quantile_vec(self.calibration_scores_, self._weights, w_te, a)
                lpb = yhat - qs
            if self._cutoff is not None:
                lpb = np.minimum(lpb, self._cutoff)
            if self.nonnegative:
                lpb = np.maximum(lpb, 0.0)
            outs.append(lpb)
        if single:
            return outs[0]
        return np.column_stack(outs)
