"""Model-agnostic multiview conformal prediction and embedding-shift diagnostics.

Provides pure NumPy/SciPy wrappers for multimodal and multiview ensembles
(e.g., mixed fine-tuned adapter views and frozen encoder views) together with a
fast cross-validated domain-classifier permutation test for detecting broken
exchangeability between calibration and test representations.

Classes & Functions
-------------------
MultiviewConformalRegressor
    Split and normalized conformal regression intervals from per-view point
    predictions ``Y_views`` of shape ``(n_samples, n_views)``, with epistemic
    difficulty scalers (``"none"``, ``"std"``, ``"iqr"``, and
    ``"tuned_frozen_gap"``) and optional ``pyconformal.scoring`` evaluation.
MultiviewConformalClassifier
    Multiview conformal classification sets (LAC / APS / RAPS / SAPS) from
    per-view probability tensors ``P_views`` of shape
    ``(n_samples, n_views, n_classes)``, supporting arithmetic/geometric view
    pooling, view-entropy and Jensen-Shannon divergence difficulty weighting,
    and inductive Venn-Abers multiprobability calibration.
embedding_shift_diagnostic
    Pure NumPy/SciPy cross-validated ridge domain classifier with exact
    permutation p-value for diagnosing representation seams and covariate shift
    between calibration and test embeddings.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from pyconformal._quantile import _check_alpha, conformal_quantile
from pyconformal.scores import get_score
from pyconformal.scoring import (
    crps_grid,
    fold_amce,
    mcb_dsc_decomposition,
    weighted_interval_score,
    worst_slab_coverage,
)
from pyconformal.venn_abers import _IVAP, _check_merge

__all__ = [
    "MultiviewConformalRegressor",
    "MultiviewConformalClassifier",
    "OnlineMultiviewConformalRegressor",
    "OnlineMultiviewResult",
    "embedding_shift_diagnostic",
]

_REG_AGGS = ("mean", "median")
_REG_SIGMA_MODES = ("none", "std", "iqr", "tuned_frozen_gap")
_ONLINE_AGGS = ("hedge", "top_k_hedge", "median", "mean", "trimmed_mean")
_ONLINE_SIGMA_MODES = (
    "epistemic_aleatoric",
    "hybrid_mad",
    "hybrid_std",
    "ewma",
    "mad",
    "std",
    "iqr",
    "tuned_frozen_gap",
    "none",
)
_ONLINE_METHODS = ("nexcp_aci", "nexcp", "aci", "agaci", "split", "view_cqr")
_CLF_POOLING = ("arithmetic", "geometric")
_CLF_DIFFICULTY = ("none", "entropy", "jsd", "tuned_frozen_jsd")
_CLF_CALIBRATE = ("none", "venn_abers")


def _as_2d_finite(arr: Any, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {out.shape}.")
    if out.shape[0] == 0 or out.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {out.shape}.")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values (no NaN or Inf).")
    return out


def _as_1d_finite(arr: Any, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 1:
        if out.ndim == 2 and out.shape[1] == 1:
            out = out.ravel()
        else:
            raise ValueError(f"{name} must be 1-D, got shape {out.shape}.")
    if out.shape[0] == 0:
        raise ValueError(f"{name} must be non-empty.")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values (no NaN or Inf).")
    return out


def _validate_view_weights(view_weights: Any, n_views: int) -> np.ndarray | None:
    if view_weights is None:
        return None
    w = np.asarray(view_weights, dtype=np.float64)
    if w.ndim != 1 or w.shape[0] != n_views:
        raise ValueError(f"view_weights must be 1-D of length {n_views}, got shape {w.shape}.")
    if not np.all(np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("view_weights must be finite and non-negative.")
    total = float(np.sum(w))
    if total <= 0.0:
        raise ValueError("view_weights must sum to a strictly positive value.")
    return w / total


def _validate_tuned_mask(tuned_mask: Any, n_views: int, *, required: bool) -> np.ndarray | None:
    if tuned_mask is None:
        if required:
            raise ValueError("tuned_mask is required for this mode.")
        return None
    m = np.asarray(tuned_mask)
    if m.ndim != 1 or m.shape[0] != n_views:
        raise ValueError(f"tuned_mask must be 1-D boolean of length {n_views}, got shape {m.shape}.")
    if m.dtype != bool:
        if np.issubdtype(m.dtype, np.integer) and np.all((m == 0) | (m == 1)):
            m = m.astype(bool)
        else:
            raise ValueError("tuned_mask must contain boolean (or 0/1) values.")
    if required and (not np.any(m) or np.all(m)):
        raise ValueError("tuned_mask must include at least one tuned (True) and one frozen (False) view.")
    return m


def _validate_p_views(P_views: Any, name: str = "P_views") -> np.ndarray:
    P = np.asarray(P_views, dtype=np.float64)
    if P.ndim != 3:
        raise ValueError(f"{name} must be 3-D of shape (n_samples, n_views, n_classes), got shape {P.shape}.")
    n, v, k = P.shape
    if n == 0 or v == 0 or k < 2:
        raise ValueError(f"{name} must have n>=1, n_views>=1, n_classes>=2; got {P.shape}.")
    if not np.all(np.isfinite(P)):
        raise ValueError(f"{name} must contain only finite values (no NaN or Inf).")
    if P.min() < -1e-12 or P.max() > 1.0 + 1e-12:
        raise ValueError(f"{name} probabilities must lie in [0, 1].")
    row_sums = P.sum(axis=2)
    if np.max(np.abs(row_sums - 1.0)) > 1e-4:
        raise ValueError(f"Each view probability vector in {name} must sum to 1 (within 1e-4).")
    return np.clip(P, 0.0, 1.0)


def _shannon_entropy(P: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise Shannon entropy along the last axis."""
    P_safe = np.clip(P, eps, 1.0)
    return -np.sum(P * np.log(P_safe), axis=-1)


class MultiviewConformalRegressor:
    """Distribution-free conformal regression from multiview ensemble predictions.

    Given per-view point predictions ``Y_views`` of shape ``(n_samples, n_views)``
    (for instance, ``K`` fine-tuned views and ``V - K`` frozen encoder views),
    aggregates a consensus point forecast and calibrates finite-sample valid
    split / locally normalized conformal intervals using view disagreement as an
    epistemic difficulty scaler.

    Parameters
    ----------
    alpha : float, default=0.1
        Default miscoverage level strictly in ``(0, 1)``.
    agg : {"mean", "median"}, default="mean"
        Consensus point estimator across views.
    sigma_mode : {"none", "std", "iqr", "tuned_frozen_gap"}, default="std"
        Epistemic difficulty scaler:
        - ``"none"``: constant scale ``1.0`` (standard Split CP).
        - ``"std"``: ``np.std(Y_views, axis=1) + eps``.
        - ``"iqr"``: interquartile range ``Q75 - Q25 + eps``.
        - ``"tuned_frozen_gap"``: ``|mean(tuned) - mean(frozen)| + beta * std(Y_views) + eps``.
    beta : float, default=1.0
        Non-negative weight on total view standard deviation inside
        ``sigma_mode="tuned_frozen_gap"``.
    eps : float, default=1e-6
        Strictly positive stability floor preventing division by zero when views
        agree identically.
    view_weights : array-like of shape (n_views,) or None, default=None
        Optional non-negative view weights used for ``agg="mean"``.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        agg: str = "mean",
        sigma_mode: str = "std",
        beta: float = 1.0,
        eps: float = 1e-6,
        view_weights=None,
    ) -> None:
        self.alpha = _check_alpha(alpha)
        if agg not in _REG_AGGS:
            raise ValueError(f"agg must be one of {_REG_AGGS}, got {agg!r}.")
        if sigma_mode not in _REG_SIGMA_MODES:
            raise ValueError(f"sigma_mode must be one of {_REG_SIGMA_MODES}, got {sigma_mode!r}.")
        beta_f = float(beta)
        if not np.isfinite(beta_f) or beta_f < 0.0:
            raise ValueError(f"beta must be finite and >= 0, got {beta!r}.")
        eps_f = float(eps)
        if not np.isfinite(eps_f) or eps_f <= 0.0:
            raise ValueError(f"eps must be finite and > 0, got {eps!r}.")
        self.agg = agg
        self.sigma_mode = sigma_mode
        self.beta = beta_f
        self.eps = eps_f
        self.view_weights = view_weights
        self.n_views_: int | None = None
        self.tuned_mask_: np.ndarray | None = None
        self.view_weights_: np.ndarray | None = None
        self.calibration_scores_: np.ndarray | None = None
        self.q_hat_: float | None = None

    def _compute_point_and_scale(
        self,
        Y_views: np.ndarray,
        tuned_mask: np.ndarray | None,
        weights: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.agg == "mean":
            if weights is not None:
                y_hat = Y_views @ weights
            else:
                y_hat = np.mean(Y_views, axis=1)
        else:
            y_hat = np.median(Y_views, axis=1)

        if self.sigma_mode == "none":
            sigma = np.ones(Y_views.shape[0], dtype=np.float64)
        elif self.sigma_mode == "std":
            sigma = np.std(Y_views, axis=1) + self.eps
        elif self.sigma_mode == "iqr":
            q75 = np.percentile(Y_views, 75.0, axis=1)
            q25 = np.percentile(Y_views, 25.0, axis=1)
            sigma = np.maximum(q75 - q25, 0.0) + self.eps
        else:  # tuned_frozen_gap
            assert tuned_mask is not None
            mean_tuned = np.mean(Y_views[:, tuned_mask], axis=1)
            mean_frozen = np.mean(Y_views[:, ~tuned_mask], axis=1)
            gap = np.abs(mean_tuned - mean_frozen)
            disp = np.std(Y_views, axis=1)
            sigma = gap + self.beta * disp + self.eps
        return np.asarray(y_hat, dtype=np.float64), np.asarray(sigma, dtype=np.float64)

    def fit(self, Y_views_cal, y_cal, *, tuned_mask=None) -> MultiviewConformalRegressor:
        """Calibrate nonconformity scores on held-out calibration predictions."""
        keep = ("n_views_", "tuned_mask_", "view_weights_", "calibration_scores_", "q_hat_")
        saved = {k: getattr(self, k) for k in keep}
        try:
            Yv = _as_2d_finite(Y_views_cal, "Y_views_cal")
            y = _as_1d_finite(y_cal, "y_cal")
            if Yv.shape[0] != y.shape[0]:
                raise ValueError(
                    f"Y_views_cal and y_cal must have matching row counts, got {Yv.shape[0]} and {y.shape[0]}."
                )
            n_views = Yv.shape[1]
            req_mask = self.sigma_mode == "tuned_frozen_gap"
            mask = _validate_tuned_mask(tuned_mask, n_views, required=req_mask)
            weights = _validate_view_weights(self.view_weights, n_views)

            y_hat, sigma = self._compute_point_and_scale(Yv, mask, weights)
            scores = np.abs(y - y_hat) / sigma
            q_hat = conformal_quantile(scores, self.alpha)

            self.n_views_ = n_views
            self.tuned_mask_ = mask.copy() if mask is not None else None
            self.view_weights_ = weights.copy() if weights is not None else None
            self.calibration_scores_ = scores
            self.q_hat_ = q_hat
            return self
        except BaseException:
            for k, v in saved.items():
                setattr(self, k, v)
            raise

    calibrate = fit

    def _check_fitted_and_inputs(self, Y_views, tuned_mask) -> tuple[np.ndarray, np.ndarray | None]:
        if self.calibration_scores_ is None or self.n_views_ is None:
            raise RuntimeError("MultiviewConformalRegressor must be fitted before prediction.")
        Yv = _as_2d_finite(Y_views, "Y_views")
        if Yv.shape[1] != self.n_views_:
            raise ValueError(f"Expected {self.n_views_} views as in fit(), got {Yv.shape[1]}.")
        use_mask = self.tuned_mask_ if tuned_mask is None else _validate_tuned_mask(
            tuned_mask, self.n_views_, required=(self.sigma_mode == "tuned_frozen_gap")
        )
        return Yv, use_mask

    def point_and_scale(self, Y_views, *, tuned_mask=None) -> tuple[np.ndarray, np.ndarray]:
        """Return consensus point predictions and epistemic difficulty scales."""
        Yv, mask = self._check_fitted_and_inputs(Y_views, tuned_mask)
        return self._compute_point_and_scale(Yv, mask, self.view_weights_)

    def predict(self, Y_views, *, tuned_mask=None) -> np.ndarray:
        """Return consensus multiview point predictions."""
        y_hat, _ = self.point_and_scale(Y_views, tuned_mask=tuned_mask)
        return y_hat

    def predict_interval(
        self,
        Y_views,
        *,
        alpha: float | None = None,
        tuned_mask=None,
        return_point: bool = False,
    ):
        """Predict finite-sample valid conformal intervals ``(y_low, y_high)``."""
        Yv, mask = self._check_fitted_and_inputs(Y_views, tuned_mask)
        y_hat, sigma = self._compute_point_and_scale(Yv, mask, self.view_weights_)
        if alpha is None:
            q = float(self.q_hat_)
        else:
            q = conformal_quantile(self.calibration_scores_, _check_alpha(alpha))
        if math.isinf(q):
            y_low = np.full_like(y_hat, -np.inf)
            y_high = np.full_like(y_hat, np.inf)
        else:
            half = q * sigma
            y_low = y_hat - half
            y_high = y_hat + half
        if return_point:
            return y_hat, y_low, y_high
        return y_low, y_high

    def predict_quantiles(
        self,
        Y_views,
        taus=(0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95),
        *,
        tuned_mask=None,
    ) -> np.ndarray:
        """Return symmetric conformalized predictive quantiles for proper-score evaluation."""
        Yv, mask = self._check_fitted_and_inputs(Y_views, tuned_mask)
        taus_arr = np.asarray(taus, dtype=np.float64)
        if taus_arr.ndim != 1 or taus_arr.size == 0 or np.any(taus_arr <= 0.0) or np.any(taus_arr >= 1.0):
            raise ValueError("taus must be a non-empty 1-D array strictly inside (0, 1).")
        y_hat, sigma = self._compute_point_and_scale(Yv, mask, self.view_weights_)
        scores = self.calibration_scores_
        out = np.empty((Yv.shape[0], taus_arr.size), dtype=np.float64)
        for j, tau in enumerate(taus_arr):
            if abs(tau - 0.5) < 1e-12:
                out[:, j] = y_hat
            else:
                level = min(abs(2.0 * tau - 1.0), 1.0 - 1e-12)
                alpha_lv = max(1.0 - level, 1e-12)
                q = conformal_quantile(scores, alpha_lv)
                if math.isinf(q):
                    # Fall back to finite empirical max score for finite proper-score integration
                    q = float(np.max(scores))
                sign = 1.0 if tau > 0.5 else -1.0
                out[:, j] = y_hat + sign * q * sigma
        return np.sort(out, axis=1)

    def evaluate(
        self,
        Y_views_test,
        y_test,
        *,
        alpha: float | None = None,
        tuned_mask=None,
        levels: tuple[float, ...] = (0.50, 0.80, 0.90, 0.95),
    ) -> dict[str, Any]:
        """Evaluate coverage, interval sharpness, and ``pyconformal.scoring`` proper scores."""
        y = _as_1d_finite(y_test, "y_test")
        Yv, mask = self._check_fitted_and_inputs(Y_views_test, tuned_mask)
        if Yv.shape[0] != y.shape[0]:
            raise ValueError("Y_views_test and y_test must have matching row counts.")

        use_alpha = self.alpha if alpha is None else _check_alpha(alpha)
        y_hat, y_low, y_high = self.predict_interval(Yv, alpha=use_alpha, tuned_mask=mask, return_point=True)
        cov = float(np.mean((y >= y_low) & (y <= y_high)))
        width = float(np.mean(y_high - y_low))
        rmse = float(np.sqrt(np.mean((y - y_hat) ** 2)))
        mae = float(np.mean(np.abs(y - y_hat)))

        # Build paired multi-level intervals for WIS, CRPS, MCB-DSC, and fold AMCE
        lv_arr = tuple(float(lv) for lv in levels)
        taus_lo = [0.5 * (1.0 - lv) for lv in lv_arr]
        taus_hi = [1.0 - 0.5 * (1.0 - lv) for lv in lv_arr]
        taus_all = np.array(sorted(set(taus_lo + [0.5] + taus_hi)), dtype=np.float64)
        q_mat = self.predict_quantiles(Yv, taus=taus_all, tuned_mask=mask)

        lo_cols = np.column_stack([q_mat[:, int(np.argmin(np.abs(taus_all - t)))] for t in taus_lo])
        hi_cols = np.column_stack([q_mat[:, int(np.argmin(np.abs(taus_all - t)))] for t in taus_hi])
        med_col = q_mat[:, int(np.argmin(np.abs(taus_all - 0.5)))]
        alphas_lv = np.array([1.0 - lv for lv in lv_arr], dtype=np.float64)

        crps_val = float(crps_grid(q_mat, taus_all, y))
        wis_val = float(weighted_interval_score(lo_cols, hi_cols, med_col, alphas_lv, y))
        dec = mcb_dsc_decomposition(q_mat, y, metric="crps", taus=taus_all)
        amce_res = fold_amce([y], [lo_cols], [hi_cols], nominal_levels=lv_arr)
        wsc_val = float(
            worst_slab_coverage(Yv, y, y_low, y_high, n_slabs=250, delta=0.10, random_state=42)
        ) if np.all(np.isfinite(y_low)) and np.all(np.isfinite(y_high)) and Yv.shape[0] >= 10 else cov

        return {
            "alpha": use_alpha,
            "coverage": cov,
            "mean_width": width,
            "rmse": rmse,
            "mae": mae,
            "crps": crps_val,
            "wis": wis_val,
            "mcb": float(dec["mcb"]),
            "dsc": float(dec["dsc"]),
            "uncertainty": float(dec["uncertainty"]),
            "amce": float(amce_res["amce"]),
            "wsc": wsc_val,
        }


class MultiviewConformalClassifier:
    """Distribution-free conformal classification from multiview probability tensors.

    Accepts per-view class probability tensors ``P_views`` of shape
    ``(n_samples, n_views, n_classes)``, pools views via arithmetic or geometric
    (log-linear) aggregation, optionally modulates nonconformity scores using
    view epistemic disagreement (entropy, Jensen-Shannon divergence, or
    tuned-vs-frozen JSD), constructs finite-sample valid LAC / APS / RAPS / SAPS
    prediction sets, and optionally fits inductive Venn-Abers multiprobability
    calibrators for calibrated class probabilities.

    Parameters
    ----------
    alpha : float, default=0.1
        Default miscoverage level strictly in ``(0, 1)``.
    pooling : {"arithmetic", "geometric"}, default="arithmetic"
        Probability pooling rule across views.
    score : {"lac", "aps", "raps", "saps"} or score object, default="aps"
        Classification nonconformity score from :mod:`pyconformal.scores`.
    difficulty_weighting : {"none", "entropy", "jsd", "tuned_frozen_jsd"}, default="none"
        Optional epistemic disagreement modulation ``s(x, y) / (1 + gamma * d(x))``.
        Because ``d(x)`` depends solely on the unlabeled view predictions
        ``P_views[i]``, finite-sample exchangeability is preserved exactly.
    difficulty_gamma : float, default=1.0
        Non-negative modulation strength when ``difficulty_weighting != "none"``.
    calibrate_proba : {"none", "venn_abers"}, default="none"
        Optional inductive Venn-Abers probability calibration (binary exact IVAP
        for ``K=2``, One-vs-Rest normalized IVAP for ``K>2``). Conformal sets
        are calibrated directly on pooled scores so set coverage stays strictly
        distribution-free without calibration-set leakage.
    va_merge : {"log", "brier"}, default="log"
        Venn-Abers merge rule when ``calibrate_proba="venn_abers"``.
    view_weights : array-like of shape (n_views,) or None, default=None
        Optional non-negative view weights for pooling.
    eps : float, default=1e-12
        Positive numerical floor for logarithms and renormalization.
    classes : array-like or None, default=None
        Optional explicit class labels of length ``n_classes``.
    random_state : int, numpy.random.Generator or None, default=None
        Seed for randomized classification scores (APS / RAPS / SAPS).
    """

    def __init__(
        self,
        alpha: float = 0.1,
        pooling: str = "arithmetic",
        score="aps",
        difficulty_weighting: str = "none",
        difficulty_gamma: float = 1.0,
        calibrate_proba: str = "none",
        va_merge: str = "log",
        view_weights=None,
        eps: float = 1e-12,
        classes=None,
        random_state=None,
    ) -> None:
        self.alpha = _check_alpha(alpha)
        if pooling not in _CLF_POOLING:
            raise ValueError(f"pooling must be one of {_CLF_POOLING}, got {pooling!r}.")
        if difficulty_weighting not in _CLF_DIFFICULTY:
            raise ValueError(
                f"difficulty_weighting must be one of {_CLF_DIFFICULTY}, got {difficulty_weighting!r}."
            )
        gamma_f = float(difficulty_gamma)
        if not np.isfinite(gamma_f) or gamma_f < 0.0:
            raise ValueError(f"difficulty_gamma must be finite and >= 0, got {difficulty_gamma!r}.")
        if calibrate_proba not in _CLF_CALIBRATE:
            raise ValueError(
                f"calibrate_proba must be one of {_CLF_CALIBRATE}, got {calibrate_proba!r}."
            )
        eps_f = float(eps)
        if not np.isfinite(eps_f) or eps_f <= 0.0:
            raise ValueError(f"eps must be finite and > 0, got {eps!r}.")

        self.pooling = pooling
        self.score = get_score(score)
        self.difficulty_weighting = difficulty_weighting
        self.difficulty_gamma = gamma_f
        self.calibrate_proba = calibrate_proba
        self.va_merge = _check_merge(va_merge)
        self.view_weights = view_weights
        self.eps = eps_f
        self.classes = classes
        self.random_state = random_state

        self.n_views_: int | None = None
        self.n_classes_: int | None = None
        self.classes_: np.ndarray | None = None
        self.tuned_mask_: np.ndarray | None = None
        self.view_weights_: np.ndarray | None = None
        self.calibration_scores_: np.ndarray | None = None
        self.q_hat_: float | None = None
        self._ivaps_: list[_IVAP] | None = None
        self._rng = (
            random_state
            if isinstance(random_state, np.random.Generator)
            else np.random.default_rng(random_state)
        )

    def _pool_views(self, P_views: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
        n, v, k = P_views.shape
        if weights is None:
            w = np.full(v, 1.0 / v, dtype=np.float64)
        else:
            w = weights
        if self.pooling == "arithmetic":
            pooled = np.tensordot(P_views, w, axes=([1], [0]))
        else:
            log_p = np.log(np.clip(P_views, self.eps, 1.0))
            weighted_log = np.tensordot(log_p, w, axes=([1], [0]))
            weighted_log -= np.max(weighted_log, axis=1, keepdims=True)
            pooled = np.exp(weighted_log)
        row_sums = np.maximum(pooled.sum(axis=1, keepdims=True), self.eps)
        return np.clip(pooled / row_sums, 0.0, 1.0)

    def _compute_disagreement(
        self,
        P_views: np.ndarray,
        P_pooled: np.ndarray,
        tuned_mask: np.ndarray | None,
        weights: np.ndarray | None,
    ) -> np.ndarray:
        n, v, k = P_views.shape
        log_k = max(math.log(k), self.eps)
        if self.difficulty_weighting == "none":
            return np.zeros(n, dtype=np.float64)
        if self.difficulty_weighting == "entropy":
            ent = _shannon_entropy(P_pooled, eps=self.eps)
            return np.clip(ent / log_k, 0.0, 1.0)
        if self.difficulty_weighting == "jsd":
            w = np.full(v, 1.0 / v, dtype=np.float64) if weights is None else weights
            mean_p = np.tensordot(P_views, w, axes=([1], [0]))
            h_mean = _shannon_entropy(mean_p, eps=self.eps)
            h_views = _shannon_entropy(P_views, eps=self.eps)  # (n, v)
            jsd = h_mean - (h_views @ w)
            return np.clip(jsd / log_k, 0.0, 1.0)
        # tuned_frozen_jsd
        assert tuned_mask is not None
        p_tuned = np.mean(P_views[:, tuned_mask, :], axis=1)
        p_frozen = np.mean(P_views[:, ~tuned_mask, :], axis=1)
        p_mid = 0.5 * (p_tuned + p_frozen)
        jsd_tf = _shannon_entropy(p_mid, eps=self.eps) - 0.5 * (
            _shannon_entropy(p_tuned, eps=self.eps) + _shannon_entropy(p_frozen, eps=self.eps)
        )
        return np.clip(jsd_tf / math.log(2.0), 0.0, 1.0)

    def _difficulty_scale(self, disagreement: np.ndarray) -> np.ndarray:
        if self.difficulty_weighting == "none" or self.difficulty_gamma == 0.0:
            return np.ones_like(disagreement)
        return 1.0 + self.difficulty_gamma * disagreement

    def _encode_labels(self, y: np.ndarray, classes: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(classes, y)
        in_bounds = (idx >= 0) & (idx < classes.size)
        if not np.all(in_bounds) or not np.all(classes[idx] == y):
            raise ValueError("y contains labels not present in classes.")
        return idx.astype(np.int64)

    def _draw_u(self, n: int, rng: np.random.Generator) -> np.ndarray | None:
        return rng.random(n) if self.score.randomized else None

    def fit(self, P_views_cal, y_cal, *, tuned_mask=None) -> MultiviewConformalClassifier:
        """Calibrate multiview conformal sets and optional Venn-Abers probabilities."""
        keep = (
            "n_views_",
            "n_classes_",
            "classes_",
            "tuned_mask_",
            "view_weights_",
            "calibration_scores_",
            "q_hat_",
            "_ivaps_",
            "_rng",
        )
        saved = {k: getattr(self, k) for k in keep}
        try:
            Pv = _validate_p_views(P_views_cal, "P_views_cal")
            y = np.asarray(y_cal).ravel()
            n, n_views, n_classes = Pv.shape
            if y.shape[0] != n:
                raise ValueError(
                    f"P_views_cal and y_cal must have matching row counts, got {n} and {y.shape[0]}."
                )
            classes = (
                np.arange(n_classes)
                if self.classes is None
                else np.asarray(self.classes)
            )
            if classes.ndim != 1 or classes.shape[0] != n_classes:
                raise ValueError(f"classes must have length {n_classes}, got shape {classes.shape}.")
            order = np.argsort(classes)
            if not np.array_equal(order, np.arange(n_classes)):
                raise ValueError("classes must be strictly sorted in ascending order.")
            if np.any(classes[1:] == classes[:-1]):
                raise ValueError("classes must contain distinct labels.")
            y_idx = self._encode_labels(y, classes)

            req_mask = self.difficulty_weighting == "tuned_frozen_jsd"
            mask = _validate_tuned_mask(tuned_mask, n_views, required=req_mask)
            weights = _validate_view_weights(self.view_weights, n_views)

            # Reset RNG deterministically if integer seed was provided (idempotent repeated fit)
            rng = (
                self.random_state
                if isinstance(self.random_state, np.random.Generator)
                else np.random.default_rng(self.random_state)
            )

            P_pool = self._pool_views(Pv, weights)
            dis = self._compute_disagreement(Pv, P_pool, mask, weights)
            scale = self._difficulty_scale(dis)
            u = self._draw_u(n, rng)
            raw_scores = self.score.label_scores(P_pool, y_idx, u)
            scores = raw_scores / scale
            q_hat = conformal_quantile(scores, self.alpha)

            ivaps: list[_IVAP] | None = None
            if self.calibrate_proba == "venn_abers":
                if n_classes == 2:
                    iv = _IVAP(merge=self.va_merge).fit(P_pool[:, 1], (y_idx == 1).astype(np.int64))
                    ivaps = [iv]
                else:
                    ivaps = [
                        _IVAP(merge=self.va_merge).fit(P_pool[:, c], (y_idx == c).astype(np.int64))
                        for c in range(n_classes)
                    ]

            self.n_views_ = n_views
            self.n_classes_ = n_classes
            self.classes_ = classes
            self.tuned_mask_ = mask.copy() if mask is not None else None
            self.view_weights_ = weights.copy() if weights is not None else None
            self.calibration_scores_ = scores
            self.q_hat_ = q_hat
            self._ivaps_ = ivaps
            self._rng = rng
            return self
        except BaseException:
            for k, v in saved.items():
                setattr(self, k, v)
            raise

    calibrate = fit

    def _check_fitted_and_inputs(self, P_views, tuned_mask) -> tuple[np.ndarray, np.ndarray | None]:
        if self.calibration_scores_ is None or self.n_views_ is None or self.n_classes_ is None:
            raise RuntimeError("MultiviewConformalClassifier must be fitted before prediction.")
        Pv = _validate_p_views(P_views, "P_views")
        if Pv.shape[1] != self.n_views_ or Pv.shape[2] != self.n_classes_:
            raise ValueError(
                f"Expected shape (n, {self.n_views_}, {self.n_classes_}) as in fit(), got {Pv.shape}."
            )
        use_mask = self.tuned_mask_ if tuned_mask is None else _validate_tuned_mask(
            tuned_mask, self.n_views_, required=(self.difficulty_weighting == "tuned_frozen_jsd")
        )
        return Pv, use_mask

    def pool_and_disagreement(self, P_views, *, tuned_mask=None) -> tuple[np.ndarray, np.ndarray]:
        """Return pooled consensus probabilities ``(n, K)`` and disagreement ``(n,)``."""
        Pv, mask = self._check_fitted_and_inputs(P_views, tuned_mask)
        P_pool = self._pool_views(Pv, self.view_weights_)
        dis = self._compute_disagreement(Pv, P_pool, mask, self.view_weights_)
        return P_pool, dis

    def predict_p0_p1(self, P_views, *, tuned_mask=None) -> tuple[np.ndarray, np.ndarray]:
        """Return Venn-Abers multiprobability bounds ``(p0, p1)``."""
        if self.calibrate_proba != "venn_abers" or self._ivaps_ is None:
            raise RuntimeError("predict_p0_p1 requires calibrate_proba='venn_abers' and fit().")
        P_pool, _ = self.pool_and_disagreement(P_views, tuned_mask=tuned_mask)
        if self.n_classes_ == 2:
            pair = self._ivaps_[0].predict_p0_p1(P_pool[:, 1])
            return np.asarray(pair[:, 0], dtype=np.float64), np.asarray(pair[:, 1], dtype=np.float64)
        n, k = P_pool.shape
        p0 = np.empty((n, k), dtype=np.float64)
        p1 = np.empty((n, k), dtype=np.float64)
        for c, iv in enumerate(self._ivaps_):
            pair = iv.predict_p0_p1(P_pool[:, c])
            p0[:, c] = pair[:, 0]
            p1[:, c] = pair[:, 1]
        return p0, p1

    def predict_proba(self, P_views, *, tuned_mask=None) -> np.ndarray:
        """Return pooled (or Venn-Abers calibrated) class probabilities of shape ``(n, K)``."""
        P_pool, _ = self.pool_and_disagreement(P_views, tuned_mask=tuned_mask)
        if self.calibrate_proba != "venn_abers" or self._ivaps_ is None:
            return P_pool
        if self.n_classes_ == 2:
            p_pos = self._ivaps_[0].predict_proba(P_pool[:, 1])[:, 1]
            p_pos = np.clip(p_pos, 0.0, 1.0)
            return np.column_stack([1.0 - p_pos, p_pos])
        n, k = P_pool.shape
        raw = np.empty((n, k), dtype=np.float64)
        for c, iv in enumerate(self._ivaps_):
            raw[:, c] = iv.predict_proba(P_pool[:, c])[:, 1]
        totals = raw.sum(axis=1, keepdims=True)
        safe = np.where(totals > self.eps, raw / np.maximum(totals, self.eps), 1.0 / k)
        return np.clip(safe, 0.0, 1.0)

    def predict_set(self, P_views, *, alpha: float | None = None, tuned_mask=None) -> np.ndarray:
        """Return boolean prediction-set mask of shape ``(n, K)``."""
        Pv, mask = self._check_fitted_and_inputs(P_views, tuned_mask)
        P_pool = self._pool_views(Pv, self.view_weights_)
        dis = self._compute_disagreement(Pv, P_pool, mask, self.view_weights_)
        scale = self._difficulty_scale(dis)
        if alpha is None:
            q = float(self.q_hat_)
        else:
            q = conformal_quantile(self.calibration_scores_, _check_alpha(alpha))
        if math.isinf(q):
            return np.ones((Pv.shape[0], self.n_classes_), dtype=bool)
        u = self._draw_u(Pv.shape[0], self._rng)
        all_scores = self.score.scores(P_pool, u) / scale[:, None]
        return np.asarray(all_scores <= q, dtype=bool)

    def predict_labels(self, P_views, *, alpha: float | None = None, tuned_mask=None) -> list[np.ndarray]:
        """Return list of predicted class label arrays per sample."""
        mask = self.predict_set(P_views, alpha=alpha, tuned_mask=tuned_mask)
        assert self.classes_ is not None
        return [self.classes_[row] for row in mask]

    def evaluate(self, P_views_test, y_test, *, alpha: float | None = None, tuned_mask=None) -> dict[str, Any]:
        """Evaluate set coverage, set size, log loss, Brier score, and view disagreement."""
        Pv, mask = self._check_fitted_and_inputs(P_views_test, tuned_mask)
        y = np.asarray(y_test).ravel()
        if y.shape[0] != Pv.shape[0]:
            raise ValueError("P_views_test and y_test must have matching row counts.")
        assert self.classes_ is not None
        y_idx = self._encode_labels(y, self.classes_)
        use_alpha = self.alpha if alpha is None else _check_alpha(alpha)

        sets = self.predict_set(Pv, alpha=use_alpha, tuned_mask=mask)
        probs = self.predict_proba(Pv, tuned_mask=mask)
        _, dis = self.pool_and_disagreement(Pv, tuned_mask=mask)

        cov = float(np.mean(sets[np.arange(Pv.shape[0]), y_idx]))
        sizes = sets.sum(axis=1)
        p_true = np.clip(probs[np.arange(Pv.shape[0]), y_idx], self.eps, 1.0)
        log_loss = float(-np.mean(np.log(p_true)))
        one_hot = np.zeros_like(probs)
        one_hot[np.arange(Pv.shape[0]), y_idx] = 1.0
        brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

        return {
            "alpha": use_alpha,
            "coverage": cov,
            "avg_set_size": float(np.mean(sizes)),
            "singleton_rate": float(np.mean(sizes == 1)),
            "empty_rate": float(np.mean(sizes == 0)),
            "log_loss": log_loss,
            "brier": brier,
            "mean_disagreement": float(np.mean(dis)),
        }


def _rankdata_average(values: np.ndarray) -> np.ndarray:
    """Exact 1-indexed average ranks (matching scipy.stats.rankdata(method='average')) in pure NumPy."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = arr.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_arr = arr[order]
    # Identify boundaries of tie runs
    diff = np.empty(n, dtype=bool)
    diff[0] = True
    diff[1:] = sorted_arr[1:] != sorted_arr[:-1]
    starts = np.flatnonzero(diff)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    # Average 1-indexed rank for run [start, end) is 0.5 * (start + 1 + end)
    avg_ranks = 0.5 * (starts + 1.0 + ends)
    run_ids = np.cumsum(diff) - 1
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = avg_ranks[run_ids]
    return ranks


def _roc_auc_exact(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney ROC AUC in pure NumPy."""
    y = y_true.astype(np.int64)
    n1 = int(np.sum(y == 1))
    n0 = int(y.size - n1)
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = _rankdata_average(scores)
    sum_pos = float(np.sum(ranks[y == 1]))
    return (sum_pos - 0.5 * n1 * (n1 + 1)) / (n1 * n0)


def _ridge_projection_operator(Z_tr: np.ndarray, Z_val: np.ndarray, reg: float) -> np.ndarray:
    """Return exact ridge prediction map ``M = Z_val (Z_tr^T Z_tr + reg I)^-1 Z_tr^T``.

    Uses primal Cholesky when ``d <= n_tr`` and dual Woodbury Cholesky when ``d > n_tr``,
    handling high-dimensional embeddings (e.g., ``d = 1024``) in sub-millisecond time
    in pure NumPy.
    """
    n_tr, d = Z_tr.shape
    if d <= n_tr:
        gram = Z_tr.T @ Z_tr
        gram[np.diag_indices(d)] += reg
        L = np.linalg.cholesky(gram)
        W = np.linalg.solve(L.T, np.linalg.solve(L, Z_val.T))
        return W.T @ Z_tr.T
    kern = Z_tr @ Z_tr.T
    kern[np.diag_indices(n_tr)] += reg
    L = np.linalg.cholesky(kern)
    K_vt = Z_val @ Z_tr.T
    return np.linalg.solve(L.T, np.linalg.solve(L, K_vt.T)).T


def embedding_shift_diagnostic(
    X_cal=None,
    X_test=None,
    n_splits: int = 5,
    n_permutations: int = 200,
    random_state=42,
    *,
    alpha_level: float = 0.05,
    auc_threshold: float = 0.55,
    reg: float | None = None,
    scores_cal=None,
    scores_test=None,
) -> dict[str, Any]:
    """Diagnose exchangeability / covariate shift and label-conditional memorization shift.

    Runs up to two complementary exact permutation tests (pure NumPy/SciPy,
    zero PyTorch dependency):

    1. **Marginal embedding shift (``X_cal`` vs ``X_test``):** cross-validated
       ridge-regularized linear domain classifier with Phipson-Smyth
       permutation p-value reusing fold projection operators across all
       permutations.
    2. **Score / residual memorization shift (optional ``scores_cal`` vs
       ``scores_test``):** exact one-sided Mann-Whitney U permutation test for
       stochastic dominance ``P(S_test > S_cal) > 0.5``, catching fine-tuned
       encoder memorization (conditional ``P(Y | Z)`` shift) that causes
       conformal under-coverage even when marginal embeddings ``P(Z)`` look
       indistinguishable (AUC ~ 0.50).

    Parameters
    ----------
    X_cal : array-like of shape (n_cal, d) or None
        Calibration feature or embedding matrix. May be None if both
        ``scores_cal`` and ``scores_test`` are supplied for a score-only audit.
    X_test : array-like of shape (n_test, d) or None
        Test feature or embedding matrix.
    n_splits : int, default=5
        Number of cross-validation folds (must satisfy ``2 <= n_splits <= n_cal + n_test``).
    n_permutations : int, default=200
        Number of random label permutations for finite-sample p-values.
    random_state : int, numpy.random.Generator or None, default=42
        Random seed or generator for fold assignment and permutations.
    alpha_level : float, default=0.05
        Significance threshold for flagging ``shift_detected``.
    auc_threshold : float, default=0.55
        Minimum practical AUC effect size required alongside ``p_value < alpha_level``
        to raise a shift warning.
    reg : float or None, default=None
        L2 ridge regularization strength. If None, uses ``max(1.0, float(d))``.
    scores_cal : array-like of shape (n_cal,) or None, default=None
        Optional calibration nonconformity scores or absolute residuals.
    scores_test : array-like of shape (n_test,) or None, default=None
        Optional held-out test nonconformity scores or absolute residuals.

    Returns
    -------
    dict
        ``{"auc", "p_value", "shift_detected", "embedding_shift_detected",
        "score_shift_auc", "score_shift_p_value", "score_shift_detected",
        "shift_type", "warning", "n_cal", "n_test", "n_features", "n_splits",
        "n_permutations", "null_auc_mean", "null_auc_std", "reg"}``.
    """
    has_emb = (X_cal is not None) or (X_test is not None)
    has_scores = (scores_cal is not None) or (scores_test is not None)
    if not has_emb and not has_scores:
        raise ValueError("Provide (X_cal, X_test), (scores_cal, scores_test), or both.")
    if has_emb and (X_cal is None or X_test is None):
        raise ValueError("Both X_cal and X_test must be provided together.")
    if has_scores and (scores_cal is None or scores_test is None):
        raise ValueError("Both scores_cal and scores_test must be provided together.")

    if not isinstance(n_permutations, (int, np.integer)) or n_permutations < 0:
        raise ValueError(f"n_permutations must be an integer >= 0, got {n_permutations!r}.")
    alpha_f = _check_alpha(alpha_level)
    auc_thr = float(auc_threshold)
    if not np.isfinite(auc_thr) or not 0.5 <= auc_thr < 1.0:
        raise ValueError(f"auc_threshold must be in [0.5, 1.0), got {auc_threshold!r}.")

    sc_c = _as_1d_finite(scores_cal, "scores_cal") if has_scores else None
    sc_t = _as_1d_finite(scores_test, "scores_test") if has_scores else None
    if has_scores and (sc_c.shape[0] < 2 or sc_t.shape[0] < 2):
        raise ValueError(
            f"Both scores_cal and scores_test require at least 2 entries, got {sc_c.shape[0]} and {sc_t.shape[0]}."
        )

    rng = (
        random_state
        if isinstance(random_state, np.random.Generator)
        else np.random.default_rng(random_state)
    )
    n_perm = int(n_permutations)

    # 1. Optional marginal embedding shift test
    if has_emb:
        Xc = _as_2d_finite(X_cal, "X_cal")
        Xt = _as_2d_finite(X_test, "X_test")
        n_cal, d_c = Xc.shape
        n_test, d_t = Xt.shape
        if d_c != d_t:
            raise ValueError(f"X_cal and X_test must have identical feature counts, got {d_c} and {d_t}.")
        if n_cal < 2 or n_test < 2:
            raise ValueError(f"Both X_cal and X_test require at least 2 rows, got {n_cal} and {n_test}.")
        if not isinstance(n_splits, (int, np.integer)) or n_splits < 2:
            raise ValueError(f"n_splits must be an integer >= 2, got {n_splits!r}.")
        n_total = n_cal + n_test
        if n_splits > n_total:
            raise ValueError(f"n_splits ({n_splits}) cannot exceed total rows ({n_total}).")
        if has_scores and (sc_c.shape[0] != n_cal or sc_t.shape[0] != n_test):
            raise ValueError(
                f"scores_cal ({sc_c.shape[0]}) and scores_test ({sc_t.shape[0]}) must match "
                f"X_cal ({n_cal}) and X_test ({n_test}) row counts."
            )
        X = np.vstack([Xc, Xt])
        y = np.concatenate([np.zeros(n_cal, dtype=np.float64), np.ones(n_test, dtype=np.float64)])
        d = d_c
        reg_val = float(max(1.0, float(d))) if reg is None else float(reg)
        if not np.isfinite(reg_val) or reg_val <= 0.0:
            raise ValueError(f"reg must be finite and > 0, got {reg!r}.")

        col_std = np.std(X, axis=0)
        active = col_std > 1e-12
        if not np.any(active):
            auc_obs, p_val, null_mean, null_std = 0.5, 1.0, 0.5, 0.0
        else:
            X_act = X[:, active]
            perm_idx = rng.permutation(n_total)
            folds = np.array_split(perm_idx, int(n_splits))

            Y_mat = np.empty((n_total, 1 + n_perm), dtype=np.float64)
            Y_mat[:, 0] = y
            for b in range(1, 1 + n_perm):
                Y_mat[:, b] = rng.permutation(y)

            S_oof = np.empty((n_total, 1 + n_perm), dtype=np.float64)
            for val_idx in folds:
                mask_tr = np.ones(n_total, dtype=bool)
                mask_tr[val_idx] = False
                tr_idx = np.flatnonzero(mask_tr)

                X_tr = X_act[tr_idx]
                X_val = X_act[val_idx]
                mu = np.mean(X_tr, axis=0)
                sd = np.std(X_tr, axis=0)
                sd = np.where(sd > 1e-12, sd, 1.0)
                Z_tr = (X_tr - mu) / sd
                Z_val = (X_val - mu) / sd

                M = _ridge_projection_operator(Z_tr, Z_val, reg_val)
                Y_tr = Y_mat[tr_idx]
                y_bar = np.mean(Y_tr, axis=0, keepdims=True)
                S_oof[val_idx] = M @ (Y_tr - y_bar)

            auc_obs = float(_roc_auc_exact(Y_mat[:, 0], S_oof[:, 0]))
            if n_perm > 0:
                null_aucs = np.array(
                    [_roc_auc_exact(Y_mat[:, b], S_oof[:, b]) for b in range(1, 1 + n_perm)],
                    dtype=np.float64,
                )
                p_val = float((1 + np.sum(null_aucs >= auc_obs - 1e-15)) / (n_perm + 1))
                null_mean = float(np.mean(null_aucs))
                null_std = float(np.std(null_aucs))
            else:
                p_val, null_mean, null_std = 1.0, 0.5, 0.0
        emb_shift_detected = bool((p_val < alpha_f) and (auc_obs > auc_thr))
    else:
        n_cal = int(sc_c.shape[0])
        n_test = int(sc_t.shape[0])
        d = 0
        reg_val = 0.0
        auc_obs, p_val, null_mean, null_std = 0.5, 1.0, 0.5, 0.0
        emb_shift_detected = False

    # 2. Optional score / residual memorization shift test (stochastic dominance S_test > S_cal)
    score_auc: float | None = None
    score_p: float | None = None
    score_shift_detected = False
    if has_scores:
        pooled_s = np.concatenate([sc_c, sc_t])
        y_s = np.concatenate([np.zeros(n_cal, dtype=np.float64), np.ones(n_test, dtype=np.float64)])
        ranks = _rankdata_average(pooled_s)
        n_pos = float(n_test)
        n_neg = float(n_cal)
        denom = n_pos * n_neg
        pos_offset = n_pos * (n_pos + 1.0) / 2.0
        score_auc = float((float(np.sum(ranks[n_cal:])) - pos_offset) / denom)
        if n_perm > 0:
            # Vectorized permutation null over precomputed ranks (O(n_perm * n_total))
            exceed = 0
            for _ in range(n_perm):
                perm_r = rng.permutation(ranks)
                auc_b = (float(np.sum(perm_r[n_cal:])) - pos_offset) / denom
                if auc_b >= score_auc - 1e-15:
                    exceed += 1
            score_p = float((1 + exceed) / (n_perm + 1))
        else:
            score_p = 1.0
        score_shift_detected = bool((score_p < alpha_f) and (score_auc > auc_thr))
        if not has_emb:
            auc_obs = score_auc
            p_val = score_p

    shift_detected = bool(emb_shift_detected or score_shift_detected)
    if emb_shift_detected and score_shift_detected:
        shift_type = "both"
        warning = (
            f"Both embedding covariate shift (CV AUC={auc_obs:.3f}, p={p_val:.4f}) and "
            f"score memorization shift (P(S_test > S_cal)={score_auc:.3f}, p={score_p:.4f}) detected. "
            "Naive split or cross-conformal coverage guarantees may undercover."
        )
    elif emb_shift_detected:
        shift_type = "embedding_marginal"
        warning = (
            f"Embedding exchangeability shift detected (CV AUC={auc_obs:.3f}, p={p_val:.4f} < {alpha_f}). "
            "Calibration and test representations are distinguishable; naive split or cross-conformal "
            "coverage guarantees may undercover. Consider multiview mixing or shift-aware weighting."
        )
    elif score_shift_detected:
        shift_type = "score_memorization"
        warning = (
            f"Score memorization shift detected (P(S_test > S_cal)={score_auc:.3f}, p={score_p:.4f} < {alpha_f}) "
            f"despite indistinguishable marginal embeddings (CV AUC={auc_obs:.3f}). "
            "Fine-tuned encoders can memorize calibration labels without shifting marginal P(Z); "
            "hold out calibration strictly outside encoder fine-tuning or use multiview mixing."
        )
    else:
        shift_type = "none"
        warning = None

    return {
        "auc": auc_obs,
        "p_value": p_val,
        "shift_detected": shift_detected,
        "embedding_shift_detected": emb_shift_detected,
        "score_shift_auc": score_auc,
        "score_shift_p_value": score_p,
        "score_shift_detected": score_shift_detected,
        "shift_type": shift_type,
        "warning": warning,
        "n_cal": n_cal,
        "n_test": n_test,
        "n_features": d,
        "n_splits": int(n_splits),
        "n_permutations": n_perm,
        "null_auc_mean": null_mean,
        "null_auc_std": null_std,
        "reg": reg_val,
    }


def _weighted_quantile_1d(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Weighted lower empirical quantile in pure NumPy."""
    if values.size == 0:
        return 0.0
    qf = float(np.clip(q, 0.0, 1.0))
    order = np.argsort(values, kind="mergesort")
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w)
    tot = float(cw[-1])
    if tot <= 0.0:
        return float(np.quantile(v, qf))
    idx = int(np.searchsorted(cw, qf * tot, side="left"))
    return float(v[min(idx, v.size - 1)])


@dataclass
class OnlineMultiviewResult:
    """Outcome of :meth:`OnlineMultiviewConformalRegressor.run`.

    Attributes
    ----------
    point : ndarray of shape (T,)
        Strictly causal consensus point forecasts.
    lower : ndarray of shape (T,)
        Lower interval endpoints.
    upper : ndarray of shape (T,)
        Upper interval endpoints.
    sigma : ndarray of shape (T,)
        Causal local epistemic / aleatoric scale used at each round.
    alphas : ndarray of shape (T,)
        Adaptive miscoverage level at each round.
    covered : ndarray of bool of shape (T,)
        Indicator ``(y >= lower) & (y <= upper)``.
    view_weights : ndarray of shape (T, V)
        Causal view weights applied at each round.
    alpha : float
        Nominal miscoverage target.
    warmup : int
        Number of initial warmup steps excluded from summary metrics.
    y : ndarray of shape (T,)
        Realized target series.
    raw_disagreement : ndarray of shape (T,)
        Per-step robust view dispersion (MAD) for conditional-coverage audits.
    """

    point: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    sigma: np.ndarray
    alphas: np.ndarray
    covered: np.ndarray
    view_weights: np.ndarray
    alpha: float
    warmup: int
    y: np.ndarray
    raw_disagreement: np.ndarray

    def _eval_slice(self) -> slice:
        w = min(max(int(self.warmup), 0), max(self.y.size - 1, 0))
        return slice(w, None)

    @property
    def coverage(self) -> float:
        """Empirical coverage over post-warmup rounds."""
        return float(np.mean(self.covered[self._eval_slice()]))

    @property
    def mean_width(self) -> float:
        """Mean interval width over post-warmup rounds."""
        sl = self._eval_slice()
        return float(np.mean(self.upper[sl] - self.lower[sl]))

    @property
    def interval_score(self) -> float:
        """Mean Winkler / Interval Score at ``self.alpha`` over post-warmup rounds."""
        sl = self._eval_slice()
        y = self.y[sl]
        lo = self.lower[sl]
        hi = self.upper[sl]
        sc = (hi - lo) + (2.0 / self.alpha) * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0))
        return float(np.mean(sc))

    @property
    def hi_vol_coverage(self) -> float:
        """Coverage on the highest-disagreement quartile of post-warmup rounds."""
        sl = self._eval_slice()
        d = self.raw_disagreement[sl]
        c = self.covered[sl]
        if d.size == 0:
            return float("nan")
        mask = d >= np.percentile(d, 75.0)
        return float(np.mean(c[mask])) if np.any(mask) else float(np.mean(c))

    @property
    def rmse(self) -> float:
        """Root mean squared error of consensus point forecast over post-warmup rounds."""
        sl = self._eval_slice()
        return float(np.sqrt(np.mean((self.y[sl] - self.point[sl]) ** 2)))

    @property
    def mae(self) -> float:
        """Mean absolute error of consensus point forecast over post-warmup rounds."""
        sl = self._eval_slice()
        return float(np.mean(np.abs(self.y[sl] - self.point[sl])))

    def evaluate(self) -> dict[str, float]:
        """Return summary metrics dictionary over post-warmup rounds."""
        return {
            "alpha": float(self.alpha),
            "coverage": self.coverage,
            "hi_vol_coverage": self.hi_vol_coverage,
            "mean_width": self.mean_width,
            "interval_score": self.interval_score,
            "rmse": self.rmse,
            "mae": self.mae,
        }


class OnlineMultiviewConformalRegressor:
    """Strictly causal online conformal forecaster for multimodal & multi-model views.

    Combines robust online view aggregation (Huber-capped Fixed-Share Hedge,
    top-K Hedge, median, trimmed mean, or mean) with causal epistemic + aleatoric
    scale normalization and delayed-feedback online conformal tracking
    (NexCP + ACI, NexCP, ACI, AgACI, expanding Split CP, or View-CQR).

    All state updates respect the forecast ``horizon >= 1``: the forecast
    issued at step ``t`` uses strictly information available from steps
    ``<= t - horizon`` (zero future lookahead leakage).

    Parameters
    ----------
    alpha : float, default=0.1
        Target miscoverage rate strictly in ``(0, 1)``.
    horizon : int, default=1
        Forecast horizon ``h >= 1`` controlling delayed feedback. When
        ``horizon=h``, the observation ``y_t`` is queued and enters calibration
        buffers, Hedge weights, EWMA volatility, and ACI updates only after
        ``h`` steps.
    agg : {"hedge", "top_k_hedge", "median", "mean", "trimmed_mean"}, default="hedge"
        Online view consensus aggregator. ``"hedge"`` and ``"top_k_hedge"``
        apply Huber-capped Fixed-Share exponential weights (immune to a single
        divergent or exploding forecaster).
    sigma_mode : {"epistemic_aleatoric", "hybrid_mad", "hybrid_std", "ewma", "mad", "std", "iqr", "tuned_frozen_gap", "none"}, default="epistemic_aleatoric"
        Strictly causal local uncertainty scaler. Hybrid modes apply a causal
        running-median Papadopoulos floor ``(1 - scale_rho) * s_med + scale_rho * min(s_t, scale_cap * s_med) + eps``
        preventing width explosions when view disagreement vanishes or spikes.
    method : {"nexcp_aci", "nexcp", "aci", "agaci", "split", "view_cqr"}, default="nexcp_aci"
        Online conformal quantile tracker applied to normalized residuals.
    signed : bool, default=False
        If ``False``, calibrates symmetric absolute normalized scores ``|z_t|``.
        If ``True``, calibrates separate lower/upper signed normalized quantiles
        ``z_t = (y_t - y_hat_t) / sigma_t`` (useful for skewed demand/shocks).
    gamma : float, default=0.02
        ACI step size (used by ``"aci"`` and ``"nexcp_aci"``).
    decay : float, default=0.98
        Exponential forgetting factor in ``(0, 1]`` for ``"nexcp"``,
        ``"nexcp_aci"``, ``"agaci"``, and ``"view_cqr"``.
    window : int, default=250
        Rolling maximum calibration buffer size.
    warmup : int, default=20
        Initial rounds before post-warmup summary evaluation.
    top_k : int or None, default=3
        Number of lowest-loss views retained by ``agg="top_k_hedge"``.
    scale_rho : float, default=0.5
        Blending weight on instantaneous dispersion inside hybrid scalers.
    ewma_alpha : float, default=0.15
        EWMA smoothing rate for causal aleatoric residual volatility.
    scale_cap : float, default=6.0
        Spike cap multiple of causal running median dispersion.
    hedge_eta : float, default=0.35
        Learning rate for Huber-capped Fixed-Share Hedge view weighting.
    hedge_share : float, default=0.03
        Fixed-share uniform mixing floor preventing permanent view extinction.
    eps : float, default=1e-6
        Strictly positive numerical stability floor.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        *,
        horizon: int = 1,
        agg: str = "hedge",
        sigma_mode: str = "epistemic_aleatoric",
        method: str = "nexcp_aci",
        signed: bool = False,
        gamma: float = 0.02,
        decay: float = 0.98,
        window: int = 250,
        warmup: int = 20,
        top_k: int | None = 3,
        scale_rho: float = 0.5,
        ewma_alpha: float = 0.15,
        scale_cap: float = 6.0,
        hedge_eta: float = 0.35,
        hedge_share: float = 0.03,
        eps: float = 1e-6,
    ) -> None:
        self.alpha = _check_alpha(alpha)
        if not isinstance(horizon, (int, np.integer)) or int(horizon) < 1:
            raise ValueError(f"horizon must be an integer >= 1, got {horizon!r}.")
        if agg not in _ONLINE_AGGS:
            raise ValueError(f"agg must be one of {_ONLINE_AGGS}, got {agg!r}.")
        if sigma_mode not in _ONLINE_SIGMA_MODES:
            raise ValueError(f"sigma_mode must be one of {_ONLINE_SIGMA_MODES}, got {sigma_mode!r}.")
        if method not in _ONLINE_METHODS:
            raise ValueError(f"method must be one of {_ONLINE_METHODS}, got {method!r}.")
        if not np.isfinite(gamma) or gamma < 0.0:
            raise ValueError(f"gamma must be finite and >= 0, got {gamma!r}.")
        if not np.isfinite(decay) or not (0.0 < decay <= 1.0):
            raise ValueError(f"decay must lie in (0, 1], got {decay!r}.")
        if not isinstance(window, (int, np.integer)) or int(window) < 2:
            raise ValueError(f"window must be an integer >= 2, got {window!r}.")
        if not isinstance(warmup, (int, np.integer)) or int(warmup) < 1:
            raise ValueError(f"warmup must be an integer >= 1, got {warmup!r}.")
        if top_k is not None and (not isinstance(top_k, (int, np.integer)) or int(top_k) < 1):
            raise ValueError(f"top_k must be None or integer >= 1, got {top_k!r}.")
        if not np.isfinite(scale_rho) or not (0.0 <= scale_rho <= 1.0):
            raise ValueError(f"scale_rho must lie in [0, 1], got {scale_rho!r}.")
        if not np.isfinite(ewma_alpha) or not (0.0 < ewma_alpha <= 1.0):
            raise ValueError(f"ewma_alpha must lie in (0, 1], got {ewma_alpha!r}.")
        if not np.isfinite(scale_cap) or scale_cap < 1.0:
            raise ValueError(f"scale_cap must be finite and >= 1.0, got {scale_cap!r}.")
        if not np.isfinite(hedge_eta) or hedge_eta < 0.0:
            raise ValueError(f"hedge_eta must be finite and >= 0, got {hedge_eta!r}.")
        if not np.isfinite(hedge_share) or not (0.0 <= hedge_share <= 1.0):
            raise ValueError(f"hedge_share must lie in [0, 1], got {hedge_share!r}.")
        if not np.isfinite(eps) or eps <= 0.0:
            raise ValueError(f"eps must be finite and > 0, got {eps!r}.")

        self.horizon = int(horizon)
        self.agg = agg
        self.sigma_mode = sigma_mode
        self.method = method
        self.signed = bool(signed)
        self.gamma = float(gamma)
        self.decay = float(decay)
        self.window = int(window)
        self.warmup = int(warmup)
        self.top_k = None if top_k is None else int(top_k)
        self.scale_rho = float(scale_rho)
        self.ewma_alpha = float(ewma_alpha)
        self.scale_cap = float(scale_cap)
        self.hedge_eta = float(hedge_eta)
        self.hedge_share = float(hedge_share)
        self.eps = float(eps)
        self._started = False

    def start(self, n_views: int, *, tuned_mask=None) -> OnlineMultiviewConformalRegressor:
        """Reset all streaming causal state for ``n_views`` forecast views."""
        nv = int(n_views)
        if nv < 1:
            raise ValueError(f"n_views must be >= 1, got {n_views!r}.")
        req_mask = self.sigma_mode == "tuned_frozen_gap"
        mask = _validate_tuned_mask(tuned_mask, nv, required=req_mask)

        self.n_views_ = nv
        self.tuned_mask_ = mask.copy() if mask is not None else None
        self.alpha_t_ = float(self.alpha)
        self.view_weights_ = np.full(nv, 1.0 / nv, dtype=np.float64)
        self._ewma_view_loss = np.zeros(nv, dtype=np.float64)
        self._y_scale_est: float | None = None
        self._ewma_vol: float | None = None
        self._y_seen: list[float] = []
        self._disp_hist: list[float] = []
        self._ewma_hist: list[float] = []
        self._res_buf: deque[float] = deque(maxlen=self.window)
        self._cqr_buf: deque[float] = deque(maxlen=self.window)
        self._pending: deque[dict[str, Any]] = deque()
        # AgACI expert state
        self._ag_gammas = np.array([0.005, 0.01, 0.02, 0.05, 0.10], dtype=np.float64)
        self._ag_alphas = np.full(self._ag_gammas.size, self.alpha, dtype=np.float64)
        self._ag_weights = np.full(self._ag_gammas.size, 1.0 / self._ag_gammas.size, dtype=np.float64)
        self._started = True
        return self

    def _check_started(self) -> None:
        if not self._started:
            raise RuntimeError("Call start() or run() first.")

    def _point_and_weights(self, v: np.ndarray) -> tuple[float, np.ndarray]:
        nv = v.size
        if self.agg == "mean":
            w = np.full(nv, 1.0 / nv, dtype=np.float64)
            return float(np.mean(v)), w
        if self.agg == "median":
            w = np.full(nv, 1.0 / nv, dtype=np.float64)
            return float(np.median(v)), w
        if self.agg == "trimmed_mean":
            k = max(1, nv // 5)
            w = np.full(nv, 1.0 / nv, dtype=np.float64)
            if nv - 2 * k < 1:
                return float(np.median(v)), w
            vs = np.sort(v)
            return float(np.mean(vs[k : nv - k])), w
        if self.agg == "hedge":
            w = self.view_weights_.copy()
            if nv >= 3:
                med = float(np.median(v))
                mad = float(1.4826 * np.median(np.abs(v - med)))
                cap_r = 10.0 * max(mad, self._y_scale_est or 0.0, self.eps)
                v_safe = np.clip(v, med - cap_r, med + cap_r)
                return float(v_safe @ w), w
            return float(v @ w), w
        # top_k_hedge
        k = min(nv, self.top_k if self.top_k is not None else max(1, nv // 2))
        if len(self._y_seen) < 3:
            w = np.full(nv, 1.0 / nv, dtype=np.float64)
            return float(np.median(v)), w
        order = np.argsort(self._ewma_view_loss)
        top = order[:k]
        lk = self._ewma_view_loss[top]
        denom = float(np.median(lk)) + self.eps
        wk = np.exp(-2.0 * (lk - float(lk.min())) / denom)
        wk /= float(np.sum(wk)) + self.eps
        w = np.zeros(nv, dtype=np.float64)
        w[top] = wk
        return float(v @ w), w

    def _causal_hybrid(self, val: float, hist: list[float], rho: float) -> float:
        if len(hist) < 3:
            return float(max(val, 0.0) + self.eps)
        med = float(np.median(hist)) + self.eps
        capped = min(max(val, 0.0), self.scale_cap * med)
        return float((1.0 - rho) * med + rho * capped + self.eps)

    def _raw_view_disp(self, v: np.ndarray) -> tuple[float, float]:
        med = float(np.median(v))
        mad = float(1.4826 * np.median(np.abs(v - med)))
        if self.sigma_mode == "none":
            return 1.0, mad
        if self.sigma_mode in ("std", "hybrid_std"):
            return float(np.std(v)), mad
        if self.sigma_mode in ("mad", "hybrid_mad", "epistemic_aleatoric"):
            return mad, mad
        if self.sigma_mode == "iqr":
            return float(max(np.percentile(v, 75.0) - np.percentile(v, 25.0), 0.0)), mad
        if self.sigma_mode == "ewma":
            return float(self._ewma_vol if self._ewma_vol is not None else (mad + self.eps)), mad
        # tuned_frozen_gap
        assert self.tuned_mask_ is not None
        gap = abs(float(np.mean(v[self.tuned_mask_])) - float(np.mean(v[~self.tuned_mask_])))
        return gap + 0.5 * mad, mad

    def _current_scale(self, v: np.ndarray) -> tuple[float, float, float]:
        raw_d, mad = self._raw_view_disp(v)
        if self.sigma_mode == "none":
            return 1.0, raw_d, mad
        if self.sigma_mode in ("std", "mad", "iqr"):
            return float(raw_d + self.eps), raw_d, mad
        if self.sigma_mode in ("hybrid_mad", "hybrid_std", "tuned_frozen_gap"):
            s = self._causal_hybrid(raw_d, self._disp_hist, self.scale_rho)
            return s, raw_d, mad
        if self.sigma_mode == "ewma":
            ev = float(self._ewma_vol if self._ewma_vol is not None else (mad + self.eps))
            s = self._causal_hybrid(ev, self._ewma_hist, min(0.7, max(self.scale_rho, 0.5)))
            return s, raw_d, mad
        # epistemic_aleatoric: 50% hybrid MAD + 50% hybrid causal EWMA aleatoric volatility
        s_ep = self._causal_hybrid(raw_d, self._disp_hist, self.scale_rho)
        if self._ewma_vol is None or len(self._ewma_hist) < 3:
            return s_ep, raw_d, mad
        s_al = self._causal_hybrid(self._ewma_vol, self._ewma_hist, min(0.7, max(self.scale_rho, 0.5)))
        # Normalize each component by its own causal median so epistemic and aleatoric blend on equal footing
        med_ep = float(np.median(self._disp_hist)) + self.eps
        med_al = float(np.median(self._ewma_hist)) + self.eps
        scale_out = 0.5 * (s_ep / med_ep) * med_al + 0.5 * s_al
        return float(max(scale_out, self.eps)), raw_d, mad

    def predict_step(self, y_views_t) -> dict[str, Any]:
        """Issue strictly causal forecast and conformal interval for current step ``t``."""
        self._check_started()
        v = _as_1d_finite(y_views_t, "y_views_t")
        if v.size != self.n_views_:
            raise ValueError(f"Expected {self.n_views_} views, got {v.size}.")

        y_hat, w = self._point_and_weights(v)
        sigma, raw_d, mad = self._current_scale(v)

        n_p = len(self._res_buf)
        ag_qs = None
        v_lo = float(np.percentile(v, 10.0))
        v_hi = float(np.percentile(v, 90.0))

        if n_p == 0:
            # Cold-start fallback before first revealed label arrives
            spread = max(mad, float(np.std(v)), self.eps)
            lo = y_hat - 2.0 * spread
            hi = y_hat + 2.0 * spread
        elif self.method == "view_cqr":
            sc = np.fromiter(self._cqr_buf, dtype=np.float64, count=len(self._cqr_buf))
            wt = self.decay ** np.arange(sc.size - 1, -1, -1, dtype=np.float64)
            lvl = float(np.clip(1.0 - self.alpha_t_, 0.0, 1.0))
            qt = _weighted_quantile_1d(sc, wt, lvl)
            lo = v_lo - qt
            hi = v_hi + qt
        else:
            res_past = np.fromiter(self._res_buf, dtype=np.float64, count=n_p)
            abs_past = np.abs(res_past)
            if self.method in ("split", "aci"):
                wt = np.ones(n_p, dtype=np.float64)
            else:
                wt = self.decay ** np.arange(n_p - 1, -1, -1, dtype=np.float64)

            if self.method == "agaci":
                ag_qs = np.array(
                    [
                        _weighted_quantile_1d(abs_past, wt, float(np.clip(1.0 - a_e, 0.0, 1.0)))
                        for a_e in self._ag_alphas
                    ],
                    dtype=np.float64,
                )
                qt = float(self._ag_weights @ ag_qs)
                lo = y_hat - qt * sigma
                hi = y_hat + qt * sigma
            else:
                lvl = (
                    (1.0 - self.alpha)
                    if self.method in ("split", "nexcp")
                    else float(np.clip(1.0 - self.alpha_t_, 0.0, 1.0))
                )
                if self.signed:
                    a_eff = 1.0 - lvl
                    q_lo = _weighted_quantile_1d(res_past, wt, a_eff / 2.0)
                    q_hi = _weighted_quantile_1d(res_past, wt, 1.0 - a_eff / 2.0)
                    lo = y_hat + q_lo * sigma
                    hi = y_hat + q_hi * sigma
                else:
                    qt = _weighted_quantile_1d(abs_past, wt, lvl)
                    lo = y_hat - qt * sigma
                    hi = y_hat + qt * sigma

        if lo > hi:
            mid = 0.5 * (lo + hi)
            lo, hi = mid, mid

        rec = {
            "v": v.copy(),
            "y_hat": y_hat,
            "sigma": sigma,
            "raw_d": raw_d,
            "mad": mad,
            "lo": float(lo),
            "hi": float(hi),
            "v_lo": v_lo,
            "v_hi": v_hi,
            "ag_qs": ag_qs,
            "alpha_t": float(self.alpha_t_),
            "weights": w,
        }
        # Track causal view dispersion history immediately (depends only on X/views at t, not y_t!)
        self._disp_hist.append(raw_d)
        if len(self._disp_hist) > self.window:
            self._disp_hist.pop(0)
        self._pending.append(rec)
        return rec

    def _apply_revealed(self, rec: dict[str, Any], y_obs: float) -> None:
        v = rec["v"]
        y_hat = rec["y_hat"]
        sigma = rec["sigma"]

        self._y_seen.append(y_obs)
        if len(self._y_seen) > self.window:
            self._y_seen.pop(0)
        if len(self._y_seen) >= 4:
            arr_y = np.asarray(self._y_seen, dtype=np.float64)
            mad_y = float(1.4826 * np.median(np.abs(arr_y - float(np.median(arr_y)))))
            self._y_scale_est = max(mad_y, float(np.std(arr_y)), self.eps)
        else:
            self._y_scale_est = max(abs(y_obs - y_hat), self.eps)

        # 1. Update Huber-capped Fixed-Share Hedge & view EWMA losses (divergent-view immune!)
        norm_err = np.minimum(np.abs(y_obs - v) / max(self._y_scale_est, self.eps), 6.0)
        losses = norm_err ** 2
        self._ewma_view_loss = 0.94 * self._ewma_view_loss + 0.06 * losses
        w_new = self.view_weights_ * np.exp(-self.hedge_eta * (losses - float(np.min(losses))))
        w_sum = float(np.sum(w_new))
        if w_sum > 0.0 and np.all(np.isfinite(w_new)):
            w_new = w_new / w_sum
        else:
            w_new = np.full(self.n_views_, 1.0 / self.n_views_, dtype=np.float64)
        self.view_weights_ = (1.0 - self.hedge_share) * w_new + (self.hedge_share / self.n_views_)

        # 2. Update causal EWMA aleatoric residual volatility
        abs_e = abs(y_obs - y_hat)
        if self._ewma_vol is None:
            self._ewma_vol = max(abs_e, self.eps)
        else:
            capped_e = min(abs_e, self.scale_cap * self._ewma_vol + self.eps)
            self._ewma_vol = (1.0 - self.ewma_alpha) * self._ewma_vol + self.ewma_alpha * capped_e
        self._ewma_hist.append(self._ewma_vol)
        if len(self._ewma_hist) > self.window:
            self._ewma_hist.pop(0)

        # 3. Update normalized calibration buffers
        z_obs = (y_obs - y_hat) / sigma
        self._res_buf.append(float(z_obs))
        cqr_sc = max(rec["v_lo"] - y_obs, y_obs - rec["v_hi"])
        self._cqr_buf.append(float(cqr_sc))

        # 4. Update ACI / AgACI tracker state
        if self.method in ("aci", "nexcp_aci", "view_cqr"):
            miss = 1.0 if (y_obs < rec["lo"] or y_obs > rec["hi"]) else 0.0
            self.alpha_t_ = float(np.clip(self.alpha_t_ + self.gamma * (self.alpha - miss), -0.1, 1.0))
        elif self.method == "agaci" and rec["ag_qs"] is not None:
            err_z = abs(z_obs)
            qs = rec["ag_qs"]
            pb = np.where(err_z > qs, (1.0 - self.alpha) * (err_z - qs), self.alpha * (qs - err_z))
            sc_pb = float(np.std(np.abs(np.fromiter(self._res_buf, dtype=np.float64)))) + self.eps
            w_e = self._ag_weights * np.exp(-0.5 * pb / sc_pb)
            ws = float(np.sum(w_e))
            w_e = (w_e / ws) if ws > 0.0 else np.full(self._ag_gammas.size, 1.0 / self._ag_gammas.size)
            self._ag_weights = 0.98 * w_e + 0.02 / self._ag_gammas.size
            misses = (err_z > qs).astype(np.float64)
            self._ag_alphas = np.clip(self._ag_alphas + self._ag_gammas * (self.alpha - misses), -0.1, 1.0)

    def update_step(self, y_obs: float | None = None) -> OnlineMultiviewConformalRegressor:
        """Feed the revealed target for the step made ``horizon`` rounds ago.

        For ``horizon=1``, call ``update_step(y_t)`` immediately after
        ``predict_step(Y_views[t])``. For ``horizon=h > 1``, pass ``y_obs=None``
        for the first ``h - 1`` calls or pass ``y_{t - h + 1}`` once revealed;
        only steps whose label has arrived enter the causal calibration state.
        """
        self._check_started()
        if y_obs is None:
            return self
        yf = float(y_obs)
        if not np.isfinite(yf):
            raise ValueError(f"y_obs must be finite, got {y_obs!r}.")
        if len(self._pending) == 0:
            raise RuntimeError("No pending prediction to update; call predict_step() first.")
        rec = self._pending.popleft()
        self._apply_revealed(rec, yf)
        return self

    def run(self, Y_views, y, *, tuned_mask=None) -> OnlineMultiviewResult:
        """Replay a time series of multiview predictions strictly causally with ``horizon`` delay."""
        Yv = _as_2d_finite(Y_views, "Y_views")
        y_arr = _as_1d_finite(y, "y")
        T, V = Yv.shape
        if y_arr.shape[0] != T:
            raise ValueError(f"Y_views ({T}) and y ({y_arr.shape[0]}) must have matching lengths.")

        self.start(V, tuned_mask=tuned_mask)
        pt = np.empty(T, dtype=np.float64)
        lo = np.empty(T, dtype=np.float64)
        hi = np.empty(T, dtype=np.float64)
        sg = np.empty(T, dtype=np.float64)
        al = np.empty(T, dtype=np.float64)
        wv = np.empty((T, V), dtype=np.float64)
        rd = np.empty(T, dtype=np.float64)

        for t in range(T):
            rec = self.predict_step(Yv[t])
            pt[t] = rec["y_hat"]
            lo[t] = rec["lo"]
            hi[t] = rec["hi"]
            sg[t] = rec["sigma"]
            al[t] = rec["alpha_t"]
            wv[t] = rec["weights"]
            rd[t] = rec["mad"]
            # Delayed feedback: label for step (t - horizon + 1) becomes available AFTER step t prediction
            rev_idx = t - self.horizon + 1
            if rev_idx >= 0:
                self.update_step(float(y_arr[rev_idx]))

        covered = (y_arr >= lo) & (y_arr <= hi)
        return OnlineMultiviewResult(
            point=pt,
            lower=lo,
            upper=hi,
            sigma=sg,
            alphas=al,
            covered=covered,
            view_weights=wv,
            alpha=self.alpha,
            warmup=min(self.warmup, max(T - 1, 0)),
            y=y_arr,
            raw_disagreement=rd,
        )
