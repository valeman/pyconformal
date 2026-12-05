"""Conformal e-prediction (Vovk, Nouretdinov & Gammerman 2024;
Gauthier, Bach & Jordan 2025).

Replaces conformal p-values with conformal **e-values** ``e(s) >= 0``
satisfying ``E[e(S_{n+1})] <= 1`` under exchangeability. Because valid
e-values can be averaged under arbitrary dependence (unlike p-values),
conformal e-prediction unlocks:

* Valid combination/ensembling of multiple conformal predictors
  (:meth:`ConformalEPredictor.merge_evalues`),
* Anytime-valid batch conformal testing, and
* Exact finite-sample e-calibrated prediction intervals/sets via Markov's
  inequality ``P(e(S_{n+1}) >= 1 / alpha) <= alpha``.
"""

from __future__ import annotations

import math

import numpy as np

from pyconformal._base import _Conformal
from pyconformal._quantile import _check_alpha

__all__ = ["ConformalEPredictor"]


class ConformalEPredictor(_Conformal):
    """Split conformal e-predictor for regression scores or general
    nonconformity scores (Vovk et al. 2024; Gauthier, Bach & Jordan 2025).

    Given calibration nonconformity scores ``s_1, ..., s_n`` (larger = less
    conforming), maps any candidate test score ``s`` to a finite-sample valid
    conformal **e-value** ``e(s) >= 0`` with ``E[e(S_{n+1})] <= 1`` under
    exchangeability:

    * ``calibrator="power"`` (default): applies Vovk-Wang's exact admissible
      p-to-e calibrator ``e(p) = kappa * p ** (kappa - 1)`` (with
      ``kappa in (0, 1)``) to the conformal p-value
      ``p(s) = (1 + #{i : s_i >= s}) / (n + 1)`` (or smoothed p-value when
      ``randomized=True``).
    * ``calibrator="ratio"`` (Gauthier, Bach & Jordan 2025): given a threshold
      ``tau`` chosen on a disjoint split (or fixed), defines the indicator
      ratio e-value ``e(s) = 1{s > tau} / ((1 + #{i : s_i > tau}) / (n + 1))``.

    By Markov's inequality, keeping all outcomes with ``e(s) < 1 / alpha``
    guarantees exact finite-sample coverage ``>= 1 - alpha``. Crucially,
    any convex combination of valid e-values from different models or splits
    remains a valid e-value (:meth:`merge_evalues`).

    Parameters
    ----------
    estimator : object or None, default=None
        Optional point regressor with ``predict``. None when passing
        ``scores=`` or ``y_pred=``.
    alpha : float, default=0.1
        Default miscoverage level (rejects candidate outcomes with
        ``e >= 1 / alpha``).
    calibrator : {"power", "ratio"}, default="power"
        E-value calibration method.
    kappa : float, default=0.5
        Exponent in ``(0, 1)`` for ``calibrator="power"``.
    tau : float or None, default=None
        Fixed score threshold for ``calibrator="ratio"``. If None, splits
        calibration data 50/50 to pick ``tau`` as the ``1 - alpha`` quantile
        on the first half and calibrate the denominator on the second half.
    randomized : bool, default=False
        Use smoothed conformal p-values in ``calibrator="power"``.
    random_state : int, np.random.Generator or None, default=None
        Random seed for ``randomized=True`` or ``calibrator="ratio"`` split.

    References
    ----------
    Gauthier, Bach and Jordan (2025). E-values expand the scope of conformal
    prediction. arXiv:2503.13050.

    Vovk and Wang (2021). E-values: calibration, combination and applications.
    Annals of Statistics 49(3), 1736-1754.
    """

    _given = "scores"
    _calibration_attrs = ("calibration_scores_", "_sorted_scores", "_tau", "_denom")

    def __init__(
        self,
        estimator=None,
        alpha: float = 0.1,
        calibrator: str = "power",
        kappa: float = 0.5,
        tau: float | None = None,
        randomized: bool = False,
        random_state=None,
    ):
        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        if calibrator not in ("power", "ratio"):
            raise ValueError("calibrator must be 'power' or 'ratio'.")
        self.calibrator = calibrator
        kp = float(kappa)
        if not (0.0 < kp < 1.0):
            raise ValueError("kappa must lie strictly in (0, 1).")
        self.kappa = kp
        self.tau = None if tau is None else float(tau)
        self.randomized = bool(randomized)
        self.random_state = random_state
        self.calibration_scores_ = None
        self._sorted_scores = None
        self._tau = None
        self._denom = None

    def _extract_scores(self, X, y, y_pred, scores) -> np.ndarray:
        if scores is not None:
            if X is not None or y is not None or y_pred is not None:
                raise TypeError("Pass scores= alone, or predictions/X with y.")
            s = np.asarray(scores, dtype=float).ravel()
        else:
            if y is None:
                raise TypeError("Pass scores=, or pass y with X or y_pred=.")
            yv = np.asarray(y, dtype=float).ravel()
            if y_pred is not None:
                yhat = np.asarray(y_pred, dtype=float).ravel()
            elif self.estimator is not None and X is not None:
                yhat = np.asarray(self.estimator.predict(X), dtype=float).ravel()
            else:
                raise TypeError("Pass scores=, or y_pred= with y, or X with an estimator and y.")
            if yhat.shape != yv.shape:
                raise ValueError("Predictions and y must have equal length.")
            s = np.abs(yv - yhat)
        if s.size == 0 or not np.all(np.isfinite(s)):
            raise ValueError("scores must be non-empty and finite.")
        return s

    def calibrate(self, X=None, y=None, *, y_pred=None, scores=None):
        """Calibrate the conformal e-predictor on held-out scores or residuals."""
        s = self._extract_scores(X, y, y_pred, scores)
        if self.calibrator == "ratio":
            if self.tau is not None:
                tau_eff = float(self.tau)
                s_cal = s
            else:
                if s.size < 2:
                    raise ValueError("Need at least 2 scores for ratio calibrator with tau=None.")
                rng = (
                    self.random_state
                    if isinstance(self.random_state, np.random.Generator)
                    else np.random.default_rng(self.random_state)
                )
                perm = rng.permutation(s.size)
                half = s.size // 2
                tau_eff = float(np.quantile(s[perm[:half]], 1.0 - self.alpha))
                s_cal = s[perm[half:]]
            denom = (1.0 + float(np.sum(s_cal > tau_eff))) / float(s_cal.size + 1)
            self._tau = tau_eff
            self._denom = denom
            self._sorted_scores = np.sort(s_cal)
            self.calibration_scores_ = s_cal.copy()
        else:
            self._tau = None
            self._denom = None
            self._sorted_scores = np.sort(s)
            self.calibration_scores_ = s.copy()
        return self

    def predict_evalue(self, X=None, y=None, *, y_pred=None, scores=None) -> np.ndarray:
        """Compute valid conformal e-values of shape ``(m,)``."""
        if self._sorted_scores is None:
            raise RuntimeError("Call calibrate() before predict_evalue().")
        s = self._extract_scores(X, y, y_pred, scores)
        if self.calibrator == "ratio":
            return np.where(s > self._tau, 1.0 / self._denom, 0.0)
        srt = self._sorted_scores
        n = srt.size
        idx_lo = np.searchsorted(srt, s, side="left")
        if not self.randomized:
            p = (1.0 + (n - idx_lo)) / float(n + 1)
        else:
            idx_hi = np.searchsorted(srt, s, side="right")
            rng = (
                self.random_state
                if isinstance(self.random_state, np.random.Generator)
                else np.random.default_rng(self.random_state)
            )
            tau = rng.random(s.size)
            p = np.maximum(((n - idx_hi) + tau * (1.0 + (idx_hi - idx_lo))) / float(n + 1), 1e-15)
        return self.kappa * np.power(p, self.kappa - 1.0)

    def threshold(self, alpha: float | None = None) -> float:
        """Maximum score accepted at level ``alpha`` (i.e. ``e(s) < 1 / alpha``)."""
        if self._sorted_scores is None:
            raise RuntimeError("Call calibrate() before threshold().")
        a = self.alpha if alpha is None else _check_alpha(alpha)
        if self.calibrator == "ratio":
            # Reject if 1/denom >= 1/a <=> denom <= a -> threshold is tau; else accept all (+inf)
            return self._tau if self._denom <= a + 1e-15 else math.inf
        # kappa * p^(kappa - 1) >= 1/a  <=>  p <= (a * kappa)^(1 / (1 - kappa))
        p_cut = (a * self.kappa) ** (1.0 / (1.0 - self.kappa))
        srt = self._sorted_scores
        n = srt.size
        # p(s) = (1 + #{s_i >= s}) / (n + 1) > p_cut <=> #{s_i >= s} > p_cut*(n+1) - 1
        # So largest accepted score is the k-th smallest where k = ceil((n+1)*(1 - p_cut))
        k = int(math.ceil((n + 1) * (1.0 - p_cut) - 1e-12))
        if k > n:
            return math.inf
        if k < 1:
            return 0.0
        return float(srt[k - 1])

    def predict_interval(self, X=None, *, y_pred=None, alpha=None) -> np.ndarray:
        """Symmetric e-conformal regression intervals of shape ``(n, 2)``."""
        if self._sorted_scores is None:
            raise RuntimeError("Call calibrate() before predict_interval().")
        if y_pred is not None:
            yhat = np.asarray(y_pred, dtype=float).ravel()
        elif self.estimator is not None and X is not None:
            yhat = np.asarray(self.estimator.predict(X), dtype=float).ravel()
        else:
            raise TypeError("Pass y_pred= or X with an estimator.")
        q = self.threshold(alpha)
        return np.column_stack([yhat - q, yhat + q])

    @staticmethod
    def merge_evalues(evalues_list, weights=None) -> np.ndarray:
        """Merge multiple arrays of valid e-values by weighted arithmetic mean.

        Valid under **arbitrary dependence** between the constituent e-values
        (e.g. different models calibrated on overlapping or identical data).
        """
        arrs = [np.asarray(e, dtype=float) for e in evalues_list]
        if not arrs:
            raise ValueError("evalues_list must be non-empty.")
        shape = arrs[0].shape
        for a in arrs[1:]:
            if a.shape != shape:
                raise ValueError("All e-value arrays must have the same shape.")
        k = len(arrs)
        if weights is None:
            w = np.full(k, 1.0 / k, dtype=float)
        else:
            w = np.asarray(weights, dtype=float).ravel()
            if w.size != k or np.any(w < 0.0) or float(w.sum()) <= 0.0:
                raise ValueError("weights must be non-negative with positive sum matching len(evalues_list).")
            w = w / float(w.sum())
        out = np.zeros(shape, dtype=float)
        for wi, ai in zip(w.tolist(), arrs):
            out += wi * ai
        return out
