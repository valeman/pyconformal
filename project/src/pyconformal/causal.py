"""Conformal inference for counterfactuals and Individual Treatment Effects
(Lei and Candes, JRSS-B 2021).

Constructs distribution-free prediction intervals for unobserved potential
outcomes ``Y(1)`` and ``Y(0)`` and for Individual Treatment Effects
``ITE = Y(1) - Y(0)`` using inverse-propensity-weighted conformal prediction
under strong ignorability (unconfoundedness).
"""

from __future__ import annotations

import math

import numpy as np

from pyconformal._base import _Conformal
from pyconformal._quantile import _check_alpha

__all__ = ["ConformalITE"]


def _weighted_quantile(scores: np.ndarray, weights: np.ndarray, test_weight: float, alpha: float) -> float:
    order = np.argsort(scores, kind="mergesort")
    s_ord = scores[order]
    w_ord = weights[order]
    tot = float(w_ord.sum()) + float(test_weight)
    if tot <= 0.0:
        return math.inf
    target = (1.0 - alpha) * tot
    if float(w_ord.sum()) < target - 1e-15:
        return math.inf
    cum = np.cumsum(w_ord)
    pos = int(np.searchsorted(cum, target - 1e-15, side="left"))
    return math.inf if pos >= s_ord.size else float(s_ord[pos])


class ConformalITE(_Conformal):
    """Conformal inference for counterfactuals and Individual Treatment
    Effects (Lei and Candes, JRSS-B 2021).

    Under observational or randomized treatment assignment ``T in {0, 1}``
    with propensity scores ``e(x) = P(T = 1 | X = x) in (0, 1)``, the treated
    calibration units (``T = 1``) follow a covariate-shifted distribution
    relative to the target population with likelihood ratio ``1 / e(x)``, and
    the control units (``T = 0``) have likelihood ratio ``1 / (1 - e(x))``.

    ``ConformalITE`` calibrates weighted split conformal intervals for
    ``Y(1)`` and ``Y(0)`` from predicted potential outcomes
    ``(mu0_pred, mu1_pred)``:

    * :meth:`predict_counterfactual`: exact weighted conformal interval for
      ``Y(1)`` or ``Y(0)`` at level ``1 - alpha``.
    * :meth:`predict_ite`: exact finite-sample interval for the unobserved
      Individual Treatment Effect ``Y(1) - Y(0)`` obtained by calibrating
      ``Y(1)`` and ``Y(0)`` at level ``alpha / 2`` each (exact Bonferroni
      combination: ``[L_1 - U_0, U_1 - L_0]`` guarantees
      ``P(Y(1) - Y(0) in [L_ite, U_ite]) >= 1 - alpha`` when propensities are
      known, e.g. in randomized trials or known-propensity observational
      studies).

    Parameters
    ----------
    alpha : float, default=0.1
        Default miscoverage level; 0.1 gives 90% ITE / counterfactual bounds.
    min_propensity : float, default=0.02
        Clip floor/ceiling ``[min_propensity, 1 - min_propensity]`` on
        propensity scores to guard against extreme inverse weights.

    Reference
    ---------
    Lei and Candes (2021). Conformal inference of counterfactuals and
    individual treatment effects. JRSS-B 83(5), 911-938. arXiv:2006.06138.
    """

    _calibration_attrs = ("_scores0", "_weights0", "_scores1", "_weights1")

    def __init__(self, alpha: float = 0.1, min_propensity: float = 0.02):
        self.alpha = _check_alpha(alpha)
        mp = float(min_propensity)
        if not (0.0 < mp < 0.5):
            raise ValueError("min_propensity must lie strictly in (0, 0.5).")
        self.min_propensity = mp
        self._scores0 = None
        self._weights0 = None
        self._scores1 = None
        self._weights1 = None

    def _check_propensity(self, e, n: int) -> np.ndarray:
        arr = np.asarray(e, dtype=float).ravel()
        if arr.shape[0] != n or not np.all(np.isfinite(arr)):
            raise ValueError("propensity must be a finite 1-D array matching sample length.")
        if np.any(arr <= 0.0) or np.any(arr >= 1.0):
            raise ValueError("propensity must lie strictly in (0, 1).")
        return np.clip(arr, self.min_propensity, 1.0 - self.min_propensity)

    def calibrate(self, *, y, treatment, mu0_pred, mu1_pred, propensity):
        """Calibrate weighted potential-outcome residuals on held-out data.

        Parameters
        ----------
        y : array-like of shape (n,)
            Observed factual outcomes ``Y_i = Y_i(T_i)``.
        treatment : array-like of {0, 1}, shape (n,)
            Binary treatment assignment ``T_i``.
        mu0_pred, mu1_pred : array-like of shape (n,)
            Predicted potential outcomes ``E[Y(0) | X]`` and ``E[Y(1) | X]``.
        propensity : array-like of shape (n,)
            Propensity scores ``e(X_i) = P(T = 1 | X_i)`` in ``(0, 1)``.
        """
        yv = np.asarray(y, dtype=float).ravel()
        t = np.asarray(treatment, dtype=int).ravel()
        m0 = np.asarray(mu0_pred, dtype=float).ravel()
        m1 = np.asarray(mu1_pred, dtype=float).ravel()
        n = yv.shape[0]
        if n == 0 or not (t.shape == m0.shape == m1.shape == yv.shape):
            raise ValueError("y, treatment, mu0_pred, and mu1_pred must be non-empty 1-D arrays of equal length.")
        if not (np.all(np.isfinite(yv)) and np.all(np.isfinite(m0)) and np.all(np.isfinite(m1))):
            raise ValueError("y, mu0_pred, and mu1_pred must be finite.")
        if not np.all((t == 0) | (t == 1)):
            raise ValueError("treatment must contain only 0 and 1.")
        e = self._check_propensity(propensity, n)

        mask0 = t == 0
        mask1 = t == 1
        if not (np.any(mask0) and np.any(mask1)):
            raise ValueError("Calibration set must contain both treated (1) and control (0) units.")

        self._scores0 = np.abs(yv[mask0] - m0[mask0])
        self._weights0 = 1.0 / (1.0 - e[mask0])
        self._scores1 = np.abs(yv[mask1] - m1[mask1])
        self._weights1 = 1.0 / e[mask1]
        return self

    def predict_counterfactual(self, *, mu_pred, propensity, arm: int, alpha: float | None = None) -> np.ndarray:
        """Weighted conformal interval for ``Y(arm)`` (``arm in {0, 1}``), shape ``(n, 2)``."""
        if self._scores0 is None:
            raise RuntimeError("Call calibrate() before predict_counterfactual().")
        if arm not in (0, 1):
            raise ValueError("arm must be 0 or 1.")
        mu = np.asarray(mu_pred, dtype=float).ravel()
        n = mu.shape[0]
        if n == 0 or not np.all(np.isfinite(mu)):
            raise ValueError("mu_pred must be non-empty and finite.")
        e = self._check_propensity(propensity, n)
        a = self.alpha if alpha is None else _check_alpha(alpha)

        if arm == 1:
            sc, w_cal, w_te = self._scores1, self._weights1, 1.0 / e
        else:
            sc, w_cal, w_te = self._scores0, self._weights0, 1.0 / (1.0 - e)

        if np.all(w_te == w_te[0]):
            q = _weighted_quantile(sc, w_cal, float(w_te[0]), a)
            radii = np.full(n, q, dtype=float)
        else:
            radii = np.array([_weighted_quantile(sc, w_cal, float(wt), a) for wt in w_te], dtype=float)
        return np.column_stack([mu - radii, mu + radii])

    def predict_ite(self, *, mu0_pred, mu1_pred, propensity, alpha: float | None = None) -> np.ndarray:
        """Distribution-free interval for ``ITE = Y(1) - Y(0)``, shape ``(n, 2)``."""
        a = self.alpha if alpha is None else _check_alpha(alpha)
        iv1 = self.predict_counterfactual(mu_pred=mu1_pred, propensity=propensity, arm=1, alpha=a / 2.0)
        iv0 = self.predict_counterfactual(mu_pred=mu0_pred, propensity=propensity, arm=0, alpha=a / 2.0)
        return np.column_stack([iv1[:, 0] - iv0[:, 1], iv1[:, 1] - iv0[:, 0]])
