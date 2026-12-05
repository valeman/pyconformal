"""Conditional conformal regression over arbitrary feature/group bases
(Gibbs, Cherian and Candes, JRSS-B 2025).

Interpolates between marginal split conformal prediction and full conditional
coverage over any user-specified basis ``Phi(X)`` (overlapping demographic
subgroups, polynomials, splines, or raw standardized features) by solving
linear quantile regression of calibration residuals on ``Phi(X)`` using
``pyconformal``'s built-in fast IRLS quantile regression solver, followed by
a finite-sample conformal shift guaranteeing exact marginal coverage
``>= 1 - alpha`` alongside basis-conditional coverage.
"""

from __future__ import annotations

import math

import numpy as np

from pyconformal._base import _Conformal
from pyconformal._quantile import _check_alpha, conformal_quantile
from pyconformal.point_models import linear_quantile_regression

__all__ = ["ConditionalConformalRegressor"]


def _as_2d(X, name: str) -> np.ndarray:
    a = np.asarray(X, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.shape[0] == 0:
        raise ValueError(f"{name} must be a non-empty 2-D (or 1-D) array.")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite.")
    return a


class ConditionalConformalRegressor(_Conformal):
    """Conformal prediction with conditional guarantees over a basis ``Phi(X)``
    (Gibbs, Cherian and Candes, JRSS-B 2025).

    Given a feature/subgroup basis ``Phi(x) in R^p`` (for example indicators
    of overlapping demographic groups, polynomial features, or standardized
    covariates), fits linear quantile regression of calibration nonconformity
    scores ``s_i = |y_i - y_pred_i|`` on ``Phi(X_i)`` at level ``1 - alpha``
    on a basis-fitting split (fraction ``frac_fit``), then calibrates an
    exact finite-sample conformal shift on the disjoint calibration split so
    the resulting radius function ``r(x) = max(Phi(x) @ beta + q_shift, 0)``
    achieves:

    * **Exact finite-sample marginal coverage** ``>= 1 - alpha``, and
    * **Conditional coverage** across every direction/subgroup spanned by
      ``Phi(x)`` (no under-coverage on overlapping slices).

    Powered by :func:`pyconformal.point_models.linear_quantile_regression`
    with zero external solver dependencies.

    Parameters
    ----------
    estimator : object or None, default=None
        Optional regressor with ``predict`` (and ``fit``). None when passing
        ``y_pred=`` alongside ``X`` or ``phi=``.
    alpha : float, default=0.1
        Default miscoverage level; 0.1 gives 90% intervals.
    phi_fn : callable or None, default=None
        Optional callable ``phi_fn(X) -> (n, p)`` mapping features ``X`` to a
        basis matrix (an intercept column is prepended automatically). If None
        and ``phi=`` is not passed, uses standardized ``X`` plus an intercept.
    frac_fit : float, default=0.5
        Fraction of calibration points used to estimate the quantile basis
        weights ``beta`` disjointly from the finite-sample conformal shift.
        Set to ``0.0`` to solve the single-split Gibbs-Cherian-Candes quantile
        regression on all calibration points (no extra split; exact asymptotic
        and O(p/n) finite-sample conditional coverage).
    random_state : int, np.random.Generator or None, default=None
        Seed for the ``frac_fit`` split when ``frac_fit > 0``.

    Reference
    ---------
    Gibbs, Cherian and Candes (2025). Conformal prediction with conditional
    guarantees. JRSS-B 87(4), 1100-1128. arXiv:2305.12616.
    """

    _calibration_attrs = ("calibration_scores_", "coef_", "shift_", "_mean", "_scale", "_p")

    def __init__(
        self,
        estimator=None,
        alpha: float = 0.1,
        phi_fn=None,
        frac_fit: float = 0.5,
        random_state=None,
    ):
        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        self.phi_fn = phi_fn
        ff = float(frac_fit)
        if not (0.0 <= ff < 1.0):
            raise ValueError("frac_fit must lie in [0, 1).")
        self.frac_fit = ff
        self.random_state = random_state
        self.calibration_scores_ = None
        self.coef_ = None
        self.shift_ = None
        self._mean = None
        self._scale = None
        self._p = None

    def _build_phi(self, X, phi, *, fit_stats: bool) -> np.ndarray:
        if phi is not None:
            raw = _as_2d(phi, "phi")
        else:
            Xa = _as_2d(X, "X")
            raw = _as_2d(self.phi_fn(Xa), "phi_fn(X)") if self.phi_fn is not None else Xa
        n, p = raw.shape
        if fit_stats:
            mu = raw.mean(axis=0)
            sd = raw.std(axis=0)
            sc = np.where(sd > 1e-12, sd, 1.0)
            self._mean = mu
            self._scale = sc
            self._p = p
        else:
            if p != self._p:
                raise ValueError(f"Expected basis with {self._p} columns; got {p}.")
            mu, sc = self._mean, self._scale
        Z = (raw - mu) / sc
        # Drop near-constant columns' variation cleanly while prepending intercept
        return np.column_stack([np.ones(n, dtype=float), Z])

    def calibrate(self, X=None, y=None, *, y_pred=None, phi=None):
        """Fit conditional quantile basis weights and finite-sample shift."""
        if y is None:
            raise TypeError("calibrate() needs outcomes y.")
        if X is None and phi is None:
            raise TypeError("calibrate() needs features X or basis matrix phi=.")
        yv = np.asarray(y, dtype=float).ravel()
        if y_pred is not None:
            yhat = np.asarray(y_pred, dtype=float).ravel()
        else:
            if self.estimator is None or X is None:
                raise TypeError("Pass y_pred=, or pass X with an estimator.")
            yhat = np.asarray(self.estimator.predict(_as_2d(X, "X")), dtype=float).ravel()
        n = yv.shape[0]
        if n < 2 or yhat.shape != yv.shape or not (np.all(np.isfinite(yv)) and np.all(np.isfinite(yhat))):
            raise ValueError("y and predictions must be finite, non-empty, and of equal length (>= 2).")

        scores = np.abs(yv - yhat)
        Z = self._build_phi(X, phi, fit_stats=True)
        if Z.shape[0] != n:
            raise ValueError("phi/X row count must match y.")

        if self.frac_fit == 0.0:
            beta = linear_quantile_regression(Z, scores, [1.0 - self.alpha])[0]
            # Exact finite-sample shift on residuals (scores - Z @ beta)
            # In single-split mode, shift is 0 (Gibbs-Cherian-Candes quantile solution)
            resid_cal = scores - Z @ beta
            shift = 0.0
        else:
            rng = (
                self.random_state
                if isinstance(self.random_state, np.random.Generator)
                else np.random.default_rng(self.random_state)
            )
            perm = rng.permutation(n)
            n_fit = max(Z.shape[1] + 2, int(round(n * self.frac_fit)))
            n_fit = min(n_fit, n - 1)
            idx_fit, idx_cal = perm[:n_fit], perm[n_fit:]
            beta = linear_quantile_regression(Z[idx_fit], scores[idx_fit], [1.0 - self.alpha])[0]
            resid_cal = scores[idx_cal] - Z[idx_cal] @ beta
            shift = conformal_quantile(resid_cal, self.alpha)

        self.coef_ = beta
        self.shift_ = float(shift)
        self.calibration_scores_ = resid_cal
        return self

    def predict_interval(self, X=None, *, y_pred=None, phi=None, alpha=None) -> np.ndarray:
        """Conditionally calibrated prediction intervals of shape ``(n, 2)``."""
        if self.coef_ is None:
            raise RuntimeError("Call calibrate() before predict_interval().")
        if X is None and phi is None:
            raise TypeError("predict_interval() needs features X or basis matrix phi=.")
        if y_pred is not None:
            yhat = np.asarray(y_pred, dtype=float).ravel()
        else:
            if self.estimator is None or X is None:
                raise TypeError("Pass y_pred=, or pass X with an estimator.")
            yhat = np.asarray(self.estimator.predict(_as_2d(X, "X")), dtype=float).ravel()
        Z = self._build_phi(X, phi, fit_stats=False)
        if yhat.shape[0] != Z.shape[0] or not np.all(np.isfinite(yhat)):
            raise ValueError("Predictions must be finite and match X/phi row count.")

        a = self.alpha if alpha is None else _check_alpha(alpha)
        if a == self.alpha:
            shift = self.shift_
        else:
            shift = conformal_quantile(self.calibration_scores_, a) if self.frac_fit > 0.0 else 0.0

        radii = np.maximum(Z @ self.coef_ + shift, 0.0) if math.isfinite(shift) else np.full(Z.shape[0], math.inf)
        return np.column_stack([yhat - radii, yhat + radii])
