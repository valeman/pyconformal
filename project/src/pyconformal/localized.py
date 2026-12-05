"""Localized conformal regression (Guan, Biometrika 2023; Hore & Barber, JRSS-B 2025).

Constructs locally adaptive prediction intervals using feature-space kernel
weights around each test point while preserving finite-sample marginal
validity:

* ``mode="rlcp"`` (default): Randomly-Localized Conformal Prediction
  (Hore & Barber, JRSS-B 2025). Draws a perturbed anchor
  ``X_tilde ~ K(X_test, .)`` and takes the exact weighted conformal quantile
  with weights ``w_i = K(X_i, X_tilde)`` and test weight
  ``w_test = K(X_test, X_tilde)``. Provably achieves exact finite-sample
  marginal coverage ``>= 1 - alpha`` and asymptotic conditional coverage in
  ``O(n_cal)`` per test point.
* ``mode="lcp"``: Localized Conformal Prediction (Guan, Biometrika 2023)
  using deterministic kernel weights ``K(X_i, X_test)`` with self-weight 1.
"""

from __future__ import annotations

import math

import numpy as np

from pyconformal._base import _Conformal
from pyconformal._quantile import _check_alpha

__all__ = ["LocalizedConformalRegressor"]

try:  # pragma: no cover - exercised when numba is installed
    from numba import njit, prange

    @njit(cache=True, parallel=True)
    def _localized_nb(anchors, w_test, X_cal, sorted_scores, alphas, kernel_code, h, out):
        m, d = anchors.shape
        n = X_cal.shape[0]
        n_alpha = alphas.shape[0]
        inv_h = 1.0 / h
        inv_h2 = inv_h * inv_h
        c_gauss = -0.5 * inv_h2
        for i in prange(m):
            w = np.empty(n, dtype=np.float64)
            tot_cal = 0.0
            if kernel_code == 0:  # gaussian
                for j in range(n):
                    d2 = 0.0
                    for k in range(d):
                        diff = anchors[i, k] - X_cal[j, k]
                        d2 += diff * diff
                    val = math.exp(c_gauss * d2)
                    w[j] = val
                    tot_cal += val
            elif kernel_code == 1:  # laplace
                for j in range(n):
                    d2 = 0.0
                    for k in range(d):
                        diff = anchors[i, k] - X_cal[j, k]
                        d2 += diff * diff
                    val = math.exp(-math.sqrt(d2) * inv_h) if d2 > 0.0 else 1.0
                    w[j] = val
                    tot_cal += val
            else:  # epanechnikov
                for j in range(n):
                    d2 = 0.0
                    for k in range(d):
                        diff = anchors[i, k] - X_cal[j, k]
                        d2 += diff * diff
                    val = 1.0 - d2 * inv_h2
                    if val < 0.0:
                        val = 0.0
                    w[j] = val
                    tot_cal += val

            wt = w_test[i]
            tot = tot_cal + wt
            for a_idx in range(n_alpha):
                if tot <= 0.0:
                    out[i, a_idx] = np.inf
                    continue
                target = (1.0 - alphas[a_idx]) * tot - 1e-15
                if tot_cal < target:
                    out[i, a_idx] = np.inf
                    continue
                cum = 0.0
                found = np.inf
                for j in range(n):
                    cum += w[j]
                    if cum >= target:
                        found = sorted_scores[j]
                        break
                out[i, a_idx] = found

    _HAVE_NUMBA = True
except Exception:  # pragma: no cover - numpy-only fallback
    _HAVE_NUMBA = False

_KERNEL_CODES = {"gaussian": 0, "laplace": 1, "epanechnikov": 2}


def _as_2d(X, name: str) -> np.ndarray:
    a = np.asarray(X, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.shape[0] == 0:
        raise ValueError(f"{name} must be a non-empty 2-D (or 1-D) feature array.")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite.")
    return a


def _kernel_weights(dist2: np.ndarray, kernel: str, h: float) -> np.ndarray:
    if kernel == "gaussian":
        return np.exp(-0.5 * dist2 / (h * h))
    if kernel == "laplace":
        return np.exp(-np.sqrt(np.maximum(dist2, 0.0)) / h)
    # epanechnikov
    u2 = dist2 / (h * h)
    return np.maximum(1.0 - u2, 0.0)


def _weighted_quantile_sorted(sorted_scores: np.ndarray, sorted_weights: np.ndarray, test_weight: float, alpha: float) -> float:
    """Exact Tibshirani-style weighted conformal quantile for pre-sorted scores."""
    tot = float(sorted_weights.sum()) + float(test_weight)
    if tot <= 0.0:
        return math.inf
    target = (1.0 - alpha) * tot
    if float(sorted_weights.sum()) < target - 1e-15:
        return math.inf
    cum = np.cumsum(sorted_weights)
    pos = int(np.searchsorted(cum, target - 1e-15, side="left"))
    if pos >= sorted_scores.size:
        return math.inf
    return float(sorted_scores[pos])


class LocalizedConformalRegressor(_Conformal):
    """Kernel-localized conformal prediction intervals for regression.

    Gives tighter, locally adaptive prediction intervals when residual noise
    varies across the feature space, without requiring a separate difficulty
    or quantile model.

    With ``mode="rlcp"`` (default, Hore & Barber, JRSS-B 2025), each test
    input ``x`` is perturbed by a kernel draw ``x_tilde = x + h * z`` and
    calibration residuals are weighted by ``K(X_i, x_tilde)`` with test
    weight ``K(x, x_tilde)``. This preserves **exact finite-sample marginal
    coverage** ``>= 1 - alpha`` under exchangeability while adapting to local
    noise scale.

    With ``mode="lcp"`` (Guan, Biometrika 2023), deterministic kernel weights
    ``K(X_i, x)`` with test self-weight ``1.0`` are used.

    Parameters
    ----------
    estimator : object or None, default=None
        Optional regressor with ``predict`` (and ``fit``). None when passing
        ``y_pred=`` alongside features ``X``.
    alpha : float, default=0.1
        Default miscoverage level; 0.1 gives 90% intervals.
    bandwidth : float or "scott", default="scott"
        Kernel bandwidth on standardized features. ``"scott"`` uses Scott's
        rule ``n ** (-1 / (d + 4))``.
    kernel : {"gaussian", "laplace", "epanechnikov"}, default="gaussian"
        Localization kernel.
    mode : {"rlcp", "lcp"}, default="rlcp"
        ``"rlcp"`` (Hore & Barber, JRSS-B 2025) gives exact finite-sample
        marginal validity via anchor randomization; ``"lcp"`` uses
        deterministic kernel weights.
    standardize : bool, default=True
        Standardize features to zero mean and unit variance using calibration
        statistics before measuring distances.
    random_state : int, np.random.Generator or None, default=None
        Seed for RLCP anchor draws.

    References
    ----------
    Hore and Barber (2025). Conformal prediction with local weights:
    randomization enables robust guarantees. JRSS-B. arXiv:2310.07850.

    Guan (2023). Localized conformal prediction: a generalized inference
    framework for conformal prediction. Biometrika 110(1), 33-50.
    """

    _calibration_attrs = ("calibration_scores_", "_X_cal", "_sorted_scores", "_mean", "_scale", "_h")

    def __init__(
        self,
        estimator=None,
        alpha: float = 0.1,
        bandwidth: float | str = "scott",
        kernel: str = "gaussian",
        mode: str = "rlcp",
        standardize: bool = True,
        random_state=None,
    ):
        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        if bandwidth != "scott":
            bw = float(bandwidth)
            if not (math.isfinite(bw) and bw > 0.0):
                raise ValueError("bandwidth must be 'scott' or a positive finite float.")
            self.bandwidth = bw
        else:
            self.bandwidth = "scott"
        if kernel not in ("gaussian", "laplace", "epanechnikov"):
            raise ValueError("kernel must be 'gaussian', 'laplace', or 'epanechnikov'.")
        self.kernel = kernel
        if mode not in ("rlcp", "lcp"):
            raise ValueError("mode must be 'rlcp' or 'lcp'.")
        self.mode = mode
        self.standardize = bool(standardize)
        self.random_state = random_state
        self.calibration_scores_ = None
        self._X_cal = None
        self._sorted_scores = None
        self._mean = None
        self._scale = None
        self._h = None

    def _transform(self, X: np.ndarray) -> np.ndarray:
        if not self.standardize:
            return X
        return (X - self._mean) / self._scale

    def calibrate(self, X, y, *, y_pred=None):
        """Calibrate localized residuals on held-out ``(X, y)``."""
        Xa = _as_2d(X, "X")
        yv = np.asarray(y, dtype=float).ravel()
        if Xa.shape[0] != yv.shape[0]:
            raise ValueError("X and y must have the same number of rows.")
        if not np.all(np.isfinite(yv)):
            raise ValueError("y must be finite.")
        if y_pred is not None:
            yhat = np.asarray(y_pred, dtype=float).ravel()
        else:
            if self.estimator is None:
                raise TypeError("Pass y_pred= when no estimator was given.")
            yhat = np.asarray(self.estimator.predict(Xa), dtype=float).ravel()
        if yhat.shape != yv.shape or not np.all(np.isfinite(yhat)):
            raise ValueError("Predictions must be finite and match y length.")

        scores = np.abs(yv - yhat)
        order = np.argsort(scores, kind="mergesort")
        n, d = Xa.shape
        if self.standardize:
            mu = Xa.mean(axis=0)
            sd = Xa.std(axis=0)
            sc = np.where(sd > 1e-12, sd, 1.0)
            Xs = (Xa - mu) / sc
        else:
            mu = np.zeros(d)
            sc = np.ones(d)
            Xs = Xa.copy()

        if self.bandwidth == "scott":
            h = float(n ** (-1.0 / (d + 4.0)))
        else:
            h = float(self.bandwidth)

        self._mean = mu
        self._scale = sc
        self._h = h
        self._X_cal = Xs[order]
        self._sorted_scores = scores[order]
        self.calibration_scores_ = scores
        return self

    def _draw_anchors(self, X_te: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Draw RLCP anchors ``X_tilde`` and compute test weights ``K(X_te, X_tilde)``."""
        m, d = X_te.shape
        h = self._h
        if self.kernel == "gaussian":
            z = rng.standard_normal((m, d))
            anchors = X_te + h * z
            w_test = np.exp(-0.5 * np.sum(z * z, axis=1))
        elif self.kernel == "laplace":
            # Isotropic Laplace-like radial draw: direction * Gamma(d, 1)
            g = rng.standard_normal((m, d))
            norms = np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
            radii = rng.gamma(shape=float(d), scale=1.0, size=(m, 1))
            step = (g / norms) * radii
            anchors = X_te + h * step
            w_test = np.exp(-radii.ravel())
        else:  # epanechnikov: sample uniformly inside unit d-ball via rejection/beta radius
            g = rng.standard_normal((m, d))
            norms = np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
            # Epanechnikov density proportional to (1 - r^2) on unit ball
            r = np.sqrt(rng.beta(d / 2.0, 2.0, size=(m, 1)))
            anchors = X_te + h * (g / norms) * r
            w_test = np.maximum(1.0 - (r.ravel() ** 2), 0.0)
        return anchors, w_test

    def predict_interval(self, X, *, y_pred=None, alpha=None) -> np.ndarray:
        """Locally adaptive conformal intervals of shape ``(n, 2)`` (or
        ``(n, 2, A)`` for multiple alphas)."""
        if self._X_cal is None:
            raise RuntimeError("Call calibrate() before predict_interval().")
        Xa = _as_2d(X, "X")
        if Xa.shape[1] != self._X_cal.shape[1]:
            raise ValueError(f"Expected {self._X_cal.shape[1]} features; got {Xa.shape[1]}.")
        if y_pred is not None:
            yhat = np.asarray(y_pred, dtype=float).ravel()
        else:
            if self.estimator is None:
                raise TypeError("Pass y_pred= when no estimator was given.")
            yhat = np.asarray(self.estimator.predict(Xa), dtype=float).ravel()
        if yhat.shape[0] != Xa.shape[0] or not np.all(np.isfinite(yhat)):
            raise ValueError("Predictions must be finite and match X rows.")

        Xs = self._transform(Xa)
        m = Xs.shape[0]
        if self.mode == "rlcp":
            rng = (
                self.random_state
                if isinstance(self.random_state, np.random.Generator)
                else np.random.default_rng(self.random_state)
            )
            anchors, w_test = self._draw_anchors(Xs, rng)
        else:
            anchors = Xs
            w_test = np.ones(m, dtype=float)

        alphas, single = self._alphas(alpha)
        alphas_arr = np.asarray(alphas, dtype=np.float64)
        X_cal = np.ascontiguousarray(self._X_cal, dtype=np.float64)
        sorted_scores = self._sorted_scores
        radii = np.empty((m, len(alphas)), dtype=float)
        if _HAVE_NUMBA:
            _localized_nb(
                np.ascontiguousarray(anchors, dtype=np.float64),
                np.ascontiguousarray(w_test, dtype=np.float64),
                X_cal,
                sorted_scores,
                alphas_arr,
                _KERNEL_CODES[self.kernel],
                self._h,
                radii,
            )
        else:
            # Compute pairwise squared distances in chunks to bound peak memory
            cal_norm2 = np.sum(X_cal * X_cal, axis=1)
            chunk = 256
            for s0 in range(0, m, chunk):
                s1 = min(m, s0 + chunk)
                A = anchors[s0:s1]
                a_norm2 = np.sum(A * A, axis=1, keepdims=True)
                dist2 = np.maximum(a_norm2 + cal_norm2[None, :] - 2.0 * (A @ X_cal.T), 0.0)
                W = _kernel_weights(dist2, self.kernel, self._h)
                W_cum = np.cumsum(W, axis=1)
                tot_cal = W_cum[:, -1]
                b = s1 - s0
                for i in range(b):
                    wt = float(w_test[s0 + i])
                    tc = float(tot_cal[i])
                    tot = tc + wt
                    if tot <= 0.0:
                        radii[s0 + i, :] = math.inf
                        continue
                    row_cum = W_cum[i]
                    for j, a in enumerate(alphas):
                        target = (1.0 - a) * tot - 1e-15
                        if tc < target:
                            radii[s0 + i, j] = math.inf
                        else:
                            pos = int(np.searchsorted(row_cum, target, side="left"))
                            radii[s0 + i, j] = math.inf if pos >= sorted_scores.size else float(sorted_scores[pos])

        outs = [np.column_stack([yhat - radii[:, j], yhat + radii[:, j]]) for j in range(len(alphas))]
        if single:
            return outs[0]
        return np.stack(outs, axis=-1)

    def predict(self, X) -> np.ndarray:
        """Point prediction from the underlying estimator."""
        if self.estimator is None:
            raise TypeError("predict() requires an estimator.")
        return np.asarray(self.estimator.predict(_as_2d(X, "X")), dtype=float).ravel()
