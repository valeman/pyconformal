"""Multivariate and multi-step joint conformal prediction regions.

* :class:`CopulaConformalRegressor` (Messoudi, Destercke & Rousseau 2021;
  Sun & Yu NeurIPS 2023 ``CopulaCPTS``): empirical copula calibration over
  multi-target ``(N, D)`` or multi-horizon ``(N, H)`` residual vectors.
  Achieves exact finite-sample joint coverage ``>= 1 - alpha`` while producing
  dramatically tighter boxes than Bonferroni (``alpha / D``) under positive
  cross-target or cross-horizon correlation.
* :class:`EllipsoidalConformalRegressor` (Johnstone & Cox 2021; Messoudi et
  al. 2022): covariance-whitened Mahalanobis ellipsoidal regions for
  multi-target ``(N, D)`` outputs with exact finite-sample joint coverage.
"""

from __future__ import annotations

import math

import numpy as np

from pyconformal._base import _Conformal
from pyconformal._quantile import _check_alpha, conformal_quantile

__all__ = ["CopulaConformalRegressor", "EllipsoidalConformalRegressor"]


def _as_2d_targets(arr, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2-D array of shape (n, D).")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite.")
    return a


class CopulaConformalRegressor(_Conformal):
    """Empirical copula conformal prediction for multi-target regression and
    multi-step time-series trajectories (Messoudi et al. 2021; Sun & Yu,
    NeurIPS 2023 ``CopulaCPTS``).

    Splits calibration residuals ``R = |y - y_pred|`` of shape ``(n, D)`` into
    a marginal-CDF split (fraction ``frac_marginal``) and a disjoint copula
    split (``1 - frac_marginal``):

    1. On the marginal split, empirical CDFs ``F_1, ..., F_D`` map each
       copula-split residual vector to pseudo-observations
       ``u_{i, d} = F_d(R_{i, d})``.
    2. The joint copula score ``s_i = max_d u_{i, d}`` is calibrated via
       exact ``conformal_quantile(s, alpha) -> q_cop``.
    3. Inverting each marginal CDF at ``q_cop`` yields coordinate radii
       ``r_d = F_d^{-1}(q_cop)`` (or ``+inf`` when ``q_cop > 1``), giving
       exact finite-sample joint coverage::

           P( forall d in 1..D, |Y_{n+1, d} - y_hat_{n+1, d}| <= r_d ) >= 1 - alpha

    Parameters
    ----------
    estimator : object or None, default=None
        Optional multi-output regressor whose ``predict(X)`` returns ``(n, D)``.
    alpha : float, default=0.1
        Default joint miscoverage level; 0.1 gives 90% simultaneous bands.
    frac_marginal : float, default=0.5
        Fraction of calibration rows used to estimate marginal CDFs (must lie
        in ``(0, 1)``).
    random_state : int, np.random.Generator or None, default=None
        Seed for splitting calibration rows into marginal and copula subsets.

    References
    ----------
    Messoudi, Destercke and Rousseau (2021). Copula-based conformal
    prediction for multi-target regression. Pattern Recognition 120, 108101.

    Sun and Yu (2023). Copula conformal prediction for multi-step time series
    forecasting. NeurIPS 2023.
    """

    _calibration_attrs = ("calibration_scores_", "_marg_sorted", "_n_targets", "radii_")

    def __init__(
        self,
        estimator=None,
        alpha: float = 0.1,
        frac_marginal: float = 0.5,
        random_state=None,
    ):
        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        fm = float(frac_marginal)
        if not (0.0 < fm < 1.0):
            raise ValueError("frac_marginal must lie strictly between 0 and 1.")
        self.frac_marginal = fm
        self.random_state = random_state
        self.calibration_scores_ = None
        self._marg_sorted = None
        self._n_targets = None
        self.radii_ = None
        self._cache: dict = {}

    def calibrate(self, X=None, y=None, *, y_pred=None):
        """Calibrate empirical copula margins on held-out ``(n, D)`` targets."""
        if y is None:
            raise TypeError("calibrate() needs the true target matrix y of shape (n, D).")
        Y = _as_2d_targets(y, "y")
        P = _as_2d_targets(self._output(X, y_pred), "y_pred")
        if Y.shape != P.shape:
            raise ValueError(f"y_pred shape {P.shape} does not match y shape {Y.shape}.")
        n, D = Y.shape
        if n < 2:
            raise ValueError("Need at least 2 calibration rows.")

        R = np.abs(Y - P)
        rng = (
            self.random_state
            if isinstance(self.random_state, np.random.Generator)
            else np.random.default_rng(self.random_state)
        )
        perm = rng.permutation(n)
        n_m = max(1, min(n - 1, int(round(n * self.frac_marginal))))
        R_m = R[perm[:n_m]]
        R_c = R[perm[n_m:]]

        marg_sorted = np.sort(R_m, axis=0)
        # Empirical CDF rank in {0, 1, ..., n_m} / (n_m + 1) -> exact monotone mapping
        # For each coordinate d, rank_d(r) = #{j : R_m[j, d] < r} + 1 (or <= r)
        # Using searchsorted(..., side='left') gives count strictly below r;
        # then u <= k/(n_m+1) <=> r <= marg_sorted[k-1, d] (exact inversion!).
        n_c = R_c.shape[0]
        U = np.empty((n_c, D), dtype=float)
        for d in range(D):
            # rank in 1..(n_m+1) where r <= marg_sorted[k-1, d] iff rank <= k
            ranks = np.searchsorted(marg_sorted[:, d], R_c[:, d], side="left") + 1
            U[:, d] = ranks / float(n_m + 1)
        copula_scores = np.max(U, axis=1)

        self._marg_sorted = marg_sorted
        self._n_targets = D
        self.calibration_scores_ = copula_scores
        self._cache = {}
        self.radii_ = self._radii_for(self.alpha)
        return self

    def _radii_for(self, alpha: float) -> np.ndarray:
        cached = self._cache.get(alpha)
        if cached is not None:
            return cached
        q_cop = conformal_quantile(self.calibration_scores_, alpha)
        n_m, D = self._marg_sorted.shape
        if not math.isfinite(q_cop):
            rad = np.full(D, math.inf, dtype=float)
        else:
            # rank <= q_cop * (n_m + 1) -> index k = floor(q_cop * (n_m + 1) + 1e-12)
            k = int(math.floor(q_cop * (n_m + 1) + 1e-12))
            if k <= 0:
                rad = np.zeros(D, dtype=float)
            elif k > n_m:
                rad = np.full(D, math.inf, dtype=float)
            else:
                rad = self._marg_sorted[k - 1, :].copy()
        self._cache[alpha] = rad
        return rad

    def predict_interval(self, X=None, *, y_pred=None, alpha=None) -> np.ndarray:
        """Joint prediction intervals of shape ``(n, D, 2)`` (or
        ``(n, D, 2, A)`` for multiple alphas)."""
        if self._marg_sorted is None:
            raise RuntimeError("Call calibrate() before predict_interval().")
        P = _as_2d_targets(self._output(X, y_pred), "y_pred")
        if P.shape[1] != self._n_targets:
            raise ValueError(f"Expected {self._n_targets} target columns; got {P.shape[1]}.")
        alphas, single = self._alphas(alpha)
        outs = []
        for a in alphas:
            r = self._radii_for(a)
            outs.append(np.stack([P - r[None, :], P + r[None, :]], axis=-1))
        if single:
            return outs[0]
        return np.stack(outs, axis=-1)


class EllipsoidalConformalRegressor(_Conformal):
    """Mahalanobis ellipsoidal conformal prediction regions for multi-target
    regression (Johnstone and Cox 2021; Messoudi et al. 2022).

    Models cross-target residual correlations via a shrinkage-regularized
    residual covariance matrix ``Sigma`` learned on a disjoint split (fraction
    ``frac_cov``), then calibrates exact Mahalanobis radii::

        s_i = sqrt( (y_i - y_pred_i)^T Sigma^{-1} (y_i - y_pred_i) )

    via ``conformal_quantile(s, alpha)``. Guarantees exact finite-sample joint
    coverage::

        P( (Y_{n+1} - y_hat)^T Sigma^{-1} (Y_{n+1} - y_hat) <= radius^2 ) >= 1 - alpha

    Parameters
    ----------
    estimator : object or None, default=None
        Optional multi-output regressor returning shape ``(n, D)``.
    alpha : float, default=0.1
        Default joint miscoverage level.
    shrinkage : float, default=0.05
        Shrinkage toward ``(tr(S) / D) * I`` in ``[0, 1]`` ensuring positive
        definiteness even when calibration samples are modest.
    frac_cov : float, default=0.5
        Fraction of calibration rows reserved to estimate the residual
        covariance matrix disjointly from the conformal quantile split.
    random_state : int, np.random.Generator or None, default=None
        Seed for splitting calibration rows.
    """

    _calibration_attrs = ("calibration_scores_", "cov_", "precision_", "radius_", "_n_targets")

    def __init__(
        self,
        estimator=None,
        alpha: float = 0.1,
        shrinkage: float = 0.05,
        frac_cov: float = 0.5,
        random_state=None,
    ):
        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        sh = float(shrinkage)
        if not (0.0 <= sh <= 1.0):
            raise ValueError("shrinkage must lie in [0, 1].")
        self.shrinkage = sh
        fc = float(frac_cov)
        if not (0.0 < fc < 1.0):
            raise ValueError("frac_cov must lie strictly between 0 and 1.")
        self.frac_cov = fc
        self.random_state = random_state
        self.calibration_scores_ = None
        self.cov_ = None
        self.precision_ = None
        self.radius_ = None
        self._n_targets = None
        self._cache: dict = {}

    def calibrate(self, X=None, y=None, *, y_pred=None, cov=None):
        """Estimate residual covariance (unless supplied via ``cov=``) and
        calibrate exact Mahalanobis conformal radii."""
        if y is None:
            raise TypeError("calibrate() needs the true target matrix y of shape (n, D).")
        Y = _as_2d_targets(y, "y")
        P = _as_2d_targets(self._output(X, y_pred), "y_pred")
        if Y.shape != P.shape:
            raise ValueError(f"y_pred shape {P.shape} does not match y shape {Y.shape}.")
        n, D = Y.shape
        res = Y - P

        if cov is not None:
            C = np.asarray(cov, dtype=float)
            if C.shape != (D, D) or not np.all(np.isfinite(C)):
                raise ValueError(f"cov must be a finite ({D}, {D}) positive-definite matrix.")
            res_cal = res
        else:
            if n < 2:
                raise ValueError("Need at least 2 calibration rows.")
            rng = (
                self.random_state
                if isinstance(self.random_state, np.random.Generator)
                else np.random.default_rng(self.random_state)
            )
            perm = rng.permutation(n)
            n_cov = max(1, min(n - 1, int(round(n * self.frac_cov))))
            R_cov = res[perm[:n_cov]]
            res_cal = res[perm[n_cov:]]
            S = (R_cov.T @ R_cov) / max(n_cov, 1)
            avg_var = max(float(np.trace(S)) / D, 1e-8)
            C = (1.0 - self.shrinkage) * S + self.shrinkage * avg_var * np.eye(D)
            # Small jitter for strict positive-definiteness
            C = 0.5 * (C + C.T) + 1e-10 * avg_var * np.eye(D)

        L = np.linalg.cholesky(C)
        # Solve L @ Z = res_cal.T -> Mahalanobis norm = ||Z||_2
        Z = np.linalg.solve(L, res_cal.T)
        scores = np.sqrt(np.sum(Z * Z, axis=0))
        inv_L = np.linalg.inv(L)
        prec = inv_L.T @ inv_L

        self._n_targets = D
        self.cov_ = C
        self.precision_ = prec
        self.calibration_scores_ = scores
        self._cache = {}
        self.radius_ = self.radius(self.alpha)
        return self

    def radius(self, alpha: float | None = None) -> float:
        """Exact Mahalanobis radius for level ``alpha``."""
        if self.calibration_scores_ is None:
            raise RuntimeError("Call calibrate() before radius().")
        a = self.alpha if alpha is None else _check_alpha(alpha)
        r = self._cache.get(a)
        if r is None:
            r = conformal_quantile(self.calibration_scores_, a)
            self._cache[a] = r
        return r

    def contains(self, X=None, y=None, *, y_pred=None, alpha=None) -> np.ndarray:
        """Boolean array of shape ``(n,)``: whether each target vector ``y[i]``
        lies inside the conformal ellipsoid."""
        if y is None:
            raise TypeError("contains() needs target vectors y.")
        Y = _as_2d_targets(y, "y")
        P = _as_2d_targets(self._output(X, y_pred), "y_pred")
        if Y.shape != P.shape or Y.shape[1] != self._n_targets:
            raise ValueError("y and y_pred must match calibrated target dimension.")
        r = self.radius(alpha)
        if not math.isfinite(r):
            return np.ones(Y.shape[0], dtype=bool)
        diff = Y - P
        d2 = np.einsum("ij,jk,ik->i", diff, self.precision_, diff)
        return d2 <= (r * r) + 1e-12

    def predict_bounds(self, X=None, *, y_pred=None, alpha=None) -> np.ndarray:
        """Axis-aligned bounding box of the conformal ellipsoid, shape ``(n, D, 2)``."""
        if self.cov_ is None:
            raise RuntimeError("Call calibrate() before predict_bounds().")
        P = _as_2d_targets(self._output(X, y_pred), "y_pred")
        if P.shape[1] != self._n_targets:
            raise ValueError(f"Expected {self._n_targets} target columns; got {P.shape[1]}.")
        r = self.radius(alpha)
        half = r * np.sqrt(np.maximum(np.diag(self.cov_), 0.0))
        return np.stack([P - half[None, :], P + half[None, :]], axis=-1)

    def volume(self, alpha: float | None = None) -> float:
        """Exact Lebesgue volume of the ``D``-dimensional conformal ellipsoid."""
        r = self.radius(alpha)
        if not math.isfinite(r):
            return math.inf
        D = self._n_targets
        sign, logdet = np.linalg.slogdet(self.cov_)
        if sign <= 0:
            return 0.0
        log_vol = (D / 2.0) * math.log(math.pi) - math.lgamma(D / 2.0 + 1.0) + D * math.log(max(r, 1e-300)) + 0.5 * float(logdet)
        return math.exp(log_vol) if log_vol < 709.0 else math.inf
