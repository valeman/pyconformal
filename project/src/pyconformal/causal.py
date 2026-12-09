"""Conformal inference for causal inference and instrumental variables.

Implements:

* :class:`ConformalITE` (Lei and Candes, JRSS-B 2021): inverse-propensity-weighted
  distribution-free intervals for counterfactuals ``Y(1)``, ``Y(0)`` and
  Individual Treatment Effects ``ITE = Y(1) - Y(0)``.
* :class:`Sieve2SLS`: pure-NumPy regularized cubic-sieve Two-Stage Least Squares
  Nonparametric Instrumental Variable (NPIV) estimator.
* :class:`ConformalIVRegressor` (Kato, arXiv:2603.25509, 2026): IV-Conditional
  Conformal Prediction (IV-CCP) providing finite-sample coverage under
  endogeneity and shifts in the instrumental variable distribution.
"""

from __future__ import annotations

import math

import numpy as np

from pyconformal._base import _Conformal
from pyconformal._quantile import _check_alpha, conformal_quantile
from pyconformal.point_models import linear_quantile_regression

__all__ = ["ConformalITE", "Sieve2SLS", "ConformalIVRegressor"]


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


def _as_2d_finite(arr, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 1-D or 2-D numeric array.")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must contain only finite values.")
    return a


def _poly_basis(A_std: np.ndarray, degree: int) -> np.ndarray:
    """Additive polynomial basis [1, a_1, ..., a_1^d, ..., a_k^d] on standardized columns."""
    n, k = A_std.shape
    cols = [np.ones((n, 1), dtype=float)]
    for p in range(1, degree + 1):
        cols.append(A_std ** p)
    return np.hstack(cols)


def _ridge_solve(A: np.ndarray, B: np.ndarray, lam: float) -> np.ndarray:
    """Solve (A^T A + lam * diag(0, 1, ..., 1)) W = A^T B with lstsq fallback."""
    p = A.shape[1]
    gram = A.T @ A
    pen = np.eye(p, dtype=float) * lam
    pen[0, 0] = 0.0
    rhs = A.T @ B
    try:
        return np.linalg.solve(gram + pen, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, B, rcond=None)[0]


class Sieve2SLS:
    """Pure-NumPy regularized polynomial-sieve Two-Stage Least Squares (NPIV).

    Estimates the structural function ``h_0(X)`` (optionally with exogenous
    controls ``W``) under endogeneity ``E[Y - h_0(X) | Z, W] = 0`` by
    projecting an additive polynomial basis of ``X`` onto an additive
    polynomial basis of ``Z`` (Stage 1), then regressing ``Y`` onto the
    first-stage fitted basis (Stage 2).

    Parameters
    ----------
    degree : int, default=3
        Polynomial degree for the additive sieve bases of ``X`` and ``Z``.
    alpha_stage1 : float, default=1e-4
        Ridge penalty on non-intercept columns in Stage 1.
    alpha_stage2 : float, default=1e-4
        Ridge penalty on non-intercept columns in Stage 2.
    """

    def __init__(
        self,
        degree: int = 3,
        alpha_stage1: float = 1e-4,
        alpha_stage2: float = 1e-4,
    ) -> None:
        deg = int(degree)
        if deg < 1:
            raise ValueError("degree must be >= 1.")
        if alpha_stage1 < 0.0 or alpha_stage2 < 0.0:
            raise ValueError("alpha_stage1 and alpha_stage2 must be non-negative.")
        self.degree = deg
        self.alpha_stage1 = float(alpha_stage1)
        self.alpha_stage2 = float(alpha_stage2)
        self.coef_ = None

    def get_params(self, deep: bool = True) -> dict:
        return {
            "degree": self.degree,
            "alpha_stage1": self.alpha_stage1,
            "alpha_stage2": self.alpha_stage2,
        }

    def set_params(self, **params) -> "Sieve2SLS":
        valid = {"degree", "alpha_stage1", "alpha_stage2"}
        for k, v in params.items():
            if k not in valid:
                raise ValueError(f"Invalid parameter {k!r} for Sieve2SLS.")
            setattr(self, k, v)
        self.coef_ = None
        return self

    def fit(self, X, Z, y, *, controls=None) -> "Sieve2SLS":
        """Fit Sieve 2SLS on endogenous ``X``, instruments ``Z``, and outcome ``y``."""
        Xa = _as_2d_finite(X, "X")
        Za = _as_2d_finite(Z, "Z")
        yv = np.asarray(y, dtype=float).ravel()
        n = yv.shape[0]
        if Xa.shape[0] != n or Za.shape[0] != n or not np.all(np.isfinite(yv)):
            raise ValueError("X, Z, and y must be finite and have matching row counts.")

        self._x_mean = Xa.mean(axis=0)
        self._x_std = np.where(Xa.std(axis=0) > 1e-8, Xa.std(axis=0), 1.0)
        self._z_mean = Za.mean(axis=0)
        self._z_std = np.where(Za.std(axis=0) > 1e-8, Za.std(axis=0), 1.0)
        self._n_x = Xa.shape[1]

        Phi_X = _poly_basis((Xa - self._x_mean) / self._x_std, self.degree)
        Phi_Z = _poly_basis((Za - self._z_mean) / self._z_std, self.degree)

        if controls is not None:
            Wa = _as_2d_finite(controls, "controls")
            if Wa.shape[0] != n:
                raise ValueError("controls row count must match y.")
            self._w_mean = Wa.mean(axis=0)
            self._w_std = np.where(Wa.std(axis=0) > 1e-8, Wa.std(axis=0), 1.0)
            self._n_w = Wa.shape[1]
            Ws = (Wa - self._w_mean) / self._w_std
            Phi_X = np.hstack([Phi_X, Ws])
            Phi_Z = np.hstack([Phi_Z, Ws])
        else:
            self._n_w = 0

        # Stage 1: project Phi_X onto Phi_Z
        W1 = _ridge_solve(Phi_Z, Phi_X, self.alpha_stage1)
        Phi_X_hat = Phi_Z @ W1
        Phi_X_hat[:, 0] = 1.0

        # Stage 2: regress y on fitted structural basis Phi_X_hat
        self.coef_ = _ridge_solve(Phi_X_hat, yv, self.alpha_stage2).ravel()
        return self

    def predict(self, X, *, controls=None) -> np.ndarray:
        """Predict structural outcome ``h_hat(X)`` (optionally with exogenous ``controls``)."""
        if self.coef_ is None:
            raise RuntimeError("Call fit() before predict().")
        Xa = _as_2d_finite(X, "X")
        if Xa.shape[1] != self._n_x:
            raise ValueError(f"Expected X with {self._n_x} columns, got {Xa.shape[1]}.")
        Phi_X = _poly_basis((Xa - self._x_mean) / self._x_std, self.degree)
        if self._n_w > 0:
            if controls is None:
                raise ValueError("controls= was supplied at fit() and must be supplied at predict().")
            Wa = _as_2d_finite(controls, "controls")
            if Wa.shape[0] != Xa.shape[0] or Wa.shape[1] != self._n_w:
                raise ValueError(f"controls must have shape ({Xa.shape[0]}, {self._n_w}).")
            Ws = (Wa - self._w_mean) / self._w_std
            Phi_X = np.hstack([Phi_X, Ws])
        return Phi_X @ self.coef_


class ConformalIVRegressor(_Conformal):
    """IV-Conditional Conformal Prediction for Nonparametric Instrumental
    Variable Regression (**IV-CCP**, Kato, arXiv:2603.25509, 2026).

    Constructs distribution-free prediction intervals for future outcomes ``Y``
    around any structural NPIV estimator ``h_hat(X)`` (built-in
    :class:`Sieve2SLS`, any external NPIV estimator, or precomputed ``y_pred=``)
    with finite-sample coverage guarantees under shifts in the instrumental
    variable distribution ``Z``:

    * ``mode="bins"`` (default): exact finite-sample Mondrian calibration over
      ``n_bins`` equal-mass IV strata (Theorem 6.2 of Kato, 2026). Simultaneously
      valid over every nonnegative IV shift in the bin span in ``O(n log n)`` time.
    * ``mode="linear"``: IV-shift-robust linear quantile calibration over
      ``phi(Z)`` (``index="z"``, Theorem 6.2) or ``phi(X, Z)`` (``index="xz"``,
      Theorem 6.1) with an exact finite-sample conformal shift on a disjoint
      calibration split.
    * ``mode="single_shift"``: exact conservative ``X``-indexed recalibration
      under a single target IV shift ``w_{f_0}(Z)`` with known upper bound
      ``sup_weight = B_{f_0}`` (Theorem 6.6); test-time prediction requires
      only ``X`` (no test instrument ``Z``).

    Parameters
    ----------
    estimator : object or None, default=None
        Optional NPIV estimator implementing ``.fit(X, Z, y)`` and ``.predict(X)``.
        When ``None`` and :meth:`fit` is called, a pure-NumPy :class:`Sieve2SLS`
        (cubic polynomial sieve) is instantiated automatically.
    alpha : float, default=0.1
        Default miscoverage level; 0.1 gives 90% prediction intervals.
    mode : {"bins", "linear", "single_shift"}, default="bins"
        Calibration strategy (see above).
    index : {"z", "xz"}, default="z"
        Conditioning variable for ``mode="bins"`` and ``mode="linear"``:
        ``"z"`` keeps interval radii indexed by instruments ``Z`` alone while
        centers depend on ``X``; ``"xz"`` indexes radii jointly by ``(X, Z)``.
    n_bins : int, default=4
        Number of equal-mass strata for ``mode="bins"``.
    finite : bool, default=False
        For ``mode="bins"``, if ``False`` (default) a stratum with too few
        calibration points for exact rank ``ceil((N_b+1)(1-alpha)) <= N_b``
        returns ``+inf`` to preserve exact Theorem 6.2 finite-sample validity;
        if ``True`` it falls back to the global calibration quantile.
    frac_fit : float, default=0.45
        Disjoint structure-learning fraction for ``mode="linear"`` (and edge
        estimation when ``mode="bins"`` is called without :meth:`fit` or
        explicit ``bin_edges=``).
    random_state : int, np.random.Generator or None, default=None
        Random seed for calibration splits.

    Reference
    ---------
    Kato, M. (2026). Conformal Prediction for Nonparametric Instrumental
    Regression. arXiv:2603.25509.
    """

    _calibration_attrs = ("calibration_scores_", "_cal_mode_")

    def __init__(
        self,
        estimator=None,
        alpha: float = 0.1,
        *,
        mode: str = "bins",
        index: str = "z",
        n_bins: int = 4,
        finite: bool = False,
        frac_fit: float = 0.45,
        random_state=None,
    ) -> None:
        if mode not in {"bins", "linear", "single_shift"}:
            raise ValueError(f"mode must be 'bins', 'linear', or 'single_shift'; got {mode!r}.")
        if index not in {"z", "xz"}:
            raise ValueError(f"index must be 'z' or 'xz'; got {index!r}.")
        if int(n_bins) < 1:
            raise ValueError("n_bins must be >= 1.")
        ff = float(frac_fit)
        if not (0.0 < ff < 1.0):
            raise ValueError("frac_fit must lie strictly in (0, 1).")

        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        self.mode = mode
        self.index = index
        self.n_bins = int(n_bins)
        self.finite = bool(finite)
        self.frac_fit = ff
        self.random_state = random_state

        self._fitted_estimator_ = None
        self._train_proj_ready_ = False
        self.calibration_scores_ = None
        self._cal_mode_ = None

    def _cond_matrix(self, X, Z) -> np.ndarray:
        if self.index == "z":
            if Z is None:
                raise TypeError("Instrument matrix Z is required when index='z'.")
            return _as_2d_finite(Z, "Z")
        if X is None or Z is None:
            raise TypeError("Both X and Z are required when index='xz'.")
        Xa = _as_2d_finite(X, "X")
        Za = _as_2d_finite(Z, "Z")
        if Xa.shape[0] != Za.shape[0]:
            raise ValueError("X and Z must have matching row counts.")
        return np.hstack([Xa, Za])

    def _fit_1d_projection(self, M: np.ndarray) -> np.ndarray:
        self._p_mean = M.mean(axis=0)
        self._p_std = np.where(M.std(axis=0) > 1e-8, M.std(axis=0), 1.0)
        Ms = (M - self._p_mean) / self._p_std
        if Ms.shape[1] == 1:
            self._p_vec = np.array([1.0], dtype=float)
            u = Ms[:, 0]
        else:
            _, _, vt = np.linalg.svd(Ms, full_matrices=False)
            self._p_vec = vt[0].copy()
            u = Ms @ self._p_vec
        return u

    def _transform_1d_projection(self, M: np.ndarray) -> np.ndarray:
        if M.shape[1] != self._p_mean.shape[0]:
            raise ValueError(f"Expected {self._p_mean.shape[0]} conditioning columns, got {M.shape[1]}.")
        Ms = (M - self._p_mean) / self._p_std
        return Ms @ self._p_vec

    def _fit_bins_from_u(self, u: np.ndarray, bin_edges=None) -> None:
        if bin_edges is not None:
            edges = np.asarray(bin_edges, dtype=float).ravel()
            if not np.all(np.isfinite(edges)):
                raise ValueError("bin_edges must be finite.")
            self._discrete_vals = None
            self._bin_edges = np.sort(edges)
            self._n_strata = self._bin_edges.size + 1
            return

        uniq = np.unique(u)
        if uniq.size <= self.n_bins:
            self._discrete_vals = uniq
            self._bin_edges = None
            self._n_strata = uniq.size
        else:
            self._discrete_vals = None
            qs = np.linspace(1.0 / self.n_bins, 1.0 - 1.0 / self.n_bins, self.n_bins - 1)
            self._bin_edges = np.unique(np.quantile(u, qs))
            self._n_strata = self._bin_edges.size + 1

    def _assign_bins(self, u: np.ndarray) -> np.ndarray:
        if self._discrete_vals is not None:
            # Map each point to nearest training discrete value
            return np.argmin(np.abs(u[:, None] - self._discrete_vals[None, :]), axis=1)
        return np.digitize(u, self._bin_edges)

    def _predict_base(self, X, controls=None) -> np.ndarray:
        est = self._fitted_estimator_ if self._fitted_estimator_ is not None else self.estimator
        if est is None:
            raise TypeError("Pass y_pred=, or fit/supply an NPIV estimator with X.")
        if controls is not None:
            try:
                return np.asarray(est.predict(X, controls=controls), dtype=float).ravel()
            except TypeError:
                Xa = _as_2d_finite(X, "X")
                Wa = _as_2d_finite(controls, "controls")
                return np.asarray(est.predict(np.hstack([Xa, Wa])), dtype=float).ravel()
        return np.asarray(est.predict(X), dtype=float).ravel()

    def fit(self, X, Z, y, *, controls=None) -> "ConformalIVRegressor":
        """Fit the underlying NPIV estimator (defaults to :class:`Sieve2SLS`)
        and fix training-split IV bin edges so 100% of calibration data remain
        untouched for exact Theorem 6.2 validity.
        """
        Xa = _as_2d_finite(X, "X")
        Za = _as_2d_finite(Z, "Z")
        yv = np.asarray(y, dtype=float).ravel()
        if Xa.shape[0] != yv.shape[0] or Za.shape[0] != yv.shape[0] or not np.all(np.isfinite(yv)):
            raise ValueError("X, Z, and y must be finite and have matching row counts.")

        est = Sieve2SLS() if self.estimator is None else self.estimator
        if controls is not None:
            try:
                est.fit(Xa, Za, yv, controls=controls)
            except TypeError:
                Wa = _as_2d_finite(controls, "controls")
                est.fit(np.hstack([Xa, Wa]), Za, yv)
        else:
            est.fit(Xa, Za, yv)
        self._fitted_estimator_ = est

        if self.mode == "bins":
            M = self._cond_matrix(Xa, Za)
            u_tr = self._fit_1d_projection(M)
            self._fit_bins_from_u(u_tr)
            self._train_proj_ready_ = True
        else:
            self._train_proj_ready_ = False
        return self

    def _compute_bin_quantiles(self, alpha: float) -> np.ndarray:
        q_glob = conformal_quantile(self._bin_scores, alpha)
        out = np.empty(self._n_strata, dtype=float)
        for b in range(self._n_strata):
            m = self._bin_ids == b
            cnt = int(np.sum(m))
            if cnt == 0:
                out[b] = q_glob if self.finite else math.inf
            else:
                qb = conformal_quantile(self._bin_scores[m], alpha)
                out[b] = q_glob if (self.finite and not math.isfinite(qb)) else qb
        return out

    def calibrate(
        self,
        X=None,
        Z=None,
        y=None,
        *,
        y_pred=None,
        controls=None,
        phi=None,
        bin_edges=None,
        iv_weights=None,
        sup_weight: float | None = None,
        scale=None,
    ) -> "ConformalIVRegressor":
        """Calibrate IV-CCP intervals on held-out calibration data."""
        if y is None:
            raise TypeError("calibrate() requires observed outcomes y.")
        yv = np.asarray(y, dtype=float).ravel()
        n = yv.shape[0]
        if n == 0 or not np.all(np.isfinite(yv)):
            raise ValueError("y must be a non-empty finite 1-D array.")

        if y_pred is not None:
            yhat = np.asarray(y_pred, dtype=float).ravel()
        else:
            if X is None:
                raise TypeError("Pass y_pred=, or pass X with a fitted NPIV estimator.")
            yhat = self._predict_base(X, controls=controls)
        if yhat.shape[0] != n or not np.all(np.isfinite(yhat)):
            raise ValueError("y_pred must be finite and match y length.")

        scores = np.abs(yv - yhat)
        rng = (
            self.random_state
            if isinstance(self.random_state, np.random.Generator)
            else np.random.default_rng(self.random_state)
        )

        if self.mode == "bins":
            M = self._cond_matrix(X, Z)
            if M.shape[0] != n:
                raise ValueError("Conditioning matrix row count must match y.")
            if bin_edges is not None:
                u = self._fit_1d_projection(M) if not self._train_proj_ready_ else self._transform_1d_projection(M)
                self._fit_bins_from_u(u, bin_edges=bin_edges)
                self._bin_scores = scores
                self._bin_ids = self._assign_bins(u)
            elif self._train_proj_ready_:
                u = self._transform_1d_projection(M)
                self._bin_scores = scores
                self._bin_ids = self._assign_bins(u)
            else:
                # Model-free call without training IVs: reserve a disjoint slice to fix
                # projection & bin edges so Theorem 6.2 holds strictly on the remainder.
                if n < 20:
                    raise ValueError("Need at least 20 calibration points when calling bins mode without fit().")
                perm = rng.permutation(n)
                n_edge = max(10, min(n - 10, int(round(0.25 * n))))
                idx_edge, idx_cal = perm[:n_edge], perm[n_edge:]
                u_edge = self._fit_1d_projection(M[idx_edge])
                self._fit_bins_from_u(u_edge)
                u_cal = self._transform_1d_projection(M[idx_cal])
                self._bin_scores = scores[idx_cal]
                self._bin_ids = self._assign_bins(u_cal)
            self._q_bins = self._compute_bin_quantiles(self.alpha)
            self.calibration_scores_ = self._bin_scores

        elif self.mode == "linear":
            if phi is not None:
                raw_phi = _as_2d_finite(phi, "phi")
                if raw_phi.shape[0] != n:
                    raise ValueError("phi row count must match y.")
                self._lin_custom_phi = True
                Phi = raw_phi
            else:
                M = self._cond_matrix(X, Z)
                if M.shape[0] != n:
                    raise ValueError("Conditioning matrix row count must match y.")
                self._lin_custom_phi = False
                Phi = M

            if n < 20:
                raise ValueError("Need at least 20 calibration points for mode='linear'.")
            perm = rng.permutation(n)
            n_fit = max(10, min(n - 10, int(round(self.frac_fit * n))))
            idx_fit, idx_cal = perm[:n_fit], perm[n_fit:]

            self._lin_mean = Phi[idx_fit].mean(axis=0)
            self._lin_std = np.where(Phi[idx_fit].std(axis=0) > 1e-8, Phi[idx_fit].std(axis=0), 1.0)
            Z_fit = np.column_stack([np.ones(n_fit), (Phi[idx_fit] - self._lin_mean) / self._lin_std])
            Z_cal = np.column_stack([np.ones(n - n_fit), (Phi[idx_cal] - self._lin_mean) / self._lin_std])

            self.coef_ = linear_quantile_regression(Z_fit, scores[idx_fit], [1.0 - self.alpha])[0]
            self._lin_resid = scores[idx_cal] - Z_cal @ self.coef_
            self.shift_ = float(conformal_quantile(self._lin_resid, self.alpha))
            self.calibration_scores_ = self._lin_resid

        else:  # mode == "single_shift" (Theorem 6.6)
            if iv_weights is None or sup_weight is None:
                raise ValueError("mode='single_shift' requires iv_weights= and sup_weight= (B_{f_0}).")
            w = np.asarray(iv_weights, dtype=float).ravel()
            if w.shape[0] != n or not np.all(np.isfinite(w)) or np.any(w < 0.0):
                raise ValueError("iv_weights must be a finite non-negative 1-D array matching y.")
            bf0 = float(sup_weight)
            if not math.isfinite(bf0) or bf0 <= 0.0:
                raise ValueError("sup_weight must be a positive finite upper bound B_{f_0}.")
            if scale is not None:
                q = np.asarray(scale, dtype=float).ravel()
                if q.shape[0] != n or not np.all(np.isfinite(q)) or np.any(q <= 0.0):
                    raise ValueError("scale must be a strictly positive finite 1-D array matching y.")
                self._ss_uses_scale = True
                norm_scores = scores / q
            else:
                self._ss_uses_scale = False
                norm_scores = scores
            self._ss_scores = norm_scores
            self._ss_weights = w
            self._ss_sup_weight = bf0
            self.cutoff_ = _weighted_quantile(norm_scores, w, bf0, self.alpha)
            self.calibration_scores_ = norm_scores

        self._cal_mode_ = self.mode
        return self

    def predict_interval(
        self,
        X=None,
        Z=None,
        *,
        y_pred=None,
        controls=None,
        phi=None,
        scale=None,
        alpha: float | None = None,
    ) -> np.ndarray:
        """Predict IV-CCP intervals of shape ``(n, 2)``."""
        if self._cal_mode_ is None:
            raise RuntimeError("Call calibrate() before predict_interval().")

        if y_pred is not None:
            yhat = np.asarray(y_pred, dtype=float).ravel()
        else:
            if X is None:
                raise TypeError("Pass y_pred=, or pass X with a fitted NPIV estimator.")
            yhat = self._predict_base(X, controls=controls)
        n = yhat.shape[0]
        if n == 0 or not np.all(np.isfinite(yhat)):
            raise ValueError("Predictions must be non-empty and finite.")

        a = self.alpha if alpha is None else _check_alpha(alpha)

        if self._cal_mode_ == "bins":
            M = self._cond_matrix(X, Z)
            if M.shape[0] != n:
                raise ValueError("Conditioning matrix row count must match predictions.")
            u = self._transform_1d_projection(M)
            bins = self._assign_bins(u)
            q_bins = self._q_bins if a == self.alpha else self._compute_bin_quantiles(a)
            radii = q_bins[bins]

        elif self._cal_mode_ == "linear":
            if self._lin_custom_phi:
                if phi is None:
                    raise ValueError("phi= was supplied at calibrate() and must be supplied at predict_interval().")
                Phi = _as_2d_finite(phi, "phi")
            else:
                Phi = self._cond_matrix(X, Z)
            if Phi.shape[0] != n or Phi.shape[1] != self._lin_mean.shape[0]:
                raise ValueError("Conditioning feature shape mismatch at predict_interval().")
            Zt = np.column_stack([np.ones(n), (Phi - self._lin_mean) / self._lin_std])
            shift = self.shift_ if a == self.alpha else float(conformal_quantile(self._lin_resid, a))
            radii = np.maximum(Zt @ self.coef_ + shift, 0.0) if math.isfinite(shift) else np.full(n, math.inf)

        else:  # single_shift
            cutoff = self.cutoff_ if a == self.alpha else _weighted_quantile(self._ss_scores, self._ss_weights, self._ss_sup_weight, a)
            if self._ss_uses_scale:
                if scale is None:
                    raise ValueError("scale= was supplied at calibrate() and must be supplied at predict_interval().")
                q = np.asarray(scale, dtype=float).ravel()
                if q.shape[0] != n or not np.all(np.isfinite(q)) or np.any(q <= 0.0):
                    raise ValueError("scale must be a strictly positive finite 1-D array matching predictions.")
                radii = cutoff * q
            else:
                radii = np.full(n, cutoff, dtype=float)

        return np.column_stack([yhat - radii, yhat + radii])
