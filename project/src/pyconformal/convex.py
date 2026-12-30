"""Convex Conformal Prediction (CoCoNet) for multi-target regression.

Pure-NumPy/SciPy implementation of volume-minimizing convex conformal regions
for multi-output regression ``(n, D)``, adapted from the CoCoNet framework
(Moradi, Bruys, Van Hentenryck & Zandehshahvar, 2026):

* :class:`CoCoNetSpline` (alias :class:`ConvexConformalRegressor`): rotated,
  input-adaptive asymmetric convex spline regions supporting both ``norm="linf"``
  (rotated asymmetric hyper-rectangles with exact linear constraints
  ``A(x) y <= b(x)`` ready for LP/MILP downstream optimization) and ``norm="l1"``
  (asymmetric convex cross-polytopes with exact closed-form volume and compact
  LP epigraph representation).
* :class:`CoCoNetICNN`: pure-NumPy/SciPy Input Convex Neural Network (ICNN)
  conformal nonconformity score strictly convex and coercive in ``y``, producing
  flexible smooth convex prediction sets with exact finite-sample joint
  coverage and radial-integration volume estimation.

Both estimators enforce a strict disjoint two-split protocol (either via
explicit ``(X_score, y_score, y_pred_score)`` arguments or an internal
``frac_score`` split of calibration data), guaranteeing exact finite-sample
joint coverage ``P(Y_{n+1} in C(X_{n+1})) >= 1 - alpha`` under exchangeability.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from pyconformal._base import _Conformal
from pyconformal._quantile import _check_alpha, conformal_quantile


class _OptResult:
    __slots__ = ("x", "fun")

    def __init__(self, x: np.ndarray, fun: float):
        self.x = x
        self.fun = fun


def _minimize_lbfgs(fun_and_grad, x0: np.ndarray, maxiter: int = 100, m: int = 10, gtol: float = 1e-6, ftol: float = 1e-7) -> _OptResult:
    """Pure-NumPy L-BFGS optimizer with Armijo backtracking line search (zero SciPy dependency)."""
    x = np.asarray(x0, dtype=np.float64).copy()
    f, g = fun_and_grad(x)
    f = float(f)
    g = np.asarray(g, dtype=np.float64)
    best_x, best_f = x.copy(), f
    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []
    rho_hist: list[float] = []

    for _ in range(int(maxiter)):
        gnorm = float(np.linalg.norm(g))
        if not math.isfinite(gnorm) or gnorm <= gtol:
            break
        # Two-loop L-BFGS recursion
        q = g.copy()
        alphas = []
        for s, y, rho in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a = rho * float(np.dot(s, q))
            alphas.append(a)
            q = q - a * y
        if y_hist:
            yy = float(np.dot(y_hist[-1], y_hist[-1]))
            gamma = float(np.dot(s_hist[-1], y_hist[-1])) / max(yy, 1e-16)
            r = gamma * q
        else:
            r = q / max(gnorm, 1.0)
        for s, y, rho, a in zip(s_hist, y_hist, rho_hist, reversed(alphas)):
            b = rho * float(np.dot(y, r))
            r = r + s * (a - b)
        p = -r
        slope = float(np.dot(g, p))
        if not math.isfinite(slope) or slope >= 0.0:
            p = -g / max(gnorm, 1.0)
            slope = float(np.dot(g, p))
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()

        # Armijo backtracking line search
        step = 1.0
        accepted = False
        for _ls in range(18):
            x_new = x + step * p
            f_new, g_new = fun_and_grad(x_new)
            f_new = float(f_new)
            if math.isfinite(f_new) and f_new <= f + 1e-4 * step * slope:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

        g_new = np.asarray(g_new, dtype=np.float64)
        s = x_new - x
        y = g_new - g
        sy = float(np.dot(s, y))
        if sy > 1e-12 * float(np.linalg.norm(s) * np.linalg.norm(y)):
            if len(s_hist) >= m:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)
            s_hist.append(s)
            y_hist.append(y)
            rho_hist.append(1.0 / sy)

        df = abs(f - f_new)
        x, f, g = x_new, f_new, g_new
        if f < best_f:
            best_x, best_f = x.copy(), f
        if df <= ftol * max(abs(f), 1.0):
            break

    return _OptResult(best_x, best_f)


def _minimize_nelder_mead(fun, x0: np.ndarray, maxiter: int = 40, fatol: float = 1e-4) -> _OptResult:
    """Pure-NumPy Nelder-Mead simplex optimizer for low-dimensional non-smooth objectives."""
    x0 = np.asarray(x0, dtype=np.float64).ravel()
    n = x0.size
    simplex = np.tile(x0, (n + 1, 1))
    for i in range(n):
        step = 0.15 if abs(x0[i]) < 1e-4 else 0.15 * abs(x0[i])
        simplex[i + 1, i] += step
    fvals = np.array([float(fun(v)) for v in simplex], dtype=np.float64)

    for _ in range(int(maxiter)):
        order = np.argsort(fvals)
        simplex = simplex[order]
        fvals = fvals[order]
        if fvals[-1] - fvals[0] <= fatol:
            break
        centroid = np.mean(simplex[:-1], axis=0)
        xr = centroid + (centroid - simplex[-1])
        fr = float(fun(xr))
        if fvals[0] <= fr < fvals[-2]:
            simplex[-1], fvals[-1] = xr, fr
        elif fr < fvals[0]:
            xe = centroid + 2.0 * (xr - centroid)
            fe = float(fun(xe))
            if fe < fr:
                simplex[-1], fvals[-1] = xe, fe
            else:
                simplex[-1], fvals[-1] = xr, fr
        else:
            xc = centroid + 0.5 * (simplex[-1] - centroid)
            fc = float(fun(xc))
            if fc < fvals[-1]:
                simplex[-1], fvals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    fvals[i] = float(fun(simplex[i]))

    best = int(np.argmin(fvals))
    return _OptResult(simplex[best].copy(), float(fvals[best]))


def minimize(fun, x0, method: str = "L-BFGS-B", jac: bool = False, options: dict | None = None) -> _OptResult:
    """Internal pure-NumPy dispatcher replacing scipy.optimize.minimize."""
    opts = options or {}
    maxiter = int(opts.get("maxiter", 80))
    if jac or method in ("L-BFGS-B", "BFGS"):
        return _minimize_lbfgs(
            fun,
            np.asarray(x0, dtype=np.float64),
            maxiter=maxiter,
            gtol=float(opts.get("gtol", 1e-6)),
            ftol=float(opts.get("ftol", 1e-7)),
        )
    return _minimize_nelder_mead(
        fun,
        np.asarray(x0, dtype=np.float64),
        maxiter=maxiter,
        fatol=float(opts.get("fatol", 1e-4)),
    )

__all__ = [
    "CoCoNetSpline",
    "CoCoNetICNN",
    "ConvexConformalRegressor",
]


def _as_2d_targets(arr, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2-D array of shape (n, D).")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite.")
    return a


def _as_optional_features(X, n_expected: int, name: str = "X") -> np.ndarray | None:
    if X is None:
        return None
    a = np.asarray(X, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.shape[0] != n_expected:
        raise ValueError(
            f"{name} must be a 2-D array with {n_expected} rows; got shape {a.shape}."
        )
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite.")
    return a


def _cayley_orthogonal(skew_params: np.ndarray, dim: int) -> np.ndarray:
    """Map upper-triangular parameters to an orthogonal matrix Q in SO(dim)."""
    if dim <= 1 or skew_params.size == 0:
        return np.eye(dim, dtype=float)
    K = np.zeros((dim, dim), dtype=float)
    iu = np.triu_indices(dim, k=1)
    K[iu] = skew_params
    K = K - K.T
    I = np.eye(dim, dtype=float)
    return np.linalg.solve(I + K, I - K)


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    pos = x >= 0
    out = np.empty_like(x, dtype=float)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ez = np.exp(x[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _build_feature_basis(
    X: np.ndarray | None,
    *,
    mean: np.ndarray | None = None,
    scale: np.ndarray | None = None,
    include_squares: bool = True,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Standardize X and optionally append clipped quadratic terms for scale adaptation."""
    if X is None:
        return None, None, None
    if mean is None or scale is None:
        mean = np.mean(X, axis=0)
        scale = np.std(X, axis=0)
        scale = np.where(scale > 1e-8, scale, 1.0)
    Z = np.clip((X - mean[None, :]) / scale[None, :], -6.0, 6.0)
    if include_squares:
        phi = np.concatenate([Z, np.clip(Z * Z - 1.0, -6.0, 6.0)], axis=1)
    else:
        phi = Z
    return phi, mean, scale


def _piecewise_spline_eval(
    pos_val: np.ndarray,
    base_slope: np.ndarray,
    knots: np.ndarray | None,
    delta_slopes: np.ndarray | None,
) -> np.ndarray:
    """Evaluate convex increasing piecewise-linear spline on pos_val >= 0.

    Shapes:
        pos_val: (n, D)
        base_slope: (n, D) or (1, D), strictly positive
        knots: (D, K-1) or None, strictly increasing positive knots
        delta_slopes: (D, K-1) or None, non-negative slope increments
    """
    out = base_slope * pos_val
    if knots is not None and delta_slopes is not None and knots.shape[1] > 0:
        for k in range(knots.shape[1]):
            out = out + delta_slopes[None, :, k] * np.maximum(pos_val - knots[None, :, k], 0.0)
    return out


def _piecewise_spline_inv(
    tau: float,
    base_slope: np.ndarray,
    knots: np.ndarray | None,
    delta_slopes: np.ndarray | None,
) -> np.ndarray:
    """Exact inverse r >= 0 solving g(r) = tau for convex increasing PL spline.

    Shapes:
        base_slope: (n, D), strictly positive
        knots: (D, K-1) or None
        delta_slopes: (D, K-1) or None
    Returns:
        r: (n, D)
    """
    n, D = base_slope.shape
    if not math.isfinite(tau):
        return np.full((n, D), math.inf, dtype=float)
    if tau <= 0.0:
        return np.zeros((n, D), dtype=float)
    if knots is None or delta_slopes is None or knots.shape[1] == 0:
        return tau / base_slope

    K_minus_1 = knots.shape[1]
    # Segment breakpoints t_0 = 0 < t_1 < ... < t_{K-1} < inf
    # On segment m (from t_m to t_{m+1}), slope is cum_slope_m = base_slope + sum_{k<m} delta_k
    r = np.empty((n, D), dtype=float)
    cum_slope = base_slope.copy()
    prev_t = np.zeros((1, D), dtype=float)
    prev_val = np.zeros((n, D), dtype=float)
    resolved = np.zeros((n, D), dtype=bool)

    for k in range(K_minus_1):
        t_k = knots[None, :, k]
        val_k = prev_val + cum_slope * (t_k - prev_t)
        in_seg = (~resolved) & (tau <= val_k)
        if np.any(in_seg):
            r[in_seg] = (prev_t + (tau - prev_val) / cum_slope)[in_seg]
            resolved |= in_seg
        prev_val = val_k
        prev_t = t_k
        cum_slope = cum_slope + delta_slopes[None, :, k]

    rem = ~resolved
    if np.any(rem):
        r[rem] = (prev_t + (tau - prev_val) / cum_slope)[rem]
    return r


class CoCoNetSpline(_Conformal):
    """Volume-minimizing convex spline conformal regressor (CoCoNet-Spline).

    Learns an orthogonal rotation ``Q``, rotated center offset ``c``,
    input-adaptive asymmetric positive/negative slopes ``a_{j,+}(x), a_{j,-}(x)``,
    and optional piecewise-linear convex spline knots strictly on a disjoint
    score-training split by minimizing the empirical ``(1/D)``-root volume of
    the convex prediction set, then calibrates an exact finite-sample threshold
    ``q_hat`` on the untouched calibration split via :func:`conformal_quantile`.

    Supported norms:
    - ``norm="linf"``: rotated asymmetric hyper-rectangle with closed-form
      volume ``prod_j (r_{j,+}(x) + r_{j,-}(x))`` and exact linear constraints
      ``A(x) y <= b(x)`` via :meth:`linear_constraints`.
    - ``norm="l1"``: rotated asymmetric convex cross-polytope (when
      ``n_knots=1``) with exact closed-form volume
      ``(1 / D!) * prod_j (r_{j,+}(x) + r_{j,-}(x))`` and compact LP epigraph
      constraints via :meth:`epigraph_constraints`.

    Parameters
    ----------
    estimator : object or None, default=None
        Optional multi-output regressor returning shape ``(n, D)``.
    alpha : float, default=0.1
        Default joint miscoverage level.
    norm : {"linf", "l1"}, default="linf"
        Convex norm aggregating coordinate spline responses.
    n_knots : int, default=1
        Number of linear segments per side (``n_knots=1`` gives exact
        asymmetric linear half-axes; ``n_knots >= 2`` adds convex spline bends
        for ``norm="linf"``).
    adaptive : bool, default=True
        When ``X`` is passed to ``calibrate()`` and ``predict`` methods,
        adapt positive and negative coordinate scales to ``X``.
    optimize_rotation : bool, default=True
        Initialize ``Q`` via residual SVD and refine via Cayley optimization
        when ``D <= max_rotation_dim``.
    max_rotation_dim : int, default=10
        Maximum target dimension ``D`` for full Cayley rotation optimization
        (higher dimensions keep the fast SVD principal-axes rotation).
    fit_center : bool, default=True
        Learn a rotated center shift ``c`` to handle skewed residuals.
    reg_lambda : float, default=1e-2
        L2 regularization on input-adaptation weights ``w_{j,+-}``.
    frac_score : float, default=0.5
        Fraction of calibration data reserved to learn score parameters when
        explicit ``y_score`` is not provided.
    max_iter : int, default=120
        Maximum L-BFGS-B iterations for score-function volume optimization.
    random_state : int, np.random.Generator or None, default=None
        Seed for the disjoint score-fit / calibration split.

    References
    ----------
    Moradi, Bruys, Van Hentenryck, and Zandehshahvar (2026). CoCoNet:
    Convex Conformal Prediction Sets for Downstream Optimization.
    arXiv:2610.24246.
    """

    _calibration_attrs = (
        "calibration_scores_",
        "rotation_",
        "center_",
        "bias_pos_",
        "bias_neg_",
        "weights_pos_",
        "weights_neg_",
        "knots_pos_",
        "knots_neg_",
        "delta_pos_",
        "delta_neg_",
        "threshold_",
        "_n_targets",
        "_x_mean",
        "_x_scale",
        "_n_phi",
    )

    def __init__(
        self,
        estimator=None,
        alpha: float = 0.1,
        *,
        norm: Literal["linf", "l1"] = "linf",
        n_knots: int = 1,
        adaptive: bool = True,
        optimize_rotation: bool = True,
        max_rotation_dim: int = 10,
        fit_center: bool = True,
        reg_lambda: float = 1e-2,
        frac_score: float = 0.5,
        max_iter: int = 120,
        random_state=None,
    ):
        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        if norm not in ("linf", "l1"):
            raise ValueError("norm must be 'linf' or 'l1'.")
        self.norm = norm
        nk = int(n_knots)
        if nk < 1:
            raise ValueError("n_knots must be >= 1.")
        if norm == "l1" and nk > 1:
            raise ValueError("norm='l1' requires n_knots=1 for exact closed-form volume and LP epigraph.")
        self.n_knots = nk
        self.adaptive = bool(adaptive)
        self.optimize_rotation = bool(optimize_rotation)
        self.max_rotation_dim = int(max_rotation_dim)
        self.fit_center = bool(fit_center)
        rl = float(reg_lambda)
        if rl < 0.0 or not math.isfinite(rl):
            raise ValueError("reg_lambda must be finite and >= 0.")
        self.reg_lambda = rl
        fs = float(frac_score)
        if not (0.0 < fs < 1.0):
            raise ValueError("frac_score must lie strictly between 0 and 1.")
        self.frac_score = fs
        self.max_iter = int(max_iter)
        self.random_state = random_state

        self.calibration_scores_ = None
        self.rotation_ = None
        self.center_ = None
        self.bias_pos_ = None
        self.bias_neg_ = None
        self.weights_pos_ = None
        self.weights_neg_ = None
        self.knots_pos_ = None
        self.knots_neg_ = None
        self.delta_pos_ = None
        self.delta_neg_ = None
        self.threshold_ = None
        self._n_targets = None
        self._x_mean = None
        self._x_scale = None
        self._n_phi = 0
        self._cache: dict = {}

    def _resolve_pred(self, X, y_pred):
        if y_pred is not None:
            return y_pred
        return self._output(X, None)

    def _compute_slopes(
        self,
        phi: np.ndarray | None,
        bias_pos: np.ndarray,
        bias_neg: np.ndarray,
        w_pos: np.ndarray | None,
        w_neg: np.ndarray | None,
        n_rows: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        if phi is not None and w_pos is not None and w_neg is not None:
            lp = np.clip(phi @ w_pos + bias_pos[None, :], -8.0, 8.0)
            ln = np.clip(phi @ w_neg + bias_neg[None, :], -8.0, 8.0)
        else:
            lp = np.broadcast_to(np.clip(bias_pos, -8.0, 8.0)[None, :], (n_rows, bias_pos.size))
            ln = np.broadcast_to(np.clip(bias_neg, -8.0, 8.0)[None, :], (n_rows, bias_neg.size))
        return np.exp(lp), np.exp(ln)

    def _eval_scores_raw(
        self,
        residuals: np.ndarray,
        phi: np.ndarray | None,
        Q: np.ndarray,
        center: np.ndarray,
        bias_pos: np.ndarray,
        bias_neg: np.ndarray,
        w_pos: np.ndarray | None,
        w_neg: np.ndarray | None,
        knots_pos: np.ndarray | None,
        knots_neg: np.ndarray | None,
        delta_pos: np.ndarray | None,
        delta_neg: np.ndarray | None,
    ) -> np.ndarray:
        U = residuals @ Q - center[None, :]
        a_pos, a_neg = self._compute_slopes(phi, bias_pos, bias_neg, w_pos, w_neg, U.shape[0])
        u_pos = np.maximum(U, 0.0)
        u_neg = np.maximum(-U, 0.0)
        g_pos = _piecewise_spline_eval(u_pos, a_pos, knots_pos, delta_pos)
        g_neg = _piecewise_spline_eval(u_neg, a_neg, knots_neg, delta_neg)
        g = g_pos + g_neg
        if self.norm == "linf":
            return np.max(g, axis=1)
        return np.sum(g, axis=1)

    def _volume_from_slopes(
        self,
        tau: float,
        a_pos: np.ndarray,
        a_neg: np.ndarray,
        knots_pos: np.ndarray | None,
        knots_neg: np.ndarray | None,
        delta_pos: np.ndarray | None,
        delta_neg: np.ndarray | None,
    ) -> np.ndarray:
        D = a_pos.shape[1]
        if not math.isfinite(tau):
            return np.full(a_pos.shape[0], math.inf, dtype=float)
        r_pos = _piecewise_spline_inv(tau, a_pos, knots_pos, delta_pos)
        r_neg = _piecewise_spline_inv(tau, a_neg, knots_neg, delta_neg)
        widths = np.maximum(r_pos + r_neg, 1e-300)
        log_vol = np.sum(np.log(widths), axis=1)
        if self.norm == "l1":
            log_vol = log_vol - math.lgamma(D + 1.0)
        return np.where(log_vol < 709.0, np.exp(np.minimum(log_vol, 709.0)), math.inf)

    def _fit_score_params(
        self,
        res_fit: np.ndarray,
        X_fit: np.ndarray | None,
    ):
        n_fit, D = res_fit.shape

        # 1. Principal-axes orthogonal rotation Q0 via SVD of centered residuals
        res_mean = np.mean(res_fit, axis=0)
        res_centered = res_fit - res_mean[None, :]
        if n_fit >= 2 and D >= 2 and float(np.sum(res_centered * res_centered)) > 1e-18:
            _, _, Vt = np.linalg.svd(res_centered, full_matrices=True)
            Q0 = Vt.T.copy()
            if np.linalg.det(Q0) < 0:
                Q0[:, -1] *= -1.0
        else:
            Q0 = np.eye(D, dtype=float)

        # Initial rotated residuals & robust quantile-based asymmetric scales
        U0 = res_fit @ Q0
        if self.fit_center and n_fit >= 3:
            c0 = np.median(U0, axis=0)
        else:
            c0 = np.zeros(D, dtype=float)

        Uc0 = U0 - c0[None, :]
        q_level = max(0.5, 1.0 - self.alpha / max(D, 1))
        pos_q = np.quantile(np.maximum(Uc0, 0.0), q_level, axis=0)
        neg_q = np.quantile(np.maximum(-Uc0, 0.0), q_level, axis=0)
        global_scale = max(float(np.median(np.abs(Uc0))), float(np.std(Uc0)), 1e-6)
        s_pos0 = np.maximum(pos_q, 0.05 * global_scale)
        s_neg0 = np.maximum(neg_q, 0.05 * global_scale)

        # Log slopes (inverse scale), centered to remove scale gauge freedom
        raw_bp = -np.log(s_pos0)
        raw_bn = -np.log(s_neg0)
        shift = 0.5 * (float(np.mean(raw_bp)) + float(np.mean(raw_bn)))
        bp0 = np.clip(raw_bp - shift, -6.0, 6.0)
        bn0 = np.clip(raw_bn - shift, -6.0, 6.0)

        # Feature basis for input-adaptive scales
        use_adaptive = self.adaptive and X_fit is not None and n_fit >= 8
        if use_adaptive:
            phi_fit, x_mean, x_scale = _build_feature_basis(X_fit, include_squares=True)
            n_phi = phi_fit.shape[1]
            if n_phi > max(1, n_fit // 4):
                phi_fit, x_mean, x_scale = _build_feature_basis(X_fit, include_squares=False)
                n_phi = phi_fit.shape[1]
            if n_phi > max(1, n_fit // 3):
                use_adaptive = False
                phi_fit, x_mean, x_scale, n_phi = None, None, None, 0
        else:
            phi_fit, x_mean, x_scale, n_phi = None, None, None, 0

        # Spline knots (fixed at empirical rotated positive/negative quantiles)
        K_extra = self.n_knots - 1
        if K_extra > 0:
            probs = np.linspace(0.5, 0.9, K_extra + 2)[1:-1]
            knots_pos = np.empty((D, K_extra), dtype=float)
            knots_neg = np.empty((D, K_extra), dtype=float)
            for j in range(D):
                pvals = Uc0[:, j][Uc0[:, j] > 0.0]
                nvals = (-Uc0[:, j])[Uc0[:, j] < 0.0]
                p_ref = pvals if pvals.size >= 2 else np.array([0.5 * s_pos0[j], s_pos0[j]])
                n_ref = nvals if nvals.size >= 2 else np.array([0.5 * s_neg0[j], s_neg0[j]])
                kp = np.quantile(p_ref, probs)
                kn = np.quantile(n_ref, probs)
                knots_pos[j] = np.maximum.accumulate(np.maximum(kp, 1e-4 * global_scale))
                knots_neg[j] = np.maximum.accumulate(np.maximum(kn, 1e-4 * global_scale))
            delta_pos0 = np.full((D, K_extra), 0.05, dtype=float)
            delta_neg0 = np.full((D, K_extra), 0.05, dtype=float)
        else:
            knots_pos = None
            knots_neg = None
            delta_pos0 = None
            delta_neg0 = None

        # Fast-path for degenerate / tiny score-fit splits
        if n_fit < max(6, D + 2) or float(np.sum(res_centered * res_centered)) <= 1e-18:
            w_pos = np.zeros((n_phi, D), dtype=float) if use_adaptive else None
            w_neg = np.zeros((n_phi, D), dtype=float) if use_adaptive else None
            return (
                Q0, c0, bp0, bn0, w_pos, w_neg,
                knots_pos, knots_neg, delta_pos0, delta_neg0,
                x_mean, x_scale, n_phi,
            )

        q_target = min(max(1.0 - self.alpha, 0.5), 1.0 - 1.0 / (n_fit + 1.0))
        norm_const = math.exp(-math.lgamma(D + 1.0) / D) if self.norm == "l1" else 1.0

        # Initialize adaptive weights via fast ridge regression on log(|u|)
        if use_adaptive:
            y_log_p = np.log(np.maximum(Uc0, 0.05 * global_scale))
            y_log_n = np.log(np.maximum(-Uc0, 0.05 * global_scale))
            # Also fit shared isotropic log-scale predictor for clean heteroscedasticity capture
            y_log_iso = np.log(np.maximum(np.linalg.norm(Uc0, axis=1, keepdims=True) / math.sqrt(D), 0.05 * global_scale))
            ridge_A = phi_fit.T @ phi_fit + max(self.reg_lambda, 1e-1) * n_fit * np.eye(n_phi)
            w_iso = -np.linalg.solve(ridge_A, phi_fit.T @ (y_log_iso - np.mean(y_log_iso)))
            wp0 = np.clip(np.repeat(w_iso, D, axis=1), -1.5, 1.5)
            wn0 = wp0.copy()
        else:
            wp0 = None
            wn0 = None

        # Exact volume evaluator for comparing candidates
        def eval_exact_root_vol(Q, c, bp, bn, wp, wn, dp, dn) -> float:
            scores = self._eval_scores_raw(
                res_fit, phi_fit, Q, c, bp, bn, wp, wn, knots_pos, knots_neg, dp, dn
            )
            tau = float(np.quantile(scores, q_target))
            if not math.isfinite(tau) or tau <= 0.0:
                return 1e12
            a_pos, a_neg = self._compute_slopes(phi_fit, bp, bn, wp, wn, n_fit)
            r_pos = _piecewise_spline_inv(tau, a_pos, knots_pos, dp)
            r_neg = _piecewise_spline_inv(tau, a_neg, knots_neg, dn)
            widths = np.maximum(r_pos + r_neg, 1e-12)
            log_vols = np.sum(np.log(widths), axis=1)
            if self.norm == "l1":
                log_vols = log_vols - math.lgamma(D + 1.0)
            m_log = float(np.max(log_vols))
            mean_log_vol = m_log + math.log(float(np.mean(np.exp(log_vols - m_log))))
            return math.exp(mean_log_vol / D)

        # Stage A: Fast analytical-gradient L-BFGS-B for (c, bp, bn, wp, wn) at Q = Q0
        # For n_knots == 1:
        #   log(V_i) = D*log(tau) + sum_j log(exp(-lp_{i,j}) + exp(-ln_{i,j})) - 1_{l1}*log(D!)
        #   root_vol = tau * ((1/n) sum_i prod_j (exp(-lp_{i,j}) + exp(-ln_{i,j})))^{1/D} * norm_const
        # Analytical subgradient using smooth softmax around empirical (1-alpha) quantile!
        U_base = res_fit @ Q0
        n_ctr = D if self.fit_center else 0
        n_b = 2 * D
        n_w = 2 * n_phi * D if use_adaptive else 0

        def unpack_fast(theta: np.ndarray):
            idx = 0
            if self.fit_center:
                c = theta[idx : idx + n_ctr]
                idx += n_ctr
            else:
                c = c0
            b_all = theta[idx : idx + n_b]
            idx += n_b
            b_all = b_all - np.mean(b_all)
            bp = np.clip(b_all[:D], -6.0, 6.0)
            bn = np.clip(b_all[D:], -6.0, 6.0)
            if use_adaptive:
                wp = theta[idx : idx + n_phi * D].reshape(n_phi, D)
                idx += n_phi * D
                wn = theta[idx : idx + n_phi * D].reshape(n_phi, D)
            else:
                wp = None
                wn = None
            return c, bp, bn, wp, wn

        def fast_loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            c, bp, bn, wp, wn = unpack_fast(theta)
            U = U_base - c[None, :]
            if use_adaptive:
                lp = np.clip(phi_fit @ wp + bp[None, :], -6.0, 6.0)
                ln = np.clip(phi_fit @ wn + bn[None, :], -6.0, 6.0)
            else:
                lp = np.broadcast_to(bp[None, :], (n_fit, D))
                ln = np.broadcast_to(bn[None, :], (n_fit, D))
            ap = np.exp(lp)
            an = np.exp(ln)
            up = np.maximum(U, 0.0)
            un = np.maximum(-U, 0.0)
            G = ap * up + an * un  # (n_fit, D)

            if self.norm == "linf":
                # Smooth max via log-sum-exp for clean gradients (temp = 0.05 * scale)
                g_max = np.max(G, axis=1, keepdims=True)
                temp = max(0.05 * float(np.median(g_max)), 1e-4)
                ex = np.exp((G - g_max) / temp)
                ex_sum = np.sum(ex, axis=1, keepdims=True)
                scores = (g_max + temp * np.log(ex_sum))[:, 0]
                ds_dG = ex / ex_sum  # (n_fit, D)
            else:
                scores = np.sum(G, axis=1)
                ds_dG = np.ones_like(G)

            # Smooth quantile threshold around empirical q_target
            tau_emp = float(np.quantile(scores, q_target))
            spread = max(float(np.std(scores)), 1e-3)
            zq = -((scores - tau_emp) / (0.20 * spread)) ** 2
            zq -= np.max(zq)
            w_tau = np.exp(zq)
            w_tau /= np.sum(w_tau)
            tau = max(float(np.sum(w_tau * scores)), 1e-8)

            # Volume factor: V_scale_i = prod_j (exp(-lp_{i,j}) + exp(-ln_{i,j}))
            inv_ap = np.exp(-lp)
            inv_an = np.exp(-ln)
            width_sum = inv_ap + inv_an  # (n_fit, D)
            log_V = np.sum(np.log(width_sum), axis=1)
            m_log = float(np.max(log_V))
            w_vol = np.exp(log_V - m_log)
            mean_exp = float(np.mean(w_vol))
            w_vol_norm = w_vol / (n_fit * mean_exp)  # softmax weights summing to 1
            mean_log_V = m_log + math.log(mean_exp)
            V_root = math.exp(mean_log_V / D) * norm_const

            # Objective: log(tau * V_root) = log(tau) + mean_log_V / D + const (scale-invariant & convex-friendly!)
            reg = 0.0
            if use_adaptive and self.reg_lambda > 0.0:
                reg += self.reg_lambda * (float(np.mean(wp * wp)) + float(np.mean(wn * wn)))
            if self.fit_center:
                reg += 1e-4 * float(np.mean(((c - c0) / (global_scale + 1e-8)) ** 2))
            loss = math.log(tau) + mean_log_V / D + reg

            # Analytical gradient of loss = log(tau) + mean_log_V / D + reg
            dL_ds = w_tau / tau  # (n_fit,)
            dL_dG = dL_ds[:, None] * ds_dG  # (n_fit, D)
            # dG/dlp = ap * up, dG/dln = an * un
            # d(mean_log_V / D)/dlp_{i,j} = (w_vol_norm[i] / D) * (-inv_ap / width_sum)
            dL_dlp = dL_dG * (ap * up) - (w_vol_norm[:, None] / D) * (inv_ap / width_sum)
            dL_dln = dL_dG * (an * un) - (w_vol_norm[:, None] / D) * (inv_an / width_sum)

            g_parts = []
            if self.fit_center:
                # dG/dU = ap * (U > 0) - an * (U < 0), dU/dc = -1
                dG_dc = -ap * (U > 0.0) + an * (U < 0.0)
                g_c = np.sum(dL_dG * dG_dc, axis=0) + (2e-4 / (D * (global_scale + 1e-8) ** 2)) * (c - c0)
                g_parts.append(g_c)
            g_bp = np.sum(dL_dlp, axis=0)
            g_bn = np.sum(dL_dln, axis=0)
            g_b = np.concatenate([g_bp, g_bn])
            g_b -= np.mean(g_b)
            g_parts.append(g_b)
            if use_adaptive:
                g_wp = phi_fit.T @ dL_dlp + (2.0 * self.reg_lambda / wp.size) * wp
                g_wn = phi_fit.T @ dL_dln + (2.0 * self.reg_lambda / wn.size) * wn
                g_parts.append(g_wp.ravel())
                g_parts.append(g_wn.ravel())
            return loss, np.concatenate(g_parts)

        parts0 = []
        if self.fit_center:
            parts0.append(c0.copy())
        parts0.append(np.concatenate([bp0, bn0]))
        if use_adaptive:
            parts0.append(wp0.ravel())
            parts0.append(wn0.ravel())
        theta0 = np.concatenate(parts0)

        res_fast = minimize(
            fast_loss_and_grad,
            theta0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": self.max_iter, "ftol": 1e-6},
        )
        c_best, bp_best, bn_best, wp_best, wn_best = unpack_fast(
            res_fast.x if np.all(np.isfinite(res_fast.x)) else theta0
        )
        Q_best = Q0
        dp_best, dn_best = delta_pos0, delta_neg0
        best_vol = eval_exact_root_vol(Q_best, c_best, bp_best, bn_best, wp_best, wn_best, dp_best, dn_best)

        # Safeguard: check initial and non-adaptive baselines so optimization never degrades exact volume
        for cand in (
            (Q0, c0, bp0, bn0, wp0, wn0),
            (Q0, c0, bp0, bn0, np.zeros_like(wp0) if use_adaptive else None, np.zeros_like(wn0) if use_adaptive else None),
        ):
            v_c = eval_exact_root_vol(*cand, dp_best, dn_best)
            if v_c < best_vol:
                best_vol = v_c
                Q_best, c_best, bp_best, bn_best, wp_best, wn_best = cand

        # Stage B (optional): Fast low-D Cayley rotation refinement (only n_rot params!)
        opt_rot = self.optimize_rotation and 2 <= D <= min(self.max_rotation_dim, 6) and n_fit >= 3 * D
        if opt_rot:
            n_rot = (D * (D - 1)) // 2

            def rot_obj(skew: np.ndarray) -> float:
                Q_try = Q0 @ _cayley_orthogonal(np.clip(skew, -2.5, 2.5), D)
                return eval_exact_root_vol(Q_try, c_best, bp_best, bn_best, wp_best, wn_best, dp_best, dn_best)

            res_rot = minimize(
                rot_obj,
                np.zeros(n_rot, dtype=float),
                method="Nelder-Mead",
                options={"maxiter": 40, "xatol": 1e-2, "fatol": 1e-4},
            )
            if math.isfinite(res_rot.fun) and res_rot.fun < best_vol - 1e-5:
                best_vol = float(res_rot.fun)
                Q_best = Q0 @ _cayley_orthogonal(np.clip(res_rot.x, -2.5, 2.5), D)

        # Stage C (optional): Fast multi-knot delta slope refinement if n_knots > 1
        if K_extra > 0:
            def knot_obj(log_d: np.ndarray) -> float:
                half = D * K_extra
                dp_t = np.exp(np.clip(log_d[:half], -8.0, 3.0)).reshape(D, K_extra)
                dn_t = np.exp(np.clip(log_d[half:], -8.0, 3.0)).reshape(D, K_extra)
                return eval_exact_root_vol(Q_best, c_best, bp_best, bn_best, wp_best, wn_best, dp_t, dn_t)

            res_k = minimize(
                knot_obj,
                np.full(2 * D * K_extra, math.log(0.05), dtype=float),
                method="Nelder-Mead",
                options={"maxiter": 40, "fatol": 1e-4},
            )
            if math.isfinite(res_k.fun) and res_k.fun < best_vol - 1e-5:
                half = D * K_extra
                dp_best = np.exp(np.clip(res_k.x[:half], -8.0, 3.0)).reshape(D, K_extra)
                dn_best = np.exp(np.clip(res_k.x[half:], -8.0, 3.0)).reshape(D, K_extra)

        return (
            Q_best, c_best, bp_best, bn_best, wp_best, wn_best,
            knots_pos, knots_neg, dp_best, dn_best,
            x_mean, x_scale, n_phi,
        )

    def calibrate(
        self,
        X=None,
        y=None,
        *,
        y_pred=None,
        X_score=None,
        y_score=None,
        y_pred_score=None,
    ):
        """Fit convex score geometry on a disjoint split and calibrate exact threshold."""
        if y is None:
            raise TypeError("calibrate() needs true target matrix y of shape (n, D).")
        Y = _as_2d_targets(y, "y")
        P = _as_2d_targets(self._resolve_pred(X, y_pred), "y_pred")
        if Y.shape != P.shape:
            raise ValueError(f"y_pred shape {P.shape} does not match y shape {Y.shape}.")
        n, D = Y.shape
        X_arr = _as_optional_features(X, n, "X")

        if y_score is not None:
            Y_sc = _as_2d_targets(y_score, "y_score")
            P_sc = _as_2d_targets(self._resolve_pred(X_score, y_pred_score), "y_pred_score")
            if Y_sc.shape != P_sc.shape or Y_sc.shape[1] != D:
                raise ValueError("y_score and y_pred_score must match target dimension D.")
            X_sc = _as_optional_features(X_score, Y_sc.shape[0], "X_score")
            res_fit = Y_sc - P_sc
            res_cal = Y - P
            X_cal = X_arr
        else:
            if n < 2:
                raise ValueError("Need at least 2 calibration rows when y_score is not supplied.")
            rng = (
                self.random_state
                if isinstance(self.random_state, np.random.Generator)
                else np.random.default_rng(self.random_state)
            )
            perm = rng.permutation(n)
            n_fit = max(1, min(n - 1, int(round(n * self.frac_score))))
            idx_fit = perm[:n_fit]
            idx_cal = perm[n_fit:]
            res_fit = (Y - P)[idx_fit]
            res_cal = (Y - P)[idx_cal]
            X_sc = X_arr[idx_fit] if X_arr is not None else None
            X_cal = X_arr[idx_cal] if X_arr is not None else None

        # Fit strictly on res_fit / X_sc (atomic: only assign state after full success)
        (
            Q, c, bp, bn, wp, wn,
            kp, kn, dp, dn,
            x_mean, x_scale, n_phi,
        ) = self._fit_score_params(res_fit, X_sc)

        phi_cal = None
        if n_phi > 0 and X_cal is not None:
            include_sq = n_phi == 2 * x_mean.size
            phi_cal, _, _ = _build_feature_basis(
                X_cal, mean=x_mean, scale=x_scale, include_squares=include_sq
            )

        cal_scores = self._eval_scores_raw(
            res_cal, phi_cal, Q, c, bp, bn, wp, wn, kp, kn, dp, dn
        )
        thr = conformal_quantile(cal_scores, self.alpha)

        self._n_targets = D
        self.rotation_ = Q
        self.center_ = c
        self.bias_pos_ = bp
        self.bias_neg_ = bn
        self.weights_pos_ = wp
        self.weights_neg_ = wn
        self.knots_pos_ = kp
        self.knots_neg_ = kn
        self.delta_pos_ = dp
        self.delta_neg_ = dn
        self._x_mean = x_mean
        self._x_scale = x_scale
        self._n_phi = n_phi
        self.calibration_scores_ = cal_scores
        self._cache = {self.alpha: thr}
        self.threshold_ = thr
        return self

    def _phi_for(self, X, n_rows: int) -> np.ndarray | None:
        if self._n_phi <= 0:
            return None
        if X is None:
            return np.zeros((n_rows, self._n_phi), dtype=float)
        X_arr = _as_optional_features(X, n_rows, "X")
        if X_arr.shape[1] != self._x_mean.size:
            raise ValueError(
                f"Expected X with {self._x_mean.size} features; got {X_arr.shape[1]}."
            )
        include_sq = self._n_phi == 2 * self._x_mean.size
        phi, _, _ = _build_feature_basis(
            X_arr, mean=self._x_mean, scale=self._x_scale, include_squares=include_sq
        )
        return phi

    def threshold(self, alpha: float | None = None) -> float:
        """Exact conformal score threshold for miscoverage ``alpha``."""
        if self.calibration_scores_ is None:
            raise RuntimeError("Call calibrate() before threshold().")
        a = self.alpha if alpha is None else _check_alpha(alpha)
        t = self._cache.get(a)
        if t is None:
            t = conformal_quantile(self.calibration_scores_, a)
            self._cache[a] = t
        return t

    def score(self, X=None, y=None, *, y_pred=None) -> np.ndarray:
        """Evaluate convex nonconformity score ``s(x_i, y_i)`` of shape ``(n,)``."""
        if self.rotation_ is None:
            raise RuntimeError("Call calibrate() before score().")
        if y is None:
            raise TypeError("score() needs target matrix y of shape (n, D).")
        Y = _as_2d_targets(y, "y")
        P = _as_2d_targets(self._resolve_pred(X, y_pred), "y_pred")
        if Y.shape != P.shape or Y.shape[1] != self._n_targets:
            raise ValueError("y and y_pred must match calibrated target dimension.")
        phi = self._phi_for(X, Y.shape[0])
        return self._eval_scores_raw(
            Y - P,
            phi,
            self.rotation_,
            self.center_,
            self.bias_pos_,
            self.bias_neg_,
            self.weights_pos_,
            self.weights_neg_,
            self.knots_pos_,
            self.knots_neg_,
            self.delta_pos_,
            self.delta_neg_,
        )

    def contains(self, X=None, y=None, *, y_pred=None, alpha=None) -> np.ndarray:
        """Boolean array of shape ``(n,)`` indicating membership in ``C(x_i)``."""
        t = self.threshold(alpha)
        scores = self.score(X=X, y=y, y_pred=y_pred)
        if not math.isfinite(t):
            return np.ones(scores.shape[0], dtype=bool)
        return scores <= t + 1e-12

    def _radii_for_inputs(self, X, n_rows: int, alpha: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        t = self.threshold(alpha)
        phi = self._phi_for(X, n_rows)
        a_pos, a_neg = self._compute_slopes(
            phi, self.bias_pos_, self.bias_neg_, self.weights_pos_, self.weights_neg_, n_rows
        )
        r_pos = _piecewise_spline_inv(t, a_pos, self.knots_pos_, self.delta_pos_)
        r_neg = _piecewise_spline_inv(t, a_neg, self.knots_neg_, self.delta_neg_)
        return r_pos, r_neg

    def volume(self, X=None, *, y_pred=None, alpha=None) -> np.ndarray:
        """Exact closed-form Lebesgue volume of ``C(x_i)``, shape ``(n,)``."""
        if self.rotation_ is None:
            raise RuntimeError("Call calibrate() before volume().")
        if y_pred is not None or self.estimator is not None:
            P = _as_2d_targets(self._resolve_pred(X, y_pred), "y_pred")
            n_rows = P.shape[0]
        elif X is not None:
            n_rows = np.asarray(X).shape[0]
        else:
            n_rows = 1
        t = self.threshold(alpha)
        phi = self._phi_for(X, n_rows)
        a_pos, a_neg = self._compute_slopes(
            phi, self.bias_pos_, self.bias_neg_, self.weights_pos_, self.weights_neg_, n_rows
        )
        return self._volume_from_slopes(
            t, a_pos, a_neg, self.knots_pos_, self.knots_neg_, self.delta_pos_, self.delta_neg_
        )

    def linear_constraints(
        self,
        X=None,
        *,
        y_pred=None,
        alpha=None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return exact linear inequalities ``(A, b)`` describing ``C(x_i) = {y : A @ y <= b[i]}``.

        For ``norm="linf"``:
            ``A`` has shape ``(2 * D, D)`` and ``b`` has shape ``(n, 2 * D)``.
            Exact equivalence: ``all(A @ y <= b[i])`` iff ``s(x_i, y) <= q_hat``.

        For ``norm="l1"`` (exact half-space representation when ``D <= 10``):
            ``A`` has shape ``(2**D, D)`` and ``b`` has shape ``(n, 2**D)``.
            For larger ``D``, use :meth:`epigraph_constraints` for a compact
            ``O(D)``-size LP formulation.
        """
        if self.rotation_ is None:
            raise RuntimeError("Call calibrate() before linear_constraints().")
        P = _as_2d_targets(self._resolve_pred(X, y_pred), "y_pred")
        if P.shape[1] != self._n_targets:
            raise ValueError(f"Expected {self._n_targets} target columns; got {P.shape[1]}.")
        n_rows, D = P.shape
        t = self.threshold(alpha)

        if self.norm == "linf":
            r_pos, r_neg = self._radii_for_inputs(X, n_rows, alpha)
            A = np.vstack([self.rotation_.T, -self.rotation_.T])
            Pc = P @ self.rotation_ + self.center_[None, :]
            b = np.hstack([Pc + r_pos, -Pc + r_neg])
            return A, b

        # norm == "l1": enumerate all 2^D orthant sign patterns when D <= 10
        if D > 10:
            raise ValueError(
                "Explicit half-space linear_constraints() for norm='l1' is limited to D <= 10 "
                "(2^D facets). Use epigraph_constraints() for compact O(D) LP constraints."
            )
        phi = self._phi_for(X, n_rows)
        a_pos, a_neg = self._compute_slopes(
            phi, self.bias_pos_, self.bias_neg_, self.weights_pos_, self.weights_neg_, n_rows
        )
        # Sign matrix S of shape (2^D, D) in {-1, +1}
        grid = np.indices((2,) * D).reshape(D, -1).T
        signs = np.where(grid == 1, 1.0, -1.0)
        # For each sample i and sign row s:
        # sum_j (a_{j,+} if s_j>0 else a_{j,-}) * s_j * u_j <= t
        # Note: if slopes vary with X, A varies by sample -> return (n, 2^D, D), (n, 2^D)
        # When slopes are constant (no X adaptation), return (2^D, D), (n, 2^D)
        Pc = P @ self.rotation_ + self.center_[None, :]
        if self._n_phi == 0:
            w = np.where(signs > 0, a_pos[0:1, :], -a_neg[0:1, :])  # (2^D, D)
            A = w @ self.rotation_.T  # (2^D, D)
            b = Pc @ w.T + t  # (n, 2^D)
            return A, b
        w = np.where(signs[None, :, :] > 0, a_pos[:, None, :], -a_neg[:, None, :])  # (n, 2^D, D)
        A = np.einsum("nid,kd->nik", w, self.rotation_)
        b = np.einsum("nid,nd->ni", w, Pc) + t
        return A, b

    def epigraph_constraints(
        self,
        X=None,
        *,
        y_pred=None,
        alpha=None,
    ) -> dict[str, np.ndarray]:
        """Compact ``O(D)`` LP epigraph representation for ``norm='l1'`` (and ``'linf'``).

        Returns a dictionary defining the exact convex set in auxiliary
        non-negative variables ``(t_pos, t_neg) >= 0`` of length ``D`` each:
        - ``Q_T``: ``(D, D)`` matrix ``Q.T``
        - ``shift``: ``(n, D)`` vector ``Q.T @ y_pred + center`` so ``Q_T @ y - shift = t_pos - t_neg``
        - ``a_pos``, ``a_neg``: ``(n, D)`` strictly positive slopes
        - ``threshold``: scalar ``q_hat`` such that
          ``sum_j (a_pos[i,j] * t_pos[j] + a_neg[i,j] * t_neg[j]) <= threshold`` (for ``l1``)
          or ``a_pos[i,j] * t_pos[j] <= threshold`` and ``a_neg[i,j] * t_neg[j] <= threshold`` (for ``linf`` with ``n_knots=1``).
        """
        if self.rotation_ is None:
            raise RuntimeError("Call calibrate() before epigraph_constraints().")
        if self.n_knots > 1:
            raise ValueError("epigraph_constraints() applies to n_knots=1; use linear_constraints() for norm='linf' splines.")
        P = _as_2d_targets(self._resolve_pred(X, y_pred), "y_pred")
        n_rows = P.shape[0]
        t = self.threshold(alpha)
        phi = self._phi_for(X, n_rows)
        a_pos, a_neg = self._compute_slopes(
            phi, self.bias_pos_, self.bias_neg_, self.weights_pos_, self.weights_neg_, n_rows
        )
        return {
            "norm": self.norm,
            "Q_T": self.rotation_.T.copy(),
            "shift": P @ self.rotation_ + self.center_[None, :],
            "a_pos": a_pos,
            "a_neg": a_neg,
            "threshold": np.float64(t),
        }

    def predict_bounds(self, X=None, *, y_pred=None, alpha=None) -> np.ndarray:
        """Exact tight axis-aligned bounding box of ``C(x_i)``, shape ``(n, D, 2)``."""
        if self.rotation_ is None:
            raise RuntimeError("Call calibrate() before predict_bounds().")
        P = _as_2d_targets(self._resolve_pred(X, y_pred), "y_pred")
        n_rows, D = P.shape
        r_pos, r_neg = self._radii_for_inputs(X, n_rows, alpha)
        # Support function of rotated box u in [-r_neg, r_pos] along +/- e_d:
        # y = y_pred + Q @ (c + u)
        Q = self.rotation_
        y_center = P + self.center_[None, :] @ Q.T
        if self.norm == "linf":
            Q_pos = np.maximum(Q, 0.0)
            Q_neg = np.maximum(-Q, 0.0)
            # max_u (Q[d,:] . u) = sum_j (Q_pos[d,j] * r_pos[i,j] + Q_neg[d,j] * r_neg[i,j])
            upper_off = r_pos @ Q_pos.T + r_neg @ Q_neg.T
            lower_off = r_neg @ Q_pos.T + r_pos @ Q_neg.T
        else:
            # For l1 polytope, vertices are +/- r_{j,+-} e_j in rotated coordinates
            # max over vertices along e_d = max_j max(Q[d,j]*r_pos[i,j], -Q[d,j]*r_neg[i,j])
            pos_contrib = r_pos[:, None, :] * Q[None, :, :]  # (n, D_out, D_rot)
            neg_contrib = -r_neg[:, None, :] * Q[None, :, :]
            upper_off = np.max(np.maximum(pos_contrib, neg_contrib), axis=2)
            lower_off = np.max(np.maximum(-pos_contrib, -neg_contrib), axis=2)
        return np.stack([y_center - lower_off, y_center + upper_off], axis=-1)

    def evaluate(self, X=None, y=None, *, y_pred=None, alpha=None) -> dict[str, float]:
        """Return empirical joint coverage and exact volume diagnostics."""
        covered = self.contains(X=X, y=y, y_pred=y_pred, alpha=alpha)
        vols = self.volume(X=X, y_pred=y_pred, alpha=alpha)
        finite_vols = vols[np.isfinite(vols)]
        D = self._n_targets
        return {
            "coverage": float(np.mean(covered)),
            "mean_volume": float(np.mean(vols)) if finite_vols.size == vols.size else math.inf,
            "median_volume": float(np.median(vols)) if finite_vols.size == vols.size else math.inf,
            "mean_root_volume": (
                float(np.mean(np.power(vols, 1.0 / D))) if finite_vols.size == vols.size else math.inf
            ),
            "threshold": float(self.threshold(alpha)),
        }


ConvexConformalRegressor = CoCoNetSpline


class CoCoNetICNN(_Conformal):
    """Pure-NumPy/SciPy Input Convex Neural Network conformal regressor (CoCoNet-ICNN).

    Learns a smooth nonconformity score ``s_theta(x, y)`` that is **strictly
    convex and coercive in ``y`` by construction**:

    .. code-block:: text

        u = L_init^{-1} (y - y_pred(x) - c_0)
        z_1 = softplus(W_u @ u + W_x @ phi(x) + b_1)
        s(x, y) = softplus(w_2)^T z_1 + w_skip^T u + quad_reg * ||u||_2^2

    Because ``softplus`` is convex and strictly increasing, ``softplus(w_2) > 0``
    elementwise, and ``quad_reg > 0``, every sublevel set
    ``C(x) = {y : s_theta(x, y) <= q_hat}`` is guaranteed **compact and strictly
    convex** for all inputs ``x`` and all parameter values ``theta``.

    Parameters
    ----------
    estimator : object or None, default=None
        Optional multi-output regressor returning shape ``(n, D)``.
    alpha : float, default=0.1
        Default joint miscoverage level.
    hidden_dim : int, default=16
        Number of hidden units in the convex layer.
    quad_reg : float, default=1e-2
        Strictly positive quadratic coercivity coefficient ensuring bounded
        strictly convex sublevel sets.
    adaptive : bool, default=True
        Allow input features ``X`` to modulate hidden-layer offsets ``W_x @ phi(x)``.
    reg_lambda : float, default=1e-2
        L2 weight regularization during L-BFGS-B training.
    frac_score : float, default=0.5
        Fraction of calibration rows reserved for ICNN training when explicit
        ``y_score`` is not supplied.
    max_iter : int, default=80
        Maximum L-BFGS-B iterations.
    random_state : int, np.random.Generator or None, default=None
        Seed for split and network initialization.
    """

    _calibration_attrs = (
        "calibration_scores_",
        "threshold_",
        "_whiten_inv",
        "_whiten_logdet",
        "_c0",
        "_W_u",
        "_W_x",
        "_b1",
        "_w2_raw",
        "_w_skip",
        "_n_targets",
        "_x_mean",
        "_x_scale",
        "_n_phi",
    )

    def __init__(
        self,
        estimator=None,
        alpha: float = 0.1,
        *,
        hidden_dim: int = 16,
        quad_reg: float = 1e-2,
        adaptive: bool = True,
        reg_lambda: float = 1e-2,
        frac_score: float = 0.5,
        max_iter: int = 80,
        random_state=None,
    ):
        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        hd = int(hidden_dim)
        if hd < 1:
            raise ValueError("hidden_dim must be >= 1.")
        self.hidden_dim = hd
        qr = float(quad_reg)
        if qr <= 0.0 or not math.isfinite(qr):
            raise ValueError("quad_reg must be strictly positive and finite.")
        self.quad_reg = qr
        self.adaptive = bool(adaptive)
        rl = float(reg_lambda)
        if rl < 0.0 or not math.isfinite(rl):
            raise ValueError("reg_lambda must be finite and >= 0.")
        self.reg_lambda = rl
        fs = float(frac_score)
        if not (0.0 < fs < 1.0):
            raise ValueError("frac_score must lie strictly between 0 and 1.")
        self.frac_score = fs
        self.max_iter = int(max_iter)
        self.random_state = random_state

        self.calibration_scores_ = None
        self.threshold_ = None
        self._whiten_inv = None
        self._whiten_logdet = None
        self._c0 = None
        self._W_u = None
        self._W_x = None
        self._b1 = None
        self._w2_raw = None
        self._w_skip = None
        self._n_targets = None
        self._x_mean = None
        self._x_scale = None
        self._n_phi = 0
        self._cache: dict = {}

    def _unpack_icnn(self, theta: np.ndarray, D: int, H: int, n_phi: int):
        idx = 0
        W_u = theta[idx : idx + D * H].reshape(D, H)
        idx += D * H
        if n_phi > 0:
            W_x = theta[idx : idx + n_phi * H].reshape(n_phi, H)
            idx += n_phi * H
        else:
            W_x = None
        b1 = theta[idx : idx + H]
        idx += H
        w2_raw = theta[idx : idx + H]
        idx += H
        w_skip = theta[idx : idx + D]
        return W_u, W_x, b1, w2_raw, w_skip

    def _forward_and_grad_u(
        self,
        U: np.ndarray,
        phi: np.ndarray | None,
        W_u: np.ndarray,
        W_x: np.ndarray | None,
        b1: np.ndarray,
        w2_raw: np.ndarray,
        w_skip: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute s(x, u) of shape (n,) and ds/du of shape (n, D)."""
        pre = U @ W_u + b1[None, :]
        if phi is not None and W_x is not None:
            pre = pre + phi @ W_x
        z1 = _softplus(pre)
        w2 = _softplus(w2_raw)
        s = z1 @ w2 + U @ w_skip + self.quad_reg * np.sum(U * U, axis=1)
        sig = _sigmoid(pre)
        ds_du = (sig * w2[None, :]) @ W_u.T + w_skip[None, :] + 2.0 * self.quad_reg * U
        return s, ds_du

    def _eval_u_scores(
        self,
        U: np.ndarray,
        phi: np.ndarray | None,
        W_u: np.ndarray,
        W_x: np.ndarray | None,
        b1: np.ndarray,
        w2_raw: np.ndarray,
        w_skip: np.ndarray,
    ) -> np.ndarray:
        pre = U @ W_u + b1[None, :]
        if phi is not None and W_x is not None:
            pre = pre + phi @ W_x
        z1 = _softplus(pre)
        w2 = _softplus(w2_raw)
        return z1 @ w2 + U @ w_skip + self.quad_reg * np.sum(U * U, axis=1)

    def _fit_icnn_params(
        self,
        res_fit: np.ndarray,
        X_fit: np.ndarray | None,
        rng: np.random.Generator,
    ):
        n_fit, D = res_fit.shape
        H = self.hidden_dim

        c0 = np.median(res_fit, axis=0) if n_fit >= 3 else np.zeros(D, dtype=float)
        Rc = res_fit - c0[None, :]
        S = (Rc.T @ Rc) / max(n_fit, 1)
        avg_var = max(float(np.trace(S)) / D, 1e-8)
        C = 0.95 * S + 0.05 * avg_var * np.eye(D)
        C = 0.5 * (C + C.T) + 1e-8 * avg_var * np.eye(D)
        L = np.linalg.cholesky(C)
        whiten_inv = np.linalg.inv(L).T  # U = (res - c0) @ whiten_inv
        whiten_logdet = float(np.sum(np.log(np.diag(L))))  # log |det L|
        U_fit = Rc @ whiten_inv

        use_adaptive = self.adaptive and X_fit is not None and n_fit >= 10
        if use_adaptive:
            phi_fit, x_mean, x_scale = _build_feature_basis(X_fit, include_squares=False)
            n_phi = phi_fit.shape[1]
            if n_phi > max(1, n_fit // 3):
                use_adaptive = False
                phi_fit, x_mean, x_scale, n_phi = None, None, None, 0
        else:
            phi_fit, x_mean, x_scale, n_phi = None, None, None, 0

        # Initialize hidden directions on unit sphere (smooth polyhedral approximation to residual hull)
        dirs = rng.normal(size=(D, H))
        norms = np.linalg.norm(dirs, axis=0, keepdims=True)
        W_u0 = dirs / np.maximum(norms, 1e-8)
        # Ensure +/- coordinate axes are represented in initial directions
        if H >= 2 * D:
            W_u0[:, :D] = np.eye(D)
            W_u0[:, D : 2 * D] = -np.eye(D)
        W_x0 = np.zeros((n_phi, H), dtype=float) if use_adaptive else None
        b1_0 = -0.5 * np.ones(H, dtype=float)
        w2_raw0 = np.full(H, math.log(math.expm1(1.0 / H)), dtype=float)
        w_skip0 = np.zeros(D, dtype=float)

        theta0_parts = [W_u0.ravel()]
        if use_adaptive:
            theta0_parts.append(W_x0.ravel())
        theta0_parts.extend([b1_0, w2_raw0, w_skip0])
        theta0 = np.concatenate(theta0_parts)

        if n_fit < max(6, D + 2):
            return (
                whiten_inv, whiten_logdet, c0,
                W_u0, W_x0, b1_0, w2_raw0, w_skip0,
                x_mean, x_scale, n_phi,
            )

        # Generate deterministic off-manifold negative points around whitened residual shell
        # Maximizing score separation between outer shell and in-distribution quantile
        # directly minimizes the conformal sublevel set volume.
        n_neg = min(max(4 * n_fit, 128), 1024)
        idx_neg = rng.integers(0, n_fit, size=n_neg)
        shell_dirs = rng.normal(size=(n_neg, D))
        shell_dirs /= np.maximum(np.linalg.norm(shell_dirs, axis=1, keepdims=True), 1e-8)
        med_r = max(float(np.quantile(np.linalg.norm(U_fit, axis=1), 1.0 - self.alpha)), 1.0)
        radii_neg = med_r * rng.uniform(0.6, 2.2, size=(n_neg, 1))
        U_neg = shell_dirs * radii_neg
        phi_neg = phi_fit[idx_neg] if use_adaptive else None

        # Smooth volume-contrastive convex score objective with analytical gradient:
        #   L(theta) = tau_soft(U_fit) - mean(log(1 + exp(s(U_neg) - tau_soft))) / D
        # Wait: minimize smooth (1 - alpha)-quantile of s(U_fit) plus soft-indicator volume
        # of outer shell points falling inside {s <= tau_soft}!
        # Let p_in(u) = sigmoid(beta * (tau_soft - s(u))). Minimizing mean(p_in(U_neg))
        # directly minimizes the Monte Carlo Lebesgue volume of {s <= tau_soft}!
        beta = 3.0
        q_target = min(max(1.0 - self.alpha, 0.5), 1.0 - 1.0 / (n_fit + 1.0))

        def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            W_u, W_x, b1, w2_raw, w_skip = self._unpack_icnn(theta, D, H, n_phi)

            # Forward on in-distribution score_fit
            pre_pos = U_fit @ W_u + b1[None, :]
            if use_adaptive:
                pre_pos = pre_pos + phi_fit @ W_x
            z1_pos = _softplus(pre_pos)
            sig_pos = _sigmoid(pre_pos)
            w2 = _softplus(w2_raw)
            dw2 = _sigmoid(w2_raw)
            s_pos = z1_pos @ w2 + U_fit @ w_skip + self.quad_reg * np.sum(U_fit * U_fit, axis=1)

            # Smooth quantile threshold via weighted softmax around empirical (1-alpha) quantile
            tau_emp = float(np.quantile(s_pos, q_target))
            # Differentiable pinball-weighted threshold surrogate:
            # use smooth weights concentrated near the (1-alpha) order statistic
            spread = max(float(np.std(s_pos)), 1e-3)
            z_q = -((s_pos - tau_emp) / (0.25 * spread)) ** 2
            z_q = z_q - np.max(z_q)
            w_tau = np.exp(z_q)
            w_tau = w_tau / np.sum(w_tau)
            tau_soft = float(np.sum(w_tau * s_pos))

            # Forward on shell negatives
            pre_neg = U_neg @ W_u + b1[None, :]
            if use_adaptive:
                pre_neg = pre_neg + phi_neg @ W_x
            z1_neg = _softplus(pre_neg)
            sig_neg = _sigmoid(pre_neg)
            s_neg = z1_neg @ w2 + U_neg @ w_skip + self.quad_reg * np.sum(U_neg * U_neg, axis=1)

            # Soft volume fraction inside {s <= tau_soft}
            # Normalize margin by score scale to prevent trivial score blow-up
            margin_scale = max(float(np.std(s_pos)), 0.25)
            logits = beta * (tau_soft - s_neg) / margin_scale
            p_in = _sigmoid(logits)
            vol_loss = float(np.mean(p_in))

            # Mild score-scale anchor so scores stay O(1)
            scale_pen = 0.05 * ((tau_soft - 1.0) ** 2)
            reg_loss = self.reg_lambda * (
                float(np.mean(W_u * W_u))
                + float(np.mean(w2_raw * w2_raw))
                + float(np.mean(w_skip * w_skip))
                + (float(np.mean(W_x * W_x)) if use_adaptive else 0.0)
            )
            total_loss = vol_loss + scale_pen + reg_loss

            # Backprop wrt s_neg and s_pos (treating margin_scale & w_tau as stop-grad weights)
            dp_dlogit = (p_in * (1.0 - p_in)) / n_neg
            dL_ds_neg = dp_dlogit * (-beta / margin_scale)
            dL_dtau = float(np.sum(dp_dlogit) * (beta / margin_scale)) + 0.10 * (tau_soft - 1.0)
            dL_ds_pos = dL_dtau * w_tau

            # Gradients for theta from pos + neg
            def accum_grad(U_b, phi_b, sig_b, z1_b, dL_ds):
                # dL/dz1 = dL_ds[:, None] * w2[None, :]
                d_pre = (dL_ds[:, None] * w2[None, :]) * sig_b  # (B, H)
                g_Wu = U_b.T @ d_pre
                g_Wx = (phi_b.T @ d_pre) if (phi_b is not None) else None
                g_b1 = np.sum(d_pre, axis=0)
                g_w2raw = (dL_ds @ z1_b) * dw2
                g_wskip = U_b.T @ dL_ds
                return g_Wu, g_Wx, g_b1, g_w2raw, g_wskip

            g_Wu_p, g_Wx_p, g_b1_p, g_w2_p, g_ws_p = accum_grad(U_fit, phi_fit, sig_pos, z1_pos, dL_ds_pos)
            g_Wu_n, g_Wx_n, g_b1_n, g_w2_n, g_ws_n = accum_grad(U_neg, phi_neg, sig_neg, z1_neg, dL_ds_neg)

            g_Wu = g_Wu_p + g_Wu_n + (2.0 * self.reg_lambda / W_u.size) * W_u
            g_b1 = g_b1_p + g_b1_n
            g_w2 = g_w2_p + g_w2_n + (2.0 * self.reg_lambda / w2_raw.size) * w2_raw
            g_ws = g_ws_p + g_ws_n + (2.0 * self.reg_lambda / w_skip.size) * w_skip

            g_parts = [g_Wu.ravel()]
            if use_adaptive:
                g_Wx = g_Wx_p + g_Wx_n + (2.0 * self.reg_lambda / W_x.size) * W_x
                g_parts.append(g_Wx.ravel())
            g_parts.extend([g_b1, g_w2, g_ws])
            return total_loss, np.concatenate(g_parts)

        res = minimize(
            loss_and_grad,
            theta0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": self.max_iter, "ftol": 1e-6},
        )
        best_theta = res.x if np.all(np.isfinite(res.x)) else theta0
        W_u, W_x, b1, w2_raw, w_skip = self._unpack_icnn(best_theta, D, H, n_phi)
        return (
            whiten_inv, whiten_logdet, c0,
            W_u, W_x, b1, w2_raw, w_skip,
            x_mean, x_scale, n_phi,
        )

    def _resolve_pred(self, X, y_pred):
        if y_pred is not None:
            return y_pred
        return self._output(X, None)

    def calibrate(
        self,
        X=None,
        y=None,
        *,
        y_pred=None,
        X_score=None,
        y_score=None,
        y_pred_score=None,
    ):
        """Fit ICNN score on a disjoint split and calibrate exact threshold."""
        if y is None:
            raise TypeError("calibrate() needs true target matrix y of shape (n, D).")
        Y = _as_2d_targets(y, "y")
        P = _as_2d_targets(self._resolve_pred(X, y_pred), "y_pred")
        if Y.shape != P.shape:
            raise ValueError(f"y_pred shape {P.shape} does not match y shape {Y.shape}.")
        n, D = Y.shape
        X_arr = _as_optional_features(X, n, "X")

        rng = (
            self.random_state
            if isinstance(self.random_state, np.random.Generator)
            else np.random.default_rng(self.random_state)
        )

        if y_score is not None:
            Y_sc = _as_2d_targets(y_score, "y_score")
            P_sc = _as_2d_targets(self._resolve_pred(X_score, y_pred_score), "y_pred_score")
            if Y_sc.shape != P_sc.shape or Y_sc.shape[1] != D:
                raise ValueError("y_score and y_pred_score must match target dimension D.")
            X_sc = _as_optional_features(X_score, Y_sc.shape[0], "X_score")
            res_fit = Y_sc - P_sc
            res_cal = Y - P
            X_cal = X_arr
        else:
            if n < 2:
                raise ValueError("Need at least 2 calibration rows when y_score is not supplied.")
            perm = rng.permutation(n)
            n_fit = max(1, min(n - 1, int(round(n * self.frac_score))))
            idx_fit = perm[:n_fit]
            idx_cal = perm[n_fit:]
            res_fit = (Y - P)[idx_fit]
            res_cal = (Y - P)[idx_cal]
            X_sc = X_arr[idx_fit] if X_arr is not None else None
            X_cal = X_arr[idx_cal] if X_arr is not None else None

        (
            whiten_inv, whiten_logdet, c0,
            W_u, W_x, b1, w2_raw, w_skip,
            x_mean, x_scale, n_phi,
        ) = self._fit_icnn_params(res_fit, X_sc, rng)

        phi_cal = None
        if n_phi > 0 and X_cal is not None:
            phi_cal, _, _ = _build_feature_basis(
                X_cal, mean=x_mean, scale=x_scale, include_squares=False
            )
        U_cal = (res_cal - c0[None, :]) @ whiten_inv
        cal_scores = self._eval_u_scores(U_cal, phi_cal, W_u, W_x, b1, w2_raw, w_skip)
        thr = conformal_quantile(cal_scores, self.alpha)

        self._n_targets = D
        self._whiten_inv = whiten_inv
        self._whiten_logdet = whiten_logdet
        self._c0 = c0
        self._W_u = W_u
        self._W_x = W_x
        self._b1 = b1
        self._w2_raw = w2_raw
        self._w_skip = w_skip
        self._x_mean = x_mean
        self._x_scale = x_scale
        self._n_phi = n_phi
        self.calibration_scores_ = cal_scores
        self._cache = {self.alpha: thr}
        self.threshold_ = thr
        return self

    def _phi_for(self, X, n_rows: int) -> np.ndarray | None:
        if self._n_phi <= 0:
            return None
        if X is None:
            return np.zeros((n_rows, self._n_phi), dtype=float)
        X_arr = _as_optional_features(X, n_rows, "X")
        if X_arr.shape[1] != self._x_mean.size:
            raise ValueError(
                f"Expected X with {self._x_mean.size} features; got {X_arr.shape[1]}."
            )
        phi, _, _ = _build_feature_basis(
            X_arr, mean=self._x_mean, scale=self._x_scale, include_squares=False
        )
        return phi

    def threshold(self, alpha: float | None = None) -> float:
        """Exact conformal threshold for miscoverage ``alpha``."""
        if self.calibration_scores_ is None:
            raise RuntimeError("Call calibrate() before threshold().")
        a = self.alpha if alpha is None else _check_alpha(alpha)
        t = self._cache.get(a)
        if t is None:
            t = conformal_quantile(self.calibration_scores_, a)
            self._cache[a] = t
        return t

    def score(self, X=None, y=None, *, y_pred=None) -> np.ndarray:
        """Evaluate strictly convex ICNN score ``s(x_i, y_i)``, shape ``(n,)``."""
        if self._W_u is None:
            raise RuntimeError("Call calibrate() before score().")
        if y is None:
            raise TypeError("score() needs target matrix y of shape (n, D).")
        Y = _as_2d_targets(y, "y")
        P = _as_2d_targets(self._resolve_pred(X, y_pred), "y_pred")
        if Y.shape != P.shape or Y.shape[1] != self._n_targets:
            raise ValueError("y and y_pred must match calibrated target dimension.")
        phi = self._phi_for(X, Y.shape[0])
        U = (Y - P - self._c0[None, :]) @ self._whiten_inv
        return self._eval_u_scores(
            U, phi, self._W_u, self._W_x, self._b1, self._w2_raw, self._w_skip
        )

    def contains(self, X=None, y=None, *, y_pred=None, alpha=None) -> np.ndarray:
        """Boolean array of shape ``(n,)`` indicating membership in ``C(x_i)``."""
        t = self.threshold(alpha)
        scores = self.score(X=X, y=y, y_pred=y_pred)
        if not math.isfinite(t):
            return np.ones(scores.shape[0], dtype=bool)
        return scores <= t + 1e-12

    def _find_u_min(self, phi_row: np.ndarray | None) -> tuple[np.ndarray, float]:
        """Find unique global minimizer u*(x) of strictly convex s(x, u)."""
        D = self._n_targets
        phi_2d = None if phi_row is None else phi_row[None, :]

        def obj(u):
            val, grad = self._forward_and_grad_u(
                u[None, :], phi_2d, self._W_u, self._W_x, self._b1, self._w2_raw, self._w_skip
            )
            return float(val[0]), grad[0]

        res = minimize(obj, np.zeros(D, dtype=float), method="BFGS", jac=True, options={"gtol": 1e-6, "maxiter": 60})
        return res.x, float(res.fun)

    def volume(
        self,
        X=None,
        *,
        y_pred=None,
        alpha=None,
        n_directions: int = 256,
        seed: int = 0,
    ) -> np.ndarray:
        """Estimate Lebesgue volume of each convex set ``C(x_i)`` via radial bisection.

        Uses exact star-shaped polar integration around the unique convex
        minimizer ``u*(x_i)`` in whitened coordinates and multiplies by
        ``|det(L_init)|`` to recover exact original-space volume.
        """
        if self._W_u is None:
            raise RuntimeError("Call calibrate() before volume().")
        if y_pred is not None or self.estimator is not None:
            P = _as_2d_targets(self._resolve_pred(X, y_pred), "y_pred")
            n_rows = P.shape[0]
        elif X is not None:
            n_rows = np.asarray(X).shape[0]
        else:
            n_rows = 1

        t = self.threshold(alpha)
        if not math.isfinite(t):
            return np.full(n_rows, math.inf, dtype=float)

        D = self._n_targets
        rng = np.random.default_rng(seed)
        dirs = rng.normal(size=(int(n_directions), D))
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
        unit_ball_log = (D / 2.0) * math.log(math.pi) - math.lgamma(D / 2.0 + 1.0)
        scale_log = unit_ball_log + self._whiten_logdet

        phi = self._phi_for(X, n_rows)
        vols = np.empty(n_rows, dtype=float)

        # If non-adaptive, all rows share identical whitened shape!
        n_unique = n_rows if phi is not None else 1
        for i in range(n_unique):
            phi_i = phi[i] if phi is not None else None
            u_star, s_min = self._find_u_min(phi_i)
            if s_min >= t:
                vols[i] = 0.0
                continue
            phi_rep = np.repeat(phi_i[None, :], dirs.shape[0], axis=0) if phi_i is not None else None

            # Bracket upper radius hi so all rays exceed threshold t
            lo = np.zeros(dirs.shape[0], dtype=float)
            hi = np.full(dirs.shape[0], 1.0, dtype=float)
            for _ in range(25):
                U_hi = u_star[None, :] + hi[:, None] * dirs
                s_hi = self._eval_u_scores(
                    U_hi, phi_rep, self._W_u, self._W_x, self._b1, self._w2_raw, self._w_skip
                )
                still_in = s_hi <= t
                if not np.any(still_in):
                    break
                hi[still_in] *= 2.0

            # 24 bisection steps -> <1e-7 relative radial accuracy
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                U_mid = u_star[None, :] + mid[:, None] * dirs
                s_mid = self._eval_u_scores(
                    U_mid, phi_rep, self._W_u, self._W_x, self._b1, self._w2_raw, self._w_skip
                )
                inside = s_mid <= t
                lo = np.where(inside, mid, lo)
                hi = np.where(inside, hi, mid)

            r_ray = 0.5 * (lo + hi)
            log_rD = D * np.log(np.maximum(r_ray, 1e-300))
            m_l = float(np.max(log_rD))
            mean_log_rD = m_l + math.log(float(np.mean(np.exp(log_rD - m_l))))
            log_vol = scale_log + mean_log_rD
            vols[i] = math.exp(log_vol) if log_vol < 709.0 else math.inf

        if n_unique == 1 and n_rows > 1:
            vols[:] = vols[0]
        return vols

    def evaluate(self, X=None, y=None, *, y_pred=None, alpha=None, n_directions: int = 256) -> dict[str, float]:
        """Return empirical joint coverage and radial-integration volume diagnostics."""
        covered = self.contains(X=X, y=y, y_pred=y_pred, alpha=alpha)
        vols = self.volume(X=X, y_pred=y_pred, alpha=alpha, n_directions=n_directions)
        finite_vols = vols[np.isfinite(vols)]
        D = self._n_targets
        return {
            "coverage": float(np.mean(covered)),
            "mean_volume": float(np.mean(vols)) if finite_vols.size == vols.size else math.inf,
            "median_volume": float(np.median(vols)) if finite_vols.size == vols.size else math.inf,
            "mean_root_volume": (
                float(np.mean(np.power(vols, 1.0 / D))) if finite_vols.size == vols.size else math.inf
            ),
            "threshold": float(self.threshold(alpha)),
        }
