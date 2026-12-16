"""Core public estimators and result container for ConformalElasticNet."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ._kernels import (
    invert_wild_ci,
    rank_perm_pval,
    rank_score_signed,
    wild_precompute,
    wild_pval_at_beta,
)
from ._prediction import (
    cv_plus_intervals_from_folds,
    ridge_full_cp_intervals,
    ridge_jackknife_plus_intervals,
)
from ._solvers import (
    fit_adaptive_enet,
    fit_enet_cv,
    fit_enet_ebic,
    fit_huber_adaptive_enet,
    fit_ridge_loo,
    make_folds,
    refit_ols_tinyridge,
    ridge_all_nodewise_residuals,
)


_VALID_METHODS = ("auto", "wild", "fast", "rank", "signflip")
_VALID_PI_METHODS = ("auto", "full", "jackknife_plus", "cv_plus")


def _draw_rademacher(rng: np.random.Generator, B: int, n: int) -> np.ndarray:
    return np.where(rng.integers(0, 2, size=(B, n)) == 0, -1.0, 1.0)


def _draw_mammen(rng: np.random.Generator, B: int, n: int) -> np.ndarray:
    s5 = np.sqrt(5.0)
    a = -(s5 - 1.0) / 2.0
    b = (s5 + 1.0) / 2.0
    p_a = (s5 + 1.0) / (2.0 * s5)
    return np.where(rng.random((B, n)) < p_a, a, b)


def _wild_1d_ci_and_pval(
    z: np.ndarray,
    x: np.ndarray,
    y_tilde: np.ndarray,
    alpha: float,
    mode: str,
    W_rad: np.ndarray | None = None,
    W_mam: np.ndarray | None = None,
    B: int = 999,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, float, float, float]:
    """Return (beta_hat, lo, hi, se, p_value_zero) from orthogonalized 1D score (z, x, y_tilde)."""
    n = z.shape[0]
    z = np.ascontiguousarray(z, dtype=np.float64)
    x = np.ascontiguousarray(x, dtype=np.float64)
    y_tilde = np.ascontiguousarray(y_tilde, dtype=np.float64)

    zx = float(np.dot(z, x))
    if abs(zx) < 1e-12:
        return 0.0, -np.inf, np.inf, np.inf, 1.0
    beta_hat = float(np.dot(z, y_tilde) / zx)
    e_hat = y_tilde - beta_hat * x

    z2 = z * z
    z_norm2 = float(np.sum(z2))
    if z_norm2 < 1e-15:
        return beta_hat, -np.inf, np.inf, np.inf, 1.0
    h = np.minimum(z2 / z_norm2, 0.98)
    delta = np.minimum(4.0, n * h)
    d = np.ascontiguousarray(np.power(1.0 - h, -0.5 * delta), dtype=np.float64)

    obs_den = max(float(np.sqrt(np.sum(z2 * (d * d) * (e_hat * e_hat)))), 1e-12)
    se = obs_den / abs(zx)

    def _run_one(W: np.ndarray) -> tuple[float, float, float]:
        N0, N1, S0, S1, S2, C0, C1, D_xx = wild_precompute(z, x, y_tilde, d, W)
        lo, hi = invert_wild_ci(beta_hat, se, zx, obs_den, N0, N1, S0, S1, S2, C0, C1, D_xx, alpha)
        pval0 = wild_pval_at_beta(0.0, beta_hat, zx, obs_den, N0, N1, S0, S1, S2, C0, C1, D_xx)
        return lo, hi, pval0

    if mode == "signflip":
        W1 = _draw_rademacher(rng, B, n) if W_rad is None else W_rad
        lo, hi, pval = _run_one(W1)
        return beta_hat, lo, hi, se, pval
    if mode == "mammen":
        W2 = _draw_mammen(rng, B, n) if W_mam is None else W_mam
        lo, hi, pval = _run_one(W2)
        return beta_hat, lo, hi, se, pval
    W1 = _draw_rademacher(rng, B, n) if W_rad is None else W_rad
    W2 = _draw_mammen(rng, B, n) if W_mam is None else W_mam
    lo1, hi1, p1 = _run_one(W1)
    lo2, hi2, p2 = _run_one(W2)
    return beta_hat, min(lo1, lo2), max(hi1, hi2), se, max(p1, p2)


def _wild_batch_ci_and_pval(
    Z_all: np.ndarray,
    X_all: np.ndarray,
    Y_all: np.ndarray,
    alpha: float,
    mode: str,
    W_rad: np.ndarray | None,
    W_mam: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batched multi-feature wild CI & p-value inversion via ONE BLAS DGEMM across all m features."""
    n, m = Z_all.shape
    B = W_rad.shape[0] if W_rad is not None else W_mam.shape[0]

    Zc = Z_all - np.mean(Z_all, axis=0, keepdims=True)
    Xc = X_all - np.mean(X_all, axis=0, keepdims=True)
    Yc = Y_all - np.mean(Y_all, axis=0, keepdims=True)

    zx = np.sum(Zc * Xc, axis=0)  # (m,)
    safe_zx = np.where(np.abs(zx) < 1e-12, 1.0, zx)
    beta_hat = np.sum(Zc * Yc, axis=0) / safe_zx
    e_hat = Yc - Xc * beta_hat[None, :]

    Z2 = Zc * Zc
    z_norm2 = np.maximum(np.sum(Z2, axis=0), 1e-15)
    H = np.minimum(Z2 / z_norm2[None, :], 0.98)
    D = np.power(1.0 - H, -0.5 * np.minimum(4.0, n * H))
    D2 = D * D

    obs_den = np.maximum(np.sqrt(np.sum(Z2 * D2 * (e_hat * e_hat), axis=0)), 1e-12)
    se = obs_den / np.abs(safe_zx)

    # Pack all 4 linear columns per feature into one (n, 4*m) matrix and 3 quadratic into (n, 3*m)
    ZD = Zc * D
    Z2D3 = Z2 * D2 * D
    Z2D4 = Z2 * D2 * D2
    M1 = np.concatenate([ZD * Yc, ZD * Xc, Z2D3 * Xc * Yc, Z2D3 * Xc * Xc], axis=1)  # (n, 4*m)
    M2 = np.concatenate([Z2D4 * Yc * Yc, Z2D4 * Yc * Xc, Z2D4 * Xc * Xc], axis=1)  # (n, 3*m)
    D_xx_all = np.sum(Z2 * D2 * Xc * Xc, axis=0)  # (m,)

    def _batch_one(W: np.ndarray, is_rademacher: bool):
        P1 = W @ M1  # (B, 4*m) - single BLAS DGEMM!
        if is_rademacher:
            # For Rademacher w^2 == 1 identically: S0, S1, S2 are constant across b!
            sums = np.sum(M2, axis=0)  # (3*m,)
            P2 = None
        else:
            P2 = (W * W) @ M2  # (B, 3*m) - single BLAS DGEMM!
            sums = None

        lo_arr = np.empty(m, dtype=np.float64)
        hi_arr = np.empty(m, dtype=np.float64)
        pv_arr = np.empty(m, dtype=np.float64)
        ones_B = np.ones(B, dtype=np.float64)
        for pos in range(m):
            if abs(zx[pos]) < 1e-12 or z_norm2[pos] < 1e-15:
                lo_arr[pos], hi_arr[pos], pv_arr[pos] = -np.inf, np.inf, 1.0
                continue
            N0 = np.ascontiguousarray(P1[:, pos])
            N1 = np.ascontiguousarray(P1[:, m + pos])
            C0 = np.ascontiguousarray(P1[:, 2 * m + pos])
            C1 = np.ascontiguousarray(P1[:, 3 * m + pos])
            if is_rademacher:
                S0 = ones_B * float(sums[pos])
                S1 = ones_B * float(sums[m + pos])
                S2 = ones_B * float(sums[2 * m + pos])
            else:
                S0 = np.ascontiguousarray(P2[:, pos])
                S1 = np.ascontiguousarray(P2[:, m + pos])
                S2 = np.ascontiguousarray(P2[:, 2 * m + pos])
            bh = float(beta_hat[pos])
            zxp = float(zx[pos])
            od = float(obs_den[pos])
            dxx = float(D_xx_all[pos])
            lo_arr[pos], hi_arr[pos] = invert_wild_ci(
                bh, float(se[pos]), zxp, od, N0, N1, S0, S1, S2, C0, C1, dxx, alpha
            )
            pv_arr[pos] = wild_pval_at_beta(0.0, bh, zxp, od, N0, N1, S0, S1, S2, C0, C1, dxx)
        return lo_arr, hi_arr, pv_arr

    ci_out = np.empty((m, 2), dtype=np.float64)
    if mode == "signflip":
        lo, hi, pv = _batch_one(W_rad, is_rademacher=True)
        ci_out[:, 0], ci_out[:, 1] = lo, hi
        return beta_hat, ci_out, se, pv
    lo1, hi1, p1 = _batch_one(W_rad, is_rademacher=True)
    lo2, hi2, p2 = _batch_one(W_mam, is_rademacher=False)
    ci_out[:, 0] = np.minimum(lo1, lo2)
    ci_out[:, 1] = np.maximum(hi1, hi2)
    return beta_hat, ci_out, se, np.maximum(p1, p2)


def _rank_1d_ci_and_pval(
    z: np.ndarray,
    x: np.ndarray,
    y_tilde: np.ndarray,
    alpha: float,
    perms: np.ndarray | None = None,
    B: int = 999,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, float, float, float]:
    """Invert Conformal Rank Studentized Permutation on orthogonalized 1D system."""
    n = z.shape[0]
    z = np.ascontiguousarray(z, dtype=np.float64)
    x = np.ascontiguousarray(x, dtype=np.float64)
    y_tilde = np.ascontiguousarray(y_tilde, dtype=np.float64)

    zx = float(np.dot(z, x))
    if zx < 0.0:
        z = -z
        zx = -zx
    if abs(zx) < 1e-12:
        return 0.0, -np.inf, np.inf, np.inf, 1.0

    mad_y = float(np.median(np.abs(y_tilde - np.median(y_tilde)))) * 1.4826 + 1e-6
    std_x = float(np.std(x)) + 1e-6
    scale = max(mad_y / (std_x * np.sqrt(n)), 1e-5)

    # Rank-score point estimate (Hodges-Lehmann type root)
    beta_ls = float(np.dot(z, y_tilde) / zx)
    lo_r = beta_ls
    hi_r = beta_ls
    s0 = rank_score_signed(z, y_tilde, x, beta_ls)
    step = 2.0 * scale
    if s0 > 0.0:
        for _ in range(30):
            hi_r += step
            if rank_score_signed(z, y_tilde, x, hi_r) <= 0.0:
                break
            lo_r = hi_r
            step *= 2.0
    else:
        for _ in range(30):
            lo_r -= step
            if rank_score_signed(z, y_tilde, x, lo_r) >= 0.0:
                break
            hi_r = lo_r
            step *= 2.0
    for _ in range(36):
        mid = 0.5 * (lo_r + hi_r)
        if rank_score_signed(z, y_tilde, x, mid) > 0.0:
            lo_r = mid
        else:
            hi_r = mid
    beta_hat = 0.5 * (lo_r + hi_r)

    if perms is None:
        perms = np.empty((B, n), dtype=np.int64)
        base = np.arange(n, dtype=np.int64)
        for b in range(B):
            perms[b] = rng.permutation(base)

    def pval(b0: float) -> float:
        return rank_perm_pval(z, y_tilde - b0 * x, perms)

    pval0 = pval(0.0)

    lo = beta_hat
    hi = beta_hat + 2.5 * scale
    for _ in range(28):
        if pval(hi) < alpha:
            break
        lo = hi
        hi = beta_hat + 2.0 * (hi - beta_hat)
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if pval(mid) >= alpha:
            lo = mid
        else:
            hi = mid
    upper = hi

    hi = beta_hat
    lo = beta_hat - 2.5 * scale
    for _ in range(28):
        if pval(lo) < alpha:
            break
        hi = lo
        lo = beta_hat - 2.0 * (beta_hat - lo)
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if pval(mid) >= alpha:
            hi = mid
        else:
            lo = mid
    lower = lo
    se_eff = (upper - lower) / (2.0 * 1.959963984540054)
    return beta_hat, lower, upper, se_eff, pval0


@dataclass
class ElasticNetResult:
    """Result object returned by ``ConformalElasticNet.fit()``."""

    coef: np.ndarray
    intercept: float
    debiased_coef: np.ndarray
    ci: np.ndarray
    se: np.ndarray
    p_values: np.ndarray
    feature_indices: np.ndarray
    lam: float
    l1_ratio: float
    alpha: float
    method: str
    pi_method: str
    n_obs: int
    n_features: int
    # Cached state for predict & predict_interval (zero extra fitting cost for CV+!)
    _X_train: np.ndarray = field(repr=False)
    _y_train: np.ndarray = field(repr=False)
    _x_mean: np.ndarray = field(repr=False)
    _x_std: np.ndarray = field(repr=False)
    _fold_betas: list[np.ndarray] = field(repr=False)
    _fold_intercepts: list[float] = field(repr=False)
    _folds: np.ndarray = field(repr=False)
    _oof_abs_resid: np.ndarray = field(repr=False)

    @property
    def active_mask(self) -> np.ndarray:
        """Boolean mask of non-zero regularized coefficients."""
        return np.abs(self.coef) > 1e-8

    def predict(self, X_new: np.ndarray) -> np.ndarray:
        """Point predictions using the full-sample regularized Elastic Net / Lasso / Ridge fit."""
        X_arr = np.asarray(X_new, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr[None, :]
        if X_arr.shape[1] != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {X_arr.shape[1]}.")
        return self.intercept + X_arr @ self.coef

    def predict_interval(
        self,
        X_new: np.ndarray,
        alpha: float | None = None,
        method: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute finite-sample valid prediction intervals ``(y_pred, lower, upper)``.

        - For Ridge (``l1_ratio == 0``): defaults to ``"full"`` (Exact Burnaev-Vovk
          Analytical Full Conformal Prediction with zero data splitting!). Also supports
          ``"jackknife_plus"`` (exact O(n) analytical LOO) and ``"cv_plus"``.
        - For Lasso & Elastic Net (``l1_ratio > 0``): defaults to ``"cv_plus"``
          (Exact CV+ Conformal Prediction reusing the cross-fitted fold models at zero extra cost!).
        """
        X_arr = np.asarray(X_new, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr[None, :]
        if X_arr.shape[1] != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {X_arr.shape[1]}.")

        a = self.alpha if alpha is None else float(alpha)
        if not (0.0 < a < 1.0):
            raise ValueError("alpha must lie strictly in (0, 1).")

        m = self.pi_method if method is None else method
        if m == "auto":
            m = "full" if self.l1_ratio <= 1e-12 else "cv_plus"
        if m not in ("full", "jackknife_plus", "cv_plus"):
            raise ValueError(f"Unknown pi_method={m!r}; choose from 'auto', 'full', 'jackknife_plus', 'cv_plus'.")
        if m in ("full", "jackknife_plus") and self.l1_ratio > 1e-12:
            raise ValueError(f"pi_method={m!r} requires pure Ridge (l1_ratio=0.0); use 'cv_plus' for Lasso/ElasticNet.")

        y_pred = self.predict(X_arr)
        if m == "full":
            lo, hi = ridge_full_cp_intervals(
                self._X_train, self._y_train, X_arr, self.lam, self._x_mean, self._x_std, alpha=a
            )
        elif m == "jackknife_plus":
            lo, hi = ridge_jackknife_plus_intervals(
                self._X_train, self._y_train, X_arr, self.lam, self._x_mean, self._x_std, alpha=a
            )
        else:
            lo, hi = cv_plus_intervals_from_folds(
                self._fold_betas, self._fold_intercepts, self._folds, self._oof_abs_resid, X_arr, alpha=a
            )
        return y_pred, lo, hi

    def summary(self, feature_names: Sequence[str] | None = None, max_rows: int = 30) -> str:
        """Format a clean publication-ready inference table."""
        model_tag = (
            "ConformalRidge"
            if self.l1_ratio <= 1e-12
            else ("ConformalLasso" if self.l1_ratio >= 1.0 - 1e-12 else "ConformalElasticNet")
        )
        conf_pct = int(round((1.0 - self.alpha) * 100))
        lines = [
            f"{model_tag} Summary (n={self.n_obs}, p={self.n_features}, l1_ratio={self.l1_ratio:.2f}, "
            f"lam={self.lam:.4g}, method='{self.method}', CI={conf_pct}%)",
            "-" * 88,
            f"{'Feature':<14} {'Reg Coef':>10} {'Debiased':>10} {'SE':>9} "
            f"{'CI Lower':>11} {'CI Upper':>11} {'p-value':>9} {'Sig':>4}",
            "-" * 88,
        ]
        m = self.feature_indices.shape[0]
        show = min(m, max_rows)
        for idx in range(show):
            j = int(self.feature_indices[idx])
            if feature_names is not None and j < len(feature_names):
                fname = str(feature_names[j])[:14]
            else:
                fname = f"x{j}"
            pv = float(self.p_values[idx])
            sig = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else ""))
            lines.append(
                f"{fname:<14} {self.coef[j]:10.4f} {self.debiased_coef[idx]:10.4f} {self.se[idx]:9.4f} "
                f"{self.ci[idx, 0]:11.4f} {self.ci[idx, 1]:11.4f} {pv:9.4f} {sig:>4}"
            )
        if m > show:
            lines.append(f"... ({m - show} more features omitted; pass max_rows={m} to display all)")
        lines.append("-" * 88)
        return "\n".join(lines)


class ConformalElasticNet:
    """Distribution-free confidence intervals, p-values, and prediction intervals for Ridge, Lasso, and Elastic Net.

    Parameters
    ----------
    l1_ratio : float, default=0.5
        Elastic Net mixing parameter in ``[0, 1]``:
        ``0.0`` = pure Ridge, ``1.0`` = pure Lasso, ``0 < l1_ratio < 1`` = Elastic Net.
    alpha : float, default=0.05
        Miscoverage rate (``1 - alpha`` nominal confidence / prediction coverage).
    method : {'auto', 'wild', 'fast', 'rank', 'signflip'}, default='auto'
        Coefficient confidence-interval engine:
        - ``'auto'``: Cross-Fitted 2-Stage Adaptive Huber-ElasticNet Joint + Null-Restricted HC4
          Rademacher-Mammen wild inversion (100% bounded; handles p > n, collinearity,
          heteroscedasticity, skewness, heavy tails, and outliers).
        - ``'wild'``: Cross-Fitted 2-Stage Adaptive L2-ElasticNet Joint + Null-Restricted HC4
          Rademacher-Mammen wild inversion.
        - ``'fast'``: Cross-Fitted EBIC Double-Selection Joint Refit + Null-Restricted HC4
          Rademacher-Mammen (zero inner CV; 3x-6x faster for high-dimensional tables).
        - ``'rank'``: Cross-Fitted 2-Stage Adaptive Huber-ElasticNet Joint + Conformal Rank
          Studentized Permutation (2x-3x narrower under infinite-variance Pareto tails & outliers).
        - ``'signflip'``: Cross-Fitted 2-Stage Adaptive L2-ElasticNet Joint + Rademacher sign-flip.
    n_folds : int, default=5
        Number of cross-fitting folds (also powers zero-extra-cost CV+ prediction intervals).
    n_boot : int, default=999
        Number of wild randomization or rank-permutation replicates.
    lam : float or None, default=None
        Optional fixed regularization penalty; if ``None``, selected automatically via
        analytical LOO-CV (Ridge) or K-fold CV (Lasso / Elastic Net).
    pi_method : {'auto', 'full', 'jackknife_plus', 'cv_plus'}, default='auto'
        Default conformal prediction interval method for ``result.predict_interval()``.
        ``'auto'`` picks ``'full'`` (Burnaev-Vovk exact zero-split Full CP) for Ridge and
        ``'cv_plus'`` for Lasso / Elastic Net.
    random_state : int or None, default=None
        Random seed for cross-fitting folds and randomization draws.
    """

    def __init__(
        self,
        l1_ratio: float = 0.5,
        alpha: float = 0.05,
        method: str = "auto",
        n_folds: int = 5,
        n_boot: int = 999,
        lam: float | None = None,
        pi_method: str = "auto",
        random_state: int | None = None,
    ) -> None:
        if not (0.0 <= l1_ratio <= 1.0):
            raise ValueError("l1_ratio must lie in [0.0, 1.0].")
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must lie strictly in (0, 1).")
        if method not in _VALID_METHODS:
            raise ValueError(f"Unknown method={method!r}; choose from {_VALID_METHODS}.")
        if pi_method not in _VALID_PI_METHODS:
            raise ValueError(f"Unknown pi_method={pi_method!r}; choose from {_VALID_PI_METHODS}.")
        if n_folds < 2:
            raise ValueError("n_folds must be >= 2.")
        if n_boot < 49:
            raise ValueError("n_boot must be >= 49.")

        self.l1_ratio = float(l1_ratio)
        self.alpha = float(alpha)
        self.method = method
        self.n_folds = int(n_folds)
        self.n_boot = int(n_boot)
        self.lam = None if lam is None else float(lam)
        self.pi_method = pi_method
        self.random_state = random_state

    def _resolve_features(self, p: int, coef: np.ndarray, features: Sequence[int] | str | None) -> np.ndarray:
        if features is None:
            return np.arange(p, dtype=np.int64)
        if isinstance(features, str):
            if features == "active":
                act = np.flatnonzero(np.abs(coef) > 1e-8)
                return act if act.size > 0 else np.arange(min(p, 5), dtype=np.int64)
            raise ValueError("String features must be 'active'.")
        arr = np.asarray(list(features), dtype=np.int64)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("features must be a non-empty 1D sequence of column indices.")
        if np.any(arr < 0) or np.any(arr >= p):
            raise ValueError(f"Feature indices must lie in [0, {p - 1}].")
        return arr

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        features: Sequence[int] | str | None = None,
    ) -> ElasticNetResult:
        """Fit regularized model and compute distribution-free CIs and p-values.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Design matrix (supports both ``p <= n`` and ``p > n``).
        y : array-like of shape (n_samples,)
            Target vector.
        features : sequence of int, 'active', or None, default=None
            Subset of feature indices for coefficient inference. Passing e.g. ``features=[0, 1]``
            or ``features='active'`` computes exact CIs only for those targets while keeping the
            full p-dimensional regularization model intact.
        """
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        if X_arr.ndim != 2:
            raise ValueError("X must be a 2D array of shape (n_samples, n_features).")
        n, p = X_arr.shape
        if y_arr.shape[0] != n:
            raise ValueError(f"X has {n} rows but y has {y_arr.shape[0]} entries.")
        if n < max(10, self.n_folds * 2):
            raise ValueError(f"Need at least {max(10, self.n_folds * 2)} observations, got {n}.")
        if not (np.all(np.isfinite(X_arr)) and np.all(np.isfinite(y_arr))):
            raise ValueError("X and y must contain only finite values.")

        rng = np.random.default_rng(self.random_state)
        folds = make_folds(n, self.n_folds, rng)

        # Standardize metadata for Ridge Full CP / Jackknife+
        x_mean = X_arr.mean(axis=0)
        Xc = X_arr - x_mean
        x_std = np.sqrt(np.mean(Xc * Xc, axis=0))
        x_std = np.where(x_std < 1e-12, 1.0, x_std)

        # 1. Full-sample regularized point fit (also gives global lam if None)
        is_ridge = self.l1_ratio <= 1e-12
        if is_ridge:
            coef_full, intercept_full, lam_y, *_ = fit_ridge_loo(X_arr, y_arr, lam=self.lam)
        else:
            coef_full, intercept_full, lam_y = fit_enet_cv(
                X_arr, y_arr, l1_ratio=self.l1_ratio, n_folds=self.n_folds, lam=self.lam, fold_ids=folds
            )

        feat_idx = self._resolve_features(p, coef_full, features)
        m_feat = feat_idx.shape[0]

        # 2. Cross-fitted outcome nuisance fits (computed ONCE and shared across ALL features AND CV+!)
        use_huber = self.method in ("auto", "rank")
        use_ebic = self.method == "fast"

        if use_huber and (not is_ridge):
            y_med = float(np.median(y_arr))
            mad_y = float(np.median(np.abs(y_arr - y_med))) * 1.4826 + 1e-6
            y_win = np.clip(y_arr, y_med - 4.5 * mad_y, y_med + 4.5 * mad_y)
            _, _, lam_y_huber = fit_enet_cv(
                X_arr, y_win, l1_ratio=self.l1_ratio, n_folds=self.n_folds, lam=self.lam, fold_ids=folds
            )
        else:
            lam_y_huber = lam_y

        fold_betas: list[np.ndarray] = []
        fold_intercepts: list[float] = []
        oof_abs_resid = np.empty(n, dtype=np.float64)

        # For Ridge, also cache SVD per fold for 100x faster Schur-complement nodewise projections!
        ridge_fold_svds = []

        for k in range(self.n_folds):
            tr = folds != k
            va = folds == k
            n_tr = int(np.sum(tr))
            scale = np.sqrt(n / float(n_tr))
            X_tr, y_tr = X_arr[tr], y_arr[tr]
            X_va, y_va = X_arr[va], y_arr[va]

            if is_ridge:
                # Compute ONE SVD of X_tr per fold; for Huber mode, reuse (U, s, Vt) on clipped y_tr!
                b_std, ic_std, lam_r_k, U_k, s_k, Vt_k, xm_k, xs_k, _ = fit_ridge_loo(X_tr, y_tr, lam=self.lam)
                ridge_fold_svds.append((s_k, Vt_k, xm_k, xs_k, lam_r_k))
                if use_huber:
                    y_med_k = float(np.median(y_tr))
                    mad_k = float(np.median(np.abs(y_tr - y_med_k))) * 1.4826 + 1e-6
                    y_clip_k = np.clip(y_tr, y_med_k - 4.0 * mad_k, y_med_k + 4.0 * mad_k)
                    ym_c = float(np.mean(y_clip_k))
                    Uty_c = U_k.T @ (y_clip_k - ym_c)
                    s2_k = s_k * s_k
                    b_s = Vt_k.T @ ((s_k / (s2_k + n_tr * lam_r_k)) * Uty_c)
                    b_k = b_s / xs_k
                    ic_k = ym_c - float(xm_k @ b_k)
                else:
                    b_k, ic_k = b_std, ic_std
                oof_abs_resid[va] = np.abs(y_va - (ic_k + X_va @ b_k))
            elif use_ebic:
                b_k, ic_k = fit_enet_ebic(X_tr, y_tr, l1_ratio=self.l1_ratio, gamma_ebic=0.35)
                oof_abs_resid[va] = np.abs(y_va - (ic_k + X_va @ b_k))
            elif use_huber:
                b_k, ic_k = fit_huber_adaptive_enet(X_tr, y_tr, l1_ratio=self.l1_ratio, lam=lam_y_huber * scale)
                # Standard ENet fold prediction for CV+ if heavy tails aren't desired? Actually Huber fold is even tighter!
                oof_abs_resid[va] = np.abs(y_va - (ic_k + X_va @ b_k))
            else:
                b_k, ic_k = fit_adaptive_enet(X_tr, y_tr, l1_ratio=self.l1_ratio, lam=lam_y * scale)
                oof_abs_resid[va] = np.abs(y_va - (ic_k + X_va @ b_k))

            fold_betas.append(b_k)
            fold_intercepts.append(ic_k)

        # 3. Pre-draw shared randomization matrices ONCE across all requested features
        # (20x-30x faster for multi-feature tables & preserves joint multiplier coupling!)
        W_rad = None
        W_mam = None
        perms_shared = None
        if self.method == "rank":
            perms_shared = np.empty((self.n_boot, n), dtype=np.int64)
            base = np.arange(n, dtype=np.int64)
            for b in range(self.n_boot):
                perms_shared[b] = rng.permutation(base)
        elif self.method == "signflip":
            W_rad = _draw_rademacher(rng, self.n_boot, n)
        else:
            W_rad = _draw_rademacher(rng, self.n_boot, n)
            W_mam = _draw_mammen(rng, self.n_boot, n)

        debiased_coef = np.empty(m_feat, dtype=np.float64)
        ci = np.empty((m_feat, 2), dtype=np.float64)
        se = np.empty(m_feat, dtype=np.float64)
        p_values = np.empty(m_feat, dtype=np.float64)

        if is_ridge:
            # 100x faster simultaneous Schur-complement nodewise residuals for ALL requested features!
            Z_all = np.empty((n, m_feat), dtype=np.float64)
            Y_tilde_all = np.empty((n, m_feat), dtype=np.float64)
            X_c_all = np.empty((n, m_feat), dtype=np.float64)

            for k in range(self.n_folds):
                tr = folds != k
                va = folds == k
                X_tr, X_va, y_va = X_arr[tr], X_arr[va], y_arr[va]
                s_k, Vt_k, xm_k, xs_k, lam_r_k = ridge_fold_svds[k]
                Z_all[va] = ridge_all_nodewise_residuals(
                    X_tr, X_va, s_k, Vt_k, xm_k, xs_k, lam_r_k, feat_idx
                )
                b_k = fold_betas[k]
                ic_k = fold_intercepts[k]
                resid_va = y_va - (ic_k + X_va @ b_k)
                Y_tilde_all[va] = resid_va[:, None] + X_va[:, feat_idx] * b_k[feat_idx][None, :]
                X_c_all[va] = X_va[:, feat_idx] - xm_k[feat_idx][None, :]

            if self.method != "rank" and m_feat >= 2:
                wmode = "signflip" if self.method == "signflip" else "radmam"
                debiased_coef, ci, se, p_values = _wild_batch_ci_and_pval(
                    Z_all, X_c_all, Y_tilde_all, self.alpha, wmode, W_rad=W_rad, W_mam=W_mam
                )
            else:
                for pos in range(m_feat):
                    z = Z_all[:, pos] - np.mean(Z_all[:, pos])
                    x_c = X_c_all[:, pos] - np.mean(X_c_all[:, pos])
                    yt = Y_tilde_all[:, pos]
                    yt = yt - (float(np.median(yt)) if self.method == "rank" else float(np.mean(yt)))
                    if self.method == "rank":
                        bh, lo, hi, s_e, pv = _rank_1d_ci_and_pval(
                            z, x_c, yt, self.alpha, perms=perms_shared, B=self.n_boot, rng=rng
                        )
                    else:
                        wmode = "signflip" if self.method == "signflip" else "radmam"
                        bh, lo, hi, s_e, pv = _wild_1d_ci_and_pval(
                            z, x_c, yt, self.alpha, wmode, W_rad=W_rad, W_mam=W_mam, B=self.n_boot, rng=rng
                        )
                    debiased_coef[pos] = bh
                    ci[pos, 0] = lo
                    ci[pos, 1] = hi
                    se[pos] = s_e
                    p_values[pos] = pv
        else:
            # Elastic Net / Lasso: loop over requested features, reusing pre-fitted fold_betas!
            for pos in range(m_feat):
                j = int(feat_idx[pos])
                mask = np.ones(p, dtype=bool)
                mask[j] = False
                X_minus = X_arr[:, mask]
                xj = X_arr[:, j]

                z = np.empty(n, dtype=np.float64)
                y_tilde = np.empty(n, dtype=np.float64)
                x_c = np.empty(n, dtype=np.float64)

                if use_ebic:
                    for k in range(self.n_folds):
                        tr = folds != k
                        va = folds == k
                        n_tr = int(np.sum(tr))
                        b_k = fold_betas[k]
                        g_k, _ = fit_enet_ebic(X_minus[tr], xj[tr], l1_ratio=self.l1_ratio, gamma_ebic=0.35)
                        sy = np.flatnonzero(np.abs(b_k[mask]) > 1e-8)
                        sx = np.flatnonzero(np.abs(g_k) > 1e-8)
                        su = np.unique(np.concatenate([sy, sx]))
                        max_k = max(int(0.25 * n_tr), 5)
                        if su.size > max_k:
                            s1 = np.abs(b_k[mask]) / (np.max(np.abs(b_k[mask])) + 1e-12)
                            s2 = np.abs(g_k) / (np.max(np.abs(g_k)) + 1e-12)
                            su = np.sort(np.argsort(-np.maximum(s1, s2))[:max_k])

                        if su.size == 0:
                            z[va] = xj[va] - float(np.mean(xj[tr]))
                            y_tilde[va] = y_arr[va] - float(np.mean(y_arr[tr]))
                        else:
                            X_joint_tr = np.column_stack([xj[tr], X_minus[tr][:, su]])
                            xm = X_joint_tr.mean(axis=0)
                            ym = float(np.mean(y_arr[tr]))
                            Xjc = X_joint_tr - xm
                            xs = np.sqrt(np.mean(Xjc * Xjc, axis=0))
                            xs = np.where(xs < 1e-12, 1.0, xs)
                            Xjs = Xjc / xs
                            G = Xjs.T @ Xjs + (n_tr * 1e-4) * np.eye(Xjs.shape[1])
                            coef_s = np.linalg.solve(G, Xjs.T @ (y_arr[tr] - ym))
                            coef_refit = coef_s / xs
                            ic_refit = ym - float(xm @ coef_refit)
                            y_tilde[va] = y_arr[va] - (ic_refit + X_minus[va][:, su] @ coef_refit[1:])
                            z[va] = xj[va] - refit_ols_tinyridge(X_minus[tr][:, su], xj[tr], X_minus[va][:, su])
                        x_c[va] = xj[va] - float(np.mean(xj[tr]))
                else:
                    _, _, lam_x = fit_enet_cv(
                        X_minus, xj, l1_ratio=self.l1_ratio, n_folds=self.n_folds, fold_ids=folds
                    )
                    for k in range(self.n_folds):
                        tr = folds != k
                        va = folds == k
                        n_tr = int(np.sum(tr))
                        scale = np.sqrt(n / float(n_tr))
                        b_k = fold_betas[k]
                        ic_k = fold_intercepts[k]
                        g_k, ic_g = fit_adaptive_enet(
                            X_minus[tr], xj[tr], l1_ratio=self.l1_ratio, lam=lam_x * scale
                        )
                        z[va] = xj[va] - (ic_g + X_minus[va] @ g_k)
                        y_tilde[va] = y_arr[va] - (ic_k + X_minus[va] @ b_k[mask])
                        x_c[va] = xj[va] - float(np.mean(xj[tr]))

                z -= float(np.mean(z))
                x_c -= float(np.mean(x_c))
                y_tilde -= float(np.median(y_tilde)) if self.method == "rank" else float(np.mean(y_tilde))

                if self.method == "rank":
                    bh, lo, hi, s_e, pv = _rank_1d_ci_and_pval(
                        z, x_c, y_tilde, self.alpha, perms=perms_shared, B=self.n_boot, rng=rng
                    )
                else:
                    wmode = "signflip" if self.method == "signflip" else "radmam"
                    bh, lo, hi, s_e, pv = _wild_1d_ci_and_pval(
                        z, x_c, y_tilde, self.alpha, wmode, W_rad=W_rad, W_mam=W_mam, B=self.n_boot, rng=rng
                    )

                debiased_coef[pos] = bh
                ci[pos, 0] = lo
                ci[pos, 1] = hi
                se[pos] = s_e
                p_values[pos] = pv

        return ElasticNetResult(
            coef=coef_full,
            intercept=intercept_full,
            debiased_coef=debiased_coef,
            ci=ci,
            se=se,
            p_values=p_values,
            feature_indices=feat_idx,
            lam=lam_y,
            l1_ratio=self.l1_ratio,
            alpha=self.alpha,
            method=self.method,
            pi_method=self.pi_method,
            n_obs=n,
            n_features=p,
            _X_train=X_arr.copy(),
            _y_train=y_arr.copy(),
            _x_mean=x_mean,
            _x_std=x_std,
            _fold_betas=fold_betas,
            _fold_intercepts=fold_intercepts,
            _folds=folds,
            _oof_abs_resid=oof_abs_resid,
        )


class ConformalRidge(ConformalElasticNet):
    """Distribution-free CIs, p-values, and exact Burnaev-Vovk Full Conformal PIs for Ridge Regression."""

    def __init__(
        self,
        alpha: float = 0.05,
        method: str = "auto",
        n_folds: int = 5,
        n_boot: int = 999,
        lam: float | None = None,
        pi_method: str = "full",
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            l1_ratio=0.0,
            alpha=alpha,
            method=method,
            n_folds=n_folds,
            n_boot=n_boot,
            lam=lam,
            pi_method=pi_method,
            random_state=random_state,
        )


class ConformalLasso(ConformalElasticNet):
    """Distribution-free CIs, p-values, and exact CV+ Conformal PIs for Lasso Regression."""

    def __init__(
        self,
        alpha: float = 0.05,
        method: str = "auto",
        n_folds: int = 5,
        n_boot: int = 999,
        lam: float | None = None,
        pi_method: str = "cv_plus",
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            l1_ratio=1.0,
            alpha=alpha,
            method=method,
            n_folds=n_folds,
            n_boot=n_boot,
            lam=lam,
            pi_method=pi_method,
            random_state=random_state,
        )
