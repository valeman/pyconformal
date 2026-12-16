"""Conformal prediction intervals for Ridge, Lasso, and Elastic Net.

Implements:
- Exact Burnaev-Vovk (2014) Analytical Full Conformal Prediction for Ridge (zero splitting!)
  via the well-conditioned saddle-point KKT / Sherman-Morrison formula (exact unpenalized
  intercept, O(1) conditioning for BOTH p <= n and p > n) + O(n log n) sweep-line
- Analytical Ridge Jackknife+ (O(n) closed-form LOO residuals & predictions)
- CV+ conformal prediction (Barber et al., AoS 2021) for Lasso & Elastic Net
  reusing cross-fitted fold models at zero extra fitting cost
"""
from __future__ import annotations

from fractions import Fraction
import math

import numpy as np

from ._kernels import full_cp_ridge_sweep


def _excluded(n, alpha):
    """Number of excluded ranks, computed exactly at decimal boundaries."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one")
    return math.floor((n+1)*Fraction(str(alpha)))


def _plus_bounds(lo_cand, hi_cand, alpha):
    n, m = lo_cand.shape
    k = _excluded(n, alpha)
    if k == 0:
        return np.full(m, -np.inf), np.full(m, np.inf)
    # Both candidate matrices are disposable. Partition in place.
    lo_cand.partition(k-1, axis=0)
    hi_cand.partition(n-k, axis=0)
    return lo_cand[k-1].copy(), hi_cand[n-k].copy()


def _ridge_saddle_precompute(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    lam: float,
    x_mean: np.ndarray,
    x_std: np.ndarray,
):
    """Precompute exact unpenalized-intercept Ridge saddle-point dual operators (condition number O(1)).

    Solves the exact KKT system:
        [K + alpha I,  1] [c    ]   [y]
        [1^T,          0] [beta0] = [0],   K = Xs @ Xs^T,  alpha = n * lam.
    Returns (Xs, alpha, M_inv, v, s1, S0_diag, r0).
    """
    n = X_tr.shape[0]
    Xs = (X_tr - x_mean) / x_std
    alpha = max(n * float(lam), 1e-8)

    K = Xs @ Xs.T  # (n, n)
    M = K.copy()
    M[np.diag_indices(n)] += alpha
    M_inv = np.linalg.inv(M)

    ones = np.ones(n, dtype=np.float64)
    v = M_inv @ ones  # (n,)
    s1 = float(np.sum(v))  # 1^T M^{-1} 1 > 0

    # S0 = M^{-1} - (v v^T) / s1 = (I - H0) / alpha
    S0_diag = np.diag(M_inv) - (v * v) / s1
    # r0 = alpha * S0 @ y_tr
    Minv_y = M_inv @ y_tr
    r0 = alpha * (Minv_y - v * (float(np.dot(v, y_tr)) / s1))
    return Xs, alpha, M_inv, v, s1, S0_diag, r0


def ridge_full_cp_intervals(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    lam: float,
    x_mean: np.ndarray,
    x_std: np.ndarray,
    alpha: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Burnaev-Vovk (2014) Full Conformal Prediction for Ridge (exact for BOTH p <= n and p > n)."""
    n = X_tr.shape[0]
    Xs, pen, M_inv, v, s1, _, r0 = _ridge_saddle_precompute(X_tr, y_tr, lam, x_mean, x_std)
    Xte_s = (X_te - x_mean) / x_std

    # Batch kernel vectors: K_tr_te = Xs @ Xte_s^T (n, m), k_qq = ||x_q||^2 (m,)
    K_tr_te = Xs @ Xte_s.T  # (n, m)
    k_qq_all = np.sum(Xte_s * Xte_s, axis=1)  # (m,)

    # Batch solve M^{-1} K_tr_te (n, m) in one GEMM!
    Mu = M_inv @ K_tr_te  # (n, m)
    gamma_all = (np.sum(Mu, axis=0) - 1.0) / s1  # (m,)
    W_all = Mu - v[:, None] * gamma_all[None, :]  # (n, m); each col sums to 1.0!
    yhat_all = y_tr @ W_all  # (m,)
    tau_all = k_qq_all + pen - np.sum(K_tr_te * W_all, axis=0) - gamma_all  # (m,)
    tau_all = np.maximum(tau_all, 1e-12)

    m = X_te.shape[0]
    lo_out = np.empty(m, dtype=np.float64)
    hi_out = np.empty(m, dtype=np.float64)
    max_strictly_less = n - _excluded(n, alpha)

    for q in range(m):
        scale = pen / float(tau_all[q])
        yhat_q = float(yhat_all[q])
        wq = W_all[:, q]
        b_new = scale
        a_new = -scale * yhat_q
        b_i = np.ascontiguousarray(-scale * wq, dtype=np.float64)
        a_i = np.ascontiguousarray(r0 + scale * yhat_q * wq, dtype=np.float64)
        lo_out[q], hi_out[q] = full_cp_ridge_sweep(
            a_i, b_i, a_new, b_new, max_strictly_less, yhat_q
        )
    return lo_out, hi_out


def ridge_jackknife_plus_intervals(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    lam: float,
    x_mean: np.ndarray,
    x_std: np.ndarray,
    alpha: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical Ridge Jackknife+ via saddle-point LOO predictions (zero refits, p <= n & p > n!)."""
    n = X_tr.shape[0]
    Xs, pen, M_inv, v, s1, S0_diag, r0 = _ridge_saddle_precompute(X_tr, y_tr, lam, x_mean, x_std)
    Xte_s = (X_te - x_mean) / x_std

    K_tr_te = Xs @ Xte_s.T  # (n, m)
    Mu = M_inv @ K_tr_te  # (n, m)
    gamma_all = (np.sum(Mu, axis=0) - 1.0) / s1
    W_all = Mu - v[:, None] * gamma_all[None, :]  # (n, m) = H_{te, tr}^T!
    yhat_te = y_tr @ W_all  # (m,)

    # Exact LOO residual: e_i^{LOO} = r0_i / (1 - H_ii) = r0_i / (pen * S0_diag_i)
    denom = np.maximum(pen * S0_diag, 1e-8)
    e_loo = r0 / denom
    abs_loo = np.abs(e_loo)

    # Exact LOO test prediction: mu_{-i}(x_q) = yhat_q - H_{q,i} * e_loo[i]
    mu_loo = yhat_te[None, :] - W_all * e_loo[:, None]
    lo_cand = mu_loo - abs_loo[:, None]
    hi_cand = mu_loo + abs_loo[:, None]

    return _plus_bounds(lo_cand, hi_cand, alpha)


def cv_plus_intervals_from_folds(
    fold_betas: list[np.ndarray],
    fold_intercepts: list[float],
    folds: np.ndarray,
    oof_abs_resid: np.ndarray,
    X_te: np.ndarray,
    alpha: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """CV+ conformal prediction (Barber et al., AoS 2021) from pre-fitted cross-fit folds."""
    n = folds.shape[0]
    K = len(fold_betas)
    m = X_te.shape[0]
    fold_preds_te = np.empty((K, m), dtype=np.float64)
    for k in range(K):
        fold_preds_te[k] = fold_intercepts[k] + X_te @ fold_betas[k]

    pred_per_i = fold_preds_te[folds]
    lo_cand = pred_per_i - oof_abs_resid[:, None]
    hi_cand = pred_per_i + oof_abs_resid[:, None]
    return _plus_bounds(lo_cand, hi_cand, alpha)
