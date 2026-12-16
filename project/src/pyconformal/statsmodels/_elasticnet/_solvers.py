"""Pure-NumPy + optional Numba regularized regression solvers for ConformalElasticNet.

Includes:
- Exact SVD Ridge with analytical LOO-CV lambda selection (p <= n and p > n)
- Schur-complement simultaneous all-p Ridge nodewise residualization (1 SVD per fold)
- Column-contiguous active-set Coordinate Descent Elastic Net & Lasso with K-fold CV
- 2-Stage Adaptive Elastic Net & Adaptive Huber-ElasticNet
- Extended BIC (EBIC) sparse path selector & tiny-ridge refitter
"""
from __future__ import annotations

import numpy as np

from ._kernels import (
    cd_enet_adaptive_colmajor,
    cd_enet_colmajor,
    cd_enet_path_cv,
    cd_enet_weighted_colmajor,
)


def make_folds(n: int, n_folds: int, rng: np.random.Generator) -> np.ndarray:
    idx = rng.permutation(n)
    folds = np.empty(n, dtype=np.int64)
    for k in range(n_folds):
        folds[idx[k::n_folds]] = k
    return folds


def fit_ridge_loo(
    X: np.ndarray,
    y: np.ndarray,
    lam: float | None = None,
    lam_grid: np.ndarray | None = None,
):
    """Exact SVD Ridge with analytical LOO-CV lambda selection (fast for p <= n and p > n).

    Returns (beta, intercept, best_lam, U, s, Vt, x_mean, x_std, y_mean).
    """
    n, p = X.shape
    x_mean = X.mean(axis=0)
    y_mean = float(y.mean())
    Xc = X - x_mean
    yc = y - y_mean
    x_std = np.sqrt(np.mean(Xc * Xc, axis=0))
    x_std = np.where(x_std < 1e-12, 1.0, x_std)
    Xs = Xc / x_std

    U, s, Vt = np.linalg.svd(Xs, full_matrices=False)
    s2 = s * s
    Uty = U.T @ yc

    if lam is None:
        if lam_grid is None:
            smax = max(float(s2[0]) if s2.size else 1.0, 1e-6)
            lam_grid = np.geomspace(1e-4 * smax / n, 10.0 * smax / n, 30)
        best_lam = float(lam_grid[0])
        best_loo = np.inf
        U2 = U * U
        for cand in lam_grid:
            alpha = n * float(cand)
            filt = s2 / (s2 + alpha)
            yhat = U @ (filt * Uty)
            h_diag = 1.0 / n + U2 @ filt
            denom = np.maximum(1.0 - h_diag, 1e-6)
            loo_err = (yc - yhat) / denom
            loo_mse = float(np.mean(loo_err * loo_err))
            if loo_mse < best_loo:
                best_loo = loo_mse
                best_lam = float(cand)
    else:
        best_lam = float(lam)

    alpha = n * best_lam
    beta_s = Vt.T @ ((s / (s2 + alpha)) * Uty)
    beta = beta_s / x_std
    intercept = y_mean - float(x_mean @ beta)
    return beta, intercept, best_lam, U, s, Vt, x_mean, x_std, y_mean


def ridge_all_nodewise_residuals(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    s: np.ndarray,
    Vt: np.ndarray,
    x_mean: np.ndarray,
    x_std: np.ndarray,
    lam: float,
    features: np.ndarray,
) -> np.ndarray:
    """Simultaneous exact nodewise Ridge residuals for requested features via Schur complement.

    For G = Xs^T Xs + alpha I_p and Omega = G^{-1} = V diag(1/(s^2+alpha)) V^T + (1/alpha)(I - V V^T),
    the exact nodewise Ridge residual for column j is (Xs_va @ Omega[:, j]) / Omega[j, j], scaled by x_std[j].
    Computes all p features in ONE matrix product instead of p separate SVDs!
    """
    n_tr, p = X_tr.shape
    alpha = max(n_tr * float(lam), 1e-8)
    inv_alpha = 1.0 / alpha
    Xs_va = (X_va - x_mean) / x_std  # (n_va, p)

    # Omega = inv_alpha * I + V @ diag(1/(s^2 + alpha) - inv_alpha) @ V^T
    # Let d = 1/(s^2 + alpha) - inv_alpha (length k = min(n_tr, p))
    d = 1.0 / (s * s + alpha) - inv_alpha  # (k,)
    # Diagonal of Omega: omega_jj = inv_alpha + sum_m d_m * Vt[m, j]^2
    V_feat = Vt[:, features]  # (k, m_feat)
    omega_diag = inv_alpha + np.sum((d[:, None]) * (V_feat * V_feat), axis=0)  # (m_feat,)
    omega_diag = np.maximum(omega_diag, 1e-12)

    # (Xs_va @ Omega)[:, features] = inv_alpha * Xs_va[:, features] + (Xs_va @ V) @ (d[:, None] * V_feat)
    XV = Xs_va @ Vt.T  # (n_va, k)
    Z_s = inv_alpha * Xs_va[:, features] + XV @ (d[:, None] * V_feat)
    # Rescale back to original feature units
    return (Z_s / omega_diag[None, :]) * x_std[features][None, :]


def fit_enet_cv(
    X: np.ndarray,
    y: np.ndarray,
    l1_ratio: float = 0.5,
    n_folds: int = 5,
    n_lambdas: int = 16,
    lam: float | None = None,
    max_iter: int = 200,
    tol: float = 1e-4,
    fold_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    """Fit Elastic Net / Lasso / Ridge with K-fold CV or fixed lambda."""
    n, p = X.shape
    if l1_ratio <= 1e-12:
        beta, intercept, best_lam, *_ = fit_ridge_loo(X, y, lam=lam)
        return beta, intercept, best_lam

    x_mean = X.mean(axis=0)
    y_mean = float(y.mean())
    Xc = X - x_mean
    yc = np.ascontiguousarray(y - y_mean, dtype=np.float64)
    x_std = np.sqrt(np.mean(Xc * Xc, axis=0))
    x_std = np.where(x_std < 1e-12, 1.0, x_std)
    Xt = np.ascontiguousarray((Xc / x_std).T, dtype=np.float64)
    col_sq = np.sum(Xt * Xt, axis=1)
    y_scale = max(float(np.std(yc)), 1.0)

    if lam is None:
        lam_max = float(np.max(np.abs(Xt @ yc)) / (n * max(l1_ratio, 1e-3)))
        lam_max = max(lam_max, 1e-6)
        lam_min = lam_max * (0.015 if p > n else 0.003)
        lambdas = np.geomspace(lam_max, lam_min, n_lambdas).astype(np.float64)
        if fold_ids is None:
            fold_ids = (np.arange(n) % n_folds).astype(np.int64)
        _, best_idx = cd_enet_path_cv(
            Xt, yc, float(l1_ratio), lambdas, fold_ids, n_folds, min(max_iter, 100), tol * y_scale * 2.0
        )
        lam = float(lambdas[best_idx])

    beta_s = np.zeros(p, dtype=np.float64)
    r = yc.copy()
    cd_enet_colmajor(
        Xt, col_sq, beta_s, r, lam * l1_ratio, lam * (1.0 - l1_ratio), max_iter, tol * y_scale
    )
    beta = beta_s / x_std
    intercept = y_mean - float(x_mean @ beta)
    return beta, intercept, float(lam)


def fit_adaptive_enet(
    X: np.ndarray,
    y: np.ndarray,
    l1_ratio: float,
    lam: float,
    gamma: float = 1.0,
) -> tuple[np.ndarray, float]:
    """2-Stage Adaptive Elastic Net: eliminates shrinkage bias on strong signals while zeroing noise."""
    n, p = X.shape
    if l1_ratio <= 1e-12:
        beta, intercept, *_ = fit_ridge_loo(X, y)
        return beta, intercept

    x_mean = X.mean(axis=0)
    y_mean = float(y.mean())
    Xc = X - x_mean
    yc = np.ascontiguousarray(y - y_mean, dtype=np.float64)
    x_std = np.sqrt(np.mean(Xc * Xc, axis=0))
    x_std = np.where(x_std < 1e-12, 1.0, x_std)
    Xt = np.ascontiguousarray((Xc / x_std).T, dtype=np.float64)
    col_sq = np.sum(Xt * Xt, axis=1)
    y_scale = max(float(np.std(yc)), 1.0)
    tol = 1e-4 * y_scale

    beta1 = np.zeros(p, dtype=np.float64)
    r1 = yc.copy()
    cd_enet_colmajor(Xt, col_sq, beta1, r1, lam * l1_ratio, lam * (1.0 - l1_ratio), 150, tol)

    max_b = float(np.max(np.abs(beta1)))
    if max_b < 1e-10:
        return np.zeros(p, dtype=np.float64), y_mean

    tau = max(0.25 * max_b, 1e-4)
    w_l1 = np.clip(np.power(np.abs(beta1) / tau + 0.15, -gamma), 0.02, 5.0)
    pen_l1 = np.ascontiguousarray((lam * l1_ratio) * w_l1, dtype=np.float64)
    lam_l2_stage2 = 0.15 * lam * (1.0 - l1_ratio)

    beta2 = beta1.copy()
    r2 = yc - (beta2 @ Xt)
    cd_enet_adaptive_colmajor(Xt, col_sq, beta2, r2, pen_l1, lam_l2_stage2, 150, tol)

    beta = beta2 / x_std
    intercept = y_mean - float(x_mean @ beta)
    return beta, intercept


def fit_huber_adaptive_enet(
    X: np.ndarray,
    y: np.ndarray,
    l1_ratio: float,
    lam: float,
) -> tuple[np.ndarray, float]:
    """2-Stage Adaptive Huber-ElasticNet: immune to heavy tails and extreme outliers."""
    n, p = X.shape
    if l1_ratio <= 1e-12:
        y_med = float(np.median(y))
        mad0 = float(np.median(np.abs(y - y_med))) * 1.4826 + 1e-6
        y_clip = np.clip(y, y_med - 4.0 * mad0, y_med + 4.0 * mad0)
        beta, intercept, *_ = fit_ridge_loo(X, y_clip)
        return beta, intercept

    x_mean = X.mean(axis=0)
    Xc = X - x_mean
    x_std = np.sqrt(np.mean(Xc * Xc, axis=0))
    x_std = np.where(x_std < 1e-12, 1.0, x_std)
    Xt = np.ascontiguousarray((Xc / x_std).T, dtype=np.float64)

    y_med = float(np.median(y))
    yc = np.ascontiguousarray(y - y_med, dtype=np.float64)
    mad_y = float(np.median(np.abs(yc))) * 1.4826 + 1e-6
    y_win = np.clip(yc, -4.5 * mad_y, 4.5 * mad_y)

    b1, ic1 = fit_adaptive_enet(X, y_win + y_med, l1_ratio=l1_ratio, lam=lam)
    beta_s = (b1 * x_std).astype(np.float64)
    ic = float(ic1 + float(x_mean @ b1) - y_med)

    r = yc - ic - (beta_s @ Xt)
    mad_r = float(np.median(np.abs(r - np.median(r)))) * 1.4826 + 1e-6
    lam_h = min(lam, 0.5 * mad_r * np.sqrt(2.0 * np.log(max(p, 2)) / n) / max(l1_ratio, 0.25))
    max_b = max(float(np.max(np.abs(beta_s))), 1e-4)
    w_l1 = np.clip(np.power(np.abs(beta_s) / (0.25 * max_b) + 0.15, -1.0), 0.02, 5.0)

    inv_w = 1.0 / w_l1
    Xt_sc = np.ascontiguousarray(Xt * inv_w[:, None], dtype=np.float64)
    beta_sc = (beta_s * w_l1).astype(np.float64)

    for _ in range(5):
        r = yc - ic - (beta_sc @ Xt_sc)
        mad_r = float(np.median(np.abs(r - np.median(r)))) * 1.4826 + 1e-6
        delta = 1.345 * mad_r
        abs_r = np.abs(r)
        w = np.ascontiguousarray(
            np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-12)), dtype=np.float64
        )
        w_sum = float(np.sum(w))
        if w_sum > 1e-12:
            ic = float(np.sum(w * (yc - (beta_sc @ Xt_sc))) / w_sum)
        yw = np.ascontiguousarray(yc - ic, dtype=np.float64)
        beta_sc = cd_enet_weighted_colmajor(
            Xt_sc, yw, w, beta_sc, lam_h * l1_ratio, 0.15 * lam_h * (1.0 - l1_ratio), 120, 1e-4 * max(mad_r, 1.0)
        )

    beta_s = beta_sc * inv_w
    beta = beta_s / x_std
    intercept = y_med + ic - float(x_mean @ beta)
    return beta, intercept


def fit_enet_ebic(
    X: np.ndarray,
    y: np.ndarray,
    l1_ratio: float,
    gamma_ebic: float = 0.35,
) -> tuple[np.ndarray, float]:
    """Fast path-based Extended BIC (Chen & Chen 2008) Elastic Net selector (zero inner CV!)."""
    n, p = X.shape
    x_mean = X.mean(axis=0)
    y_mean = float(y.mean())
    Xc = X - x_mean
    yc = np.ascontiguousarray(y - y_mean, dtype=np.float64)
    x_std = np.sqrt(np.mean(Xc * Xc, axis=0))
    x_std = np.where(x_std < 1e-12, 1.0, x_std)
    Xt = np.ascontiguousarray((Xc / x_std).T, dtype=np.float64)
    col_sq = np.sum(Xt * Xt, axis=1)
    y_scale = max(float(np.std(yc)), 1.0)
    tol = 2e-4 * y_scale

    lam_max = float(np.max(np.abs(Xt @ yc)) / (n * max(l1_ratio, 1e-3)))
    lam_max = max(lam_max, 1e-6)
    lambdas = np.geomspace(lam_max, lam_max * 0.02, 18)

    beta_s = np.zeros(p, dtype=np.float64)
    r = yc.copy()
    best_ebic = np.inf
    best_beta_s = np.zeros(p, dtype=np.float64)
    log_n = np.log(max(n, 2))
    log_p = np.log(max(p, 2))

    for lam in lambdas:
        cd_enet_colmajor(Xt, col_sq, beta_s, r, float(lam) * l1_ratio, float(lam) * (1.0 - l1_ratio), 100, tol)
        k = int(np.sum(np.abs(beta_s) > 1e-8))
        if k > int(0.35 * n):
            break
        rss = max(float(np.dot(r, r)), 1e-12)
        ebic = n * np.log(rss / n) + k * log_n + 2.0 * gamma_ebic * k * log_p
        if ebic < best_ebic:
            best_ebic = ebic
            best_beta_s = beta_s.copy()

    beta = best_beta_s / x_std
    intercept = y_mean - float(x_mean @ beta)
    return beta, intercept


def refit_ols_tinyridge(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    tiny_ridge: float = 1e-4,
) -> np.ndarray:
    """Fast OLS/tiny-ridge refit on a parsimonious selected support."""
    n_tr = X_tr.shape[0]
    y_mean = float(np.mean(y_tr))
    k = X_tr.shape[1]
    if k == 0:
        return np.full(X_va.shape[0], y_mean, dtype=np.float64)
    x_mean = np.mean(X_tr, axis=0)
    Xc = X_tr - x_mean
    yc = y_tr - y_mean
    x_std = np.sqrt(np.mean(Xc * Xc, axis=0))
    x_std = np.where(x_std < 1e-12, 1.0, x_std)
    Xs = Xc / x_std
    G = Xs.T @ Xs + (n_tr * tiny_ridge) * np.eye(k)
    beta_s = np.linalg.solve(G, Xs.T @ yc)
    return y_mean + ((X_va - x_mean) / x_std) @ beta_s
