"""Compiled Numba kernels with 100% pure-NumPy fallbacks for ConformalElasticNet.

Every numerical kernel runs with pure NumPy out of the box and automatically
accelerates with single-core LLVM-compiled Numba when ``numba`` is installed
(``pip install conformal-elasticnet[fast]``).
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit as _njit

    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised in numpy-only CI job
    NUMBA_AVAILABLE = False

    def _njit(*args, **kwargs):
        def decorator(fn):
            return fn

        return decorator


# ---------------------------------------------------------------------------
# 1. Column-contiguous active-set Coordinate Descent kernels (Elastic Net)
# ---------------------------------------------------------------------------
@_njit(cache=True, fastmath=True)
def _soft_thresh(z: float, thresh: float) -> float:
    if z > thresh:
        return z - thresh
    if z < -thresh:
        return z + thresh
    return 0.0


@_njit(cache=True, fastmath=True)
def _cd_enet_colmajor_nb(
    Xt: np.ndarray,
    col_sq: np.ndarray,
    beta: np.ndarray,
    r: np.ndarray,
    lam_l1: float,
    lam_l2: float,
    max_iter: int,
    tol: float,
) -> None:
    p, n = Xt.shape
    inv_n = 1.0 / n
    active = np.zeros(p, dtype=np.uint8)
    n_act = 0
    for j in range(p):
        if beta[j] != 0.0:
            active[j] = 1
            n_act += 1

    for _ in range(max_iter):
        if n_act > 0:
            for _inner in range(max_iter):
                max_diff = 0.0
                for j in range(p):
                    if active[j] == 0:
                        continue
                    old_b = beta[j]
                    xj = Xt[j]
                    dot = 0.0
                    for i in range(n):
                        dot += xj[i] * r[i]
                    cs = col_sq[j]
                    z = dot * inv_n + (cs * inv_n) * old_b
                    denom = cs * inv_n + lam_l2
                    new_b = _soft_thresh(z, lam_l1) / denom if denom > 1e-15 else 0.0
                    diff = new_b - old_b
                    if diff != 0.0:
                        beta[j] = new_b
                        for i in range(n):
                            r[i] -= xj[i] * diff
                        ad = abs(diff)
                        if ad > max_diff:
                            max_diff = ad
                if max_diff < tol:
                    break

        kkt_viol = 0
        max_full = 0.0
        for j in range(p):
            old_b = beta[j]
            xj = Xt[j]
            dot = 0.0
            for i in range(n):
                dot += xj[i] * r[i]
            cs = col_sq[j]
            z = dot * inv_n + (cs * inv_n) * old_b
            if active[j] == 0:
                if abs(z) <= lam_l1:
                    continue
                denom = cs * inv_n + lam_l2
                new_b = _soft_thresh(z, lam_l1) / denom if denom > 1e-15 else 0.0
                if new_b != 0.0:
                    beta[j] = new_b
                    active[j] = 1
                    n_act += 1
                    kkt_viol += 1
                    for i in range(n):
                        r[i] -= xj[i] * new_b
                    if abs(new_b) > max_full:
                        max_full = abs(new_b)
            else:
                denom = cs * inv_n + lam_l2
                new_b = _soft_thresh(z, lam_l1) / denom if denom > 1e-15 else 0.0
                diff = new_b - old_b
                if diff != 0.0:
                    beta[j] = new_b
                    for i in range(n):
                        r[i] -= xj[i] * diff
                    if abs(diff) > max_full:
                        max_full = abs(diff)
        if kkt_viol == 0 and max_full < tol:
            break


def _cd_enet_colmajor_np(
    Xt: np.ndarray,
    col_sq: np.ndarray,
    beta: np.ndarray,
    r: np.ndarray,
    lam_l1: float,
    lam_l2: float,
    max_iter: int,
    tol: float,
) -> None:
    p, n = Xt.shape
    inv_n = 1.0 / n
    denom_all = col_sq * inv_n + lam_l2
    active = beta != 0.0

    for _ in range(max_iter):
        act_idx = np.flatnonzero(active)
        if act_idx.size > 0:
            for _inner in range(max_iter):
                max_diff = 0.0
                for j in act_idx:
                    old_b = beta[j]
                    xj = Xt[j]
                    z = float(np.dot(xj, r)) * inv_n + (col_sq[j] * inv_n) * old_b
                    d = denom_all[j]
                    if d <= 1e-15:
                        new_b = 0.0
                    elif z > lam_l1:
                        new_b = (z - lam_l1) / d
                    elif z < -lam_l1:
                        new_b = (z + lam_l1) / d
                    else:
                        new_b = 0.0
                    diff = new_b - old_b
                    if diff != 0.0:
                        beta[j] = new_b
                        r -= xj * diff
                        ad = abs(diff)
                        if ad > max_diff:
                            max_diff = ad
                if max_diff < tol:
                    break

        # Vectorized KKT gradient check
        grad = (Xt @ r) * inv_n + (col_sq * inv_n) * beta
        kkt_viol = False
        max_full = 0.0
        for j in range(p):
            if not active[j]:
                if abs(grad[j]) <= lam_l1:
                    continue
                old_b = 0.0
                xj = Xt[j]
                z = float(np.dot(xj, r)) * inv_n
                if abs(z) <= lam_l1:
                    continue
                d = denom_all[j]
                new_b = ((z - lam_l1) if z > lam_l1 else (z + lam_l1)) / d if d > 1e-15 else 0.0
                if new_b != 0.0:
                    beta[j] = new_b
                    active[j] = True
                    kkt_viol = True
                    r -= xj * new_b
                    max_full = max(max_full, abs(new_b))
            else:
                old_b = beta[j]
                xj = Xt[j]
                z = float(np.dot(xj, r)) * inv_n + (col_sq[j] * inv_n) * old_b
                d = denom_all[j]
                if d <= 1e-15:
                    new_b = 0.0
                elif z > lam_l1:
                    new_b = (z - lam_l1) / d
                elif z < -lam_l1:
                    new_b = (z + lam_l1) / d
                else:
                    new_b = 0.0
                diff = new_b - old_b
                if diff != 0.0:
                    beta[j] = new_b
                    r -= xj * diff
                    max_full = max(max_full, abs(diff))
        if (not kkt_viol) and max_full < tol:
            break


def cd_enet_colmajor(
    Xt: np.ndarray,
    col_sq: np.ndarray,
    beta: np.ndarray,
    r: np.ndarray,
    lam_l1: float,
    lam_l2: float,
    max_iter: int = 200,
    tol: float = 1e-4,
) -> None:
    if NUMBA_AVAILABLE:
        _cd_enet_colmajor_nb(Xt, col_sq, beta, r, lam_l1, lam_l2, max_iter, tol)
    else:
        _cd_enet_colmajor_np(Xt, col_sq, beta, r, lam_l1, lam_l2, max_iter, tol)


@_njit(cache=True, fastmath=True)
def _cd_enet_adaptive_colmajor_nb(
    Xt: np.ndarray,
    col_sq: np.ndarray,
    beta: np.ndarray,
    r: np.ndarray,
    pen_l1: np.ndarray,
    lam_l2: float,
    max_iter: int,
    tol: float,
) -> None:
    p, n = Xt.shape
    inv_n = 1.0 / n
    active = np.zeros(p, dtype=np.uint8)
    n_act = 0
    for j in range(p):
        if beta[j] != 0.0:
            active[j] = 1
            n_act += 1

    for _ in range(max_iter):
        if n_act > 0:
            for _inner in range(max_iter):
                max_diff = 0.0
                for j in range(p):
                    if active[j] == 0:
                        continue
                    old_b = beta[j]
                    xj = Xt[j]
                    dot = 0.0
                    for i in range(n):
                        dot += xj[i] * r[i]
                    cs = col_sq[j]
                    z = dot * inv_n + (cs * inv_n) * old_b
                    denom = cs * inv_n + lam_l2
                    new_b = _soft_thresh(z, pen_l1[j]) / denom if denom > 1e-15 else 0.0
                    diff = new_b - old_b
                    if diff != 0.0:
                        beta[j] = new_b
                        for i in range(n):
                            r[i] -= xj[i] * diff
                        ad = abs(diff)
                        if ad > max_diff:
                            max_diff = ad
                if max_diff < tol:
                    break

        kkt_viol = 0
        max_full = 0.0
        for j in range(p):
            old_b = beta[j]
            xj = Xt[j]
            dot = 0.0
            for i in range(n):
                dot += xj[i] * r[i]
            cs = col_sq[j]
            z = dot * inv_n + (cs * inv_n) * old_b
            pl1 = pen_l1[j]
            if active[j] == 0:
                if abs(z) <= pl1:
                    continue
                denom = cs * inv_n + lam_l2
                new_b = _soft_thresh(z, pl1) / denom if denom > 1e-15 else 0.0
                if new_b != 0.0:
                    beta[j] = new_b
                    active[j] = 1
                    n_act += 1
                    kkt_viol += 1
                    for i in range(n):
                        r[i] -= xj[i] * new_b
                    if abs(new_b) > max_full:
                        max_full = abs(new_b)
            else:
                denom = cs * inv_n + lam_l2
                new_b = _soft_thresh(z, pl1) / denom if denom > 1e-15 else 0.0
                diff = new_b - old_b
                if diff != 0.0:
                    beta[j] = new_b
                    for i in range(n):
                        r[i] -= xj[i] * diff
                    if abs(diff) > max_full:
                        max_full = abs(diff)
        if kkt_viol == 0 and max_full < tol:
            break


def _cd_enet_adaptive_colmajor_np(
    Xt: np.ndarray,
    col_sq: np.ndarray,
    beta: np.ndarray,
    r: np.ndarray,
    pen_l1: np.ndarray,
    lam_l2: float,
    max_iter: int,
    tol: float,
) -> None:
    p, n = Xt.shape
    inv_n = 1.0 / n
    denom_all = col_sq * inv_n + lam_l2
    active = beta != 0.0

    for _ in range(max_iter):
        act_idx = np.flatnonzero(active)
        if act_idx.size > 0:
            for _inner in range(max_iter):
                max_diff = 0.0
                for j in act_idx:
                    old_b = beta[j]
                    xj = Xt[j]
                    pl1 = pen_l1[j]
                    z = float(np.dot(xj, r)) * inv_n + (col_sq[j] * inv_n) * old_b
                    d = denom_all[j]
                    if d <= 1e-15:
                        new_b = 0.0
                    elif z > pl1:
                        new_b = (z - pl1) / d
                    elif z < -pl1:
                        new_b = (z + pl1) / d
                    else:
                        new_b = 0.0
                    diff = new_b - old_b
                    if diff != 0.0:
                        beta[j] = new_b
                        r -= xj * diff
                        max_diff = max(max_diff, abs(diff))
                if max_diff < tol:
                    break

        grad = (Xt @ r) * inv_n + (col_sq * inv_n) * beta
        kkt_viol = False
        max_full = 0.0
        for j in range(p):
            pl1 = pen_l1[j]
            if not active[j]:
                if abs(grad[j]) <= pl1:
                    continue
                xj = Xt[j]
                z = float(np.dot(xj, r)) * inv_n
                if abs(z) <= pl1:
                    continue
                d = denom_all[j]
                new_b = ((z - pl1) if z > pl1 else (z + pl1)) / d if d > 1e-15 else 0.0
                if new_b != 0.0:
                    beta[j] = new_b
                    active[j] = True
                    kkt_viol = True
                    r -= xj * new_b
                    max_full = max(max_full, abs(new_b))
            else:
                old_b = beta[j]
                xj = Xt[j]
                z = float(np.dot(xj, r)) * inv_n + (col_sq[j] * inv_n) * old_b
                d = denom_all[j]
                if d <= 1e-15:
                    new_b = 0.0
                elif z > pl1:
                    new_b = (z - pl1) / d
                elif z < -pl1:
                    new_b = (z + pl1) / d
                else:
                    new_b = 0.0
                diff = new_b - old_b
                if diff != 0.0:
                    beta[j] = new_b
                    r -= xj * diff
                    max_full = max(max_full, abs(diff))
        if (not kkt_viol) and max_full < tol:
            break


def cd_enet_adaptive_colmajor(
    Xt: np.ndarray,
    col_sq: np.ndarray,
    beta: np.ndarray,
    r: np.ndarray,
    pen_l1: np.ndarray,
    lam_l2: float,
    max_iter: int = 150,
    tol: float = 1e-4,
) -> None:
    if NUMBA_AVAILABLE:
        _cd_enet_adaptive_colmajor_nb(Xt, col_sq, beta, r, pen_l1, lam_l2, max_iter, tol)
    else:
        _cd_enet_adaptive_colmajor_np(Xt, col_sq, beta, r, pen_l1, lam_l2, max_iter, tol)


@_njit(cache=True, fastmath=True)
def _cd_enet_weighted_colmajor_nb(
    Xt: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    beta: np.ndarray,
    lam_l1: float,
    lam_l2: float,
    max_iter: int,
    tol: float,
) -> np.ndarray:
    p, n = Xt.shape
    inv_n = 1.0 / n
    w_col_sq = np.empty(p, dtype=np.float64)
    for j in range(p):
        xj = Xt[j]
        s = 0.0
        for i in range(n):
            v = xj[i]
            s += w[i] * v * v
        w_col_sq[j] = s

    r = y.copy()
    active = np.zeros(p, dtype=np.uint8)
    n_act = 0
    for j in range(p):
        bj = beta[j]
        if bj != 0.0:
            active[j] = 1
            n_act += 1
            xj = Xt[j]
            for i in range(n):
                r[i] -= xj[i] * bj

    for _ in range(max_iter):
        if n_act > 0:
            for _inner in range(max_iter):
                max_diff = 0.0
                for j in range(p):
                    if active[j] == 0:
                        continue
                    old_b = beta[j]
                    xj = Xt[j]
                    dot = 0.0
                    for i in range(n):
                        dot += w[i] * xj[i] * r[i]
                    cs = w_col_sq[j]
                    z = dot * inv_n + (cs * inv_n) * old_b
                    denom = cs * inv_n + lam_l2
                    new_b = _soft_thresh(z, lam_l1) / denom if denom > 1e-15 else 0.0
                    diff = new_b - old_b
                    if diff != 0.0:
                        beta[j] = new_b
                        for i in range(n):
                            r[i] -= xj[i] * diff
                        if abs(diff) > max_diff:
                            max_diff = abs(diff)
                if max_diff < tol:
                    break

        kkt_viol = 0
        max_full = 0.0
        for j in range(p):
            old_b = beta[j]
            xj = Xt[j]
            dot = 0.0
            for i in range(n):
                dot += w[i] * xj[i] * r[i]
            cs = w_col_sq[j]
            z = dot * inv_n + (cs * inv_n) * old_b
            if active[j] == 0:
                if abs(z) <= lam_l1:
                    continue
                denom = cs * inv_n + lam_l2
                new_b = _soft_thresh(z, lam_l1) / denom if denom > 1e-15 else 0.0
                if new_b != 0.0:
                    beta[j] = new_b
                    active[j] = 1
                    n_act += 1
                    kkt_viol += 1
                    for i in range(n):
                        r[i] -= xj[i] * new_b
                    if abs(new_b) > max_full:
                        max_full = abs(new_b)
            else:
                denom = cs * inv_n + lam_l2
                new_b = _soft_thresh(z, lam_l1) / denom if denom > 1e-15 else 0.0
                diff = new_b - old_b
                if diff != 0.0:
                    beta[j] = new_b
                    for i in range(n):
                        r[i] -= xj[i] * diff
                    if abs(diff) > max_full:
                        max_full = abs(diff)
        if kkt_viol == 0 and max_full < tol:
            break
    return beta


def _cd_enet_weighted_colmajor_np(
    Xt: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    beta: np.ndarray,
    lam_l1: float,
    lam_l2: float,
    max_iter: int,
    tol: float,
) -> np.ndarray:
    p, n = Xt.shape
    inv_n = 1.0 / n
    w_col_sq = (Xt * Xt) @ w
    denom_all = w_col_sq * inv_n + lam_l2
    r = y - (beta @ Xt)
    active = beta != 0.0

    for _ in range(max_iter):
        act_idx = np.flatnonzero(active)
        if act_idx.size > 0:
            for _inner in range(max_iter):
                max_diff = 0.0
                wr = w * r
                for j in act_idx:
                    old_b = beta[j]
                    xj = Xt[j]
                    z = float(np.dot(xj, wr)) * inv_n + (w_col_sq[j] * inv_n) * old_b
                    d = denom_all[j]
                    if d <= 1e-15:
                        new_b = 0.0
                    elif z > lam_l1:
                        new_b = (z - lam_l1) / d
                    elif z < -lam_l1:
                        new_b = (z + lam_l1) / d
                    else:
                        new_b = 0.0
                    diff = new_b - old_b
                    if diff != 0.0:
                        beta[j] = new_b
                        r -= xj * diff
                        wr = w * r
                        max_diff = max(max_diff, abs(diff))
                if max_diff < tol:
                    break

        grad = (Xt @ (w * r)) * inv_n + (w_col_sq * inv_n) * beta
        kkt_viol = False
        max_full = 0.0
        for j in range(p):
            if not active[j]:
                if abs(grad[j]) <= lam_l1:
                    continue
                xj = Xt[j]
                z = float(np.dot(xj, w * r)) * inv_n
                if abs(z) <= lam_l1:
                    continue
                d = denom_all[j]
                new_b = ((z - lam_l1) if z > lam_l1 else (z + lam_l1)) / d if d > 1e-15 else 0.0
                if new_b != 0.0:
                    beta[j] = new_b
                    active[j] = True
                    kkt_viol = True
                    r -= xj * new_b
                    max_full = max(max_full, abs(new_b))
            else:
                old_b = beta[j]
                xj = Xt[j]
                z = float(np.dot(xj, w * r)) * inv_n + (w_col_sq[j] * inv_n) * old_b
                d = denom_all[j]
                if d <= 1e-15:
                    new_b = 0.0
                elif z > lam_l1:
                    new_b = (z - lam_l1) / d
                elif z < -lam_l1:
                    new_b = (z + lam_l1) / d
                else:
                    new_b = 0.0
                diff = new_b - old_b
                if diff != 0.0:
                    beta[j] = new_b
                    r -= xj * diff
                    max_full = max(max_full, abs(diff))
        if (not kkt_viol) and max_full < tol:
            break
    return beta


def cd_enet_weighted_colmajor(
    Xt: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    beta: np.ndarray,
    lam_l1: float,
    lam_l2: float,
    max_iter: int = 120,
    tol: float = 1e-4,
) -> np.ndarray:
    if NUMBA_AVAILABLE:
        return _cd_enet_weighted_colmajor_nb(Xt, y, w, beta, lam_l1, lam_l2, max_iter, tol)
    return _cd_enet_weighted_colmajor_np(Xt, y, w, beta, lam_l1, lam_l2, max_iter, tol)


@_njit(cache=True, fastmath=True)
def _cd_enet_path_cv_nb(
    Xt_all: np.ndarray,
    y_all: np.ndarray,
    l1_ratio: float,
    lambdas: np.ndarray,
    fold_ids: np.ndarray,
    n_folds: int,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, int]:
    p, n = Xt_all.shape
    n_lam = lambdas.shape[0]
    cv_mse = np.zeros(n_lam, dtype=np.float64)

    for k in range(n_folds):
        n_tr = 0
        n_va = 0
        for i in range(n):
            if fold_ids[i] == k:
                n_va += 1
            else:
                n_tr += 1

        Xt_tr = np.empty((p, n_tr), dtype=np.float64)
        Xt_va = np.empty((p, n_va), dtype=np.float64)
        y_tr = np.empty(n_tr, dtype=np.float64)
        y_va = np.empty(n_va, dtype=np.float64)
        tr_idx = np.empty(n_tr, dtype=np.int64)
        va_idx = np.empty(n_va, dtype=np.int64)

        it = 0
        iv = 0
        for i in range(n):
            if fold_ids[i] == k:
                va_idx[iv] = i
                y_va[iv] = y_all[i]
                iv += 1
            else:
                tr_idx[it] = i
                y_tr[it] = y_all[i]
                it += 1

        y_mean = 0.0
        for i in range(n_tr):
            y_mean += y_tr[i]
        y_mean /= n_tr
        for i in range(n_tr):
            y_tr[i] -= y_mean

        col_sq = np.empty(p, dtype=np.float64)
        for j in range(p):
            row = Xt_all[j]
            m = 0.0
            for t in range(n_tr):
                m += row[tr_idx[t]]
            m /= n_tr
            s2 = 0.0
            for t in range(n_tr):
                v = row[tr_idx[t]] - m
                Xt_tr[j, t] = v
                s2 += v * v
            col_sq[j] = s2
            for t in range(n_va):
                Xt_va[j, t] = row[va_idx[t]] - m

        beta = np.zeros(p, dtype=np.float64)
        r = y_tr.copy()
        pred = np.empty(n_va, dtype=np.float64)

        for li in range(n_lam):
            lam = lambdas[li]
            _cd_enet_colmajor_nb(
                Xt_tr, col_sq, beta, r, lam * l1_ratio, lam * (1.0 - l1_ratio), max_iter, tol
            )
            for i in range(n_va):
                pred[i] = y_mean
            for j in range(p):
                bj = beta[j]
                if bj != 0.0:
                    xv = Xt_va[j]
                    for i in range(n_va):
                        pred[i] += xv[i] * bj
            err2 = 0.0
            for i in range(n_va):
                d = y_va[i] - pred[i]
                err2 += d * d
            cv_mse[li] += err2 / n

    best_idx = 0
    best_val = cv_mse[0]
    for li in range(1, n_lam):
        if cv_mse[li] < best_val:
            best_val = cv_mse[li]
            best_idx = li
    return cv_mse, best_idx


def _cd_enet_path_cv_np(
    Xt_all: np.ndarray,
    y_all: np.ndarray,
    l1_ratio: float,
    lambdas: np.ndarray,
    fold_ids: np.ndarray,
    n_folds: int,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, int]:
    p, n = Xt_all.shape
    n_lam = lambdas.shape[0]
    cv_mse = np.zeros(n_lam, dtype=np.float64)

    for k in range(n_folds):
        va = fold_ids == k
        tr = ~va
        Xt_tr = Xt_all[:, tr]
        Xt_va = Xt_all[:, va]
        y_tr = y_all[tr]
        y_va = y_all[va]

        y_mean = float(np.mean(y_tr))
        y_tr_c = y_tr - y_mean
        x_mean = np.mean(Xt_tr, axis=1, keepdims=True)
        Xt_tr_c = np.ascontiguousarray(Xt_tr - x_mean)
        Xt_va_c = np.ascontiguousarray(Xt_va - x_mean)
        col_sq = np.sum(Xt_tr_c * Xt_tr_c, axis=1)

        beta = np.zeros(p, dtype=np.float64)
        r = y_tr_c.copy()
        for li in range(n_lam):
            lam = float(lambdas[li])
            _cd_enet_colmajor_np(
                Xt_tr_c, col_sq, beta, r, lam * l1_ratio, lam * (1.0 - l1_ratio), max_iter, tol
            )
            pred = y_mean + (beta @ Xt_va_c)
            d = y_va - pred
            cv_mse[li] += float(np.dot(d, d)) / n

    best_idx = int(np.argmin(cv_mse))
    return cv_mse, best_idx


def cd_enet_path_cv(
    Xt_all: np.ndarray,
    y_all: np.ndarray,
    l1_ratio: float,
    lambdas: np.ndarray,
    fold_ids: np.ndarray,
    n_folds: int,
    max_iter: int = 100,
    tol: float = 2e-4,
) -> tuple[np.ndarray, int]:
    if NUMBA_AVAILABLE:
        return _cd_enet_path_cv_nb(Xt_all, y_all, l1_ratio, lambdas, fold_ids, n_folds, max_iter, tol)
    return _cd_enet_path_cv_np(Xt_all, y_all, l1_ratio, lambdas, fold_ids, n_folds, max_iter, tol)


# ---------------------------------------------------------------------------
# 2. Exact O(B) Null-Restricted HC4 Wild Randomization Inversion
# ---------------------------------------------------------------------------
@_njit(cache=True, fastmath=True)
def _wild_precompute_nb(
    z: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    d: np.ndarray,
    W: np.ndarray,
):
    B, n = W.shape
    N0 = np.zeros(B, dtype=np.float64)
    N1 = np.zeros(B, dtype=np.float64)
    S0 = np.zeros(B, dtype=np.float64)
    S1 = np.zeros(B, dtype=np.float64)
    S2 = np.zeros(B, dtype=np.float64)
    C0 = np.zeros(B, dtype=np.float64)
    C1 = np.zeros(B, dtype=np.float64)

    a0 = np.empty(n, dtype=np.float64)
    a1 = np.empty(n, dtype=np.float64)
    s0_v = np.empty(n, dtype=np.float64)
    s1_v = np.empty(n, dtype=np.float64)
    s2_v = np.empty(n, dtype=np.float64)
    c0_v = np.empty(n, dtype=np.float64)
    c1_v = np.empty(n, dtype=np.float64)

    D_xx = 0.0
    for i in range(n):
        zi = z[i]
        xi = x[i]
        yi = y[i]
        di = d[i]
        di2 = di * di
        zi2 = zi * zi
        a0[i] = zi * di * yi
        a1[i] = zi * di * xi
        z2d4 = zi2 * di2 * di2
        s0_v[i] = z2d4 * yi * yi
        s1_v[i] = z2d4 * yi * xi
        s2_v[i] = z2d4 * xi * xi
        z2d3 = zi2 * di2 * di
        c0_v[i] = z2d3 * xi * yi
        c1_v[i] = z2d3 * xi * xi
        D_xx += zi2 * di2 * xi * xi

    for b in range(B):
        n0 = 0.0
        n1 = 0.0
        q0 = 0.0
        q1 = 0.0
        q2 = 0.0
        r0 = 0.0
        r1 = 0.0
        for i in range(n):
            w = W[b, i]
            w2 = w * w
            n0 += w * a0[i]
            n1 += w * a1[i]
            q0 += w2 * s0_v[i]
            q1 += w2 * s1_v[i]
            q2 += w2 * s2_v[i]
            r0 += w * c0_v[i]
            r1 += w * c1_v[i]
        N0[b] = n0
        N1[b] = n1
        S0[b] = q0
        S1[b] = q1
        S2[b] = q2
        C0[b] = r0
        C1[b] = r1
    return N0, N1, S0, S1, S2, C0, C1, D_xx


def _wild_precompute_blas(
    z: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    d: np.ndarray,
    W: np.ndarray,
):
    d2 = d * d
    z2 = z * z
    zd = z * d
    z2d4 = z2 * d2 * d2
    z2d3 = z2 * d2 * d
    # Pack 4 linear projections into one GEMM (W @ M1) and 3 quadratic into one GEMM (W2 @ M2)
    M1 = np.column_stack([zd * y, zd * x, z2d3 * x * y, z2d3 * x * x])
    P1 = W @ M1
    M2 = np.column_stack([z2d4 * y * y, z2d4 * y * x, z2d4 * x * x])
    P2 = (W * W) @ M2
    D_xx = float(np.sum(z2 * d2 * x * x))
    return (
        np.ascontiguousarray(P1[:, 0]),
        np.ascontiguousarray(P1[:, 1]),
        np.ascontiguousarray(P2[:, 0]),
        np.ascontiguousarray(P2[:, 1]),
        np.ascontiguousarray(P2[:, 2]),
        np.ascontiguousarray(P1[:, 2]),
        np.ascontiguousarray(P1[:, 3]),
        D_xx,
    )


def wild_precompute(
    z: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    d: np.ndarray,
    W: np.ndarray,
):
    # BLAS DGEMM wins for large n >= 2048 or when Numba is unavailable
    if (not NUMBA_AVAILABLE) or (z.shape[0] >= 2048):
        return _wild_precompute_blas(z, x, y, d, W)
    return _wild_precompute_nb(z, x, y, d, W)


@_njit(cache=True, fastmath=True)
def _wild_pval_at_beta_nb(
    beta0: float,
    beta_hat: float,
    zx: float,
    obs_den: float,
    N0: np.ndarray,
    N1: np.ndarray,
    S0: np.ndarray,
    S1: np.ndarray,
    S2: np.ndarray,
    C0: np.ndarray,
    C1: np.ndarray,
    D_xx: float,
) -> float:
    t_obs = abs((beta_hat - beta0) * zx) / obs_den
    t_obs2 = t_obs * t_obs
    B = N0.shape[0]
    inv_zx = 1.0 / zx
    b0_2 = beta0 * beta0
    two_b0 = 2.0 * beta0
    ge = 0
    for b in range(B):
        num = N0[b] - beta0 * N1[b]
        cb = num * inv_zx
        vv = S0[b] - two_b0 * S1[b] + b0_2 * S2[b]
        xv = C0[b] - beta0 * C1[b]
        den2 = vv - 2.0 * cb * xv + cb * cb * D_xx
        if den2 < 1e-24:
            den2 = 1e-24
        # Exact sqrt-free comparison: |num|/sqrt(den2) >= t_obs <=> num^2 >= t_obs^2 * den2
        if num * num >= t_obs2 * den2 * (1.0 - 1e-12):
            ge += 1
    return (ge + 1.0) / (B + 1.0)


def _wild_pval_at_beta_np(
    beta0: float,
    beta_hat: float,
    zx: float,
    obs_den: float,
    N0: np.ndarray,
    N1: np.ndarray,
    S0: np.ndarray,
    S1: np.ndarray,
    S2: np.ndarray,
    C0: np.ndarray,
    C1: np.ndarray,
    D_xx: float,
) -> float:
    t_obs = abs((beta_hat - beta0) * zx) / obs_den
    t_obs2 = t_obs * t_obs
    num = N0 - beta0 * N1
    cb = num / zx
    vv = S0 - 2.0 * beta0 * S1 + (beta0 * beta0) * S2
    xv = C0 - beta0 * C1
    den2 = np.maximum(vv - 2.0 * cb * xv + (cb * cb) * D_xx, 1e-24)
    ge = int(np.sum((num * num) >= t_obs2 * den2 * (1.0 - 1e-12)))
    return (ge + 1.0) / (N0.shape[0] + 1.0)


def wild_pval_at_beta(
    beta0: float,
    beta_hat: float,
    zx: float,
    obs_den: float,
    N0: np.ndarray,
    N1: np.ndarray,
    S0: np.ndarray,
    S1: np.ndarray,
    S2: np.ndarray,
    C0: np.ndarray,
    C1: np.ndarray,
    D_xx: float,
) -> float:
    if NUMBA_AVAILABLE:
        return _wild_pval_at_beta_nb(beta0, beta_hat, zx, obs_den, N0, N1, S0, S1, S2, C0, C1, D_xx)
    return _wild_pval_at_beta_np(beta0, beta_hat, zx, obs_den, N0, N1, S0, S1, S2, C0, C1, D_xx)


@_njit(cache=True, fastmath=True)
def _invert_wild_ci_nb(
    beta_hat: float,
    se_init: float,
    zx: float,
    obs_den: float,
    N0: np.ndarray,
    N1: np.ndarray,
    S0: np.ndarray,
    S1: np.ndarray,
    S2: np.ndarray,
    C0: np.ndarray,
    C1: np.ndarray,
    D_xx: float,
    alpha: float,
) -> tuple[float, float]:
    step = max(se_init, 1e-6)
    lo_r = beta_hat
    hi_r = beta_hat + 2.0 * step
    for _ in range(30):
        p = _wild_pval_at_beta_nb(hi_r, beta_hat, zx, obs_den, N0, N1, S0, S1, S2, C0, C1, D_xx)
        if p < alpha:
            break
        lo_r = hi_r
        hi_r = beta_hat + 2.0 * (hi_r - beta_hat)
    for _ in range(36):
        mid = 0.5 * (lo_r + hi_r)
        p = _wild_pval_at_beta_nb(mid, beta_hat, zx, obs_den, N0, N1, S0, S1, S2, C0, C1, D_xx)
        if p >= alpha:
            lo_r = mid
        else:
            hi_r = mid
    upper = hi_r

    hi_l = beta_hat
    lo_l = beta_hat - 2.0 * step
    for _ in range(30):
        p = _wild_pval_at_beta_nb(lo_l, beta_hat, zx, obs_den, N0, N1, S0, S1, S2, C0, C1, D_xx)
        if p < alpha:
            break
        hi_l = lo_l
        lo_l = beta_hat - 2.0 * (beta_hat - lo_l)
    for _ in range(36):
        mid = 0.5 * (lo_l + hi_l)
        p = _wild_pval_at_beta_nb(mid, beta_hat, zx, obs_den, N0, N1, S0, S1, S2, C0, C1, D_xx)
        if p >= alpha:
            hi_l = mid
        else:
            lo_l = mid
    lower = lo_l
    return lower, upper


def invert_wild_ci(
    beta_hat: float,
    se_init: float,
    zx: float,
    obs_den: float,
    N0: np.ndarray,
    N1: np.ndarray,
    S0: np.ndarray,
    S1: np.ndarray,
    S2: np.ndarray,
    C0: np.ndarray,
    C1: np.ndarray,
    D_xx: float,
    alpha: float,
) -> tuple[float, float]:
    if NUMBA_AVAILABLE:
        return _invert_wild_ci_nb(
            beta_hat, se_init, zx, obs_den, N0, N1, S0, S1, S2, C0, C1, D_xx, alpha
        )
    step = max(se_init, 1e-6)
    lo_r = beta_hat
    hi_r = beta_hat + 2.0 * step
    for _ in range(30):
        if _wild_pval_at_beta_np(hi_r, beta_hat, zx, obs_den, N0, N1, S0, S1, S2, C0, C1, D_xx) < alpha:
            break
        lo_r = hi_r
        hi_r = beta_hat + 2.0 * (hi_r - beta_hat)
    for _ in range(36):
        mid = 0.5 * (lo_r + hi_r)
        if _wild_pval_at_beta_np(mid, beta_hat, zx, obs_den, N0, N1, S0, S1, S2, C0, C1, D_xx) >= alpha:
            lo_r = mid
        else:
            hi_r = mid
    upper = hi_r

    hi_l = beta_hat
    lo_l = beta_hat - 2.0 * step
    for _ in range(30):
        if _wild_pval_at_beta_np(lo_l, beta_hat, zx, obs_den, N0, N1, S0, S1, S2, C0, C1, D_xx) < alpha:
            break
        hi_l = lo_l
        lo_l = beta_hat - 2.0 * (beta_hat - lo_l)
    for _ in range(36):
        mid = 0.5 * (lo_l + hi_l)
        if _wild_pval_at_beta_np(mid, beta_hat, zx, obs_den, N0, N1, S0, S1, S2, C0, C1, D_xx) >= alpha:
            hi_l = mid
        else:
            lo_l = mid
    return lo_l, upper


# ---------------------------------------------------------------------------
# 3. Conformal Rank Studentized Permutation kernels
# ---------------------------------------------------------------------------
@_njit(cache=True, fastmath=True)
def _rank_perm_pval_nb(z: np.ndarray, e: np.ndarray, perms: np.ndarray) -> float:
    n = z.shape[0]
    B = perms.shape[0]
    order = np.argsort(e)
    r = np.empty(n, dtype=np.float64)
    half = 0.5 * (n - 1.0)
    for idx in range(n):
        r[order[idx]] = idx - half

    zm = 0.0
    for i in range(n):
        zm += z[i]
    zm /= n
    zc = np.empty(n, dtype=np.float64)
    for i in range(n):
        zc[i] = z[i] - zm

    obs_num = 0.0
    obs_den2 = 0.0
    for i in range(n):
        v = zc[i] * r[i]
        obs_num += v
        obs_den2 += v * v
    if obs_den2 < 1e-24:
        return 1.0
    t_obs = abs(obs_num) / np.sqrt(obs_den2)

    ge = 0
    for b in range(B):
        p_num = 0.0
        p_den2 = 0.0
        for i in range(n):
            v = zc[i] * r[perms[b, i]]
            p_num += v
            p_den2 += v * v
        if p_den2 < 1e-24:
            p_den2 = 1e-24
        tb = abs(p_num) / np.sqrt(p_den2)
        if tb >= t_obs - 1e-12:
            ge += 1
    return (ge + 1.0) / (B + 1.0)


def _rank_perm_pval_np(z: np.ndarray, e: np.ndarray, perms: np.ndarray) -> float:
    n = z.shape[0]
    order = np.argsort(e)
    r = np.empty(n, dtype=np.float64)
    r[order] = np.arange(n, dtype=np.float64) - 0.5 * (n - 1.0)
    zc = z - np.mean(z)
    obs_v = zc * r
    obs_den2 = float(np.dot(obs_v, obs_v))
    if obs_den2 < 1e-24:
        return 1.0
    t_obs = abs(float(np.sum(obs_v))) / np.sqrt(obs_den2)

    r_perm = r[perms]  # (B, n)
    v_perm = r_perm * zc[None, :]
    p_num = np.abs(np.sum(v_perm, axis=1))
    p_den = np.sqrt(np.maximum(np.sum(v_perm * v_perm, axis=1), 1e-24))
    ge = int(np.sum((p_num / p_den) >= t_obs - 1e-12))
    return (ge + 1.0) / (perms.shape[0] + 1.0)


def rank_perm_pval(z: np.ndarray, e: np.ndarray, perms: np.ndarray) -> float:
    if NUMBA_AVAILABLE:
        return _rank_perm_pval_nb(z, e, perms)
    return _rank_perm_pval_np(z, e, perms)


@_njit(cache=True, fastmath=True)
def _rank_score_signed_nb(z: np.ndarray, y: np.ndarray, x: np.ndarray, beta0: float) -> float:
    n = z.shape[0]
    e = np.empty(n, dtype=np.float64)
    for i in range(n):
        e[i] = y[i] - beta0 * x[i]
    order = np.argsort(e)
    r = np.empty(n, dtype=np.float64)
    half = 0.5 * (n - 1.0)
    for idx in range(n):
        r[order[idx]] = idx - half
    zm = 0.0
    for i in range(n):
        zm += z[i]
    zm /= n
    s = 0.0
    for i in range(n):
        s += (z[i] - zm) * r[i]
    return s


def rank_score_signed(z: np.ndarray, y: np.ndarray, x: np.ndarray, beta0: float) -> float:
    if NUMBA_AVAILABLE:
        return _rank_score_signed_nb(z, y, x, beta0)
    e = y - beta0 * x
    n = z.shape[0]
    order = np.argsort(e)
    r = np.empty(n, dtype=np.float64)
    r[order] = np.arange(n, dtype=np.float64) - 0.5 * (n - 1.0)
    return float(np.dot(z - np.mean(z), r))


# ---------------------------------------------------------------------------
# 4. Exact Burnaev-Vovk Full Conformal Sweep-Line for Ridge Regression
# ---------------------------------------------------------------------------
@_njit(cache=True, fastmath=True)
def _full_cp_ridge_sweep_nb(
    a_i: np.ndarray,
    b_i: np.ndarray,
    a_new: float,
    b_new: float,
    max_strictly_less: int,
    fallback: float,
) -> tuple[float, float]:
    """Exact O(n log n) sweep-line for Burnaev-Vovk Full Conformal Prediction.

    For each i=0..n-1, solves the quadratic inequality |a_i + b_i y| < |a_new + b_new y|
    to construct exact interval events, then sweeps in O(n log n) with ZERO O(n^2) matrix!
    """
    n = a_i.shape[0]
    # Maximum 2 events per training point (at most 2n endpoints)
    ev_x = np.empty(2 * n + 2, dtype=np.float64)
    ev_delta = np.empty(2 * n + 2, dtype=np.int64)
    n_ev = 0
    base_count = 0

    for i in range(n):
        # f_i(y) = (a_i + b_i y)^2 - (a_new + b_new y)^2 < 0
        #        = ((a_i - a_new) + (b_i - b_new) y) * ((a_i + a_new) + (b_i + b_new) y) < 0
        # Leading coeff: A = b_i^2 - b_new^2
        d1 = b_i[i] - b_new
        d2 = b_i[i] + b_new
        A = d1 * d2
        c1 = a_i[i] - a_new
        c2 = a_i[i] + a_new
        if abs(d1) < 1e-12 or abs(d2) < 1e-12:
            # Linear: (c1*d2 + c2*d1) y + c1*c2 < 0
            B_lin = c1 * d2 + c2 * d1
            C_lin = c1 * c2
            if abs(B_lin) < 1e-12:
                if C_lin < 0.0:
                    base_count += 1
            else:
                root = -C_lin / B_lin
                if np.isfinite(root):
                    if B_lin > 0.0:
                        base_count += 1
                        ev_x[n_ev] = root
                        ev_delta[n_ev] = -1
                        n_ev += 1
                    else:
                        ev_x[n_ev] = root
                        ev_delta[n_ev] = 1
                        n_ev += 1
        else:
            r1 = -c1 / d1
            r2 = -c2 / d2
            if not (np.isfinite(r1) and np.isfinite(r2)):
                continue
            lo = r1 if r1 <= r2 else r2
            hi = r2 if r1 <= r2 else r1
            if A < 0.0:
                # Strictly less holds on (-inf, lo) U (hi, +inf)
                base_count += 1
                ev_x[n_ev] = lo
                ev_delta[n_ev] = -1
                n_ev += 1
                ev_x[n_ev] = hi
                ev_delta[n_ev] = 1
                n_ev += 1
            else:
                # Strictly less holds on (lo, hi)
                ev_x[n_ev] = lo
                ev_delta[n_ev] = 1
                n_ev += 1
                ev_x[n_ev] = hi
                ev_delta[n_ev] = -1
                n_ev += 1

    if n_ev == 0:
        return -np.inf, np.inf

    order = np.argsort(ev_x[:n_ev])
    cur = base_count
    found = False
    lo_out = fallback
    hi_out = fallback
    if cur <= max_strictly_less:
        lo_out = -np.inf
        found = True

    for idx in range(n_ev):
        o = order[idx]
        x_val = ev_x[o]
        cur += ev_delta[o]
        if idx + 1 < n_ev and ev_x[order[idx + 1]] == x_val:
            continue
        if cur <= max_strictly_less:
            if not found:
                lo_out = x_val
                found = True
            if idx + 1 < n_ev:
                hi_out = ev_x[order[idx + 1]]
            else:
                hi_out = np.inf
    return lo_out, hi_out


def full_cp_ridge_sweep(
    a_i: np.ndarray,
    b_i: np.ndarray,
    a_new: float,
    b_new: float,
    max_strictly_less: int,
    fallback: float,
) -> tuple[float, float]:
    if NUMBA_AVAILABLE:
        return _full_cp_ridge_sweep_nb(a_i, b_i, a_new, b_new, max_strictly_less, fallback)
    d1 = b_i - b_new
    d2 = b_i + b_new
    A = d1 * d2
    c1 = a_i - a_new
    c2 = a_i + a_new
    ev_x = []
    ev_d = []
    base_count = 0
    for i in range(a_i.shape[0]):
        d1i = float(d1[i])
        d2i = float(d2[i])
        ai = float(A[i])
        if abs(d1i) < 1e-12 or abs(d2i) < 1e-12:
            B_lin = float(c1[i] * d2i + c2[i] * d1i)
            C_lin = float(c1[i] * c2[i])
            if abs(B_lin) < 1e-12:
                if C_lin < 0.0:
                    base_count += 1
            else:
                root = -C_lin / B_lin
                if np.isfinite(root):
                    if B_lin > 0.0:
                        base_count += 1
                        ev_x.append(root)
                        ev_d.append(-1)
                    else:
                        ev_x.append(root)
                        ev_d.append(1)
        else:
            r1 = float(-c1[i] / d1i)
            r2 = float(-c2[i] / d2i)
            if not (np.isfinite(r1) and np.isfinite(r2)):
                continue
            lo, hi = (r1, r2) if r1 <= r2 else (r2, r1)
            if ai < 0.0:
                base_count += 1
                ev_x.extend((lo, hi))
                ev_d.extend((-1, 1))
            else:
                ev_x.extend((lo, hi))
                ev_d.extend((1, -1))
    if not ev_x:
        return -np.inf, np.inf
    ex = np.asarray(ev_x, dtype=np.float64)
    ed = np.asarray(ev_d, dtype=np.int64)
    order = np.argsort(ex)
    ex = ex[order]
    ed = ed[order]
    cur = base_count
    found = cur <= max_strictly_less
    lo_out = -np.inf if found else fallback
    hi_out = fallback
    n_ev = ex.shape[0]
    for idx in range(n_ev):
        xv = float(ex[idx])
        cur += int(ed[idx])
        if idx + 1 < n_ev and float(ex[idx + 1]) == xv:
            continue
        if cur <= max_strictly_less:
            if not found:
                lo_out = xv
                found = True
            hi_out = float(ex[idx + 1]) if idx + 1 < n_ev else np.inf
    return lo_out, hi_out
