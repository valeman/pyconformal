"""Optional Numba-accelerated kernels for conformal econometrics & causal inference.

With ``numba`` installed, these kernels run in compiled multi-threaded machine
code; without it, :mod:`pyconformal.causal` falls back automatically to fast
vectorized pure-NumPy implementations.
"""

from __future__ import annotations

import math

import numpy as np

try:  # pragma: no cover - exercised when numba is installed
    from numba import njit, prange

    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    HAVE_NUMBA = False
    prange = range

    def njit(*args, **kwargs):
        def wrap(f):
            return f

        return wrap


@njit(cache=True, parallel=True, fastmath=True)
def perm_ar_quadratics_numba(
    xt: np.ndarray,
    yt: np.ndarray,
    Qz: np.ndarray,
    n_perm: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass parallel Fisher--Yates computation of exact Anderson--Rubin
    permutation quadratic coefficients ``(a_b, c_b, d_b)`` for ``b = 0..B-1``.
    """
    n = xt.shape[0]
    kz = Qz.shape[1]
    a_out = np.empty(n_perm, dtype=np.float64)
    c_out = np.empty(n_perm, dtype=np.float64)
    d_out = np.empty(n_perm, dtype=np.float64)
    base_seed = np.uint64(seed)
    c_mix = np.uint64(0x9E3779B97F4A7C15)
    c_mul = np.uint64(2685821657736338717)

    for b in prange(n_perm):
        st = base_seed + c_mix * np.uint64(b + 1)
        if st == np.uint64(0):
            st = np.uint64(1)
        idx = np.arange(n, dtype=np.int32)
        qx = np.zeros(kz, dtype=np.float64)
        qy = np.zeros(kz, dtype=np.float64)
        for i in range(n - 1, -1, -1):
            if i > 0:
                st ^= st >> np.uint64(12)
                st ^= st << np.uint64(25)
                st ^= st >> np.uint64(27)
                j = int((st * c_mul) % np.uint64(i + 1))
                p = idx[j]
                idx[j] = idx[i]
            else:
                p = idx[0]
            xi = xt[p]
            yi = yt[p]
            for k in range(kz):
                qik = Qz[i, k]
                qx[k] += xi * qik
                qy[k] += yi * qik
        aa = 0.0
        cc = 0.0
        dd = 0.0
        for k in range(kz):
            aa += qx[k] * qx[k]
            cc += qx[k] * qy[k]
            dd += qy[k] * qy[k]
        a_out[b] = aa
        c_out[b] = cc
        d_out[b] = dd
    return a_out, c_out, d_out


@njit(cache=True, parallel=True, fastmath=True)
def rademacher_multiplier_numba(psi: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Zero-allocation parallel Rademacher wild multiplier bootstrap ``W @ psi``.

    Generates 64 independent Rademacher signs per XorShift64* step without
    materializing the ``(n_boot, n)`` sign matrix.
    """
    n, p = psi.shape
    out = np.zeros((n_boot, p), dtype=np.float64)
    base_seed = np.uint64(seed)
    c_mix = np.uint64(0x9E3779B97F4A7C15)
    c_mul = np.uint64(2685821657736338717)

    for b in prange(n_boot):
        st = base_seed + c_mix * np.uint64(b + 1)
        if st == np.uint64(0):
            st = np.uint64(1)
        i = 0
        while i < n:
            st ^= st >> np.uint64(12)
            st ^= st << np.uint64(25)
            st ^= st >> np.uint64(27)
            bits = st * c_mul
            end = i + 64
            if end > n:
                end = n
            for t in range(i, end):
                sgn = 1.0 if (bits & np.uint64(1)) else -1.0
                bits >>= np.uint64(1)
                for j in range(p):
                    out[b, j] += sgn * psi[t, j]
            i = end
    return out


@njit(cache=True, fastmath=True)
def fista_simplex_numba(
    XtX: np.ndarray,
    Xty: np.ndarray,
    w_init: np.ndarray,
    step: float,
    max_iter: int,
    tol: float,
) -> np.ndarray:
    """Adaptive-restart FISTA (O'Donoghue and Candes, 2015) with exact Duchi
    simplex projection solving ``min_{w in Delta_J} 0.5 w^T XtX w - Xty^T w``.
    """
    J = XtX.shape[0]
    w = w_init.copy()
    z = w_init.copy()
    w_next = np.empty(J, dtype=np.float64)
    v_proj = np.empty(J, dtype=np.float64)
    t = 1.0

    for _ in range(max_iter):
        # v_proj = z - step * (XtX @ z - Xty)
        for i in range(J):
            g = -Xty[i]
            for j in range(J):
                g += XtX[i, j] * z[j]
            v_proj[i] = z[i] - step * g

        # Exact Duchi simplex projection
        u = np.sort(v_proj)
        cssv = -1.0
        rho = 0
        theta = 0.0
        for idx in range(J):
            val = u[J - 1 - idx]
            cssv += val
            cand = cssv / (idx + 1.0)
            if val - cand > 0.0:
                rho = idx
                theta = cand

        max_diff = 0.0
        restart_dot = 0.0
        for i in range(J):
            val = v_proj[i] - theta
            if val < 0.0:
                val = 0.0
            w_next[i] = val
            d = val - w[i]
            ad = abs(d)
            if ad > max_diff:
                max_diff = ad
            restart_dot += (z[i] - val) * d

        if max_diff < tol:
            return w_next

        if restart_dot > 0.0:
            t = 1.0
            for i in range(J):
                w[i] = w_next[i]
                z[i] = w_next[i]
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            mom = (t - 1.0) / t_next
            for i in range(J):
                z[i] = w_next[i] + mom * (w_next[i] - w[i])
                w[i] = w_next[i]
            t = t_next

    return w
