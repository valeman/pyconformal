"""Optional Numba-accelerated kernels for ConformalOLS.

Uses a single-pass algebraic identity for the residualized HC4/HC3 denominator
``M = Qz^T diag(w2) Qz`` so that NO ``(B, n)`` residual matrices are ever
allocated and Pass 2 over ``n`` is completely eliminated.
"""

from __future__ import annotations

import math

import numpy as np

try:  # pragma: no cover - exercised when numba is installed
    from numba import njit

    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        def wrap(f):
            return f

        return wrap


@njit(cache=True, fastmath=True)
def wild_quadratics_numba(
    xt: np.ndarray,
    yt: np.ndarray,
    Qz: np.ndarray,
    Qz_w: np.ndarray,
    M: np.ndarray,
    w2: np.ndarray,
    n_resamples: int,
    weight_kind: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass, zero-allocation computation of residualized wild score-t
    quadratic coefficients ``(py, px, Ap, Cp, Dp)``.

    Uses exact identity:
      ``||diag(sqrt(w2)) (v*y - Qz q_y)||^2 = sum w2 (v*y)^2 - 2 q_y^T g_y + q_y^T M q_y``
    where ``q_y = Qz^T (v*y)``, ``g_y = Qz_w^T (v*y)``, ``M = Qz^T diag(w2) Qz``.
    """
    n = xt.shape[0]
    k = Qz.shape[1]
    py = np.empty(n_resamples, dtype=np.float64)
    px = np.empty(n_resamples, dtype=np.float64)
    Ap = np.empty(n_resamples, dtype=np.float64)
    Cp = np.empty(n_resamples, dtype=np.float64)
    Dp = np.empty(n_resamples, dtype=np.float64)

    base_seed = np.uint64(seed)
    c_mix = np.uint64(0x9E3779B97F4A7C15)
    c_mul = np.uint64(2685821657736338717)

    s5 = math.sqrt(5.0)
    v1 = -(s5 - 1.0) * 0.5
    v2 = (s5 + 1.0) * 0.5
    p1 = (s5 + 1.0) / (2.0 * s5)
    inv_53 = 1.0 / 9007199254740992.0
    n_blocks = (n + 63) // 64

    # For Rademacher (v^2 == 1), the raw unprojected quadratic terms are constant!
    rad_a0 = 0.0
    rad_c0 = 0.0
    rad_d0 = 0.0
    if weight_kind == 0:
        for t in range(n):
            wt = w2[t]
            xtt = xt[t]
            ytt = yt[t]
            rad_a0 += wt * xtt * xtt
            rad_c0 += wt * xtt * ytt
            rad_d0 += wt * ytt * ytt

    qy = np.empty(k, dtype=np.float64)
    qx = np.empty(k, dtype=np.float64)
    gy = np.empty(k, dtype=np.float64)
    gx = np.empty(k, dtype=np.float64)

    for b in range(n_resamples):
        st = base_seed + c_mix * np.uint64(b + 1)
        if st == np.uint64(0):
            st = np.uint64(1)

        for j in range(k):
            qy[j] = 0.0
            qx[j] = 0.0
            gy[j] = 0.0
            gx[j] = 0.0
        s_py = 0.0
        s_px = 0.0

        if weight_kind == 0:
            s_a0 = rad_a0
            s_c0 = rad_c0
            s_d0 = rad_d0
            for blk in range(n_blocks):
                st ^= st >> np.uint64(12)
                st ^= st << np.uint64(25)
                st ^= st >> np.uint64(27)
                bits = st * c_mul
                i0 = blk * 64
                end = i0 + 64
                if end > n:
                    end = n
                for t in range(i0, end):
                    v = 1.0 if (bits & np.uint64(1)) else -1.0
                    bits >>= np.uint64(1)
                    xtt = xt[t]
                    vy = v * yt[t]
                    vx = v * xtt
                    s_py += vy * xtt
                    s_px += vx * xtt
                    for j in range(k):
                        qtj = Qz[t, j]
                        qwj = Qz_w[t, j]
                        qy[j] += vy * qtj
                        qx[j] += vx * qtj
                        gy[j] += vy * qwj
                        gx[j] += vx * qwj
        else:
            s_a0 = 0.0
            s_c0 = 0.0
            s_d0 = 0.0
            for t in range(n):
                st ^= st >> np.uint64(12)
                st ^= st << np.uint64(25)
                st ^= st >> np.uint64(27)
                u = float((st * c_mul) >> np.uint64(11)) * inv_53
                v = v1 if u < p1 else v2
                xtt = xt[t]
                vy = v * yt[t]
                vx = v * xtt
                wt = w2[t]
                s_py += vy * xtt
                s_px += vx * xtt
                s_a0 += wt * vx * vx
                s_c0 += wt * vx * vy
                s_d0 += wt * vy * vy
                for j in range(k):
                    qtj = Qz[t, j]
                    qwj = Qz_w[t, j]
                    qy[j] += vy * qtj
                    qx[j] += vx * qtj
                    gy[j] += vy * qwj
                    gx[j] += vx * qwj

        # O(k^2) exact projection correction
        qg_x = 0.0
        qg_y = 0.0
        qg_xy = 0.0
        qMq_x = 0.0
        qMq_y = 0.0
        qMq_xy = 0.0
        for j in range(k):
            qxj = qx[j]
            qyj = qy[j]
            qg_x += qxj * gx[j]
            qg_y += qyj * gy[j]
            qg_xy += qxj * gy[j] + qyj * gx[j]
            mx = 0.0
            my = 0.0
            for l in range(k):
                mjl = M[j, l]
                mx += mjl * qx[l]
                my += mjl * qy[l]
            qMq_x += qxj * mx
            qMq_y += qyj * my
            qMq_xy += qxj * my

        py[b] = s_py
        px[b] = s_px
        Ap[b] = s_a0 - 2.0 * qg_x + qMq_x
        Cp[b] = s_c0 - qg_xy + qMq_xy
        Dp[b] = s_d0 - 2.0 * qg_y + qMq_y

    return py, px, Ap, Cp, Dp


@njit(cache=True, fastmath=True)
def perm_quadratics_numba(
    xt: np.ndarray,
    yt: np.ndarray,
    Qz: np.ndarray,
    Qz_w: np.ndarray,
    M: np.ndarray,
    w2: np.ndarray,
    n_resamples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass residualized permutation quadratics ``(py, px, Ap, Cp, Dp)``."""
    n = xt.shape[0]
    k = Qz.shape[1]
    py = np.empty(n_resamples, dtype=np.float64)
    px = np.empty(n_resamples, dtype=np.float64)
    Ap = np.empty(n_resamples, dtype=np.float64)
    Cp = np.empty(n_resamples, dtype=np.float64)
    Dp = np.empty(n_resamples, dtype=np.float64)

    base_seed = np.uint64(seed)
    c_mix = np.uint64(0x9E3779B97F4A7C15)
    c_mul = np.uint64(2685821657736338717)

    idx = np.empty(n, dtype=np.int32)
    qy = np.empty(k, dtype=np.float64)
    qx = np.empty(k, dtype=np.float64)
    gy = np.empty(k, dtype=np.float64)
    gx = np.empty(k, dtype=np.float64)

    for b in range(n_resamples):
        st = base_seed + c_mix * np.uint64(b + 1)
        if st == np.uint64(0):
            st = np.uint64(1)
        for i in range(n):
            idx[i] = i
        for j in range(k):
            qy[j] = 0.0
            qx[j] = 0.0
            gy[j] = 0.0
            gx[j] = 0.0
        s_py = 0.0
        s_px = 0.0
        s_a0 = 0.0
        s_c0 = 0.0
        s_d0 = 0.0

        # Fused backward Fisher-Yates + single accumulation pass
        for t in range(n - 1, -1, -1):
            if t > 0:
                st ^= st >> np.uint64(12)
                st ^= st << np.uint64(25)
                st ^= st >> np.uint64(27)
                r = int((st * c_mul) % np.uint64(t + 1))
                p = idx[r]
                idx[r] = idx[t]
            else:
                p = idx[0]
            vy = yt[p]
            vx = xt[p]
            xtt = xt[t]
            wt = w2[t]
            s_py += vy * xtt
            s_px += vx * xtt
            s_a0 += wt * vx * vx
            s_c0 += wt * vx * vy
            s_d0 += wt * vy * vy
            for j in range(k):
                qtj = Qz[t, j]
                qwj = Qz_w[t, j]
                qy[j] += vy * qtj
                qx[j] += vx * qtj
                gy[j] += vy * qwj
                gx[j] += vx * qwj

        qg_x = 0.0
        qg_y = 0.0
        qg_xy = 0.0
        qMq_x = 0.0
        qMq_y = 0.0
        qMq_xy = 0.0
        for j in range(k):
            qxj = qx[j]
            qyj = qy[j]
            qg_x += qxj * gx[j]
            qg_y += qyj * gy[j]
            qg_xy += qxj * gy[j] + qyj * gx[j]
            mx = 0.0
            my = 0.0
            for l in range(k):
                mjl = M[j, l]
                mx += mjl * qx[l]
                my += mjl * qy[l]
            qMq_x += qxj * mx
            qMq_y += qyj * my
            qMq_xy += qxj * my

        py[b] = s_py
        px[b] = s_px
        Ap[b] = s_a0 - 2.0 * qg_x + qMq_x
        Cp[b] = s_c0 - qg_xy + qMq_xy
        Dp[b] = s_d0 - 2.0 * qg_y + qMq_y

    return py, px, Ap, Cp, Dp


@njit(cache=True, fastmath=True)
def _eval_quad_pval(
    bv: float,
    xy: float,
    xx: float,
    den_obs: float,
    py: np.ndarray,
    px: np.ndarray,
    Ap: np.ndarray,
    Cp: np.ndarray,
    Dp: np.ndarray,
    equal_tailed: bool,
) -> float:
    B = py.shape[0]
    t_obs = (xy - bv * xx) / den_obs
    bv2 = bv * bv
    if equal_tailed:
        ge = 0
        le = 0
        for b in range(B):
            den2 = Ap[b] * bv2 - 2.0 * Cp[b] * bv + Dp[b]
            if den2 < 1e-18:
                den2 = 1e-18
            tp = (py[b] - bv * px[b]) / math.sqrt(den2)
            if tp >= t_obs - 1e-14:
                ge += 1
            if tp <= t_obs + 1e-14:
                le += 1
        p_hi = (1.0 + ge) / (B + 1.0)
        p_lo = (1.0 + le) / (B + 1.0)
        p = 2.0 * (p_hi if p_hi < p_lo else p_lo)
        return 1.0 if p > 1.0 else p
    else:
        at_obs = abs(t_obs)
        ge = 0
        for b in range(B):
            den2 = Ap[b] * bv2 - 2.0 * Cp[b] * bv + Dp[b]
            if den2 < 1e-18:
                den2 = 1e-18
            tp = abs(py[b] - bv * px[b]) / math.sqrt(den2)
            if tp >= at_obs - 1e-14:
                ge += 1
        return (1.0 + ge) / (B + 1.0)


@njit(cache=True, fastmath=True)
def invert_quadratic_numba(
    xy: float,
    xx: float,
    den_obs: float,
    py: np.ndarray,
    px: np.ndarray,
    Ap: np.ndarray,
    Cp: np.ndarray,
    Dp: np.ndarray,
    bh: float,
    se: float,
    alpha: float,
    equal_tailed: bool,
) -> tuple[float, float, float]:
    """Compiled dynamic bracketing + bisection returning ``(lower, upper, p_zero)``."""
    p_zero = _eval_quad_pval(0.0, xy, xx, den_obs, py, px, Ap, Cp, Dp, equal_tailed)
    if _eval_quad_pval(bh, xy, xx, den_obs, py, px, Ap, Cp, Dp, equal_tailed) < alpha:
        return bh, bh, p_zero

    step = 2.0 * se if 2.0 * se > 1e-4 else 1e-4
    hi = bh + step
    bounded_hi = False
    for _ in range(28):
        if _eval_quad_pval(hi, xy, xx, den_obs, py, px, Ap, Cp, Dp, equal_tailed) < alpha:
            bounded_hi = True
            break
        step *= 2.0
        hi = bh + step
        if step > 1e8:
            break
    if bounded_hi:
        a = bh
        b = hi
        for _ in range(28):
            m = 0.5 * (a + b)
            if _eval_quad_pval(m, xy, xx, den_obs, py, px, Ap, Cp, Dp, equal_tailed) >= alpha:
                a = m
            else:
                b = m
        right = a
    else:
        right = math.inf

    step = 2.0 * se if 2.0 * se > 1e-4 else 1e-4
    lo = bh - step
    bounded_lo = False
    for _ in range(28):
        if _eval_quad_pval(lo, xy, xx, den_obs, py, px, Ap, Cp, Dp, equal_tailed) < alpha:
            bounded_lo = True
            break
        step *= 2.0
        lo = bh - step
        if step > 1e8:
            break
    if bounded_lo:
        a = lo
        b = bh
        for _ in range(28):
            m = 0.5 * (a + b)
            if _eval_quad_pval(m, xy, xx, den_obs, py, px, Ap, Cp, Dp, equal_tailed) >= alpha:
                b = m
            else:
                a = m
        left = b
    else:
        left = -math.inf

    return left, right, p_zero


@njit(cache=True, fastmath=True)
def prepermute_x_numba(xt: np.ndarray, n_resamples: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate ``(B, n)`` permuted copies of ``xt`` and ``xt^2``."""
    n = xt.shape[0]
    xt_p = np.empty((n_resamples, n), dtype=np.float64)
    xt2_p = np.empty((n_resamples, n), dtype=np.float64)
    base_seed = np.uint64(seed)
    c_mix = np.uint64(0x9E3779B97F4A7C15)
    c_mul = np.uint64(2685821657736338717)
    for b in range(n_resamples):
        st = base_seed + c_mix * np.uint64(b + 1)
        if st == np.uint64(0):
            st = np.uint64(1)
        for i in range(n):
            xt_p[b, i] = xt[i]
        for i in range(n - 1, 0, -1):
            st ^= st >> np.uint64(12)
            st ^= st << np.uint64(25)
            st ^= st >> np.uint64(27)
            j = int((st * c_mul) % np.uint64(i + 1))
            tmp = xt_p[b, i]
            xt_p[b, i] = xt_p[b, j]
            xt_p[b, j] = tmp
        for i in range(n):
            v = xt_p[b, i]
            xt2_p[b, i] = v * v
    return xt_p, xt2_p


@njit(cache=True, fastmath=True)
def rank_perm_pval_numba(
    xt: np.ndarray,
    xt2: np.ndarray,
    xt_p: np.ndarray,
    xt2_p: np.ndarray,
    psi: np.ndarray,
) -> float:
    """Compiled studentized Wilcoxon rank-score permutation p-value."""
    B = xt_p.shape[0]
    n = xt.shape[0]
    num_o = 0.0
    den_o = 0.0
    for i in range(n):
        ps = psi[i]
        num_o += xt[i] * ps
        den_o += xt2[i] * ps * ps
    if den_o < 1e-18:
        den_o = 1e-18
    t_obs = (num_o * num_o) / den_o

    ge = 0
    for b in range(B):
        num = 0.0
        den = 0.0
        for i in range(n):
            ps = psi[i]
            num += xt_p[b, i] * ps
            den += xt2_p[b, i] * ps * ps
        if den < 1e-18:
            den = 1e-18
        if (num * num) / den >= t_obs - 1e-14:
            ge += 1
    return (1.0 + ge) / (B + 1.0)
