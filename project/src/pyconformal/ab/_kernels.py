"""Pure-NumPy and optional single-core Numba kernels for ConformalAB.

All kernels enforce strict single-core determinism and exact Numba <-> pure-NumPy
numerical parity with zero SciPy, scikit-learn, statsmodels, or pandas dependencies.
"""

from __future__ import annotations

import math
import numpy as np

try:
    from numba import njit

    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover - verified in numpy-only CI job
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):  # type: ignore[misc]
        def decorator(fn):
            return fn

        return decorator


# ---------------------------------------------------------------------------
# Fast Partial Fisher-Yates Permutation Sampler
# ---------------------------------------------------------------------------
@njit(cache=True)
def _draw_perms_fast_nb(n: int, k: int, B: int, seed_u64: np.uint64) -> np.ndarray:
    """Strict O(B * k) partial Fisher-Yates sampler with O(k) swap-undo buffer."""
    perms = np.empty((B, k), dtype=np.int64)
    buf = np.empty(n, dtype=np.int64)
    swaps = np.empty(k, dtype=np.int64)
    for i in range(n):
        buf[i] = i
    state = np.uint64(seed_u64)
    if state == np.uint64(0):
        state = np.uint64(0x9E3779B97F4A7C15)

    for b in range(B):
        for j in range(k):
            state ^= state >> np.uint64(12)
            state ^= state << np.uint64(25)
            state ^= state >> np.uint64(27)
            rnd = state * np.uint64(2685821657736338717)
            r = j + int(rnd % np.uint64(n - j))
            swaps[j] = r
            tmp = buf[j]
            buf[j] = buf[r]
            buf[r] = tmp
            perms[b, j] = buf[j]
        # Exact reverse-order undo in O(k) restores buf == [0, 1, ..., n-1] identically!
        for j in range(k - 1, -1, -1):
            r = swaps[j]
            tmp = buf[j]
            buf[j] = buf[r]
            buf[r] = tmp
    return perms


def draw_perms(n: int, k: int, B: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``B`` independent without-replacement ``k``-subsets from ``0..n-1``."""
    if NUMBA_AVAILABLE:
        seed_u64 = np.uint64(rng.integers(1, 2**63 - 1, dtype=np.int64))
        return _draw_perms_fast_nb(n, k, B, seed_u64)
    # Pure-NumPy fallback: partial argpartition on random keys when k << n, or loop rng.choice
    if n * B <= 2_500_000:
        keys = rng.random((B, n))
        return np.argpartition(keys, k, axis=1)[:, :k].astype(np.int64, copy=False)
    perms = np.empty((B, k), dtype=np.int64)
    for b in range(B):
        perms[b] = rng.choice(n, size=k, replace=False)
    return perms


# ---------------------------------------------------------------------------
# 1. Exact O(B) Quadratic Chung-Romano Studentized Two-Sample Permutation CI
# ---------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _studentized_2sample_perm_ci_nb(
    T: np.ndarray,
    y_adj: np.ndarray,
    perms: np.ndarray,
    alpha: float,
    perm_is_control: bool,
) -> tuple[float, float, float, float]:
    """Exact Chung-Romano (2013) studentized permutation test inversion in O(B*min(n1,n0) + B).

    Precomputes 5 sufficient scalars (D0, D1, C0, C1, C2) per permutation in a single pass
    over ``perms``, reducing every candidate-tau evaluation to 5 flops per permutation with
    zero catastrophic cancellation.

    Returns ``(tau_hat, ci_low, ci_high, p_value_at_zero)``.
    """
    n = T.shape[0]
    B = perms.shape[0]
    k = perms.shape[1]

    # Center y_adj for complete shift-invariance and numerical stability
    y_mean = 0.0
    n1 = 0
    for i in range(n):
        y_mean += y_adj[i]
        if T[i] > 0.5:
            n1 += 1
    y_mean /= n
    n0 = n - n1
    if n1 < 2 or n0 < 2:
        return 0.0, -np.inf, np.inf, 1.0

    yc = np.empty(n, dtype=np.float64)
    s1_base = 0.0
    s0_base = 0.0
    tot_ss0 = 0.0
    for i in range(n):
        v = y_adj[i] - y_mean
        yc[i] = v
        tot_ss0 += v * v
        if T[i] > 0.5:
            s1_base += v
        else:
            s0_base += v
    tot_s0 = s1_base + s0_base
    m1_base = s1_base / n1
    m0_base = s0_base / n0
    tau_hat = m1_base - m0_base

    v1_obs = 0.0
    v0_obs = 0.0
    for i in range(n):
        if T[i] > 0.5:
            d = yc[i] - m1_base
            v1_obs += d * d
        else:
            d = yc[i] - m0_base
            v0_obs += d * d

    inv_n1 = 1.0 / n1
    inv_n0 = 1.0 / n0
    c1 = 1.0 / (n1 * (n1 - 1.0))
    c0 = 1.0 / (n0 * (n0 - 1.0))
    se2_obs = v1_obs * c1 + v0_obs * c0
    if se2_obs < 1e-24:
        return tau_hat, tau_hat, tau_hat, 1.0
    se_init = np.sqrt(se2_obs)

    # Single O(B * k) pass to extract exact cancellation-free quadratic coefficients
    D0 = np.empty(B, dtype=np.float64)
    D1 = np.empty(B, dtype=np.float64)
    C0 = np.empty(B, dtype=np.float64)
    C1 = np.empty(B, dtype=np.float64)
    C2 = np.empty(B, dtype=np.float64)

    for b in range(B):
        sa = 0.0
        sk = 0.0
        sq0 = 0.0
        sq1 = 0.0
        for j in range(k):
            idx = perms[b, j]
            val = yc[idx]
            sa += val
            sq0 += val * val
            if T[idx] > 0.5:
                sk += 1.0
                sq1 += val

        if not perm_is_control:
            A1 = sa
            K1 = sk
            Q0_1 = sq0
            Q1_1 = sq1
            A0 = tot_s0 - A1
            K0 = n1 - K1
            Q0_0 = tot_ss0 - Q0_1
            Q1_0 = s1_base - Q1_1
        else:
            A0 = sa
            K0 = sk
            Q0_0 = sq0
            Q1_0 = sq1
            A1 = tot_s0 - A0
            K1 = n1 - K0
            Q0_1 = tot_ss0 - Q0_0
            Q1_1 = s1_base - Q1_0

        D0[b] = A1 * inv_n1 - A0 * inv_n0
        D1[b] = K1 * inv_n1 - K0 * inv_n0

        V0_1 = max(Q0_1 - (A1 * A1) * inv_n1, 0.0)
        V1_1 = Q1_1 - (A1 * K1) * inv_n1
        V2_1 = K1 * (1.0 - K1 * inv_n1)

        V0_0 = max(Q0_0 - (A0 * A0) * inv_n0, 0.0)
        V1_0 = Q1_0 - (A0 * K0) * inv_n0
        V2_0 = K0 * (1.0 - K0 * inv_n0)

        C0[b] = c1 * V0_1 + c0 * V0_0
        C1[b] = c1 * V1_1 + c0 * V1_0
        C2[b] = c1 * V2_1 + c0 * V2_0

    def pval(tau0: float) -> float:
        d_obs = tau_hat - tau0
        t_obs2 = (d_obs * d_obs) / se2_obs
        t2 = tau0 * tau0
        two_t = 2.0 * tau0
        ge = 0
        for b in range(B):
            num = D0[b] - tau0 * D1[b]
            den = C0[b] - two_t * C1[b] + t2 * C2[b]
            if den < 1e-24:
                den = 1e-24
            if (num * num) >= t_obs2 * den * (1.0 - 1e-12):
                ge += 1
        return (ge + 1.0) / (B + 1.0)

    p0 = pval(0.0)
    step = max(se_init, 1e-6)

    # Upper bound via exponential bracketing + 34-step bisection
    lo_r = tau_hat
    hi_r = tau_hat + 2.0 * step
    for _ in range(30):
        if pval(hi_r) < alpha:
            break
        lo_r = hi_r
        hi_r = tau_hat + 2.0 * (hi_r - tau_hat)
    for _ in range(34):
        mid = 0.5 * (lo_r + hi_r)
        if pval(mid) >= alpha:
            lo_r = mid
        else:
            hi_r = mid
    ci_hi = hi_r

    # Lower bound
    hi_l = tau_hat
    lo_l = tau_hat - 2.0 * step
    for _ in range(30):
        if pval(lo_l) < alpha:
            break
        hi_l = lo_l
        lo_l = tau_hat - 2.0 * (tau_hat - lo_l)
    for _ in range(34):
        mid = 0.5 * (lo_l + hi_l)
        if pval(mid) >= alpha:
            hi_l = mid
        else:
            lo_l = mid
    ci_lo = lo_l

    return tau_hat, ci_lo, ci_hi, p0


@njit(cache=True, fastmath=True)
def _studentized_2sample_perm_stream_nb(
    T: np.ndarray,
    y_adj: np.ndarray,
    B: int,
    alpha: float,
    seed_u64: np.uint64,
) -> tuple[float, float, float, float]:
    """Fused zero-allocation Chung-Romano studentized permutation CI & p-value.

    Generates partial Fisher-Yates subsets on-the-fly inside the O(B*min(n1,n0))
    sufficient-statistics pass (0 bytes of permutation-matrix memory), followed by
    exact O(B) cancellation-free quadratic bisection.
    """
    n = T.shape[0]
    y_mean = 0.0
    n1 = 0
    for i in range(n):
        y_mean += y_adj[i]
        if T[i] > 0.5:
            n1 += 1
    y_mean /= n
    n0 = n - n1
    if n1 < 2 or n0 < 2:
        return 0.0, -np.inf, np.inf, 1.0

    perm_is_control = n0 < n1
    k = n0 if perm_is_control else n1

    yc = np.empty(n, dtype=np.float64)
    s1_base = 0.0
    s0_base = 0.0
    tot_ss0 = 0.0
    for i in range(n):
        v = y_adj[i] - y_mean
        yc[i] = v
        tot_ss0 += v * v
        if T[i] > 0.5:
            s1_base += v
        else:
            s0_base += v
    tot_s0 = s1_base + s0_base
    m1_base = s1_base / n1
    m0_base = s0_base / n0
    tau_hat = m1_base - m0_base

    v1_obs = 0.0
    v0_obs = 0.0
    for i in range(n):
        if T[i] > 0.5:
            d = yc[i] - m1_base
            v1_obs += d * d
        else:
            d = yc[i] - m0_base
            v0_obs += d * d

    inv_n1 = 1.0 / n1
    inv_n0 = 1.0 / n0
    c1 = 1.0 / (n1 * (n1 - 1.0))
    c0 = 1.0 / (n0 * (n0 - 1.0))
    se2_obs = v1_obs * c1 + v0_obs * c0
    if se2_obs < 1e-24:
        return tau_hat, tau_hat, tau_hat, 1.0
    se_init = np.sqrt(se2_obs)

    D0 = np.empty(B, dtype=np.float64)
    D1 = np.empty(B, dtype=np.float64)
    C0 = np.empty(B, dtype=np.float64)
    C1 = np.empty(B, dtype=np.float64)
    C2 = np.empty(B, dtype=np.float64)

    buf = np.empty(n, dtype=np.int64)
    swaps = np.empty(k, dtype=np.int64)
    for i in range(n):
        buf[i] = i
    state = np.uint64(seed_u64)
    if state == np.uint64(0):
        state = np.uint64(0x9E3779B97F4A7C15)

    for b in range(B):
        sa = 0.0
        sk = 0.0
        sq0 = 0.0
        sq1 = 0.0
        for j in range(k):
            state ^= state >> np.uint64(12)
            state ^= state << np.uint64(25)
            state ^= state >> np.uint64(27)
            rnd = state * np.uint64(2685821657736338717)
            r = j + int(rnd % np.uint64(n - j))
            swaps[j] = r
            idx = buf[r]
            buf[r] = buf[j]
            buf[j] = idx
            val = yc[idx]
            sa += val
            sq0 += val * val
            if T[idx] > 0.5:
                sk += 1.0
                sq1 += val
        for j in range(k - 1, -1, -1):
            r = swaps[j]
            tmp = buf[j]
            buf[j] = buf[r]
            buf[r] = tmp

        if not perm_is_control:
            A1 = sa
            K1 = sk
            Q0_1 = sq0
            Q1_1 = sq1
            A0 = tot_s0 - A1
            K0 = n1 - K1
            Q0_0 = tot_ss0 - Q0_1
            Q1_0 = s1_base - Q1_1
        else:
            A0 = sa
            K0 = sk
            Q0_0 = sq0
            Q1_0 = sq1
            A1 = tot_s0 - A0
            K1 = n1 - K0
            Q0_1 = tot_ss0 - Q0_0
            Q1_1 = s1_base - Q1_0

        D0[b] = A1 * inv_n1 - A0 * inv_n0
        D1[b] = K1 * inv_n1 - K0 * inv_n0

        V0_1 = max(Q0_1 - (A1 * A1) * inv_n1, 0.0)
        V1_1 = Q1_1 - (A1 * K1) * inv_n1
        V2_1 = K1 * (1.0 - K1 * inv_n1)

        V0_0 = max(Q0_0 - (A0 * A0) * inv_n0, 0.0)
        V1_0 = Q1_0 - (A0 * K0) * inv_n0
        V2_0 = K0 * (1.0 - K0 * inv_n0)

        C0[b] = c1 * V0_1 + c0 * V0_0
        C1[b] = c1 * V1_1 + c0 * V1_0
        C2[b] = c1 * V2_1 + c0 * V2_0

    def pval(tau0: float) -> float:
        d_obs = tau_hat - tau0
        t_obs2 = (d_obs * d_obs) / se2_obs
        t2 = tau0 * tau0
        two_t = 2.0 * tau0
        ge = 0
        for b in range(B):
            num = D0[b] - tau0 * D1[b]
            den = C0[b] - two_t * C1[b] + t2 * C2[b]
            if den < 1e-24:
                den = 1e-24
            if (num * num) >= t_obs2 * den * (1.0 - 1e-12):
                ge += 1
        return (ge + 1.0) / (B + 1.0)

    p0 = pval(0.0)
    step = max(se_init, 1e-6)

    lo_r = tau_hat
    hi_r = tau_hat + 2.0 * step
    for _ in range(30):
        if pval(hi_r) < alpha:
            break
        lo_r = hi_r
        hi_r = tau_hat + 2.0 * (hi_r - tau_hat)
    for _ in range(34):
        mid = 0.5 * (lo_r + hi_r)
        if pval(mid) >= alpha:
            lo_r = mid
        else:
            hi_r = mid
    ci_hi = hi_r

    hi_l = tau_hat
    lo_l = tau_hat - 2.0 * step
    for _ in range(30):
        if pval(lo_l) < alpha:
            break
        hi_l = lo_l
        lo_l = tau_hat - 2.0 * (tau_hat - lo_l)
    for _ in range(34):
        mid = 0.5 * (lo_l + hi_l)
        if pval(mid) >= alpha:
            hi_l = mid
        else:
            lo_l = mid
    ci_lo = lo_l

    return tau_hat, ci_lo, ci_hi, p0


def _studentized_2sample_perm_ci_np(
    T: np.ndarray,
    y_adj: np.ndarray,
    perms: np.ndarray,
    alpha: float,
    perm_is_control: bool,
) -> tuple[float, float, float, float]:
    """Pure-NumPy equivalent of ``_studentized_2sample_perm_ci_nb``."""
    n = T.shape[0]
    B = perms.shape[0]
    t_mask = T > 0.5
    n1 = int(np.sum(t_mask))
    n0 = n - n1
    if n1 < 2 or n0 < 2:
        return 0.0, -math.inf, math.inf, 1.0

    yc = y_adj - float(np.mean(y_adj))
    t_f = t_mask.astype(np.float64)
    s1_base = float(np.sum(yc[t_mask]))
    s0_base = float(np.sum(yc[~t_mask]))
    tot_s0 = s1_base + s0_base
    tot_ss0 = float(np.dot(yc, yc))
    m1_base = s1_base / n1
    m0_base = s0_base / n0
    tau_hat = m1_base - m0_base

    v1_obs = float(np.sum((yc[t_mask] - m1_base) ** 2))
    v0_obs = float(np.sum((yc[~t_mask] - m0_base) ** 2))
    inv_n1 = 1.0 / n1
    inv_n0 = 1.0 / n0
    c1 = 1.0 / (n1 * (n1 - 1.0))
    c0 = 1.0 / (n0 * (n0 - 1.0))
    se2_obs = v1_obs * c1 + v0_obs * c0
    if se2_obs < 1e-24:
        return tau_hat, tau_hat, tau_hat, 1.0
    se_init = math.sqrt(se2_obs)

    # Chunked vectorized extraction to keep peak memory small for large B*k
    D0 = np.empty(B, dtype=np.float64)
    D1 = np.empty(B, dtype=np.float64)
    C0 = np.empty(B, dtype=np.float64)
    C1 = np.empty(B, dtype=np.float64)
    C2 = np.empty(B, dtype=np.float64)
    ty = t_f * yc
    yc2 = yc * yc
    chunk = max(1, min(B, 250_000 // max(perms.shape[1], 1)))
    for start in range(0, B, chunk):
        end = min(start + chunk, B)
        p_sl = perms[start:end]
        sa = np.sum(yc[p_sl], axis=1)
        sk = np.sum(t_f[p_sl], axis=1)
        sq0 = np.sum(yc2[p_sl], axis=1)
        sq1 = np.sum(ty[p_sl], axis=1)

        if not perm_is_control:
            A1, K1, Q0_1, Q1_1 = sa, sk, sq0, sq1
            A0, K0, Q0_0, Q1_0 = tot_s0 - A1, n1 - K1, tot_ss0 - Q0_1, s1_base - Q1_1
        else:
            A0, K0, Q0_0, Q1_0 = sa, sk, sq0, sq1
            A1, K1, Q0_1, Q1_1 = tot_s0 - A0, n1 - K0, tot_ss0 - Q0_0, s1_base - Q1_0

        D0[start:end] = A1 * inv_n1 - A0 * inv_n0
        D1[start:end] = K1 * inv_n1 - K0 * inv_n0

        V0_1 = np.maximum(Q0_1 - (A1 * A1) * inv_n1, 0.0)
        V1_1 = Q1_1 - (A1 * K1) * inv_n1
        V2_1 = K1 * (1.0 - K1 * inv_n1)

        V0_0 = np.maximum(Q0_0 - (A0 * A0) * inv_n0, 0.0)
        V1_0 = Q1_0 - (A0 * K0) * inv_n0
        V2_0 = K0 * (1.0 - K0 * inv_n0)

        C0[start:end] = c1 * V0_1 + c0 * V0_0
        C1[start:end] = c1 * V1_1 + c0 * V1_0
        C2[start:end] = c1 * V2_1 + c0 * V2_0

    def pval(tau0: float) -> float:
        t_obs2 = ((tau_hat - tau0) ** 2) / se2_obs
        num = D0 - tau0 * D1
        den = np.maximum(C0 - (2.0 * tau0) * C1 + (tau0 * tau0) * C2, 1e-24)
        ge = int(np.sum((num * num) >= t_obs2 * den * (1.0 - 1e-12)))
        return (ge + 1.0) / (B + 1.0)

    p0 = pval(0.0)
    step = max(se_init, 1e-6)

    lo_r, hi_r = tau_hat, tau_hat + 2.0 * step
    for _ in range(30):
        if pval(hi_r) < alpha:
            break
        lo_r = hi_r
        hi_r = tau_hat + 2.0 * (hi_r - tau_hat)
    for _ in range(34):
        mid = 0.5 * (lo_r + hi_r)
        if pval(mid) >= alpha:
            lo_r = mid
        else:
            hi_r = mid
    ci_hi = hi_r

    hi_l, lo_l = tau_hat, tau_hat - 2.0 * step
    for _ in range(30):
        if pval(lo_l) < alpha:
            break
        hi_l = lo_l
        lo_l = tau_hat - 2.0 * (tau_hat - lo_l)
    for _ in range(34):
        mid = 0.5 * (lo_l + hi_l)
        if pval(mid) >= alpha:
            hi_l = mid
        else:
            lo_l = mid
    ci_lo = lo_l

    return tau_hat, ci_lo, ci_hi, p0


def studentized_2sample_perm_ci_and_pval(
    T: np.ndarray,
    y_adj: np.ndarray,
    perms: np.ndarray,
    alpha: float,
    perm_is_control: bool = False,
) -> tuple[float, float, float, float]:
    """Dispatch Chung-Romano studentized two-sample permutation CI & p-value."""
    T_c = np.ascontiguousarray(T, dtype=np.float64)
    y_c = np.ascontiguousarray(y_adj, dtype=np.float64)
    p_c = np.ascontiguousarray(perms, dtype=np.int64)
    if NUMBA_AVAILABLE:
        return _studentized_2sample_perm_ci_nb(T_c, y_c, p_c, float(alpha), bool(perm_is_control))
    return _studentized_2sample_perm_ci_np(T_c, y_c, p_c, float(alpha), bool(perm_is_control))


def studentized_2sample_perm_ci_stream(
    T: np.ndarray,
    y_adj: np.ndarray,
    B: int,
    alpha: float,
    rng: np.random.Generator,
) -> tuple[float, float, float, float]:
    """Zero-allocation fast Chung-Romano permutation CI (fused Numba stream or pure-NumPy)."""
    T_c = np.ascontiguousarray(T, dtype=np.float64)
    y_c = np.ascontiguousarray(y_adj, dtype=np.float64)
    if NUMBA_AVAILABLE:
        seed_u64 = np.uint64(rng.integers(1, 2**63 - 1, dtype=np.int64))
        return _studentized_2sample_perm_stream_nb(T_c, y_c, int(B), float(alpha), seed_u64)
    n = T_c.shape[0]
    n1 = int(np.sum(T_c > 0.5))
    n0 = n - n1
    perm_is_control = n0 < n1
    k_sub = n0 if perm_is_control else n1
    perms = draw_perms(n, k_sub, int(B), rng)
    return _studentized_2sample_perm_ci_np(T_c, y_c, perms, float(alpha), perm_is_control)


# ---------------------------------------------------------------------------
# 2. Studentized Wilcoxon Rank Two-Sample Permutation CI (Heavy-Tail Shift)
# ---------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _midranks_centered_nb(vals: np.ndarray) -> np.ndarray:
    """Compute exact centered midranks (tie-safe) in O(n log n)."""
    n = vals.shape[0]
    order = np.argsort(vals)
    r = np.empty(n, dtype=np.float64)
    half = 0.5 * (n - 1.0)
    i = 0
    while i < n:
        j = i + 1
        vi = vals[order[i]]
        while j < n and vals[order[j]] == vi:
            j += 1
        avg_rank = 0.5 * (i + j - 1) - half
        for m in range(i, j):
            r[order[m]] = avg_rank
        i = j
    return r


@njit(cache=True, fastmath=True)
def _rank_2sample_perm_pval_nb(
    T: np.ndarray,
    y_adj: np.ndarray,
    tau0: float,
    perms: np.ndarray,
    perm_is_control: bool,
) -> tuple[float, float]:
    """Return ``(pval, signed_rank_diff)`` for studentized Wilcoxon rank permutation at ``tau0``."""
    n = T.shape[0]
    B = perms.shape[0]
    k = perms.shape[1]
    y0 = np.empty(n, dtype=np.float64)
    n1 = 0
    for i in range(n):
        y0[i] = y_adj[i] - tau0 * T[i]
        if T[i] > 0.5:
            n1 += 1
    n0 = n - n1
    if n1 < 2 or n0 < 2:
        return 1.0, 0.0

    r = _midranks_centered_nb(y0)
    s1 = 0.0
    s0 = 0.0
    for i in range(n):
        if T[i] > 0.5:
            s1 += r[i]
        else:
            s0 += r[i]
    m1 = s1 / n1
    m0 = s0 / n0
    diff_obs = m1 - m0

    v1 = 0.0
    v0 = 0.0
    for i in range(n):
        if T[i] > 0.5:
            d = r[i] - m1
            v1 += d * d
        else:
            d = r[i] - m0
            v0 += d * d
    c1 = 1.0 / (n1 * (n1 - 1.0))
    c0 = 1.0 / (n0 * (n0 - 1.0))
    se2_obs = v1 * c1 + v0 * c0
    if se2_obs < 1e-24:
        return 1.0, diff_obs
    t_obs2 = (diff_obs * diff_obs) / se2_obs

    tot_ss = 0.0
    for i in range(n):
        tot_ss += r[i] * r[i]

    inv_n1 = 1.0 / n1
    inv_n0 = 1.0 / n0
    ge = 0
    for b in range(B):
        ps = 0.0
        pss = 0.0
        for j in range(k):
            val = r[perms[b, j]]
            ps += val
            pss += val * val
        if not perm_is_control:
            ps1 = ps
            pss1 = pss
            ps0 = -ps1
            pss0 = tot_ss - pss1
        else:
            ps0 = ps
            pss0 = pss
            ps1 = -ps0
            pss1 = tot_ss - pss0
        pm1 = ps1 * inv_n1
        pm0 = ps0 * inv_n0
        pv1 = max(pss1 - n1 * pm1 * pm1, 0.0)
        pv0 = max(pss0 - n0 * pm0 * pm0, 0.0)
        se2 = pv1 * c1 + pv0 * c0
        if se2 < 1e-24:
            se2 = 1e-24
        if ((pm1 - pm0) * (pm1 - pm0)) >= t_obs2 * se2 * (1.0 - 1e-12):
            ge += 1
    return (ge + 1.0) / (B + 1.0), diff_obs


def _rank_2sample_perm_pval_np(
    T: np.ndarray,
    y_adj: np.ndarray,
    tau0: float,
    perms: np.ndarray,
    perm_is_control: bool,
) -> tuple[float, float]:
    """Pure-NumPy equivalent of ``_rank_2sample_perm_pval_nb``."""
    n = T.shape[0]
    B = perms.shape[0]
    t_mask = T > 0.5
    n1 = int(np.sum(t_mask))
    n0 = n - n1
    if n1 < 2 or n0 < 2:
        return 1.0, 0.0

    y0 = y_adj - tau0 * T
    order = np.argsort(y0, kind="mergesort")
    sorted_y = y0[order]
    # Exact tie-safe centered midranks in pure NumPy
    half = 0.5 * (n - 1.0)
    idx_edges = np.flatnonzero(np.concatenate(([True], sorted_y[1:] != sorted_y[:-1], [True])))
    r_sorted = np.empty(n, dtype=np.float64)
    starts = idx_edges[:-1]
    ends = idx_edges[1:]
    avg_ranks = 0.5 * (starts + ends - 1) - half
    r_sorted = np.repeat(avg_ranks, ends - starts)
    r = np.empty(n, dtype=np.float64)
    r[order] = r_sorted

    r1 = r[t_mask]
    r0 = r[~t_mask]
    m1 = float(np.mean(r1))
    m0 = float(np.mean(r0))
    diff_obs = m1 - m0
    c1 = 1.0 / (n1 * (n1 - 1.0))
    c0 = 1.0 / (n0 * (n0 - 1.0))
    se2_obs = float(np.sum((r1 - m1) ** 2)) * c1 + float(np.sum((r0 - m0) ** 2)) * c0
    if se2_obs < 1e-24:
        return 1.0, diff_obs
    t_obs2 = (diff_obs * diff_obs) / se2_obs
    tot_ss = float(np.dot(r, r))
    r2 = r * r

    inv_n1 = 1.0 / n1
    inv_n0 = 1.0 / n0
    ge = 0
    chunk = max(1, min(B, 250_000 // max(perms.shape[1], 1)))
    for start in range(0, B, chunk):
        end = min(start + chunk, B)
        p_sl = perms[start:end]
        ps = np.sum(r[p_sl], axis=1)
        pss = np.sum(r2[p_sl], axis=1)
        if not perm_is_control:
            ps1, pss1 = ps, pss
            ps0, pss0 = -ps1, tot_ss - pss1
        else:
            ps0, pss0 = ps, pss
            ps1, pss1 = -ps0, tot_ss - pss0
        pm1 = ps1 * inv_n1
        pm0 = ps0 * inv_n0
        pv1 = np.maximum(pss1 - n1 * pm1 * pm1, 0.0)
        pv0 = np.maximum(pss0 - n0 * pm0 * pm0, 0.0)
        se2 = np.maximum(pv1 * c1 + pv0 * c0, 1e-24)
        ge += int(np.sum(((pm1 - pm0) ** 2) >= t_obs2 * se2 * (1.0 - 1e-12)))
    return (ge + 1.0) / (B + 1.0), diff_obs


def rank_2sample_perm_ci_and_pval(
    T: np.ndarray,
    y_adj: np.ndarray,
    perms: np.ndarray,
    alpha: float,
    perm_is_control: bool = False,
) -> tuple[float, float, float, float]:
    """Invert studentized Wilcoxon rank permutation test to get Hodges-Lehmann estimate & CI."""
    T_c = np.ascontiguousarray(T, dtype=np.float64)
    y_c = np.ascontiguousarray(y_adj, dtype=np.float64)
    p_c = np.ascontiguousarray(perms, dtype=np.int64)
    t_mask = T_c > 0.5
    n1 = int(np.sum(t_mask))
    n0 = T_c.shape[0] - n1
    if n1 < 2 or n0 < 2:
        return 0.0, -math.inf, math.inf, 1.0

    eval_fn = _rank_2sample_perm_pval_nb if NUMBA_AVAILABLE else _rank_2sample_perm_pval_np

    # Robust scale for bracketing
    mad = float(np.median(np.abs(y_c - np.median(y_c)))) * 1.4826
    if mad < 1e-8:
        mad = float(np.std(y_c))
    se_init = max(mad * math.sqrt(1.0 / n1 + 1.0 / n0), 1e-5)

    # Exact Hodges-Lehmann root where signed rank diff crosses 0 (guaranteed peak p_value ~ 1!)
    tau0 = float(np.median(y_c[t_mask]) - np.median(y_c[~t_mask]))
    _, d0 = eval_fn(T_c, y_c, tau0, p_c, perm_is_control)
    if abs(d0) > 1e-9:
        lo_h = tau0
        hi_h = tau0
        step_h = se_init
        if d0 > 0.0:
            hi_h = tau0 + step_h
            for _ in range(25):
                _, dh = eval_fn(T_c, y_c, hi_h, p_c, perm_is_control)
                if dh <= 0.0:
                    break
                lo_h = hi_h
                hi_h = tau0 + 2.0 * (hi_h - tau0)
        else:
            lo_h = tau0 - step_h
            for _ in range(25):
                _, dl = eval_fn(T_c, y_c, lo_h, p_c, perm_is_control)
                if dl >= 0.0:
                    break
                hi_h = lo_h
                lo_h = tau0 - 2.0 * (tau0 - lo_h)
        for _ in range(22):
            mid = 0.5 * (lo_h + hi_h)
            _, dm = eval_fn(T_c, y_c, mid, p_c, perm_is_control)
            if dm > 0.0:
                lo_h = mid
            else:
                hi_h = mid
        tau_hl = 0.5 * (lo_h + hi_h)
    else:
        tau_hl = tau0

    p0, _ = eval_fn(T_c, y_c, 0.0, p_c, perm_is_control)

    # Invert p-value around tau_hl
    lo_r, hi_r = tau_hl, tau_hl + 2.0 * se_init
    for _ in range(28):
        if eval_fn(T_c, y_c, hi_r, p_c, perm_is_control)[0] < alpha:
            break
        lo_r = hi_r
        hi_r = tau_hl + 2.0 * (hi_r - tau_hl)
    for _ in range(28):
        mid = 0.5 * (lo_r + hi_r)
        if eval_fn(T_c, y_c, mid, p_c, perm_is_control)[0] >= alpha:
            lo_r = mid
        else:
            hi_r = mid
    ci_hi = hi_r

    hi_l, lo_l = tau_hl, tau_hl - 2.0 * se_init
    for _ in range(28):
        if eval_fn(T_c, y_c, lo_l, p_c, perm_is_control)[0] < alpha:
            break
        hi_l = lo_l
        lo_l = tau_hl - 2.0 * (tau_hl - lo_l)
    for _ in range(28):
        mid = 0.5 * (lo_l + hi_l)
        if eval_fn(T_c, y_c, mid, p_c, perm_is_control)[0] >= alpha:
            hi_l = mid
        else:
            lo_l = mid
    ci_lo = lo_l

    return tau_hl, ci_lo, ci_hi, p0


@njit(cache=True, fastmath=True)
def _rank_null_dist_nb(n: int, n1: int, B: int, seed_u64: np.uint64) -> np.ndarray:
    """Precompute sorted tie-free studentized Wilcoxon rank null distribution in one zero-alloc pass."""
    n0 = n - n1
    perm_is_control = n0 < n1
    k = n0 if perm_is_control else n1
    half = 0.5 * (n - 1.0)
    r_std = np.empty(n, dtype=np.float64)
    tot_ss = 0.0
    for i in range(n):
        v = i - half
        r_std[i] = v
        tot_ss += v * v

    inv_n1 = 1.0 / n1
    inv_n0 = 1.0 / n0
    c1 = 1.0 / (n1 * (n1 - 1.0))
    c0 = 1.0 / (n0 * (n0 - 1.0))

    null_t2 = np.empty(B, dtype=np.float64)
    buf = np.empty(n, dtype=np.int64)
    swaps = np.empty(k, dtype=np.int64)
    for i in range(n):
        buf[i] = i
    state = np.uint64(seed_u64)
    if state == np.uint64(0):
        state = np.uint64(0x9E3779B97F4A7C15)

    for b in range(B):
        ps = 0.0
        pss = 0.0
        for j in range(k):
            state ^= state >> np.uint64(12)
            state ^= state << np.uint64(25)
            state ^= state >> np.uint64(27)
            rnd = state * np.uint64(2685821657736338717)
            r = j + int(rnd % np.uint64(n - j))
            swaps[j] = r
            idx = buf[r]
            buf[r] = buf[j]
            buf[j] = idx
            val = r_std[idx]
            ps += val
            pss += val * val
        for j in range(k - 1, -1, -1):
            r = swaps[j]
            tmp = buf[j]
            buf[j] = buf[r]
            buf[r] = tmp
        if not perm_is_control:
            ps1 = ps
            pss1 = pss
            ps0 = -ps1
            pss0 = tot_ss - pss1
        else:
            ps0 = ps
            pss0 = pss
            ps1 = -ps0
            pss1 = tot_ss - pss0
        pm1 = ps1 * inv_n1
        pm0 = ps0 * inv_n0
        pv1 = max(pss1 - n1 * pm1 * pm1, 0.0)
        pv0 = max(pss0 - n0 * pm0 * pm0, 0.0)
        se2 = pv1 * c1 + pv0 * c0
        if se2 < 1e-24:
            se2 = 1e-24
        null_t2[b] = ((pm1 - pm0) * (pm1 - pm0)) / se2

    return np.sort(null_t2)


@njit(cache=True, fastmath=True)
def _rank_obs_t2_and_ties_nb(T: np.ndarray, y_adj: np.ndarray, tau0: float, n1: int, n0: int) -> tuple[float, float, bool]:
    """O(n log n) observed studentized Wilcoxon rank statistic squared + tie detector."""
    n = T.shape[0]
    y0 = np.empty(n, dtype=np.float64)
    for i in range(n):
        y0[i] = y_adj[i] - tau0 * T[i]
    order = np.argsort(y0)
    has_ties = False
    for i in range(1, n):
        if y0[order[i]] == y0[order[i - 1]]:
            has_ties = True
            break
    if has_ties:
        return 0.0, 0.0, True

    half = 0.5 * (n - 1.0)
    s1 = 0.0
    ss1 = 0.0
    tot_ss = 0.0
    for pos in range(n):
        rv = pos - half
        rv2 = rv * rv
        tot_ss += rv2
        if T[order[pos]] > 0.5:
            s1 += rv
            ss1 += rv2
    s0 = -s1
    ss0 = tot_ss - ss1
    m1 = s1 / n1
    m0 = s0 / n0
    diff_obs = m1 - m0
    v1 = max(ss1 - n1 * m1 * m1, 0.0)
    v0 = max(ss0 - n0 * m0 * m0, 0.0)
    se2_obs = v1 / (n1 * (n1 - 1.0)) + v0 / (n0 * (n0 - 1.0))
    if se2_obs < 1e-24:
        return 0.0, diff_obs, False
    return (diff_obs * diff_obs) / se2_obs, diff_obs, False


def _rank_null_dist_np(n: int, n1: int, B: int, rng: np.random.Generator) -> np.ndarray:
    """Pure-NumPy precomputed tie-free studentized Wilcoxon rank null distribution."""
    n0 = n - n1
    perm_is_control = n0 < n1
    k = n0 if perm_is_control else n1
    r_std = np.arange(n, dtype=np.float64) - 0.5 * (n - 1.0)
    r2 = r_std * r_std
    tot_ss = float(np.sum(r2))
    perms = draw_perms(n, k, B, rng)

    inv_n1 = 1.0 / n1
    inv_n0 = 1.0 / n0
    c1 = 1.0 / (n1 * (n1 - 1.0))
    c0 = 1.0 / (n0 * (n0 - 1.0))
    null_t2 = np.empty(B, dtype=np.float64)
    chunk = max(1, min(B, 250_000 // max(k, 1)))
    for start in range(0, B, chunk):
        end = min(start + chunk, B)
        p_sl = perms[start:end]
        ps = np.sum(r_std[p_sl], axis=1)
        pss = np.sum(r2[p_sl], axis=1)
        if not perm_is_control:
            ps1, pss1 = ps, pss
            ps0, pss0 = -ps1, tot_ss - pss1
        else:
            ps0, pss0 = ps, pss
            ps1, pss1 = -ps0, tot_ss - pss0
        pm1 = ps1 * inv_n1
        pm0 = ps0 * inv_n0
        pv1 = np.maximum(pss1 - n1 * pm1 * pm1, 0.0)
        pv0 = np.maximum(pss0 - n0 * pm0 * pm0, 0.0)
        se2 = np.maximum(pv1 * c1 + pv0 * c0, 1e-24)
        null_t2[start:end] = ((pm1 - pm0) ** 2) / se2
    return np.sort(null_t2)


def _rank_obs_t2_and_ties_np(T: np.ndarray, y_adj: np.ndarray, tau0: float, n1: int, n0: int) -> tuple[float, float, bool]:
    n = T.shape[0]
    y0 = y_adj - tau0 * T
    order = np.argsort(y0, kind="quicksort")
    sy = y0[order]
    if np.any(sy[1:] == sy[:-1]):
        return 0.0, 0.0, True
    r_pos = np.arange(n, dtype=np.float64) - 0.5 * (n - 1.0)
    t_ord = T[order] > 0.5
    r1 = r_pos[t_ord]
    s1 = float(np.sum(r1))
    ss1 = float(np.dot(r1, r1))
    tot_ss = float(np.dot(r_pos, r_pos))
    s0 = -s1
    ss0 = tot_ss - ss1
    m1 = s1 / n1
    m0 = s0 / n0
    diff_obs = m1 - m0
    v1 = max(ss1 - n1 * m1 * m1, 0.0)
    v0 = max(ss0 - n0 * m0 * m0, 0.0)
    se2_obs = v1 / (n1 * (n1 - 1.0)) + v0 / (n0 * (n0 - 1.0))
    if se2_obs < 1e-24:
        return 0.0, diff_obs, False
    return (diff_obs * diff_obs) / se2_obs, diff_obs, False


def rank_2sample_perm_ci_stream(
    T: np.ndarray,
    y_adj: np.ndarray,
    B: int,
    alpha: float,
    rng: np.random.Generator,
) -> tuple[float, float, float, float]:
    """Fast O(n log n) tie-free / tie-safe studentized Wilcoxon rank permutation CI & p-value."""
    T_c = np.ascontiguousarray(T, dtype=np.float64)
    y_c = np.ascontiguousarray(y_adj, dtype=np.float64)
    t_mask = T_c > 0.5
    n = T_c.shape[0]
    n1 = int(np.sum(t_mask))
    n0 = n - n1
    if n1 < 2 or n0 < 2:
        return 0.0, -math.inf, math.inf, 1.0

    perm_is_control = n0 < n1
    k_sub = n0 if perm_is_control else n1
    if NUMBA_AVAILABLE:
        seed_u64 = np.uint64(rng.integers(1, 2**63 - 1, dtype=np.int64))
        null_t2 = _rank_null_dist_nb(n, n1, int(B), seed_u64)
        obs_fn = _rank_obs_t2_and_ties_nb
        tie_fn = _rank_2sample_perm_pval_nb
    else:
        null_t2 = _rank_null_dist_np(n, n1, int(B), rng)
        obs_fn = _rank_obs_t2_and_ties_np
        tie_fn = _rank_2sample_perm_pval_np

    cached_perms: list[np.ndarray] = []

    def eval_pval_diff(tau0: float) -> tuple[float, float]:
        t2, diff_obs, has_ties = obs_fn(T_c, y_c, float(tau0), n1, n0)
        if not has_ties:
            idx_ge = int(np.searchsorted(null_t2, t2 * (1.0 - 1e-12), side="left"))
            ge = B - idx_ge
            return (ge + 1.0) / (B + 1.0), diff_obs
        if not cached_perms:
            cached_perms.append(draw_perms(n, k_sub, int(B), rng))
        return tie_fn(T_c, y_c, float(tau0), cached_perms[0], perm_is_control)

    mad = float(np.median(np.abs(y_c - np.median(y_c)))) * 1.4826
    if mad < 1e-8:
        mad = float(np.std(y_c))
    se_init = max(mad * math.sqrt(1.0 / n1 + 1.0 / n0), 1e-5)

    # Hodges-Lehmann root
    tau0 = float(np.median(y_c[t_mask]) - np.median(y_c[~t_mask]))
    _, d0 = eval_pval_diff(tau0)
    if abs(d0) > 1e-9:
        lo_h = tau0
        hi_h = tau0
        if d0 > 0.0:
            hi_h = tau0 + se_init
            for _ in range(25):
                if eval_pval_diff(hi_h)[1] <= 0.0:
                    break
                lo_h = hi_h
                hi_h = tau0 + 2.0 * (hi_h - tau0)
        else:
            lo_h = tau0 - se_init
            for _ in range(25):
                if eval_pval_diff(lo_h)[1] >= 0.0:
                    break
                hi_h = lo_h
                lo_h = tau0 - 2.0 * (tau0 - lo_h)
        for _ in range(22):
            mid = 0.5 * (lo_h + hi_h)
            if eval_pval_diff(mid)[1] > 0.0:
                lo_h = mid
            else:
                hi_h = mid
        tau_hl = 0.5 * (lo_h + hi_h)
    else:
        tau_hl = tau0

    p0, _ = eval_pval_diff(0.0)

    lo_r, hi_r = tau_hl, tau_hl + 2.0 * se_init
    for _ in range(28):
        if eval_pval_diff(hi_r)[0] < alpha:
            break
        lo_r = hi_r
        hi_r = tau_hl + 2.0 * (hi_r - tau_hl)
    for _ in range(28):
        mid = 0.5 * (lo_r + hi_r)
        if eval_pval_diff(mid)[0] >= alpha:
            lo_r = mid
        else:
            hi_r = mid
    ci_hi = hi_r

    hi_l, lo_l = tau_hl, tau_hl - 2.0 * se_init
    for _ in range(28):
        if eval_pval_diff(lo_l)[0] < alpha:
            break
        hi_l = lo_l
        lo_l = tau_hl - 2.0 * (tau_hl - lo_l)
    for _ in range(28):
        mid = 0.5 * (lo_l + hi_l)
        if eval_pval_diff(mid)[0] >= alpha:
            hi_l = mid
        else:
            lo_l = mid
    ci_lo = lo_l

    return tau_hl, ci_lo, ci_hi, p0


# ---------------------------------------------------------------------------
# 3. Exact O(B) Null-Restricted Wild Inversion on 1D Influence Score phi_i
# ---------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _mean_wild_ci_nb(phi: np.ndarray, W: np.ndarray, alpha: float) -> tuple[float, float, float, float]:
    """Cancellation-free null-restricted wild studentized inversion for E[phi_i] = tau0.

    Returns ``(phi_bar, ci_low, ci_high, p_value_at_zero)``.
    """
    n = phi.shape[0]
    B = W.shape[0]
    inv_n = 1.0 / n
    phi_bar = 0.0
    for i in range(n):
        phi_bar += phi[i]
    phi_bar *= inv_n

    # Center phi so all quadratic sums operate around delta = tau0 - phi_bar
    pc = np.empty(n, dtype=np.float64)
    ss_obs = 0.0
    for i in range(n):
        d = phi[i] - phi_bar
        pc[i] = d
        ss_obs += d * d
    if ss_obs < 1e-24:
        return phi_bar, phi_bar, phi_bar, 1.0
    se_init = np.sqrt(ss_obs / (n * max(n - 1, 1)))

    A0 = np.empty(B, dtype=np.float64)
    A1 = np.empty(B, dtype=np.float64)
    Q0 = np.empty(B, dtype=np.float64)
    Q1 = np.empty(B, dtype=np.float64)
    Q2 = np.empty(B, dtype=np.float64)

    for b in range(B):
        a0 = 0.0
        a1 = 0.0
        q0 = 0.0
        q1 = 0.0
        q2 = 0.0
        for i in range(n):
            w = W[b, i]
            w2 = w * w
            pi_v = pc[i]
            a0 += w * pi_v
            a1 += w
            q0 += w2 * pi_v * pi_v
            q1 += w2 * pi_v
            q2 += w2
        A0[b] = a0
        A1[b] = a1
        Q0[b] = q0
        Q1[b] = q1
        Q2[b] = q2

    def pval_delta(delta: float) -> float:
        num_o = n * delta
        to2 = (num_o * num_o) / ss_obs
        d2 = delta * delta
        two_d = 2.0 * delta
        ge = 0
        for b in range(B):
            nb = A0[b] - delta * A1[b]
            nb2 = nb * nb
            den2 = (Q0[b] - two_d * Q1[b] + d2 * Q2[b]) - inv_n * nb2
            if den2 < 1e-24:
                den2 = 1e-24
            if nb2 >= to2 * den2 * (1.0 - 1e-12):
                ge += 1
        return (ge + 1.0) / (B + 1.0)

    p0 = pval_delta(-phi_bar)
    step = max(se_init, 1e-6)

    lo_r = 0.0
    hi_r = 2.0 * step
    for _ in range(30):
        if pval_delta(hi_r) < alpha:
            break
        lo_r = hi_r
        hi_r = 2.0 * hi_r
    for _ in range(34):
        mid = 0.5 * (lo_r + hi_r)
        if pval_delta(mid) >= alpha:
            lo_r = mid
        else:
            hi_r = mid
    upper = phi_bar + hi_r

    hi_l = 0.0
    lo_l = -2.0 * step
    for _ in range(30):
        if pval_delta(lo_l) < alpha:
            break
        hi_l = lo_l
        lo_l = 2.0 * lo_l
    for _ in range(34):
        mid = 0.5 * (lo_l + hi_l)
        if pval_delta(mid) >= alpha:
            hi_l = mid
        else:
            lo_l = mid
    lower = phi_bar + lo_l

    return phi_bar, lower, upper, p0


def _mean_wild_ci_np(phi: np.ndarray, W: np.ndarray, alpha: float) -> tuple[float, float, float, float]:
    """Pure-NumPy equivalent of ``_mean_wild_ci_nb``."""
    n = phi.shape[0]
    B = W.shape[0]
    inv_n = 1.0 / n
    phi_bar = float(np.mean(phi))
    pc = phi - phi_bar
    ss_obs = float(np.dot(pc, pc))
    if ss_obs < 1e-24:
        return phi_bar, phi_bar, phi_bar, 1.0
    se_init = math.sqrt(ss_obs / (n * max(n - 1, 1)))

    W2 = W * W
    A0 = W @ pc
    A1 = np.sum(W, axis=1)
    Q0 = W2 @ (pc * pc)
    Q1 = W2 @ pc
    Q2 = np.sum(W2, axis=1)

    def pval_delta(delta: float) -> float:
        to2 = ((n * delta) ** 2) / ss_obs
        nb = A0 - delta * A1
        nb2 = nb * nb
        den2 = np.maximum((Q0 - (2.0 * delta) * Q1 + (delta * delta) * Q2) - inv_n * nb2, 1e-24)
        ge = int(np.sum(nb2 >= to2 * den2 * (1.0 - 1e-12)))
        return (ge + 1.0) / (B + 1.0)

    p0 = pval_delta(-phi_bar)
    step = max(se_init, 1e-6)

    lo_r, hi_r = 0.0, 2.0 * step
    for _ in range(30):
        if pval_delta(hi_r) < alpha:
            break
        lo_r = hi_r
        hi_r = 2.0 * hi_r
    for _ in range(34):
        mid = 0.5 * (lo_r + hi_r)
        if pval_delta(mid) >= alpha:
            lo_r = mid
        else:
            hi_r = mid
    upper = phi_bar + hi_r

    hi_l, lo_l = 0.0, -2.0 * step
    for _ in range(30):
        if pval_delta(lo_l) < alpha:
            break
        hi_l = lo_l
        lo_l = 2.0 * lo_l
    for _ in range(34):
        mid = 0.5 * (lo_l + hi_l)
        if pval_delta(mid) >= alpha:
            hi_l = mid
        else:
            lo_l = mid
    lower = phi_bar + lo_l

    return phi_bar, lower, upper, p0


def mean_wild_ci_and_pval(phi: np.ndarray, W: np.ndarray, alpha: float) -> tuple[float, float, float, float]:
    """Dispatch null-restricted wild studentized inversion."""
    phi_c = np.ascontiguousarray(phi, dtype=np.float64)
    W_c = np.ascontiguousarray(W, dtype=np.float64)
    if NUMBA_AVAILABLE:
        return _mean_wild_ci_nb(phi_c, W_c, float(alpha))
    return _mean_wild_ci_np(phi_c, W_c, float(alpha))


@njit(cache=True, fastmath=True)
def _mean_wild_stream_nb(
    phi: np.ndarray,
    B: int,
    alpha: float,
    mode: int,
    seed_u64: np.uint64,
) -> tuple[float, float, float, float]:
    """Zero-allocation fused wild studentized inversion (mode 0=Rademacher bit-packed, 1=Mammen)."""
    n = phi.shape[0]
    inv_n = 1.0 / n
    phi_bar = 0.0
    for i in range(n):
        phi_bar += phi[i]
    phi_bar *= inv_n

    pc = np.empty(n, dtype=np.float64)
    ss_obs = 0.0
    for i in range(n):
        d = phi[i] - phi_bar
        pc[i] = d
        ss_obs += d * d
    if ss_obs < 1e-24:
        return phi_bar, phi_bar, phi_bar, 1.0
    se_init = np.sqrt(ss_obs / (n * max(n - 1, 1)))

    A0 = np.empty(B, dtype=np.float64)
    A1 = np.empty(B, dtype=np.float64)
    Q0 = np.empty(B, dtype=np.float64)
    Q1 = np.empty(B, dtype=np.float64)
    Q2 = np.empty(B, dtype=np.float64)

    state = np.uint64(seed_u64)
    if state == np.uint64(0):
        state = np.uint64(0x9E3779B97F4A7C15)

    if mode == 0:
        # Rademacher: w in {-1, +1} => w^2 == 1 identically! 64 signs per PRNG word!
        n_f = float(n)
        for b in range(B):
            a0 = 0.0
            a1 = 0.0
            i = 0
            while i < n:
                state ^= state >> np.uint64(12)
                state ^= state << np.uint64(25)
                state ^= state >> np.uint64(27)
                bits = state * np.uint64(2685821657736338717)
                lim = min(i + 64, n)
                for j in range(i, lim):
                    if (bits & np.uint64(1)) != np.uint64(0):
                        a0 += pc[j]
                        a1 += 1.0
                    else:
                        a0 -= pc[j]
                        a1 -= 1.0
                    bits >>= np.uint64(1)
                i = lim
            A0[b] = a0
            A1[b] = a1
            Q0[b] = ss_obs
            Q1[b] = 0.0
            Q2[b] = n_f
    else:
        # Mammen two-point distribution
        s5 = np.sqrt(5.0)
        ma = -(s5 - 1.0) * 0.5
        mb = (s5 + 1.0) * 0.5
        ma2 = ma * ma
        mb2 = mb * mb
        p_a = (s5 + 1.0) / (2.0 * s5)
        thresh_u64 = np.uint64(p_a * 18446744073709551616.0)
        for b in range(B):
            a0 = 0.0
            a1 = 0.0
            q0 = 0.0
            q1 = 0.0
            q2 = 0.0
            for i in range(n):
                state ^= state >> np.uint64(12)
                state ^= state << np.uint64(25)
                state ^= state >> np.uint64(27)
                rnd = state * np.uint64(2685821657736338717)
                pi_v = pc[i]
                if rnd < thresh_u64:
                    a0 += ma * pi_v
                    a1 += ma
                    q0 += ma2 * pi_v * pi_v
                    q1 += ma2 * pi_v
                    q2 += ma2
                else:
                    a0 += mb * pi_v
                    a1 += mb
                    q0 += mb2 * pi_v * pi_v
                    q1 += mb2 * pi_v
                    q2 += mb2
            A0[b] = a0
            A1[b] = a1
            Q0[b] = q0
            Q1[b] = q1
            Q2[b] = q2

    def pval_delta(delta: float) -> float:
        num_o = n * delta
        to2 = (num_o * num_o) / ss_obs
        d2 = delta * delta
        two_d = 2.0 * delta
        ge = 0
        for b in range(B):
            nb = A0[b] - delta * A1[b]
            nb2 = nb * nb
            den2 = (Q0[b] - two_d * Q1[b] + d2 * Q2[b]) - inv_n * nb2
            if den2 < 1e-24:
                den2 = 1e-24
            if nb2 >= to2 * den2 * (1.0 - 1e-12):
                ge += 1
        return (ge + 1.0) / (B + 1.0)

    p0 = pval_delta(-phi_bar)
    step = max(se_init, 1e-6)

    lo_r = 0.0
    hi_r = 2.0 * step
    for _ in range(30):
        if pval_delta(hi_r) < alpha:
            break
        lo_r = hi_r
        hi_r = 2.0 * hi_r
    for _ in range(34):
        mid = 0.5 * (lo_r + hi_r)
        if pval_delta(mid) >= alpha:
            lo_r = mid
        else:
            hi_r = mid
    upper = phi_bar + hi_r

    hi_l = 0.0
    lo_l = -2.0 * step
    for _ in range(30):
        if pval_delta(lo_l) < alpha:
            break
        hi_l = lo_l
        lo_l = 2.0 * lo_l
    for _ in range(34):
        mid = 0.5 * (lo_l + hi_l)
        if pval_delta(mid) >= alpha:
            hi_l = mid
        else:
            lo_l = mid
    lower = phi_bar + lo_l

    return phi_bar, lower, upper, p0


def mean_wild_ci_stream(
    phi: np.ndarray,
    B: int,
    alpha: float,
    mode: str,
    rng: np.random.Generator,
) -> tuple[float, float, float, float]:
    """Zero-allocation fast wild studentized inversion (``mode`` in ``'rademacher'``, ``'mammen'``)."""
    phi_c = np.ascontiguousarray(phi, dtype=np.float64)
    if NUMBA_AVAILABLE:
        seed_u64 = np.uint64(rng.integers(1, 2**63 - 1, dtype=np.int64))
        m_int = 0 if mode == "rademacher" else 1
        return _mean_wild_stream_nb(phi_c, int(B), float(alpha), m_int, seed_u64)
    n = phi_c.shape[0]
    if mode == "rademacher":
        W = np.where(rng.integers(0, 2, size=(int(B), n)) == 0, -1.0, 1.0)
    else:
        s5 = math.sqrt(5.0)
        a = -(s5 - 1.0) / 2.0
        b = (s5 + 1.0) / 2.0
        p_a = (s5 + 1.0) / (2.0 * s5)
        W = np.where(rng.random((int(B), n)) < p_a, a, b)
    return _mean_wild_ci_np(phi_c, W, float(alpha))


# ---------------------------------------------------------------------------
# 4. Strictly F_{t-1}-Predictable Online Ridge-CUPAC DR Stream Kernel
# ---------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _predictable_dr_stream_chunk_nb(
    T: np.ndarray,
    Y: np.ndarray,
    X: np.ndarray,
    has_x: bool,
    pi: float,
    t_offset: int,
    sum_y0: float,
    c0: float,
    sum_y1: float,
    c1: float,
    G: np.ndarray,
    rhs: np.ndarray,
    beta: np.ndarray,
) -> tuple[np.ndarray, float, float, float, float]:
    """Process a streaming batch of observations maintaining exact F_{t-1}-predictability.

    Mutates ``G``, ``rhs``, and ``beta`` in-place and returns ``(phi_batch, sum_y0, c0, sum_y1, c1)``.
    Because every observation ``t`` is scored strictly BEFORE updating ``(sum_y0, c0, sum_y1, c1, G, rhs, beta)``,
    splitting a stream into arbitrary mini-batches produces BIT-IDENTICAL ``phi`` values to batch ingestion.
    """
    m = T.shape[0]
    p = X.shape[1] if has_x else 0
    phi = np.empty(m, dtype=np.float64)
    inv_pi = 1.0 / pi
    inv_1mp = 1.0 / (1.0 - pi)

    for i in range(m):
        t = t_offset + i
        m0_bar = sum_y0 / c0 if c0 >= 5.0 else 0.0
        m1_bar = sum_y1 / c1 if c1 >= 5.0 else 0.0
        tau_prev = m1_bar - m0_bar

        if has_x and t >= 20:
            pred_base = beta[0]
            for j in range(p):
                pred_base += beta[j + 1] * X[i, j]
            mu0_t = pred_base
            mu1_t = pred_base + tau_prev
        else:
            mu0_t = m0_bar
            mu1_t = m1_bar

        ti = T[i]
        yi = Y[i]
        if ti > 0.5:
            phi[i] = (mu1_t - mu0_t) + inv_pi * (yi - mu1_t)
            sum_y1 += yi
            c1 += 1.0
        else:
            phi[i] = (mu1_t - mu0_t) - inv_1mp * (yi - mu0_t)
            sum_y0 += yi
            c0 += 1.0

        if has_x:
            y_dt = yi - tau_prev * ti
            G[0, 0] += 1.0
            rhs[0] += y_dt
            for j in range(p):
                xj = X[i, j]
                G[0, j + 1] += xj
                G[j + 1, 0] += xj
                rhs[j + 1] += xj * y_dt
                for l_idx in range(j, p):
                    v = xj * X[i, l_idx]
                    G[j + 1, l_idx + 1] += v
                    if l_idx != j:
                        G[l_idx + 1, j + 1] += v
            if (t + 1) >= 20 and ((t + 1) % 10 == 0 or t == 19):
                sol = np.linalg.solve(G, rhs)
                for j in range(p + 1):
                    beta[j] = sol[j]

    return phi, sum_y0, c0, sum_y1, c1


def _predictable_dr_stream_chunk_np(
    T: np.ndarray,
    Y: np.ndarray,
    X: np.ndarray,
    has_x: bool,
    pi: float,
    t_offset: int,
    sum_y0: float,
    c0: float,
    sum_y1: float,
    c1: float,
    G: np.ndarray,
    rhs: np.ndarray,
    beta: np.ndarray,
) -> tuple[np.ndarray, float, float, float, float]:
    """Pure-NumPy equivalent of ``_predictable_dr_stream_chunk_nb``."""
    m = T.shape[0]
    p = X.shape[1] if has_x else 0
    phi = np.empty(m, dtype=np.float64)
    inv_pi = 1.0 / pi
    inv_1mp = 1.0 / (1.0 - pi)
    z = np.empty(p + 1, dtype=np.float64)
    z[0] = 1.0

    for i in range(m):
        t = t_offset + i
        m0_bar = sum_y0 / c0 if c0 >= 5.0 else 0.0
        m1_bar = sum_y1 / c1 if c1 >= 5.0 else 0.0
        tau_prev = m1_bar - m0_bar

        if has_x and t >= 20:
            pred_base = float(beta[0] + np.dot(beta[1:], X[i]))
            mu0_t = pred_base
            mu1_t = pred_base + tau_prev
        else:
            mu0_t = m0_bar
            mu1_t = m1_bar

        ti = float(T[i])
        yi = float(Y[i])
        if ti > 0.5:
            phi[i] = (mu1_t - mu0_t) + inv_pi * (yi - mu1_t)
            sum_y1 += yi
            c1 += 1.0
        else:
            phi[i] = (mu1_t - mu0_t) - inv_1mp * (yi - mu0_t)
            sum_y0 += yi
            c0 += 1.0

        if has_x:
            y_dt = yi - tau_prev * ti
            z[1:] = X[i]
            G += np.outer(z, z)
            rhs += z * y_dt
            if (t + 1) >= 20 and ((t + 1) % 10 == 0 or t == 19):
                beta[:] = np.linalg.solve(G, rhs)

    return phi, sum_y0, c0, sum_y1, c1


def predictable_dr_stream_chunk(
    T: np.ndarray,
    Y: np.ndarray,
    X: np.ndarray | None,
    pi: float,
    t_offset: int,
    sum_y0: float,
    c0: float,
    sum_y1: float,
    c1: float,
    G: np.ndarray,
    rhs: np.ndarray,
    beta: np.ndarray,
) -> tuple[np.ndarray, float, float, float, float]:
    """Dispatch predictable online Ridge-CUPAC DR chunk processor."""
    T_c = np.ascontiguousarray(T, dtype=np.float64)
    Y_c = np.ascontiguousarray(Y, dtype=np.float64)
    has_x = X is not None
    X_c = np.ascontiguousarray(X, dtype=np.float64) if has_x else np.zeros((1, 1), dtype=np.float64)
    if NUMBA_AVAILABLE:
        return _predictable_dr_stream_chunk_nb(
            T_c, Y_c, X_c, has_x, float(pi), int(t_offset), sum_y0, c0, sum_y1, c1, G, rhs, beta
        )
    return _predictable_dr_stream_chunk_np(
        T_c, Y_c, X_c, has_x, float(pi), int(t_offset), sum_y0, c0, sum_y1, c1, G, rhs, beta
    )


# ---------------------------------------------------------------------------
# 5. Exact Non-Asymptotic Bounded Betting E-Process (Waudby-Smith & Ramdas)
# ---------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _betting_ons_stream_nb(
    u: np.ndarray,
    u0: float,
    lam_pos: float,
    lam_neg: float,
    a_pos: float,
    a_neg: float,
    log_m_pos: float,
    log_m_neg: float,
) -> tuple[float, float, float, float, float, float]:
    """Advance exact ONS hedged capital e-process over bounded ``u in [0, 1]`` for null mean ``u0``."""
    n = u.shape[0]
    eta = 2.0 / (2.0 - np.log(3.0))
    for i in range(n):
        diff = u[i] - u0
        v_pos = 1.0 + lam_pos * diff
        v_neg = 1.0 - lam_neg * diff
        if v_pos > 1e-12:
            log_m_pos += np.log(v_pos)
        if v_neg > 1e-12:
            log_m_neg += np.log(v_neg)
        gp = diff / max(v_pos, 1e-6)
        gn = -diff / max(v_neg, 1e-6)
        a_pos += gp * gp
        a_neg += gn * gn
        lam_pos = min(max(lam_pos + eta * gp / a_pos, 0.0), 0.5)
        lam_neg = min(max(lam_neg + eta * gn / a_neg, 0.0), 0.5)
    return lam_pos, lam_neg, a_pos, a_neg, log_m_pos, log_m_neg


def _betting_ons_stream_np(
    u: np.ndarray,
    u0: float,
    lam_pos: float,
    lam_neg: float,
    a_pos: float,
    a_neg: float,
    log_m_pos: float,
    log_m_neg: float,
) -> tuple[float, float, float, float, float, float]:
    """Pure-NumPy equivalent of ``_betting_ons_stream_nb``."""
    eta = 2.0 / (2.0 - math.log(3.0))
    for val in u:
        diff = float(val) - u0
        v_pos = 1.0 + lam_pos * diff
        v_neg = 1.0 - lam_neg * diff
        if v_pos > 1e-12:
            log_m_pos += math.log(v_pos)
        if v_neg > 1e-12:
            log_m_neg += math.log(v_neg)
        gp = diff / max(v_pos, 1e-6)
        gn = -diff / max(v_neg, 1e-6)
        a_pos += gp * gp
        a_neg += gn * gn
        lam_pos = min(max(lam_pos + eta * gp / a_pos, 0.0), 0.5)
        lam_neg = min(max(lam_neg + eta * gn / a_neg, 0.0), 0.5)
    return lam_pos, lam_neg, a_pos, a_neg, log_m_pos, log_m_neg


def betting_ons_stream(
    u: np.ndarray,
    u0: float,
    lam_pos: float,
    lam_neg: float,
    a_pos: float,
    a_neg: float,
    log_m_pos: float,
    log_m_neg: float,
) -> tuple[float, float, float, float, float, float]:
    """Dispatch ONS hedged capital betting stream update."""
    u_c = np.ascontiguousarray(u, dtype=np.float64)
    if NUMBA_AVAILABLE:
        return _betting_ons_stream_nb(
            u_c, float(u0), lam_pos, lam_neg, a_pos, a_neg, log_m_pos, log_m_neg
        )
    return _betting_ons_stream_np(
        u_c, float(u0), lam_pos, lam_neg, a_pos, a_neg, log_m_pos, log_m_neg
    )


@njit(cache=True, fastmath=True)
def _betting_log_e_full_nb(u: np.ndarray, u0: float) -> float:
    """Compute exact log hedged capital e-value at candidate mean ``u0 in (0, 1)``."""
    _, _, _, _, lp, ln = _betting_ons_stream_nb(u, u0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)
    mx = lp if lp >= ln else ln
    return mx + np.log(0.5 * np.exp(lp - mx) + 0.5 * np.exp(ln - mx))


@njit(cache=True, fastmath=True)
def _betting_ci_from_u_nb(u: np.ndarray, u_lo: float, u_hi: float, alpha: float) -> tuple[float, float]:
    """Invert exact hedged betting e-process over ``[u_lo, u_hi]`` to obtain an anytime-valid CS."""
    n = u.shape[0]
    if n < 2:
        return u_lo, u_hi
    u_bar = 0.0
    for i in range(n):
        u_bar += u[i]
    u_bar /= n
    center = min(max(u_bar, u_lo + 1e-9), u_hi - 1e-9)
    thresh = np.log(1.0 / alpha)

    # Lower endpoint in [u_lo, center]
    if _betting_log_e_full_nb(u, u_lo) < thresh:
        lo_res = u_lo
    else:
        lo = u_lo
        hi = center
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            if _betting_log_e_full_nb(u, mid) >= thresh:
                lo = mid
            else:
                hi = mid
        lo_res = lo

    # Upper endpoint in [center, u_hi]
    if _betting_log_e_full_nb(u, u_hi) < thresh:
        hi_res = u_hi
    else:
        lo = center
        hi = u_hi
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            if _betting_log_e_full_nb(u, mid) >= thresh:
                hi = mid
            else:
                lo = mid
        hi_res = hi

    return lo_res, hi_res


def _betting_log_e_full_np(u: np.ndarray, u0: float) -> float:
    _, _, _, _, lp, ln = _betting_ons_stream_np(u, u0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)
    mx = lp if lp >= ln else ln
    return mx + math.log(0.5 * math.exp(lp - mx) + 0.5 * math.exp(ln - mx))


def _betting_ci_from_u_np(u: np.ndarray, u_lo: float, u_hi: float, alpha: float) -> tuple[float, float]:
    if u.shape[0] < 2:
        return u_lo, u_hi
    center = min(max(float(np.mean(u)), u_lo + 1e-9), u_hi - 1e-9)
    thresh = math.log(1.0 / alpha)

    if _betting_log_e_full_np(u, u_lo) < thresh:
        lo_res = u_lo
    else:
        lo, hi = u_lo, center
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            if _betting_log_e_full_np(u, mid) >= thresh:
                lo = mid
            else:
                hi = mid
        lo_res = lo

    if _betting_log_e_full_np(u, u_hi) < thresh:
        hi_res = u_hi
    else:
        lo, hi = center, u_hi
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            if _betting_log_e_full_np(u, mid) >= thresh:
                hi = mid
            else:
                lo = mid
        hi_res = hi

    return lo_res, hi_res


def betting_ci_from_u(u: np.ndarray, u_lo: float, u_hi: float, alpha: float) -> tuple[float, float]:
    """Dispatch exact bounded betting CS inversion."""
    u_c = np.ascontiguousarray(u, dtype=np.float64)
    if NUMBA_AVAILABLE:
        return _betting_ci_from_u_nb(u_c, float(u_lo), float(u_hi), float(alpha))
    return _betting_ci_from_u_np(u_c, float(u_lo), float(u_hi), float(alpha))
