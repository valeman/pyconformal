"""Fast pieces for pyconformal.trackers.

* ``SortedWindow``: the last ``cap`` values in arrival order and in sorted
  order, so quantiles and ranks are read without sorting at every step.
* ``q_linear`` and ``q_inverted``: ``np.quantile(values, q)`` with
  ``method="linear"`` and ``method="inverted_cdf"``, read off the sorted
  values with NumPy's own index and interpolation arithmetic (same numbers).
* ``saocp_radius`` and ``saocp_step``: SAOCP's expert loop, compiled when
  numba is installed, with the arithmetic of the pure-Python reference in the
  same order (same numbers).
"""

from __future__ import annotations

import bisect
import math
from collections import deque

import numpy as np

try:  # pragma: no cover - exercised when numba is installed
    from numba import njit

    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        def wrap(f):
            return f

        if args and callable(args[0]):
            return args[0]
        return wrap


def q_linear(srt, q):
    """``np.quantile(values, q)`` (linear method) from the sorted values."""
    n = len(srt)
    q = float(q)
    v = n * q + (1.0 + q * -1.0) - 1
    if v >= n - 1:
        return float(srt[-1])
    if v < 0:
        return float(srt[0])
    fl = math.floor(v)
    a = float(srt[fl])
    b = float(srt[fl + 1])
    g = v - fl
    d = b - a
    if g >= 0.5:
        return b - d * (1 - g)
    return a + d * g


def q_inverted(srt, q):
    """``np.quantile(values, clip(q, 0, 1), method="inverted_cdf")`` from the
    sorted values; 0 for an empty window."""
    n = len(srt)
    if n == 0:
        return 0.0
    q = min(max(float(q), 0.0), 1.0)
    v = n * q - 1
    fl = math.floor(v)
    idx = min(max(int(fl) + (0 if v - fl == 0 else 1), 0), n - 1)
    return float(srt[idx])


def q_inverted_many(srt_array, qs):
    """Vector form of :func:`q_inverted` for many levels."""
    n = srt_array.shape[0]
    q = np.clip(np.asarray(qs, dtype=float), 0.0, 1.0)
    v = n * q - 1
    fl = np.floor(v)
    idx = np.where(v - fl == 0, fl, fl + 1).astype(np.int64)
    return srt_array[np.clip(idx, 0, n - 1)]


_BLOCK = 512


class _SortedBlocks:
    """Two-level sorted list of floats with O(sqrt(n)) insert/delete and
    O(1) min/max access, supporting len(), indexing, iteration and pickling."""

    __slots__ = ("_blocks", "_maxes", "_n")

    def __init__(self, sorted_vals=()):
        vals = list(sorted_vals)
        self._n = len(vals)
        if not vals:
            self._blocks = []
            self._maxes = []
        else:
            step = _BLOCK
            self._blocks = [vals[i : i + step] for i in range(0, len(vals), step)]
            self._maxes = [b[-1] for b in self._blocks]

    def __len__(self):
        return self._n

    def __bool__(self):
        return self._n > 0

    def __iter__(self):
        for b in self._blocks:
            yield from b

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return list(self)[idx]
        n = self._n
        if idx < 0:
            idx += n
        if idx < 0 or idx >= n:
            raise IndexError("sorted window index out of range")
        if idx == 0:
            return self._blocks[0][0]
        if idx == n - 1:
            return self._blocks[-1][-1]
        for b in self._blocks:
            lb = len(b)
            if idx < lb:
                return b[idx]
            idx -= lb
        raise IndexError("sorted window index out of range")

    def __eq__(self, other):
        if isinstance(other, _SortedBlocks):
            return self._n == other._n and list(self) == list(other)
        if isinstance(other, list):
            return self._n == len(other) and list(self) == other
        return NotImplemented

    def __repr__(self):
        return repr(list(self))

    def __getstate__(self):
        return (self._blocks, self._maxes, self._n)

    def __setstate__(self, state):
        self._blocks, self._maxes, self._n = state

    def insert(self, x: float):
        blocks = self._blocks
        maxes = self._maxes
        if not blocks:
            blocks.append([x])
            maxes.append(x)
            self._n = 1
            return
        pos = bisect.bisect_left(maxes, x)
        if pos == len(blocks):
            pos -= 1
            blk = blocks[pos]
            blk.append(x)
            maxes[pos] = x
        else:
            blk = blocks[pos]
            bisect.insort(blk, x)
        self._n += 1
        if len(blk) >= 2 * _BLOCK:
            half = len(blk) >> 1
            right = blk[half:]
            del blk[half:]
            maxes[pos] = blk[-1]
            blocks.insert(pos + 1, right)
            maxes.insert(pos + 1, right[-1])

    def remove(self, x: float):
        blocks = self._blocks
        maxes = self._maxes
        pos = bisect.bisect_left(maxes, x)
        blk = blocks[pos]
        i = bisect.bisect_left(blk, x)
        del blk[i]
        self._n -= 1
        if not blk:
            del blocks[pos]
            del maxes[pos]
        elif i == len(blk):
            maxes[pos] = blk[-1]

    def bisect_left(self, x: float) -> int:
        blocks = self._blocks
        maxes = self._maxes
        if not blocks:
            return 0
        pos = bisect.bisect_left(maxes, x)
        if pos == len(blocks):
            return self._n
        offset = 0
        for j in range(pos):
            offset += len(blocks[j])
        return offset + bisect.bisect_left(blocks[pos], x)


class SortedWindow:
    """The last ``cap`` values (all if ``cap`` is None), kept in arrival
    order and in sorted order."""

    __slots__ = ("cap", "arrival", "srt")

    def __init__(self, values=(), cap=None):
        self.cap = None if cap is None else int(cap)
        if self.cap is not None and self.cap < 1:
            raise ValueError("cap must be a positive integer or None.")
        vals = [float(v) for v in values]
        if self.cap is not None:
            vals = vals[-self.cap:]
        self.arrival = deque(vals)
        self.srt = _SortedBlocks(sorted(vals))

    def __len__(self):
        return len(self.srt)

    def __getstate__(self):
        return (self.cap, self.arrival, self.srt)

    def __setstate__(self, state):
        self.cap, self.arrival, self.srt = state

    def add(self, x):
        x = float(x)
        self.arrival.append(x)
        self.srt.insert(x)
        if self.cap is not None and len(self.arrival) > self.cap:
            old = self.arrival.popleft()
            self.srt.remove(old)

    def count_ge(self, x):
        return len(self.srt) - self.srt.bisect_left(float(x))


# ------------------------------------------------------------------ SAOCP


@njit(cache=True)
def saocp_radius(n, tid, yhat, z, wz, st):  # pragma: no cover - compiled
    if n == 0:
        return 0.0
    prior = np.empty(n)
    zs = 0.0
    for i in range(n):
        t = tid[i]
        prior[i] = 1.0 / ((t * t) * (1.0 + math.floor(math.log2(t))))
        zs = zs + prior[i]
    sp = 0.0
    p = np.empty(n)
    for i in range(n):
        prior[i] = prior[i] / zs
        w = 0.0
        if st[i] != 0:
            w = z[i] / st[i] * (1.0 + wz[i])
        if not (w > 0.0):
            w = 0.0
        p[i] = prior[i] * w
        sp = sp + p[i]
    r = 0.0
    if sp > 0:
        for i in range(n):
            r = r + (p[i] / sp) * yhat[i]
    else:
        for i in range(n):
            r = r + prior[i] * yhat[i]
    return r


@njit(cache=True)
def saocp_step(n, tid, yhat, gn, life, z, wz, st, t, s, scale, base_lr, alpha, g):  # pragma: no cover - compiled
    """One SAOCP step; the arrays must have room for one more expert.
    Returns the new number of experts."""
    s_hat = saocp_radius(n, tid, yhat, z, wz, st)
    k = 0
    for i in range(n):
        if not (st[i] > life[i]):
            if k != i:
                tid[k] = tid[i]
                yhat[k] = yhat[i]
                gn[k] = gn[i]
                life[k] = life[i]
                z[k] = z[i]
                wz[k] = wz[i]
                st[k] = st[i]
            k += 1
    n = k
    u = 0
    tt = t
    while tt % 2 == 0:
        tt //= 2
        u += 1
    tid[n] = t
    yhat[n] = s_hat
    gn[n] = 0.0
    life[n] = g * 2**u
    z[n] = 0.0
    wz[n] = 0.0
    st[n] = 0
    n += 1
    cov = 1.0 - alpha
    rad = saocp_radius(n, tid, yhat, z, wz, st)
    meta = max(cov * (s - rad), (1 - cov) * (rad - s))
    q = 1.0 - alpha
    m = max(alpha, 1.0 - alpha)
    for i in range(n):
        w = 0.0
        if st[i] != 0:
            w = z[i] / st[i] * (1.0 + wz[i])
        loss = max(q * (s - yhat[i]), (1 - q) * (yhat[i] - s))
        gg = (meta - loss) / scale / m
        lo = -1.0 if w > 0 else 0.0
        if gg < lo:
            gg = lo
        if gg > 1.0:
            gg = 1.0
        z[i] = z[i] + gg
        wz[i] = wz[i] + gg * w
        st[i] += 1
        grad = -q * (1.0 if s > yhat[i] else 0.0) + (1 - q) * (1.0 if s < yhat[i] else 0.0)
        gn[i] = gn[i] + grad**2
        if gn[i] != 0:
            v = yhat[i] - base_lr / math.sqrt(gn[i]) * grad
            yhat[i] = v if v > 0 else 0.0
    return n


@njit(cache=True)
def _median_sorted(s):  # pragma: no cover - compiled
    n = s.size
    h = n // 2
    if n % 2 == 1:
        return s[h]
    return (s[h - 1] + s[h]) / 2.0


@njit(cache=True)
def bcaci_state(B, b, init, alpha_t, k, clip):  # pragma: no cover - compiled
    """BCACI radius and shift; same numbers as the NumPy route (median, then
    the ``inverted_cdf`` quantile of the centred absolute errors)."""
    n = B.size
    if n == 0:
        return 0.0, 0.0
    med = _median_sorted(np.sort(B))
    tau = k * _median_sorted(np.sort(np.abs(B - med)))
    if init and abs(b) > tau:
        sc = np.sort(np.abs(B - b))
        sh = b
    else:
        sc = np.sort(np.abs(B))
        sh = 0.0
    if clip:
        a = min(max(alpha_t, 1e-4), 1 - 1e-4)
        level = min(1.0, np.ceil((n + 1) * (1 - a) - 1e-9) / n)
    else:
        a = alpha_t
        if a >= 1.0:
            return 0.0, sh
        if a <= 0:
            return np.inf, sh
        level = np.ceil((n + 1) * (1 - a) - 1e-9) / n
        if level > 1.0:
            return np.inf, sh
    v = n * level - 1
    fl = np.floor(v)
    idx = int(fl) + (0 if v - fl == 0 else 1)
    idx = min(max(idx, 0), n - 1)
    return sc[idx], sh


# ------------------------------------------------------------------ weighted split conformal (Wang-Hyndman wcp)


@njit(cache=True)
def wcp_margin(es, sign, p, decay):  # pragma: no cover - compiled
    """The weighted type-7 quantile of ``conformalForecast``'s ``wcp`` at
    level ``p`` of ``sign * es`` with an infinite value appended, weights
    ``decay ** age``, on Kish's effective sample size; the repeated values
    are walked through without being built. Sums in double precision (the
    reference uses extended precision; the result differs in the last
    digits at most)."""
    m = es.size + 1
    x = np.empty(m)
    for i in range(m - 1):
        x[i] = sign * es[i]
    x[m - 1] = np.inf
    w = np.empty(m)
    sw = 0.0
    sw2 = 0.0
    for k in range(m):
        w[k] = decay ** (m - k)
        sw += w[k]
        sw2 += w[k] * w[k]
    kess = sw * sw / sw2
    order = np.argsort(x, kind="mergesort")
    F = 0.0
    first = True
    prev_pk = 0.0
    prev_x = 0.0
    for r in range(m):
        i = order[r]
        wi = w[i] / sw
        rep = int(math.ceil(wi * kess))
        if rep <= 0:
            continue
        f = wi / rep
        xi = x[i]
        for _ in range(rep):
            F += f
            pk = (F - f) / (1.0 - f) if f < 1.0 else 1.0
            if first:
                first = False
                if p <= pk:
                    return xi
            elif pk >= p:
                if p == pk or prev_x == xi:
                    return xi
                return prev_x + (xi - prev_x) * ((p - prev_pk) / (pk - prev_pk))
            prev_pk = pk
            prev_x = xi
    return prev_x


@njit(cache=True)
def _sorted_insert(a, n, x):  # pragma: no cover - compiled
    j = np.searchsorted(a[:n], x, side="right")
    for k in range(n, j, -1):
        a[k] = a[k - 1]
    a[j] = x


@njit(cache=True)
def _sorted_remove(a, n, x):  # pragma: no cover - compiled
    j = np.searchsorted(a[:n], x, side="left")
    for k in range(j, n - 1):
        a[k] = a[k + 1]


@njit(cache=True)
def wh_stream(v, batch, ncal, alpha, gamma, clip, weighted, decay, F, s_lo, s_up, ring, st,
              out_lo, out_up, out_err):  # pragma: no cover - compiled
    """Wang and Hyndman's ``acp`` (``scp``/``wcp`` with ``gamma = 0``) over
    signed errors ``v`` revealed ``batch`` at a time, from the state ``st`` =
    [a_lo, a_up, max_lo, max_up, n, ring head, ring length]; the window is
    kept in ``ring`` (time order) and sorted in ``s_lo`` (negated) and
    ``s_up``. Same arithmetic as the Python reference."""
    T = v.size
    a2 = alpha / 2.0
    win = np.empty(ncal)
    s = 0
    while s < T:
        e_end = min(s + batch, T)
        a_lo = st[0]
        a_up = st[1]
        n = int(st[4])
        L = int(st[6])
        # margins in force for the batch
        if n < ncal:
            q_lo = np.nan
            q_up = np.nan
        elif weighted:
            h = int(st[5])
            for k in range(L):
                win[k] = ring[(h + k) % ncal]
            q_lo = wcp_margin(win[:L], -1.0, 1.0 - a2, decay)
            q_up = wcp_margin(win[:L], 1.0, 1.0 - a2, decay)
        else:
            k = np.searchsorted(F, 1.0 - a_lo, side="left")
            q_lo = np.inf if k >= L else s_lo[k]
            k = np.searchsorted(F, 1.0 - a_up, side="left")
            q_up = np.inf if k >= L else s_up[k]
        p_lo = q_lo
        p_up = q_up
        if clip and n > 0:
            if np.isinf(p_lo):
                p_lo = st[2]
            if np.isinf(p_up):
                p_up = st[3]
        for i in range(s, e_end):
            e = v[i]
            out_lo[i] = p_lo
            out_up[i] = p_up
            out_err[i] = (-e > p_lo) or (e > p_up)
            n = int(st[4])
            if n >= ncal:
                miss_lo = 1.0 if -e > q_lo else 0.0
                miss_up = 1.0 if e > q_up else 0.0
                if a_lo >= 1:
                    miss_lo = 1.0
                elif a_lo <= 0:
                    miss_lo = 0.0
                if a_up >= 1:
                    miss_up = 1.0
                elif a_up <= 0:
                    miss_up = 0.0
                st[0] = st[0] + gamma * (a2 - miss_lo)
                st[1] = st[1] + gamma * (a2 - miss_up)
            h = int(st[5])
            L = int(st[6])
            if L == ncal:
                old = ring[h]
                _sorted_remove(s_lo, L, -old)
                _sorted_remove(s_up, L, old)
                ring[h] = e
                h = (h + 1) % ncal
                L -= 1
            else:
                ring[(h + L) % ncal] = e
            _sorted_insert(s_lo, L, -e)
            _sorted_insert(s_up, L, e)
            st[5] = h
            st[6] = L + 1
            st[2] = max(st[2], -e)
            st[3] = max(st[3], e)
            st[4] = n + 1
        s = e_end
