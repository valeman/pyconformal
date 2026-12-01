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


class SortedWindow:
    """The last ``cap`` values (all if ``cap`` is None), kept in arrival
    order and in sorted order."""

    __slots__ = ("cap", "arrival", "srt")

    def __init__(self, values=(), cap=None):
        self.cap = None if cap is None else int(cap)
        vals = [float(v) for v in values]
        if self.cap is not None:
            vals = vals[-self.cap:]
        self.arrival = deque(vals)
        self.srt = sorted(vals)

    def __len__(self):
        return len(self.srt)

    def add(self, x):
        x = float(x)
        self.arrival.append(x)
        bisect.insort(self.srt, x)
        if self.cap is not None and len(self.arrival) > self.cap:
            old = self.arrival.popleft()
            del self.srt[bisect.bisect_left(self.srt, old)]

    def count_ge(self, x):
        return len(self.srt) - bisect.bisect_left(self.srt, x)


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
