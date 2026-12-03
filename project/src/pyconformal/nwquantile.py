"""Weighted Nadaraya-Watson quantile regression (the conditional quantile
model of KOWCPI; Lee, Xu and Xie, ICLR 2025).

The quantile at a query point is a weighted empirical quantile of the
training targets. A training row's weight is an Epanechnikov kernel of its
distance to the query, multiplied by a tilt ``1 / (n (1 - lambda d_t))``
whose ``lambda`` solves a local moment condition along the first feature
(Hall and Presnell's biased bootstrap), found by Newton's method. The
bandwidth is chosen by AIC over a grid at the first fit.

Compiled with numba when it is installed; otherwise the same arithmetic runs
in Python (slowly).
"""

from __future__ import annotations

import numpy as np

try:  # pragma: no cover - exercised when numba is installed
    from numba import njit, prange
except Exception:  # pragma: no cover
    from pyconformal._tracker_kernel import njit

    prange = range

__all__ = ["NadarayaWatsonQuantile"]


@njit(cache=True, parallel=True, nogil=True)
def _aic_grid(X, y, bws):  # pragma: no cover - compiled
    """AIC of the Nadaraya-Watson mean smoother for each bandwidth, one
    parallel pass over the rows with distance pruning."""
    n, d = X.shape
    B = bws.shape[0]
    bw_max = 0.0
    for b in range(B):
        if bws[b] > bw_max:
            bw_max = bws[b]
    bw_max2 = bw_max * bw_max
    rss_i = np.empty((n, B))
    tr_i = np.empty((n, B))
    for i in prange(n):
        rs = np.zeros(B)
        ky = np.zeros(B)
        kk = np.zeros(B)
        for t in range(n):
            s = 0.0
            for j in range(d):
                df = X[i, j] - X[t, j]
                s += df * df
            if s > bw_max2:
                continue
            dist = np.sqrt(s)
            for b in range(B):
                z = dist / bws[b]
                if z <= 1.0:
                    k = 0.75 * (1.0 - z * z)
                    if k > 0.0:
                        rs[b] += k
                        ky[b] += k * y[t]
                        kk[b] += k * k
        for b in range(B):
            r = rs[b] if rs[b] != 0.0 else 1.0
            e = y[i] - ky[b] / r
            rss_i[i, b] = e * e
            tr_i[i, b] = kk[b] / (r * r)
    out = np.empty(B)
    for b in range(B):
        rss = 0.0
        trace = 0.0
        for i in range(n):
            rss += rss_i[i, b]
            trace += tr_i[i, b]
        den = n - (trace + 2.0)
        if rss <= 0.0 or den <= 0.0:
            out[b] = np.inf
        else:
            out[b] = np.log(rss) + (n + trace) / den
    return out


@njit(cache=True)
def _slope(dk, m, lam):  # pragma: no cover - compiled
    s = 0.0
    for c in range(m):
        v = 1.0 - lam * dk[c]
        if v < 1e-12:
            v = 1e-12
        s += dk[c] / v
    return s


@njit(cache=True)
def _curv(dk, m, lam):  # pragma: no cover - compiled
    s = 0.0
    for c in range(m):
        v = 1.0 - lam * dk[c]
        if v < 1e-12:
            v = 1e-12
        s += (dk[c] * dk[c]) / (v * v)
    return s


@njit(cache=True, parallel=True)
def _query(Xtr, order, ys, Xq, qs, h, tilt):  # pragma: no cover - compiled
    n, d = Xtr.shape
    out = np.empty((Xq.shape[0], qs.shape[0]))
    for i in prange(Xq.shape[0]):
        K = np.empty(n)
        dk = np.empty(n)
        w = np.empty(n)
        cdf = np.empty(n)
        live = np.empty(n, np.int64)
        m = 0
        for t in range(n):
            s = 0.0
            for j in range(d):
                df = Xtr[t, j] - Xq[i, j]
                s += df * df
            z = np.sqrt(s) / h
            k = 0.0
            if abs(z) <= 1.0:
                k = 0.75 * (1.0 - z * z)
                if k < 0.0:
                    k = 0.0
            K[t] = k
            w[t] = 0.0
            if k > 0.0:
                live[m] = t
                m += 1
        lam = 0.0
        if tilt:
            hi = np.inf
            lo = -np.inf
            for c in range(m):
                t = live[c]
                v = (Xtr[t, 0] - Xq[i, 0]) * K[t]
                dk[c] = v
                if v > 0.0:
                    if 1.0 / v < hi:
                        hi = 1.0 / v
                elif v < 0.0:
                    if 1.0 / v > lo:
                        lo = 1.0 / v
            if lo != -np.inf and hi != np.inf and lo < hi:
                a = lo + 1e-9
                b = hi - 1e-9
                if a < b and _slope(dk, m, a) * _slope(dk, m, b) <= 0.0:
                    # safeguarded Newton: the slope increases in lam on (lo, hi), so [a, b] keeps a sign
                    # change; a Newton step that leaves the bracket (or stalls) is replaced by bisection
                    fa = _slope(dk, m, a)
                    x = 0.0 if a < 0.0 < b else 0.5 * (a + b)
                    for _ in range(200):
                        f = _slope(dk, m, x)
                        if f == 0.0 or not np.isfinite(f):
                            break
                        if (f < 0.0) == (fa < 0.0):
                            a, fa = x, f
                        else:
                            b = x
                        g = _curv(dk, m, x)
                        xn = x - f / g if g > 0.0 and np.isfinite(g) else 0.5 * (a + b)
                        if not (a < xn < b):
                            xn = 0.5 * (a + b)
                        if abs(xn - x) <= 1e-10 * max(1.0, abs(x)) or b - a <= 1e-12 * max(1.0, abs(a), abs(b)):
                            x = xn
                            break
                        x = xn
                    lam = x if x == x else 0.0
        total = 0.0
        for c in range(m):
            t = live[c]
            den = 1.0
            if tilt:
                den = 1.0 - lam * dk[c]
                if abs(den) < 1e-12:
                    den = 1e-12
            v = (1.0 / n) / den * K[t]
            w[t] = v
            total += v
        acc = 0.0
        uniform = total <= 0.0 or not np.isfinite(total)
        first, last = 0, n - 1
        if uniform:
            for j in range(n):
                acc += 1.0 / n
                cdf[j] = acc
        else:
            first, last = n, 0
            for j in range(n):
                wj = w[order[j]]
                acc += wj / total
                cdf[j] = acc
                if wj > 0.0:
                    if j < first:
                        first = j
                    last = j
        for q in range(qs.shape[0]):
            # the smallest value of positive weight whose distribution function reaches the level
            idx = np.searchsorted(cdf, qs[q])
            if idx < first:
                idx = first
            if idx > last:
                idx = last
            while not uniform and idx < last and w[order[idx]] <= 0.0:
                idx += 1
            out[i, q] = ys[idx]
    return out


class NadarayaWatsonQuantile:
    """Weighted Nadaraya-Watson quantile regression.

    Parameters
    ----------
    bandwidth : float or None, default=None
        None: chosen by AIC over ``bandwidth_grid`` at ``fit`` (and kept).
    bandwidth_grid : array-like, default=numpy.linspace(0.1, 3.0, 30)
    tilt : bool, default=True
        Hall and Presnell's moment tilt of the kernel weights (KOWCPI's
        "optimal weights"). False: plain kernel weights.

    Notes
    -----
    ``predict(X, quantiles=[...])`` returns one column per quantile: the
    smallest training target whose weighted distribution function reaches
    the level.
    """

    def __init__(self, bandwidth=None, bandwidth_grid=None, tilt: bool = True):
        self.bandwidth = bandwidth
        self.bandwidth_grid = bandwidth_grid
        self.tilt = bool(tilt)

    def get_params(self, deep: bool = False):
        return {"bandwidth": self.bandwidth, "bandwidth_grid": self.bandwidth_grid, "tilt": self.tilt}

    def set_params(self, **params):
        for k in params:
            if k not in ("bandwidth", "bandwidth_grid", "tilt"):
                raise ValueError(f"Unknown parameter {k!r} for NadarayaWatsonQuantile.")
        for k, v in params.items():
            setattr(self, k, bool(v) if k == "tilt" else v)
        return self

    def fit(self, X, y):
        X = np.ascontiguousarray(X, dtype=np.float64)
        y = np.ascontiguousarray(y, dtype=np.float64).ravel()
        if X.ndim != 2 or X.shape[0] != y.size or y.size == 0:
            raise ValueError("X must be 2-D with one row per value of y.")
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
            raise ValueError("X and y must be finite.")
        self._X, self._y = X, y
        if self.bandwidth is None:
            grid = (np.linspace(0.1, 3.0, 30) if self.bandwidth_grid is None
                    else np.asarray(self.bandwidth_grid, dtype=np.float64))
            self.aic_ = _aic_grid(X, y, grid)
            self.bandwidth_ = float(grid[int(np.argmin(self.aic_))])
        else:
            self.bandwidth_ = float(self.bandwidth)
        self._order = np.argsort(y).astype(np.int64)
        self._ys = np.ascontiguousarray(y[self._order])
        return self

    def predict(self, X, quantiles=(0.5,)):
        X = np.ascontiguousarray(np.atleast_2d(np.asarray(X, dtype=np.float64)))
        q = np.ascontiguousarray(np.atleast_1d(np.asarray(quantiles, dtype=np.float64)))
        if not hasattr(self, "_X"):
            raise RuntimeError("Call fit() first.")
        if not np.all((q >= 0) & (q <= 1)):  # also rejects NaN
            raise ValueError("quantiles must be in [0, 1].")
        if X.shape[1] != self._X.shape[1]:
            raise ValueError(f"X has {X.shape[1]} columns; the model was fitted on {self._X.shape[1]}.")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must be finite.")
        return _query(self._X, self._order, self._ys, X, q, self.bandwidth_, self.tilt)

