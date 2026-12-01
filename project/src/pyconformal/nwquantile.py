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


@njit(cache=True)
def _aic_grid(X, y, bws):  # pragma: no cover - compiled
    """AIC of the Nadaraya-Watson mean smoother for each bandwidth, one
    pass over the pairs of rows."""
    n, d = X.shape
    B = bws.shape[0]
    rss = np.zeros(B)
    trace = np.zeros(B)
    rs = np.empty(B)
    ky = np.empty(B)
    kk = np.empty(B)
    for i in range(n):
        for b in range(B):
            rs[b] = 0.0
            ky[b] = 0.0
            kk[b] = 0.0
        for t in range(n):
            s = 0.0
            for j in range(d):
                df = X[i, j] - X[t, j]
                s += df * df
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
            rss[b] += e * e
            trace[b] += kk[b] / (r * r)
    out = np.empty(B)
    for b in range(B):
        den = n - (trace[b] + 2.0)
        if rss[b] <= 0.0 or den <= 0.0:
            out[b] = np.inf
        else:
            out[b] = np.log(rss[b]) + (n + trace[b]) / den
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
                    x0 = 0.0
                    x = 0.0
                    for _ in range(50):
                        f = _slope(dk, m, x0)
                        if f == 0.0:
                            x = x0
                            break
                        g = _curv(dk, m, x0)
                        if g == 0.0:
                            x = x0
                            break
                        x = x0 - f / g
                        if abs(x - x0) <= 1e-6:
                            break
                        x0 = x
                    if x != x:
                        lam = 0.0
                    else:
                        lam = min(max(x, a), b)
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
        if total <= 0.0 or not np.isfinite(total):
            for j in range(n):
                acc += 1.0 / n
                cdf[j] = acc
        else:
            for j in range(n):
                acc += w[order[j]] / total
                cdf[j] = acc
        for q in range(qs.shape[0]):
            idx = np.searchsorted(cdf, qs[q])
            out[i, q] = ys[min(idx, n - 1)]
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
        for k, v in params.items():
            setattr(self, k, v)
        return self

    def fit(self, X, y):
        X = np.ascontiguousarray(X, dtype=np.float64)
        y = np.ascontiguousarray(y, dtype=np.float64).ravel()
        if X.ndim != 2 or X.shape[0] != y.size or y.size == 0:
            raise ValueError("X must be 2-D with one row per value of y.")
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
        if np.any((q < 0) | (q > 1)):
            raise ValueError("quantiles must be in [0, 1].")
        return _query(self._X, self._order, self._ys, X, q, self.bandwidth_, self.tilt)

