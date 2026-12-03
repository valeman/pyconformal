"""Point models: ridge regression, nearest neighbours, extremely randomised
trees and linear quantile regression, written for speed with NumPy (and numba
where it pays), so that no method in pyconformal needs scikit-learn or
statsmodels for its defaults.

* ``Ridge``: ridge regression with an unpenalised intercept, solved by
  Cholesky on centred data (the same estimate as scikit-learn's ``Ridge``).
* ``KNeighbors``: k nearest neighbours by Euclidean distance, mean of their
  outcomes (scikit-learn's ``KNeighborsRegressor`` with uniform weights).
* ``ExtraTrees``: extremely randomised trees (Geurts, Ernst and Wehenkel
  2006): at each node one uniform random threshold per feature, the best of
  them by squared-error reduction; no bootstrap. Grown and evaluated in
  parallel with numba; without numba the same code runs in plain Python
  (same trees, much slower). Its random draws are its own, so its trees are
  not scikit-learn's.
* ``linear_quantile_regression``: the iteratively reweighted least squares
  of statsmodels' ``QuantReg`` (same start, same weights, same stopping
  rule), compiled with numba.
"""

from __future__ import annotations

import inspect
import math
import warnings

import numpy as np

__all__ = ["Ridge", "KNeighbors", "ExtraTrees", "linear_quantile_regression"]

try:  # pragma: no cover - exercised when numba is installed
    from numba import njit, prange

    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    HAVE_NUMBA = False

    def njit(*a, **k):
        return lambda f: f

    prange = range


def _xy(X, y=None, n_features=None):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2:
        raise ValueError("X must be 1-D or 2-D.")
    if X.shape[1] < 1:
        raise ValueError("X has no columns.")
    if n_features is not None and X.shape[1] != n_features:
        raise ValueError(f"X has {X.shape[1]} columns; the model was fitted on {n_features}.")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or infinite values.")
    if y is None:
        return np.ascontiguousarray(X)
    y = np.asarray(y, dtype=np.float64).ravel()
    if len(y) != len(X):
        raise ValueError("X and y have different numbers of rows.")
    if len(y) == 0:
        raise ValueError("No rows to fit.")
    if not np.all(np.isfinite(y)):
        raise ValueError("y contains NaN or infinite values.")
    return np.ascontiguousarray(X), y


class _Params:
    """``get_params`` / ``set_params`` in scikit-learn's convention, so the
    models can be cloned and tuned like scikit-learn's (no dependency)."""

    def get_params(self, deep: bool = False):
        names = [p for p in inspect.signature(type(self).__init__).parameters if p != "self"]
        return {k: getattr(self, k) for k in names}

    def set_params(self, **params):
        """Set parameters and discard any fitted state; call ``fit`` again before ``predict``."""
        valid = self.get_params()
        for k in params:
            if k not in valid:
                raise ValueError(f"Unknown parameter {k!r} for {type(self).__name__}.")
        fresh = type(self)(**{**valid, **params})  # checks the values; a bad one leaves this object unchanged
        for k in params:
            setattr(self, k, getattr(fresh, k))
        # The fitted state no longer matches the parameters: drop it, so that
        # predict raises until the model is fitted again.
        for k in [k for k in vars(self) if k not in valid]:
            delattr(self, k)
        return self

    def __repr__(self):
        args = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"{type(self).__name__}({args})"

    def _check_fitted(self):
        if not hasattr(self, "n_features_in_"):
            raise RuntimeError(f"Call {type(self).__name__}.fit() first.")


class Ridge(_Params):
    """Ridge regression: minimises ``|y - b0 - X b|^2 + alpha |b|^2``.

    Parameters
    ----------
    alpha : float, default=1.0
    fit_intercept : bool, default=True
    """

    def __init__(self, alpha: float = 1.0, fit_intercept: bool = True):
        if not (np.isfinite(alpha) and alpha >= 0):
            raise ValueError("alpha must be finite and non-negative.")
        self.alpha, self.fit_intercept = float(alpha), bool(fit_intercept)

    def fit(self, X, y):
        X, y = _xy(X, y)
        if self.fit_intercept:
            xm, ym = X.mean(axis=0), y.mean()
            Xc, yc = X - xm, y - ym
        else:
            xm, ym = np.zeros(X.shape[1]), 0.0
            Xc, yc = X, y
        A = Xc.T @ Xc
        A[np.diag_indices_from(A)] += self.alpha
        try:
            L = np.linalg.cholesky(A)
            self.coef_ = np.linalg.solve(L.T, np.linalg.solve(L, Xc.T @ yc))
        except np.linalg.LinAlgError:
            self.coef_ = np.linalg.lstsq(A, Xc.T @ yc, rcond=None)[0]
        self.intercept_ = float(ym - xm @ self.coef_)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        self._check_fitted()
        return _xy(X, n_features=self.n_features_in_) @ self.coef_ + self.intercept_


@njit(parallel=True, cache=True)
def _topk_mean(G, sq, y, k, out):  # pragma: no cover - compiled
    """For each row of the inner products ``G``, the mean of ``y`` over the
    ``k`` smallest ``sq - 2 G`` (a sorted list of k kept by insertion)."""
    n = G.shape[1]
    for i in prange(G.shape[0]):
        bd = np.empty(k)
        bi = np.empty(k, dtype=np.int64)
        m = 0
        for j in range(n):
            v = sq[j] - 2.0 * G[i, j]
            if m < k:
                p = m
                m += 1
            elif v < bd[k - 1]:
                p = k - 1
            else:
                continue
            while p > 0 and bd[p - 1] > v:
                bd[p] = bd[p - 1]
                bi[p] = bi[p - 1]
                p -= 1
            bd[p] = v
            bi[p] = j
        t = 0.0
        for r in range(k):
            t += y[bi[r]]
        out[i] = t / k


class KNeighbors(_Params):
    """k nearest neighbours regression: the mean outcome of the ``k`` training
    rows closest in Euclidean distance (brute force, one matrix product per
    block of rows; exact ties at the k-th distance are broken arbitrarily).

    Parameters
    ----------
    n_neighbors : int, default=10
    block : int, default=2048
        Test rows per block of the distance matrix (bounds memory).
    """

    def __init__(self, n_neighbors: int = 10, block: int = 2048):
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be at least 1.")
        if block < 1:
            raise ValueError("block must be at least 1.")
        self.n_neighbors, self.block = int(n_neighbors), int(block)

    def fit(self, X, y):
        X, self.y_ = _xy(X, y)
        if self.n_neighbors > len(self.y_):
            raise ValueError("n_neighbors is larger than the number of training rows.")
        # distances are computed on data centred at the training mean: |x|^2 - 2 q.x loses digits when the
        # features have a large common offset; centring leaves the distances unchanged and keeps them
        self._xm = X.mean(axis=0)
        self.X_ = X
        self._Xc = np.ascontiguousarray(X - self._xm)
        self._sq = np.einsum("ij,ij->i", self._Xc, self._Xc)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        self._check_fitted()
        X = _xy(X, n_features=self.n_features_in_) - self._xm
        k, out = self.n_neighbors, np.empty(len(X))
        n = len(self.y_)
        for s in range(0, len(X), self.block):
            Q = X[s:s + self.block]
            if k >= n:
                out[s:s + len(Q)] = self.y_.mean()
                continue
            d = Q @ self._Xc.T                      # one BLAS call; distance less |q|^2 is |x|^2 - 2 q.x
            if HAVE_NUMBA:
                _topk_mean(d, self._sq, self.y_, k, out[s:s + len(Q)])
            else:
                d *= -2.0
                d += self._sq
                nb = np.argpartition(d, k - 1, axis=1)[:, :k]
                out[s:s + len(Q)] = self.y_[nb].mean(axis=1)
        return out


# ------------------------------------------------------------------ extra trees


@njit(cache=True)
def _rand(state):  # pragma: no cover - compiled (xorshift64*)
    x = state[0]
    x ^= x >> np.uint64(12)
    x ^= x << np.uint64(25)
    x ^= x >> np.uint64(27)
    state[0] = x
    return float((x * np.uint64(2685821657736338717)) >> np.uint64(11)) / 9007199254740992.0


@njit(cache=True)
def _grow(XT, y, seed, max_depth, min_split, feat, thr, left, right, val, idx, perm, xb, yb):  # pragma: no cover
    p, n = XT.shape
    st = np.empty(1, dtype=np.uint64)
    st[0] = np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(1)
    for i in range(n):
        idx[i] = i
    s_lo = np.empty(min(max_depth, n) + 3, dtype=np.int64)
    s_hi = np.empty_like(s_lo)
    s_node = np.empty_like(s_lo)
    s_dep = np.empty_like(s_lo)
    top = 0
    s_lo[0], s_hi[0], s_node[0], s_dep[0] = 0, n, 0, 0
    n_nodes = 1
    while top >= 0:
        lo, hi, node, dep = s_lo[top], s_hi[top], s_node[top], s_dep[top]
        top -= 1
        m = hi - lo
        tot = 0.0
        for j in range(lo, hi):
            tot += y[idx[j]]
        val[node] = tot / m
        left[node] = -1
        if dep >= max_depth or m < min_split:
            continue
        ymin, ymax = y[idx[lo]], y[idx[lo]]
        for j in range(lo, hi):
            v = y[idx[j]]
            ymin = min(ymin, v)
            ymax = max(ymax, v)
        if ymax == ymin:
            continue
        for f in range(p):
            perm[f] = f
        for f in range(p - 1, 0, -1):
            r = int(_rand(st) * (f + 1))
            perm[f], perm[r] = perm[r], perm[f]
        best, bf, bt = -1.0, -1, 0.0
        ym = tot / m
        for j in range(m):
            yb[j] = y[idx[lo + j]] - ym  # centred: sums of yb do not lose digits to a large offset in y
        for q in range(p):
            f = perm[q]
            row = XT[f]
            a = row[idx[lo]]
            b = a
            for j in range(m):
                v = row[idx[lo + j]]
                xb[j] = v
                if v < a:
                    a = v
                elif v > b:
                    b = v
            if b <= a:
                continue
            t = a + _rand(st) * (b - a)
            if t >= b:
                t = a
            sl, nl = 0.0, 0
            for j in range(m):
                if xb[j] <= t:
                    sl += yb[j]
                    nl += 1
            nr = m - nl
            if nl == 0 or nr == 0:
                continue
            gain = sl * sl * m / (nl * nr)  # squared-error reduction (sl is the centred left sum)
            if gain > best:
                best, bf, bt = gain, f, t
        if bf < 0:
            continue
        i, j = lo, hi - 1
        while i <= j:
            if XT[bf, idx[i]] <= bt:
                i += 1
            else:
                idx[i], idx[j] = idx[j], idx[i]
                j -= 1
        feat[node], thr[node] = bf, bt
        left[node], right[node] = n_nodes, n_nodes + 1
        top += 1
        s_lo[top], s_hi[top], s_node[top], s_dep[top] = lo, i, n_nodes, dep + 1
        top += 1
        s_lo[top], s_hi[top], s_node[top], s_dep[top] = i, hi, n_nodes + 1, dep + 1
        n_nodes += 2
    return n_nodes


@njit(parallel=True, cache=True)
def _grow_all(XT, y, seeds, max_depth, min_split, feat, thr, left, right, val, n_nodes):  # pragma: no cover
    for t in prange(len(seeds)):
        idx = np.empty(XT.shape[1], dtype=np.int64)
        perm = np.empty(XT.shape[0], dtype=np.int64)
        xb = np.empty(XT.shape[1])
        yb = np.empty(XT.shape[1])
        n_nodes[t] = _grow(
            XT, y, seeds[t], max_depth, min_split, feat[t], thr[t], left[t], right[t], val[t], idx, perm, xb, yb
        )


@njit(parallel=True, cache=True)
def _predict_all(X, feat, thr, left, right, val, out):  # pragma: no cover
    T = feat.shape[0]
    for i in prange(X.shape[0]):
        s = 0.0
        for t in range(T):
            node = 0
            while left[t, node] >= 0:
                node = left[t, node] if X[i, feat[t, node]] <= thr[t, node] else right[t, node]
            s += val[t, node]
        out[i] = s / T


class ExtraTrees(_Params):
    """Extremely randomised trees for regression (mean of the trees).

    Parameters
    ----------
    n_estimators : int, default=100
    max_depth : int, default=None
        None: grown until leaves are pure or have fewer than
        ``min_samples_split`` rows.
    min_samples_split : int, default=2
    random_state : int or None, default=None

    Notes
    -----
    Fast with numba (``pip install pyconformal[fast]``); without it the same
    trees are grown in plain Python, which is correct but slow.
    """

    def __init__(self, n_estimators: int = 100, max_depth=None, min_samples_split: int = 2, random_state=None):
        if int(n_estimators) < 1:
            raise ValueError("n_estimators must be at least 1.")
        if max_depth is not None and int(max_depth) < 1:
            raise ValueError("max_depth must be None or at least 1.")
        if int(min_samples_split) < 2:
            raise ValueError("min_samples_split must be at least 2.")
        self.n_estimators, self.max_depth = int(n_estimators), max_depth
        self.min_samples_split, self.random_state = int(min_samples_split), random_state

    def fit(self, X, y):
        X, y = _xy(X, y)
        depth = len(y) if self.max_depth is None else int(self.max_depth)
        cap = min(2 ** min(depth + 1, 62), 2 * len(y)) + 1
        T = self.n_estimators
        rng = np.random.default_rng(self.random_state)
        seeds = rng.integers(1, 2 ** 62, size=T).astype(np.uint64)
        feat = np.zeros((T, cap), dtype=np.int64)
        thr = np.zeros((T, cap))
        left = np.full((T, cap), -1, dtype=np.int64)
        right = np.full((T, cap), -1, dtype=np.int64)
        val = np.zeros((T, cap))
        n_nodes = np.empty(T, dtype=np.int64)
        with np.errstate(over="ignore"):  # the generator's uint64 arithmetic wraps on purpose (plain-Python path)
            _grow_all(np.ascontiguousarray(X.T), y, seeds, depth, max(2, self.min_samples_split), feat, thr, left,
                      right, val, n_nodes)
        keep = int(n_nodes.max())
        self._feat = np.ascontiguousarray(feat[:, :keep])
        self._thr = np.ascontiguousarray(thr[:, :keep])
        self._left = np.ascontiguousarray(left[:, :keep])
        self._right = np.ascontiguousarray(right[:, :keep])
        self._val = np.ascontiguousarray(val[:, :keep])
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        self._check_fitted()
        X = _xy(X, n_features=self.n_features_in_)
        out = np.empty(len(X))
        _predict_all(X, self._feat, self._thr, self._left, self._right, self._val, out)
        return out


# ------------------------------------------------------------------ quantile regression


@njit(cache=True)
def _irls(Z, y, q, max_iter, p_tol):  # pragma: no cover - compiled
    n, d = Z.shape
    beta = np.ones(d)
    xs = Z.copy()
    hist = np.empty((10, d))
    it = 0
    diff = 10.0
    cycle = False
    while it < max_iter and diff > p_tol and not cycle:
        it += 1
        A = xs.T @ Z
        v = xs.T @ y
        b = np.linalg.pinv(A) @ v
        diff = 0.0
        for j in range(d):
            diff = max(diff, abs(b[j] - beta[j]))
        beta = b
        for i in range(n):
            r = y[i]
            for j in range(d):
                r -= Z[i, j] * b[j]
            if abs(r) < 1e-6:
                r = 1e-6 if r >= 0 else -1e-6
            w = abs(q * r) if r < 0 else abs((1 - q) * r)
            for j in range(d):
                xs[i, j] = Z[i, j] / w
        hist[it % 10] = b
        if it >= 300 and it % 100 == 0:
            for k in range(2, 10):
                same = True
                for j in range(d):
                    if b[j] != hist[(it - k + 1) % 10, j]:
                        same = False
                        break
                if same:
                    cycle = True
                    break
    return beta


@njit(parallel=True, cache=True)
def _irls_many(Z, y, qs, max_iter, p_tol, out):  # pragma: no cover - compiled
    for k in prange(len(qs)):
        out[k] = _irls(Z, y, qs[k], max_iter, p_tol)


def linear_quantile_regression(Z, y, quantiles, max_iter: int = 2000, p_tol: float = 1e-6):
    """Coefficients of linear quantile regressions of ``y`` on the columns of
    ``Z`` (include a column of ones for an intercept), one row per level,
    by statsmodels' iteratively reweighted least squares. Compiled and run
    in parallel over levels with numba; NumPy otherwise. The compiled
    arithmetic rounds differently from NumPy's, so coefficients agree with
    statsmodels' to the iteration's tolerance, not bit for bit."""
    Z, y = _xy(Z, y)
    qs = np.atleast_1d(np.asarray(quantiles, dtype=np.float64)).ravel()
    if qs.size == 0 or not np.all((qs > 0.0) & (qs < 1.0)):
        raise ValueError("quantiles must be strictly between 0 and 1.")
    if int(max_iter) < 1 or not (np.isfinite(p_tol) and p_tol > 0):
        raise ValueError("max_iter must be at least 1 and p_tol positive.")
    if HAVE_NUMBA:
        out = np.empty((len(qs), Z.shape[1]))
        _irls_many(Z, y, qs, int(max_iter), float(p_tol), out)
        return out
    from pyconformal.online_quantile import _quantreg_many

    return _quantreg_many(Z, y, list(qs), max_iter, p_tol)
