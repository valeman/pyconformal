"""Exact Full (Transductive) Conformal Prediction for Ridge / linear regression
(Vovk, Gammerman & Shafer, 2005; Burnaev & Vovk, COLT 2014).

Uses **100% of the labeled data** for both model fitting and calibration — zero
data splitting required — and computes the **exact** transductive full conformal
prediction interval for every test point in ``O(n log n)`` via Sherman-Morrison
rank-1 hat-matrix updates and exact piecewise-linear root sweeping (no discrete
``y``-grid approximation, pure NumPy + optional parallel Numba).

Reference
---------
Burnaev and Vovk (2014). Efficiency of conformalized ridge regression. COLT 2014,
PMLR 35, 605–622.

Vovk, Gammerman and Shafer (2005). *Algorithmic Learning in a Random World*.
Springer.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from pyconformal._base import _Conformal
from pyconformal._quantile import _check_alpha

__all__ = ["FullConformalRegressor"]


try:  # pragma: no cover - exercised when numba is installed
    from numba import njit, prange

    @njit(cache=True)
    def _solve_full_1d_nb(a, b, a_t, b_t, k_needed):
        """Exact sweep-line for {y : 1 + #{i : |a_i + b_i y| >= |a_t + b_t y|} >= k_needed}.

        Returns ``(lo, hi)`` (the convex hull of the exact valid conformal set).
        """
        n = a.shape[0]
        # Each training point i generates at most 2 endpoints where |a_i + b_i y| == |a_t + b_t y|
        ev_y = np.empty(2 * n, dtype=np.float64)
        ev_d = np.empty(2 * n, dtype=np.int64)
        m = 0
        # Count how many points satisfy |a_i + b_i y| >= |a_t + b_t y| at y = -infinity
        # plus 1 for the test point itself
        base_cnt = 1
        eps = 1e-12

        for i in range(n):
            ai = a[i]
            bi = b[i]
            # Solve (ai + bi*y)^2 >= (a_t + b_t*y)^2
            # <-> ((bi - b_t)*y + (ai - a_t)) * ((bi + b_t)*y + (ai + a_t)) >= 0
            # <-> c2 * y^2 + c1 * y + c0 >= 0
            d_minus = bi - b_t
            d_plus = bi + b_t
            c2 = d_minus * d_plus  # bi^2 - b_t^2
            if abs(c2) <= eps:
                # Linear: c1 * y + c0 >= 0
                c1 = 2.0 * (ai * bi - a_t * b_t)
                c0 = ai * ai - a_t * a_t
                if abs(c1) <= eps:
                    if c0 >= -eps:
                        base_cnt += 1
                else:
                    r = -c0 / c1
                    if c1 > 0.0:
                        # Valid on [r, +inf)
                        ev_y[m] = r
                        ev_d[m] = 1
                        m += 1
                    else:
                        # Valid on (-inf, r]
                        base_cnt += 1
                        ev_y[m] = r
                        ev_d[m] = -1
                        m += 1
            else:
                r1 = -(ai - a_t) / d_minus
                r2 = -(ai + a_t) / d_plus
                if r1 > r2:
                    r1, r2 = r2, r1
                if c2 > 0.0:
                    # Valid on (-inf, r1] U [r2, +inf)
                    base_cnt += 1
                    ev_y[m] = r1
                    ev_d[m] = -1
                    m += 1
                    ev_y[m] = r2
                    ev_d[m] = 1
                    m += 1
                else:
                    # Valid on [r1, r2]
                    ev_y[m] = r1
                    ev_d[m] = 1
                    m += 1
                    ev_y[m] = r2
                    ev_d[m] = -1
                    m += 1

        if m == 0:
            if base_cnt >= k_needed:
                return -math.inf, math.inf
            return math.nan, math.nan

        order = np.argsort(ev_y[:m])
        lo = math.inf
        hi = -math.inf
        if base_cnt >= k_needed:
            lo = -math.inf

        cur = base_cnt
        idx = 0
        while idx < m:
            y_val = ev_y[order[idx]]
            pos_add = 0
            neg_sub = 0
            while idx < m and abs(ev_y[order[idx]] - y_val) <= 1e-12:
                d = ev_d[order[idx]]
                if d > 0:
                    pos_add += d
                else:
                    neg_sub += d
                idx += 1
            # Closed intervals: at y_val itself, all entering (+1) are active before leaving (-1)
            at_point = cur + pos_add
            if at_point >= k_needed:
                if y_val < lo:
                    lo = y_val
                if y_val > hi:
                    hi = y_val
            cur = at_point + neg_sub
            if cur >= k_needed:
                if y_val < lo:
                    lo = y_val
                if idx == m:
                    hi = math.inf
                else:
                    next_y = ev_y[order[idx]]
                    if next_y > hi:
                        hi = next_y
        if lo > hi:
            return math.nan, math.nan
        return lo, hi

    @njit(cache=True, parallel=True)
    def _full_predict_nb(Z_tr, Z_te, M, beta0, r0, k_needed, out):
        m_te = Z_te.shape[0]
        n = Z_tr.shape[0]
        d = Z_tr.shape[1]
        for t in prange(m_te):
            # u = M @ x, h = x @ u, y0 = x @ beta0
            u = np.zeros(d, dtype=np.float64)
            y0 = 0.0
            for j in range(d):
                xj = Z_te[t, j]
                y0 += xj * beta0[j]
                for c in range(d):
                    u[c] += M[c, j] * xj
            h = 0.0
            for j in range(d):
                h += Z_te[t, j] * u[j]
            gamma = 1.0 / (1.0 + h)
            a = np.empty(n, dtype=np.float64)
            b = np.empty(n, dtype=np.float64)
            for i in range(n):
                vi = 0.0
                for j in range(d):
                    vi += Z_tr[i, j] * u[j]
                gv = gamma * vi
                a[i] = r0[i] + y0 * gv
                b[i] = -gv
            lo, hi = _solve_full_1d_nb(a, b, -gamma * y0, gamma, k_needed)
            out[t, 0] = lo
            out[t, 1] = hi

    _HAVE_NUMBA = True
except Exception:  # pragma: no cover - numpy-only fallback
    _HAVE_NUMBA = False


def _solve_full_1d_np(a: np.ndarray, b: np.ndarray, a_t: float, b_t: float, k_needed: int) -> tuple[float, float]:
    """Pure-NumPy exact sweep-line matching ``_solve_full_1d_nb``."""
    eps = 1e-12
    d_minus = b - b_t
    d_plus = b + b_t
    c2 = d_minus * d_plus
    ev_y = []
    ev_d = []
    base_cnt = 1

    lin_mask = np.abs(c2) <= eps
    if np.any(lin_mask):
        al = a[lin_mask]
        bl = b[lin_mask]
        c1 = 2.0 * (al * bl - a_t * b_t)
        c0 = al * al - a_t * a_t
        const = np.abs(c1) <= eps
        base_cnt += int(np.sum(const & (c0 >= -eps)))
        nz = ~const
        if np.any(nz):
            r = -c0[nz] / c1[nz]
            pos = c1[nz] > 0.0
            if np.any(pos):
                ev_y.append(r[pos])
                ev_d.append(np.ones(int(np.sum(pos)), dtype=np.int64))
            neg = ~pos
            if np.any(neg):
                base_cnt += int(np.sum(neg))
                ev_y.append(r[neg])
                ev_d.append(-np.ones(int(np.sum(neg)), dtype=np.int64))

    quad_mask = ~lin_mask
    if np.any(quad_mask):
        aq = a[quad_mask]
        dm = d_minus[quad_mask]
        dp = d_plus[quad_mask]
        c2q = c2[quad_mask]
        r1 = -(aq - a_t) / dm
        r2 = -(aq + a_t) / dp
        lo_r = np.minimum(r1, r2)
        hi_r = np.maximum(r1, r2)
        pos_q = c2q > 0.0
        if np.any(pos_q):
            cnt_p = int(np.sum(pos_q))
            base_cnt += cnt_p
            ev_y.extend([lo_r[pos_q], hi_r[pos_q]])
            ev_d.extend([-np.ones(cnt_p, dtype=np.int64), np.ones(cnt_p, dtype=np.int64)])
        neg_q = ~pos_q
        if np.any(neg_q):
            cnt_n = int(np.sum(neg_q))
            ev_y.extend([lo_r[neg_q], hi_r[neg_q]])
            ev_d.extend([np.ones(cnt_n, dtype=np.int64), -np.ones(cnt_n, dtype=np.int64)])

    if not ev_y:
        return (-math.inf, math.inf) if base_cnt >= k_needed else (math.nan, math.nan)

    ys = np.concatenate(ev_y)
    ds = np.concatenate(ev_d)
    order = np.argsort(ys, kind="mergesort")
    ys = ys[order]
    ds = ds[order]

    lo = -math.inf if base_cnt >= k_needed else math.inf
    hi = -math.inf
    cur = base_cnt
    idx = 0
    m = ys.size
    while idx < m:
        y_val = float(ys[idx])
        pos_add = 0
        neg_sub = 0
        while idx < m and abs(float(ys[idx]) - y_val) <= 1e-12:
            d = int(ds[idx])
            if d > 0:
                pos_add += d
            else:
                neg_sub += d
            idx += 1
        at_point = cur + pos_add
        if at_point >= k_needed:
            if y_val < lo:
                lo = y_val
            if y_val > hi:
                hi = y_val
        cur = at_point + neg_sub
        if cur >= k_needed:
            if y_val < lo:
                lo = y_val
            if idx == m:
                hi = math.inf
            else:
                ny = float(ys[idx])
                if ny > hi:
                    hi = ny
    if lo > hi:
        return math.nan, math.nan
    return lo, hi


def _k_needed(n: int, alpha: float) -> int:
    """Exact minimum count ``C(y) = 1 + #{i : |r_i(y)| >= |r_{n+1}(y)|}``
    required so ``p(y) = C(y) / (n + 1) > alpha`` (exact rational arithmetic)."""
    # C(y) > alpha * (n + 1)  <=>  C(y) >= floor(alpha * (n + 1)) + 1
    x = Fraction(repr(float(alpha))) * (n + 1)
    return math.floor(x) + 1


class FullConformalRegressor(_Conformal):
    """Exact Full (Transductive) Conformal Ridge Regression
    (Burnaev & Vovk, COLT 2014).

    Uses **100% of the labeled observations** for both fitting and calibration
    (no train/calibration split), computing the **exact** transductive conformal
    prediction interval for every test point in ``O(n log n)`` via
    Sherman-Morrison rank-1 updates and exact piecewise-linear root sweeping.

    Under exchangeability, guarantees exact finite-sample marginal coverage
    ``>= 1 - alpha`` without losing statistical efficiency to data splitting —
    particularly valuable on small-sample regression datasets.

    Parameters
    ----------
    alpha : float, default=0.1
        Default miscoverage level (0.1 gives 90% intervals).
    lam : float, default=1.0
        Non-negative L2 (Ridge) regularization strength (``>= 0``).
    fit_intercept : bool, default=True
        Include an unpenalized intercept term.
    """

    _calibration_attrs = ("_Z_tr", "_M", "_beta0", "_r0", "_n_features")

    def __init__(self, alpha: float = 0.1, *, lam: float = 1.0, fit_intercept: bool = True):
        self.alpha = _check_alpha(alpha)
        lv = float(lam)
        if not (math.isfinite(lv) and lv >= 0.0):
            raise ValueError("lam must be a finite non-negative float.")
        self.lam = lv
        self.fit_intercept = bool(fit_intercept)

        self._Z_tr = None
        self._M = None
        self._beta0 = None
        self._r0 = None
        self._n_features = None

    def _augment(self, X: np.ndarray) -> np.ndarray:
        Xa = np.asarray(X, dtype=np.float64)
        if Xa.ndim == 1:
            Xa = Xa[:, None]
        if Xa.ndim != 2 or Xa.shape[0] == 0 or not np.all(np.isfinite(Xa)):
            raise ValueError("X must be a finite non-empty 2-D array.")
        if self.fit_intercept:
            return np.ascontiguousarray(np.column_stack([Xa, np.ones(Xa.shape[0], dtype=np.float64)]))
        return np.ascontiguousarray(Xa, dtype=np.float64)

    def fit(self, X, y):
        """Fit exact transductive ridge state on all labeled data ``(X, y)``."""
        Z = self._augment(X)
        yv = np.asarray(y, dtype=np.float64).ravel()
        if yv.shape[0] != Z.shape[0] or not np.all(np.isfinite(yv)):
            raise ValueError("y must be finite and match X rows.")
        d = Z.shape[1]
        pen = np.eye(d, dtype=np.float64) * self.lam
        if self.fit_intercept:
            # Tiny jitter on intercept only if lam == 0 to keep invertibility on degenerate inputs
            pen[-1, -1] = 1e-12 if self.lam == 0.0 else 0.0
        A = Z.T @ Z + pen
        try:
            M = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            M = np.linalg.pinv(A)
        beta0 = M @ (Z.T @ yv)
        r0 = yv - Z @ beta0

        self._Z_tr = Z
        self._M = np.ascontiguousarray(M, dtype=np.float64)
        self._beta0 = np.ascontiguousarray(beta0, dtype=np.float64)
        self._r0 = np.ascontiguousarray(r0, dtype=np.float64)
        self._n_features = Z.shape[1] - (1 if self.fit_intercept else 0)
        return self

    def calibrate(self, X, y):
        """Alias for :meth:`fit` (full conformal uses all data jointly)."""
        return self.fit(X, y)

    def predict(self, X) -> np.ndarray:
        """Ridge point predictions on ``X``."""
        if self._Z_tr is None:
            raise RuntimeError("Call fit(X, y) first.")
        Z_te = self._augment(X)
        if Z_te.shape[1] != self._Z_tr.shape[1]:
            raise ValueError(f"Expected {self._n_features} features, got {Z_te.shape[1] - int(self.fit_intercept)}.")
        return Z_te @ self._beta0

    def predict_interval(self, X, alpha=None) -> np.ndarray:
        """Exact full conformal prediction intervals of shape ``(n_test, 2)``
        (or ``(n_test, 2, n_levels)`` for a list of alphas)."""
        if self._Z_tr is None:
            raise RuntimeError("Call fit(X, y) first.")
        Z_te = self._augment(X)
        if Z_te.shape[1] != self._Z_tr.shape[1]:
            raise ValueError(f"Expected {self._n_features} features, got {Z_te.shape[1] - int(self.fit_intercept)}.")
        alphas, single = self._alphas(alpha)
        n = self._Z_tr.shape[0]
        m = Z_te.shape[0]

        outs = []
        for a in alphas:
            k_req = _k_needed(n, a)
            band = np.empty((m, 2), dtype=np.float64)
            if _HAVE_NUMBA:
                _full_predict_nb(self._Z_tr, Z_te, self._M, self._beta0, self._r0, k_req, band)
            else:
                U = Z_te @ self._M  # (m, d)
                h = np.sum(Z_te * U, axis=1)
                gamma = 1.0 / (1.0 + h)
                y0 = Z_te @ self._beta0
                V = U @ self._Z_tr.T  # (m, n)
                for t in range(m):
                    gv = gamma[t] * V[t]
                    a_vec = self._r0 + y0[t] * gv
                    b_vec = -gv
                    band[t, 0], band[t, 1] = _solve_full_1d_np(
                        a_vec, b_vec, -gamma[t] * y0[t], gamma[t], k_req
                    )
            outs.append(band)
        return outs[0] if single else np.stack(outs, axis=-1)
