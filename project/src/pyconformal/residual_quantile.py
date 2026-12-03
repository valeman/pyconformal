"""Conditional quantile adjusted conformal prediction (CQACP; Yu, Zhu and Zhu,
ICML 2026, PMLR 306).

A quantile model predicts the whole curve of quantiles (levels 0.01 to 0.99)
of the next signed error ``y - prediction`` from the last ``w`` errors. The
curve is smoothed by a Cornish-Fisher expansion: least squares on ``K``
Hermite polynomials of the normal quantile, refitted under the constraint
that it never decreases when the plain fit does. One asymmetry ratio ``rho``
makes the interval at the reference level ``alpha0`` narrowest, and the
interval at level ``alpha`` is ``[prediction + Q(rho alpha), prediction +
Q(1 - alpha + rho alpha)]``: intervals of different levels are nested.

Written from the paper (no code was released). The choices the paper leaves
open are those of the conformal forecasting study (Manokhin, Nurmatov,
Sreenivas and Liang 2026, doi:10.5281/zenodo.24715782), where CQACP came 40th
of 66: a quantile forest as the learner, ``w = 20``, refits every 100
errors, ``K`` chosen from 3 to 10 by 5-fold cross-validation over the levels,
``alpha0 = 0.1``. Runs on NumPy alone: the normal quantile is Wichura's
algorithm AS 241 and the constrained fit is an exact active-set solver.
"""

from __future__ import annotations

import copy

import numpy as np

from pyconformal.online import ACIResult

__all__ = ["CQACP"]

GRID = np.round(np.arange(1, 100) / 100.0, 2)
P_MIN, P_MAX = 0.001, 0.999


# Wichura (1988), algorithm AS 241 (PPND16): the normal quantile to about
# 1e-16 relative error, the algorithm of Python's statistics.NormalDist.
_A = (3.3871328727963666080e0, 1.3314166789178437745e2, 1.9715909503065514427e3, 1.3731693765509461125e4,
      4.5921953931549871457e4, 6.7265770927008700853e4, 3.3430575583588128105e4, 2.5090809287301226727e3)
_B = (1.0, 4.2313330701600911252e1, 6.8718700749205790830e2, 5.3941960214247511077e3,
      2.1213794301586595867e4, 3.9307895800092710610e4, 2.8729085735721942674e4, 5.2264952788528545610e3)
_C = (1.42343711074968357734e0, 4.63033784615654529590e0, 5.76949722146069140550e0, 3.64784832476320460504e0,
      1.27045825245236838258e0, 2.41780725177450611770e-1, 2.27238449892691845833e-2, 7.74545014278341407640e-4)
_D = (1.0, 2.05319162663775882187e0, 1.67638483018380384940e0, 6.89767334985100004550e-1,
      1.48103976427480074590e-1, 1.51986665636164571966e-2, 5.47593808499534494600e-4, 1.05075007164441684324e-9)
_E = (6.65790464350110377720e0, 5.46378491116411436990e0, 1.78482653991729133580e0, 2.96560571828504891230e-1,
      2.65321895265761230930e-2, 1.24266094738807843860e-3, 2.71155556874348757815e-5, 2.01033439929228813265e-7)
_F = (1.0, 5.99832206555887937690e-1, 1.36929880922735805310e-1, 1.48753612908506148525e-2,
      7.86869131145613259100e-4, 1.84631831751005468180e-5, 1.42151175831644588870e-7, 2.04426310338993978564e-15)


def _poly(c, x):
    out = np.full_like(x, c[-1])
    for v in c[-2::-1]:
        out = out * x + v
    return out


def norm_ppf(p):
    """Quantile function of the standard normal distribution (AS 241).

    ``p`` in (0, 1); 0 and 1 give -inf and inf, anything else outside gives NaN.
    """
    p = np.asarray(p, dtype=np.float64)
    q = p - 0.5
    out = np.empty_like(q)
    mid = np.abs(q) <= 0.425
    r = 0.180625 - q[mid] * q[mid]
    out[mid] = q[mid] * _poly(_A, r) / _poly(_B, r)
    tl = ~mid & (p > 0) & (p < 1)
    r = np.sqrt(-np.log(np.minimum(p[tl], 1.0 - p[tl])))
    near = r <= 5.0
    x = np.where(near, _poly(_C, r - 1.6) / _poly(_D, r - 1.6), _poly(_E, r - 5.0) / _poly(_F, r - 5.0))
    out[tl] = np.where(q[tl] < 0, -x, x)
    out[p == 0] = -np.inf
    out[p == 1] = np.inf
    out[~mid & ~tl & (p != 0) & (p != 1)] = np.nan
    return out


def _monotone_lsq(Z, y, D, x0, max_iter=500):
    """Exact minimiser of ``||Z theta - y||^2`` subject to ``D theta >= 0``.

    Primal active-set method for a strictly convex quadratic programme
    (Nocedal and Wright 2006, algorithm 16.3) started at ``x0``, which must
    satisfy ``D x0 > 0``. Every iterate is feasible, and the result solves
    the KKT conditions up to rounding.
    """
    H, g = Z.T @ Z, Z.T @ y
    k = H.shape[0]
    theta = np.asarray(x0, dtype=np.float64).copy()
    work = []
    for _ in range(max_iter):
        A = D[work]
        m = len(work)
        kkt = np.zeros((k + m, k + m))
        kkt[:k, :k], kkt[:k, k:], kkt[k:, :k] = H, -A.T, A
        rhs = np.concatenate([g - H @ theta, np.zeros(m)])
        try:
            sol = np.linalg.solve(kkt, rhs)
        except np.linalg.LinAlgError:
            return theta
        step, nu = sol[:k], sol[k:]
        if np.linalg.norm(step) <= 1e-12 * (1.0 + np.linalg.norm(theta)):
            if m == 0 or nu.min() >= 0:
                return theta
            work.pop(int(np.argmin(nu)))
            continue
        slope = D @ step
        slack = np.maximum(D @ theta, 0.0)
        cand = slope < 0
        cand[work] = False
        t, block = 1.0, -1
        if cand.any():
            idx = np.flatnonzero(cand)
            ratios = slack[idx] / -slope[idx]
            j = int(np.argmin(ratios))
            if ratios[j] < 1.0:
                t, block = float(ratios[j]), int(idx[j])
        theta = theta + t * step
        if block >= 0:
            work.append(block)
    return theta


def _design(z, K):
    from numpy.polynomial import hermite_e as He

    return He.hermevander(np.asarray(z, dtype=np.float64), K - 1)


def _design_deriv(z, K):
    V = _design(z, K)
    D = np.zeros_like(V)
    for j in range(1, K):
        D[:, j] = j * V[:, j - 1]
    return D


class _Curve:
    """Cornish-Fisher fit of a quantile curve given on ``GRID``."""

    def __init__(self, K):
        self.K = int(K)
        self.z = norm_ppf(GRID)
        self.Z = _design(self.z, self.K)
        self.pinv = np.linalg.pinv(self.Z)
        tail = np.arange(1, 10) / 1000.0
        zc = np.concatenate([norm_ppf(tail), self.z, norm_ppf(1.0 - tail[::-1])])
        self.D = _design_deriv(zc, self.K)
        self.constrained = False

    def fit(self, q):
        q = np.asarray(q, dtype=np.float64)
        theta = self.pinv @ q
        self.constrained = False
        scale = float(np.std(q)) or 1.0
        if np.any(self.D @ theta < -1e-10 * scale):
            self.constrained = True
            qs = q / scale
            x0 = np.zeros(self.K)
            x0[0] = float(np.mean(qs))
            x0[1] = max(float(np.std(qs)), 1e-8)
            theta = _monotone_lsq(self.Z, qs, self.D, x0) * scale
            if not np.all(np.isfinite(theta)) or np.any(self.D @ theta < -1e-7 * scale):
                theta = x0 * scale
        self.theta = theta
        return self

    def __call__(self, p):
        p = np.clip(np.asarray(p, dtype=np.float64), P_MIN, P_MAX)
        return _design(norm_ppf(p), self.K) @ self.theta


def _choose_K(curves, candidates=range(3, 11), folds=5):
    z = norm_ppf(GRID)
    fold = np.arange(len(GRID)) % folds
    best, best_cv = None, np.inf
    for K in candidates:
        Z = _design(z, K)
        cv = 0.0
        for j in range(folds):
            tr, te = fold != j, fold == j
            theta = np.linalg.lstsq(Z[tr], curves[:, tr].T, rcond=None)[0]
            cv += float(np.mean((Z[te] @ theta - curves[:, te].T) ** 2))
        if cv < best_cv - 1e-15:
            best, best_cv = K, cv
    return int(best)


class CQACP:
    """Conditional quantile adjusted conformal prediction on signed errors.

    Parameters
    ----------
    alpha : float, default=0.1
    quantile_model : object or None, default=None
        ``fit(X, y)`` and ``predict(X, quantiles=[...])``; copied at every
        refit. None: ``QuantileForest(20, min_samples_leaf=5,
        max_features=1.0)``.
    window : int, default=20
        Past errors used as inputs (at most a fifth of the calibration
        errors).
    K : int or "cv", default="cv"
    alpha0 : float, default=0.1
    refit_every : int, default=100
    random_state : int or None, default=None

    Notes
    -----
    Usage: ``calibrate(residuals=...)`` with at least 30 past errors, then
    ``run(y_pred=..., y=..., alpha=..., batch_size=...)``. No finite-sample
    guarantee; the paper proves asymptotic conditional coverage.
    """

    def __init__(self, alpha: float = 0.1, quantile_model=None, window: int = 20, K="cv", alpha0: float = 0.1,
                 refit_every: int = 100, random_state=None):
        if not 0 < float(alpha0) < 1:
            raise ValueError("alpha0 must be strictly between 0 and 1.")
        self.alpha, self.quantile_model, self.window, self.K = alpha, quantile_model, int(window), K
        self.alpha0, self.refit_every, self.random_state = float(alpha0), int(refit_every), random_state

    def get_params(self, deep: bool = False):
        import inspect

        return {k: getattr(self, k) for k in inspect.signature(type(self).__init__).parameters if k != "self"}

    def _new_model(self):
        if self.quantile_model is None:
            from pyconformal.forest import QuantileForest

            return QuantileForest(n_estimators=20, min_samples_leaf=5, max_features=1.0, random_state=self.random_state)
        m = copy.deepcopy(self.quantile_model)
        if self.random_state is not None and hasattr(m, "random_state"):
            if hasattr(m, "set_params"):
                m.set_params(random_state=self.random_state)
            else:
                m.random_state = self.random_state
        return m

    def _pairs(self):
        e = np.asarray(self._e, dtype=np.float64)
        w = self.w_
        idx = np.arange(w, len(e))
        X = np.lib.stride_tricks.sliding_window_view(e, w)[: len(idx), ::-1]
        return np.ascontiguousarray(X), e[idx]

    def _fit_model(self):
        Xp, yp = self._pairs()
        self._model = self._new_model().fit(Xp, yp)
        self._since = 0

    def _raw(self, windows):
        out = np.asarray(self._model.predict(windows, quantiles=[float(p) for p in GRID]), dtype=np.float64)
        return out.reshape(len(windows), len(GRID))

    def calibrate(self, *, residuals):
        """Start from past signed errors (oldest first, at least 30)."""
        e = np.asarray(residuals, dtype=np.float64).ravel()
        if e.size < 30 or not np.all(np.isfinite(e)):
            raise ValueError("CQACP needs at least 30 finite calibration errors.")
        self._e = list(e)
        self.w_ = max(2, min(self.window, e.size // 5))
        self._fit_model()
        if self.K == "cv":
            Xp, _ = self._pairs()
            self.K_ = _choose_K(self._raw(Xp[-20:]))
        else:
            self.K_ = int(self.K)
            if self.K_ < 3:
                raise ValueError("K must be at least 3.")
        self._curve = _Curve(self.K_)
        self._ready = True
        return self

    def _current(self):
        e = np.asarray(self._e[-self.w_:], dtype=np.float64)[::-1]
        c = self._curve.fit(self._raw(e[None, :])[0])
        width = c(1 - self.alpha0 + GRID * self.alpha0) - c(GRID * self.alpha0)
        self.rho_ = float(GRID[int(np.argmin(width))])
        return c

    def _margins(self, alphas):
        c = self._current()
        lo, hi = np.empty(len(alphas)), np.empty(len(alphas))
        for i, a in enumerate(alphas):
            lo[i], hi[i] = (float(v) for v in c(np.array([self.rho_ * a, 1 - a + self.rho_ * a])))
        return lo, hi

    def run(self, *, y_pred=None, y=None, residuals=None, alpha=None, batch_size: int = 1) -> ACIResult:
        """Replay a stream, ``batch_size`` steps at a time. Same output
        conventions as :class:`pyconformal.ResCP`."""
        if not getattr(self, "_ready", False):
            raise RuntimeError("Call calibrate() first.")
        if residuals is None:
            if y_pred is None or y is None:
                raise TypeError("Give y_pred and y, or residuals.")
            p = np.asarray(y_pred, dtype=np.float64).ravel()
            r = np.asarray(y, dtype=np.float64).ravel() - p
        else:
            p, r = None, np.asarray(residuals, dtype=np.float64).ravel()
        b = int(batch_size)
        if b < 1:
            raise ValueError("batch_size must be a positive integer.")
        a0 = self.alpha if alpha is None else alpha
        single = np.ndim(a0) == 0
        al = [float(a0)] if single else [float(a) for a in a0]
        if any(not 0 < a < 1 for a in al):
            raise ValueError("alpha must be strictly between 0 and 1.")
        T = r.size
        lo_m, hi_m = np.empty((T, len(al))), np.empty((T, len(al)))
        for s in range(0, T, b):
            e = min(s + b, T)
            lo_m[s:e], hi_m[s:e] = self._margins(al)
            self._e.extend(float(v) for v in r[s:e])
            self._since += e - s
            if self._since >= self.refit_every:
                self._fit_model()
        err = (r < lo_m[:, 0]) | (r > hi_m[:, 0])
        res = ACIResult((hi_m[:, 0] - lo_m[:, 0]) / 2.0, err, np.full(T, al[0]))
        res.shifts = (hi_m[:, 0] + lo_m[:, 0]) / 2.0
        # margins as distances below and above the forecast (the convention
        # of WangHyndmanACP): interval = [y_pred - lower_margins, y_pred + upper_margins]
        res.lower_margins = -lo_m[:, 0] if single else -lo_m
        res.upper_margins = hi_m[:, 0] if single else hi_m
        if p is not None:
            iv = np.stack([p[:, None] + lo_m, p[:, None] + hi_m], axis=1)
            res.intervals = iv[:, :, 0] if single else iv
        return res
