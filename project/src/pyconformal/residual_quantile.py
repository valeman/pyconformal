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
``alpha0 = 0.1``. Needs SciPy (normal quantile and the constrained fit).
"""

from __future__ import annotations

import copy

import numpy as np

from pyconformal.online import ACIResult

__all__ = ["CQACP"]

GRID = np.round(np.arange(1, 100) / 100.0, 2)
P_MIN, P_MAX = 0.001, 0.999


def _scipy():
    try:
        from scipy.optimize import minimize
        from scipy.stats import norm
    except ImportError as exc:  # pragma: no cover
        raise ImportError("CQACP needs SciPy: pip install scipy") from exc
    return norm, minimize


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
        norm, self._minimize = _scipy()
        self._ppf = norm.ppf
        self.K = int(K)
        self.z = norm.ppf(GRID)
        self.Z = _design(self.z, self.K)
        self.pinv = np.linalg.pinv(self.Z)
        tail = np.arange(1, 10) / 1000.0
        zc = np.concatenate([norm.ppf(tail), self.z, norm.ppf(1.0 - tail[::-1])])
        self.D = _design_deriv(zc, self.K)
        self.ZtZ = self.Z.T @ self.Z
        self.constrained = False

    def fit(self, q):
        q = np.asarray(q, dtype=np.float64)
        theta = self.pinv @ q
        self.constrained = False
        scale = float(np.std(q)) or 1.0
        if np.any(self.D @ theta < -1e-10 * scale):
            self.constrained = True
            qs = q / scale
            ZtZ, Ztq = self.ZtZ, self.Z.T @ qs
            x0 = np.zeros(self.K)
            x0[0] = float(np.mean(qs))
            x0[1] = max(float(np.std(qs)), 1e-8)
            D = self.D
            res = self._minimize(lambda t: float(t @ ZtZ @ t - 2 * Ztq @ t), x0, jac=lambda t: 2 * (ZtZ @ t - Ztq),
                                 constraints=[{"type": "ineq", "fun": lambda t: D @ t, "jac": lambda t: D}],
                                 method="SLSQP", options={"maxiter": 200, "ftol": 1e-12})
            theta = res.x * scale
            if np.any(self.D @ theta < -1e-7 * scale):
                theta = x0 * scale
        self.theta = theta
        return self

    def __call__(self, p):
        p = np.clip(np.asarray(p, dtype=np.float64), P_MIN, P_MAX)
        return _design(self._ppf(p), self.K) @ self.theta


def _choose_K(curves, candidates=range(3, 11), folds=5):
    norm, _ = _scipy()
    z = norm.ppf(GRID)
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
