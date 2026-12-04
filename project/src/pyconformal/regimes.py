"""Conformal prediction for time series with change points (CPTC; Sun and Yu,
NeurIPS 2025, arXiv 2509.02844), on a Markov-switching autoregression.

CPTC keeps a list of scores and a working level for each regime (state) of a
state model. At each step every likely state gives an interval, its own
forecast plus or minus a quantile of its scores; the set is the union of the
intervals of the most probable states, taken until their probabilities reach
``1 - alpha``. After the outcome one state is drawn from the step's state
probabilities; its working level moves by ACI and the absolute error joins
its scores.

The authors pair the layer with a trained deep switching model. As in the
conformal forecasting study (Manokhin, Nurmatov, Sreenivas and Liang 2026,
doi:10.5281/zenodo.24715782; CPTC 43rd of 66), the state model here is a
Markov-switching linear regression on the features, fitted by EM, with 2 or 3
regimes chosen by BIC, then run as a forward filter. The union is returned as
its outer bounds. Written from the paper and the authors' release, which has
no licence file; none of their code is included.
"""

from __future__ import annotations

import bisect
import math

import numpy as np

from pyconformal._tracker_kernel import q_linear
from pyconformal.online_quantile import _Stream, _matrix
from pyconformal.univariate import UnivariateResult, _levels

__all__ = ["CPTC", "MarkovSwitchingAR"]

STUDY_LEVELS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def _recursions(B, P, pi):
    """Scaled forward and backward passes, written as loops (compiled by
    numba when it is installed)."""
    T, K = B.shape
    a = np.empty((T, K))
    b = np.empty((T, K))
    c = np.empty(T)
    tot = 0.0
    for j in range(K):
        a[0, j] = pi[j] * B[0, j]
        tot += a[0, j]
    c[0] = tot
    for j in range(K):
        a[0, j] /= tot
    for t in range(1, T):
        tot = 0.0
        for j in range(K):
            v = 0.0
            for i in range(K):
                v += a[t - 1, i] * P[i, j]
            v *= B[t, j]
            a[t, j] = v
            tot += v
        c[t] = tot
        for j in range(K):
            a[t, j] /= tot
    for j in range(K):
        b[T - 1, j] = 1.0
    w = np.empty(K)
    for t in range(T - 2, -1, -1):
        for j in range(K):
            w[j] = B[t + 1, j] * b[t + 1, j]
        for i in range(K):
            v = 0.0
            for j in range(K):
                v += P[i, j] * w[j]
            b[t, i] = v / c[t + 1]
    return a, b, c


try:  # pragma: no cover - exercised when numba is installed
    from numba import njit

    _recursions_fast = njit(cache=True, nogil=True)(_recursions)
except Exception:  # pragma: no cover
    _recursions_fast = None


def _forward_backward(logB, P, pi):
    B = np.exp(logB - logB.max(axis=1, keepdims=True))
    fn = _recursions_fast or _recursions
    a, b, c = fn(np.ascontiguousarray(B), np.ascontiguousarray(P), np.ascontiguousarray(pi, dtype=np.float64))
    xi = ((a[:-1] / c[1:, None]).T @ (B[1:] * b[1:])) * P
    g = a * b
    g /= g.sum(axis=1, keepdims=True)
    return g, xi, float(np.sum(np.log(c)) + np.sum(logB.max(axis=1))), a


class MarkovSwitchingAR:
    """Markov-switching linear regression on lag features, fitted by EM on
    standardised data from a deterministic start; 2 or 3 regimes by BIC
    (``n_states="auto"``). ``predict(X)`` gives state probabilities, state
    forecasts and the overall forecast for the next rows; ``update(X, y)``
    runs the forward filter."""

    def __init__(self, n_states="auto", ridge: float = 1.0, max_iter: int = 30, tol: float = 1e-4,
                 sticky: float = 5.0):
        self.n_states, self.ridge, self.max_iter, self.tol, self.sticky = (
            n_states, float(ridge), int(max_iter), float(tol), float(sticky))

    def _wridge(self, Z, y, w):
        sw = w.sum()
        A = (Z * w[:, None]).T @ Z + self.ridge * np.eye(Z.shape[1]) * (sw / len(y))
        A[-1, -1] -= self.ridge * (sw / len(y))
        return np.linalg.solve(A + 1e-10 * np.eye(Z.shape[1]), (Z * w[:, None]).T @ y)

    @staticmethod
    def _logB(Z, y, beta, var):
        r = y[:, None] - Z @ beta.T
        return -0.5 * (np.log(2 * math.pi * var)[None, :] + r * r / var[None, :])

    def _fit_k(self, Z, y, K):
        T, d = Z.shape
        b0 = self._wridge(Z, y, np.ones(T))
        r0 = np.abs(y - Z @ b0)
        win = min(T, max(5, min(20, T // 10)))
        vol = np.convolve(r0, np.ones(win) / win, mode="same")
        edges = np.quantile(vol, np.linspace(0, 1, K + 1)[1:-1])
        lab = np.searchsorted(edges, vol, side="right")
        g = np.full((T, K), 0.1 / max(K - 1, 1))
        g[np.arange(T), lab] = 0.9
        beta = np.tile(b0, (K, 1))
        var = np.ones(K)
        P = np.full((K, K), 1.0 / K)
        pi = np.full(K, 1.0 / K)
        var_floor = max(1e-6, 1e-4 * float(np.mean(r0 * r0)))
        ll_old = -np.inf
        ll = -np.inf
        filt = g
        for it in range(self.max_iter + 1):
            if it > 0:
                g, xi, ll, filt = _forward_backward(self._logB(Z, y, beta, var), P, pi)
                if abs(ll - ll_old) <= self.tol * (1.0 + abs(ll)) or it == self.max_iter:
                    break
                ll_old = ll
                P = xi + self.sticky * np.eye(K) + 1e-3
                P /= P.sum(axis=1, keepdims=True)
                pi = (g[0] + 1e-3) / (g[0] + 1e-3).sum()
            else:
                cnt = np.zeros((K, K))
                np.add.at(cnt, (lab[:-1], lab[1:]), 1.0)
                P = cnt + self.sticky * np.eye(K) + 1e-3
                P /= P.sum(axis=1, keepdims=True)
            for z in range(K):
                w = g[:, z]
                if w.sum() < d + 5:
                    beta[z] = b0
                    var[z] = max(var_floor, float(np.mean(r0 * r0)))
                    continue
                beta[z] = self._wridge(Z, y, w)
                rz = y - Z @ beta[z]
                var[z] = max(var_floor, float((w * rz * rz).sum() / w.sum()))
        n_par = K * (d + 1) + K * (K - 1)
        return dict(beta=beta.copy(), var=var.copy(), P=P.copy(), bic=-2 * ll + n_par * math.log(T),
                    filt=filt[-1].copy(), K=K)

    def _design(self, X):
        X = _matrix(X)
        if X.shape[1] != len(self.x_mean):
            raise ValueError(f"X has {X.shape[1]} columns; the model was fitted on {len(self.x_mean)}.")
        return np.column_stack([(X - self.x_mean) / self.x_std, np.ones(len(X))])

    def fit(self, X, y):
        X = _matrix(X)
        y = np.asarray(y, dtype=np.float64).ravel()
        if X.shape[0] != y.size:
            raise ValueError("X and y have different numbers of rows.")
        if y.size < 10:
            raise ValueError("MarkovSwitchingAR needs at least 10 rows.")
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
            raise ValueError("X and y must be finite.")
        self.x_mean = X.mean(axis=0)
        self.x_std = X.std(axis=0)
        self.x_std[self.x_std < 1e-12] = 1.0
        self.y_mean = float(y.mean())
        self.y_std = float(y.std()) or 1.0
        Z, ys = self._design(X), (y - self.y_mean) / self.y_std
        ks = [2, 3] if self.n_states == "auto" else [int(self.n_states)]
        ks = [k for k in ks if len(y) >= 10 * k * 2] or [ks[0]]
        best = min((self._fit_k(Z, ys, k) for k in ks), key=lambda f: f["bic"])
        self.K, self.beta, self.var, self.P = best["K"], best["beta"], best["var"], best["P"]
        self.state = best["filt"]
        return self

    def predict(self, X):
        Z = self._design(X)
        mu = (Z @ self.beta.T) * self.y_std + self.y_mean
        p = np.empty((len(Z), self.K))
        s = self.state
        for j in range(len(Z)):
            s = s @ self.P
            s = s / s.sum()
            p[j] = s
        return p, mu, (p * mu).sum(axis=1)

    def update(self, X, y):
        Z = self._design(X)
        ys = (np.asarray(y, dtype=np.float64).ravel() - self.y_mean) / self.y_std
        logB = self._logB(Z, ys, self.beta, self.var)
        s = self.state
        for t in range(len(ys)):
            v = (s @ self.P) * np.exp(logB[t] - logB[t].max())
            tot = v.sum()
            s = v / tot if tot > 0 and np.isfinite(tot) else s @ self.P
        self.state = s / s.sum()
        return self


class CPTC(_Stream):
    """CPTC's conformal layer on a Markov-switching autoregression.

    Parameters
    ----------
    alpha : float, default=0.1
    levels : tuple of float, default=the study's 11 levels
        Levels served (each keeps its own working levels, so they are fixed
        at construction; ``alpha`` is added if missing).
    n_states : 2, 3 or "auto", default="auto"
    gamma : float, default=0.2
    min_residuals : int, default=25
        Below this many scores a state uses the pooled warm-start scores.
    order : {"paper", "code"}, default="paper"
        "paper": most probable states first (equation 11); "code": the
        authors' function, least probable first.
    cal_fraction : float, default=0.2
        Last share of the training rows used to warm the layer up.
    ridge : float, default=1.0
    random_state : int or None, default=None

    Notes
    -----
    No finite-sample guarantee; the paper gives long-run coverage for the
    union under its assumptions.
    """

    def __init__(self, alpha: float = 0.1, levels=STUDY_LEVELS, n_states="auto", gamma: float = 0.2,
                 min_residuals: int = 25, order: str = "paper", cal_fraction: float = 0.2, ridge: float = 1.0,
                 random_state=None):
        if order not in ("paper", "code"):
            raise ValueError("order must be 'paper' or 'code'.")
        if not 0.0 < float(cal_fraction) < 1.0:
            raise ValueError("cal_fraction must be between 0 and 1.")
        if float(gamma) < 0.0 or not math.isfinite(float(gamma)):
            raise ValueError("gamma must be finite and >= 0.")
        if int(min_residuals) < 1:
            raise ValueError("min_residuals must be at least 1.")
        self.alpha, self.levels, self.n_states, self.gamma = alpha, tuple(levels), n_states, float(gamma)
        self.min_residuals, self.order, self.cal_fraction = int(min_residuals), order, float(cal_fraction)
        self.ridge, self.random_state = float(ridge), random_state

    def fit(self, X, y):
        X = _matrix(X)
        y = np.asarray(y, dtype=np.float64).ravel()
        if X.shape[0] != y.size:
            raise ValueError("X and y must have the same number of rows.")
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
            raise ValueError("X and y must be finite.")
        n_cal = int(math.ceil(len(y) * self.cal_fraction))
        if n_cal < 5 or len(y) - n_cal < X.shape[1] + 10:
            raise ValueError("CPTC needs more training rows.")
        al = [round(float(a), 12) for a in self.levels]
        if round(float(self.alpha), 12) not in al:
            al.append(round(float(self.alpha), 12))
        self.levels_ = tuple(al)
        self.model_ = MarkovSwitchingAR(self.n_states, ridge=self.ridge).fit(X[:-n_cal], y[:-n_cal])
        K = self.model_.K
        zp = np.empty((n_cal, K))
        pt = np.empty(n_cal)
        for t in range(len(y) - n_cal, len(y)):
            p, _, point = self.model_.predict(X[t:t + 1])
            zp[t - (len(y) - n_cal)], pt[t - (len(y) - n_cal)] = p[0], point[0]
            self.model_.update(X[t:t + 1], y[t:t + 1])
        res = np.abs(y[-n_cal:] - pt)
        mw = float(res.max())
        self._rng = np.random.RandomState(self.random_state)
        self._S = [[mw] for _ in range(K)]
        for t in range(n_cal):
            for z in range(K):
                if zp[t, z] > 0.3:
                    self._S[z].append(float(res[t]))
        self._S = [sorted(v) for v in self._S]           # kept sorted: quantiles by index
        self._S_all = sorted([float(r) for r in res] + [mw])
        self._az = np.tile(np.asarray(self.levels_, dtype=np.float64)[:, None], (1, K))
        self._issued = None
        self._fitted = True
        return self

    def _sets(self, p, mu):
        K = self.model_.K
        pools = [self._S[z] if len(self._S[z]) >= self.min_residuals else self._S_all for z in range(K)]
        out = []
        for i, a in enumerate(self.levels_):
            cand = []
            for z in range(K):
                if p[z] == 0:
                    continue
                r = q_linear(pools[z], min(max(1.0 - self._az[i, z], 0.0), 1.0))
                cand.append((float(mu[z]), r, float(p[z])))
            cand.sort(key=lambda c: c[2], reverse=(self.order == "paper"))
            chosen, mass = [], 0.0
            for c in cand:
                if mass < 1 - a:
                    chosen.append(c)
                    mass += c[2]
                else:
                    break
            out.append(chosen)
        return out

    def _intervals(self, X, alphas, remember):
        keys = [round(float(a), 12) for a in alphas]
        for k in keys:
            if k not in self.levels_:
                raise ValueError(f"alpha {k} is not one of the levels set at construction: {self.levels_}")
        zp, mu, point = self.model_.predict(X)
        played = [self._sets(zp[t], mu[t]) for t in range(len(X))]
        lo = np.empty((len(keys), len(X)))
        hi = np.empty_like(lo)
        for j, k in enumerate(keys):
            i = self.levels_.index(k)
            for t in range(len(X)):
                ch = played[t][i]
                if not ch:
                    lo[j, t] = hi[j, t] = point[t]
                else:
                    lo[j, t] = min(m - r for m, r, _ in ch)
                    hi[j, t] = max(m + r for m, r, _ in ch)
        if remember:
            self._issued = (X.copy(), zp, point, played)
        return lo, hi, point

    def predict(self, X):
        """Probability-weighted mean of the state forecasts."""
        self._check()
        return self.model_.predict(_matrix(X))[2]

    def update(self, X, y):
        """Reveal a batch: for each row, one state is drawn, its working level
        moves and its scores grow; then the state filter steps forward."""
        self._check()
        X = _matrix(X)
        y = np.asarray(y, dtype=np.float64).ravel()
        got = self._issued
        if got is not None and got[0].shape == X.shape and np.array_equal(got[0], X):
            _, zp, point, played = got
        else:
            zp, mu, point = self.model_.predict(X)
            played = [self._sets(zp[t], mu[t]) for t in range(len(X))]
        K = self.model_.K
        for t in range(len(y)):
            yt = float(y[t])
            pz = np.asarray(zp[t], dtype=np.float64)
            s_pz = float(pz.sum())
            if s_pz > 0.0 and abs(s_pz - 1.0) > 1e-12:
                pz = pz / s_pz
            z = int(self._rng.choice(K, p=pz))
            for i, a in enumerate(self.levels_):
                err = 0 if any(m - r <= yt <= m + r for m, r, _ in played[t][i]) else 1
                self._az[i, z] += self.gamma * (a - err)
            bisect.insort(self._S[z], float(abs(float(point[t]) - yt)))
        self.model_.update(X, y)
        self._issued = None
        return self
