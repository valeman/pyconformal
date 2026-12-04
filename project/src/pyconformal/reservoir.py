"""Reservoir conformal prediction (ResCP; Neglia, Cini, Bronstein and Bianchi,
ICLR 2026, arXiv 2510.05060).

An echo state network with fixed random weights reads the signed residuals
``y - prediction`` one at a time; nothing is trained. To forecast a step,
past steps are weighted by how close their reservoir state was to the
current one (a softmax of dot products at temperature ``T``, times a linear
ramp in time), and the interval is the narrowest pair of weighted residual
quantiles ``(Q(beta), Q(1 - alpha + beta))`` on a grid of ``beta``.

Written from the paper and the authors' MIT-licensed release
(github.com/RobertoNeglia/reservoir-conformal-prediction): the same
sampler, with the weighted quantile computed exactly instead of by drawing
residuals, every level served as asked (the release holds levels in [0.001,
0.3]), and residuals divided by the standard deviation of the calibration
residuals before they enter the reservoir, so the result does not depend on
the unit. These are the settings of the conformal forecasting study
(Manokhin, Nurmatov, Sreenivas and Liang 2026, doi:10.5281/zenodo.24715782),
where ResCP came 38th of 66, and 37th with the temperature tuned per series.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from pyconformal.online import ACIResult

__all__ = ["ResCP"]


@lru_cache(maxsize=4)
def _reservoir(n, connectivity, spectral_radius, input_scaling, seed):
    rng = np.random.default_rng(seed)
    W = np.where(rng.random((n, n)) < connectivity, rng.random((n, n)) - 0.5, 0.0)
    rho = float(np.max(np.abs(np.linalg.eigvals(W))))
    if rho > 0.0:
        W *= spectral_radius / rho
    w_in = (2.0 * rng.integers(0, 2, size=n) - 1.0) * input_scaling
    return W, w_in


class _Core:
    """Window of (query state, residual) pairs, kept in a ring."""

    def __init__(self, alphas, temperature, n_quantiles, window, decay):
        self.alphas = list(alphas)
        self.T, self.nq, self.window, self.decay = float(temperature), int(n_quantiles), int(window), decay
        self._grids = None

    def start(self, states, residuals):
        states = np.asarray(states, dtype=np.float64)[-self.window:]
        residuals = np.asarray(residuals, dtype=np.float64).ravel()[-self.window:]
        self.S = np.empty((self.window, states.shape[1]))
        self.R = np.empty(self.window)
        self.n = states.shape[0]
        self.S[: self.n] = states
        self.R[: self.n] = residuals
        self.head = 0           # index of the oldest pair once the ring is full

    def _ordered(self, a):
        if self.n < self.window or self.head == 0:
            return a[: self.n]
        return np.concatenate([a[self.head:], a[: self.head]])

    def weights(self, query):
        x = self._ordered(self.S[: self.n] @ query if self.n < self.window else self.S @ query) / self.T
        e = np.exp(x - np.max(x))
        w = e / np.sum(e)
        if self.decay == "linear":
            ramp = np.arange(len(w), dtype=np.float64)
            if ramp.sum() > 0:
                w = w * ramp
                s = w.sum()
                w = w / s if s > 0 else np.full(len(w), 1.0 / len(w))
        return w

    def margins(self, query, alphas=None):
        alphas = self.alphas if alphas is None else alphas
        w = self.weights(query)
        r = self._ordered(self.R)
        order = np.argsort(r, kind="stable")
        v = r[order]
        cdf = np.cumsum(w[order])
        cdf /= cdf[-1]
        lo, hi = np.empty(len(alphas)), np.empty(len(alphas))
        last = len(v) - 1
        for i, a in enumerate(alphas):
            margin = min(1.0e-3, 0.25 * a)
            lb = np.linspace(margin, a - margin, self.nq) if self.nq > 1 else np.array([a / 2.0])
            ub = 1.0 - a + lb
            ql = v[np.minimum(np.searchsorted(cdf, lb - 1e-12, side="left"), last)]
            qu = v[np.minimum(np.searchsorted(cdf, ub - 1e-12, side="left"), last)]
            j = int(np.argmin(qu - ql))
            lo[i], hi[i] = ql[j], qu[j]
        return lo, hi

    def add(self, query, residual):
        if self.n < self.window:
            self.S[self.n] = query
            self.R[self.n] = residual
            self.n += 1
        else:
            self.S[self.head] = query
            self.R[self.head] = residual
            self.head = (self.head + 1) % self.window


class ResCP:
    """Reservoir conformal prediction on signed residuals.

    Parameters
    ----------
    alpha : float, default=0.1
    n_units, leak, spectral_radius, input_scaling, connectivity : reservoir
        512, 0.8, 0.95, 0.25 and 0.2: the authors' setting for an ARIMA
        forecaster on their electricity data.
    temperature : float or "tune", default=0.1
        "tune" picks, for the series, the value of ``tune_grid`` with the
        smallest mean interval score at ``tune_alpha`` over the last
        ``tune_fraction`` of the calibration residuals (at most 300).
    n_quantiles : int, default=100
        Values of ``beta`` tried, from 0.001 to ``alpha - 0.001``.
    window : int, default=1000
    decay : "linear" or None, default="linear"
    reservoir_seed : int, default=0

    Notes
    -----
    Usage: ``calibrate(residuals=...)`` with past signed errors (at least 10),
    then ``run(y_pred=..., y=..., alpha=..., batch_size=...)`` or
    ``predict_interval``/``update`` step by step.

    No finite-sample guarantee: the paper proves asymptotic conditional
    coverage under mixing conditions.
    """

    def __init__(self, alpha: float = 0.1, n_units: int = 512, leak: float = 0.8, spectral_radius: float = 0.95,
                 input_scaling: float = 0.25, connectivity: float = 0.2, temperature=0.1, n_quantiles: int = 100,
                 window: int = 1000, decay="linear", reservoir_seed: int = 0,
                 tune_grid=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0), tune_fraction: float = 0.3,
                 tune_alpha: float = 0.1):
        if decay not in ("linear", None):
            raise ValueError("decay must be 'linear' or None.")
        self.alpha = alpha
        self.n_units, self.leak, self.spectral_radius = int(n_units), float(leak), float(spectral_radius)
        self.input_scaling, self.connectivity = float(input_scaling), float(connectivity)
        self.temperature, self.n_quantiles, self.window, self.decay = temperature, n_quantiles, window, decay
        self.reservoir_seed = int(reservoir_seed)
        self.tune_grid, self.tune_fraction, self.tune_alpha = tuple(tune_grid), float(tune_fraction), float(tune_alpha)

    def get_params(self, deep: bool = False):
        import inspect

        return {k: getattr(self, k) for k in inspect.signature(type(self).__init__).parameters if k != "self"}

    # ------------------------------------------------------------ reservoir

    def _advance(self, x):
        self._h = (1.0 - self.leak) * self._h + np.tanh(self._W @ self._h + self._w_in * x)

    def _query(self):
        n = float(np.linalg.norm(self._h))
        return self._h / n if n > 0 else np.full(self.n_units, 1.0 / math.sqrt(self.n_units))

    def calibrate(self, *, residuals):
        """Start from past signed errors ``y - prediction``, oldest first."""
        res = np.asarray(residuals, dtype=np.float64).ravel()
        if res.size < 10 or not np.all(np.isfinite(res)):
            raise ValueError("ResCP needs at least 10 finite calibration residuals.")
        self._scale = float(np.std(res)) or 1.0
        self._W, self._w_in = _reservoir(self.n_units, self.connectivity, self.spectral_radius, self.input_scaling,
                                         self.reservoir_seed)
        self._h = np.zeros(self.n_units)
        q = np.empty((res.size - 1, self.n_units))
        for t in range(res.size - 1):
            self._advance(res[t] / self._scale)
            q[t] = self._query()
        self._advance(res[-1] / self._scale)
        self.temperature_ = self._tune(q, res[1:]) if self.temperature == "tune" else float(self.temperature)
        self._core = _Core([], self.temperature_, self.n_quantiles, self.window, self.decay)
        self._core.start(q, res[1:])
        self._ready = True
        return self

    def _tune(self, queries, residuals):
        n = len(residuals)
        n_val = min(int(n * self.tune_fraction), 300)
        if n_val < 20 or n - n_val < 20:
            return 0.1
        a = self.tune_alpha
        best, best_score = 0.1, np.inf
        for T in self.tune_grid:
            core = _Core([a], T, self.n_quantiles, self.window, self.decay)
            core.start(queries[: n - n_val], residuals[: n - n_val])
            score = 0.0
            for t in range(n - n_val, n):
                lo, hi = core.margins(queries[t])
                r = residuals[t]
                score += (hi[0] - lo[0]) + (2.0 / a) * (max(lo[0] - r, 0.0) + max(r - hi[0], 0.0))
                core.add(queries[t], float(r))
            if score < best_score - 1e-12 * max(1.0, abs(best_score) if np.isfinite(best_score) else 1.0):
                best, best_score = float(T), score
        return best

    def _check(self):
        if not getattr(self, "_ready", False):
            raise RuntimeError("Call calibrate() first.")

    @staticmethod
    def _levels(alpha, default):
        alpha = default if alpha is None else alpha
        single = np.ndim(alpha) == 0
        al = [float(alpha)] if single else [float(a) for a in alpha]
        if any(not 0 < a < 1 for a in al):
            raise ValueError("alpha must be strictly between 0 and 1.")
        return al, single

    def margins(self, alpha=None):
        """(lower, upper) margins for the next step: the interval is
        ``[prediction + lower, prediction + upper]``."""
        self._check()
        al, single = self._levels(alpha, self.alpha)
        lo, hi = self._core.margins(self._query(), al)
        return (float(lo[0]), float(hi[0])) if single else (lo, hi)

    def predict_interval(self, y_pred, alpha=None):
        p = np.asarray(y_pred, dtype=np.float64).ravel()
        lo, hi = self.margins(alpha)
        if np.ndim(lo) == 0:
            return np.column_stack([p + lo, p + hi])
        return np.stack([p[:, None] + lo[None, :], p[:, None] + hi[None, :]], axis=1)

    def update(self, *, residual):
        """Reveal one signed error."""
        self._check()
        r = float(residual)
        self._core.add(self._query(), r)
        self._advance(r / self._scale)
        return self

    def run(self, *, y_pred=None, y=None, residuals=None, alpha=None, batch_size: int = 1) -> ACIResult:
        """Replay a stream, ``batch_size`` steps at a time (each batch gets the
        margins in force at its start). Give ``y_pred`` and ``y``, or the
        ``residuals``. With a list of levels ``intervals`` is (T, 2, A) and
        ``lower_margins``/``upper_margins`` are (T, A)."""
        self._check()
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
        al, single = self._levels(alpha, self.alpha)
        T = r.size
        lo_m, hi_m = np.empty((T, len(al))), np.empty((T, len(al)))
        for s in range(0, T, b):
            e = min(s + b, T)
            lo, hi = self._core.margins(self._query(), al)
            lo_m[s:e], hi_m[s:e] = lo, hi
            for i in range(s, e):
                self._core.add(self._query(), float(r[i]))
                self._advance(float(r[i]) / self._scale)
        err = (r < lo_m[:, 0]) | (r > hi_m[:, 0])
        res = ACIResult((hi_m[:, 0] - lo_m[:, 0]) / 2.0, err, np.full(T, float(al[0])))
        res.shifts = (hi_m[:, 0] + lo_m[:, 0]) / 2.0
        # margins as distances below and above the forecast (the convention
        # of WangHyndmanACP): interval = [y_pred - lower_margins, y_pred + upper_margins]
        res.lower_margins = -lo_m[:, 0] if single else -lo_m
        res.upper_margins = hi_m[:, 0] if single else hi_m
        if p is not None:
            iv = np.stack([p[:, None] + lo_m, p[:, None] + hi_m], axis=1)
            res.intervals = iv[:, :, 0] if single else iv
        return res
