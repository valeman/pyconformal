"""One-step interval forecasters that read only the series itself.

Each one learns from a history with ``fit(y)``, gives the interval for the
next value with ``predict_interval(alpha)``, learns new values with
``update(values)``, and replays a stream with ``run(y, alpha, batch_size)``.
In a batch of ``k`` steps, the forecast for each step uses every value
before it (one step ahead), while whatever the method learns from errors is
updated once, when the batch is revealed: the protocol of the conformal
forecasting study (Manokhin, Nurmatov, Sreenivas and Liang 2026,
doi:10.5281/zenodo.24715782).

* :class:`NaiveDiffInterval` - quantiles of the past one-step changes added
  to the last value: the interval version of the naive forecast.
* :class:`CPTSD` - conformal prediction with time-series decomposition
  (Prinzhorn et al. 2024): trend, seasonal and remainder each get a linear
  forecast and a split-conformal interval, and the intervals are added.
* :class:`LaplaceSkater` - Peter Cotton's ``laplace`` forecaster from the
  ``skaters`` package (MIT licence), run under the same protocol. Needs
  ``pip install skaters``.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from pyconformal._quantile import _rank
from pyconformal._tracker_kernel import SortedWindow, q_inverted, q_linear

__all__ = ["NaiveDiffInterval", "NaiveInterval", "MarginalInterval", "SeasonalNaiveInterval", "CPTSD", "LaplaceSkater", "UnivariateResult"]


@dataclass
class UnivariateResult:
    """``intervals``: (T, 2) for one level, (T, 2, A) for a list of levels;
    ``predictions``: (T,); ``alphas``: the levels."""

    intervals: np.ndarray
    predictions: np.ndarray
    alphas: tuple
    y: np.ndarray

    @property
    def coverage(self):
        """Share of outcomes inside the interval (one number per level)."""
        iv = self.intervals if self.intervals.ndim == 3 else self.intervals[:, :, None]
        inside = (iv[:, 0, :] <= self.y[:, None]) & (self.y[:, None] <= iv[:, 1, :])
        c = inside.mean(axis=0)
        return float(c[0]) if self.intervals.ndim == 2 else c


def _series(y, name="y"):
    a = np.asarray(y, dtype=np.float64).ravel()
    if a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a non-empty series of finite numbers.")
    return a


def _levels(alpha, default):
    if alpha is None:
        alpha = default
    single = np.ndim(alpha) == 0
    al = (float(alpha),) if single else tuple(float(a) for a in alpha)
    for a in al:
        if not 0.0 < a < 1.0:
            raise ValueError("alpha must be strictly between 0 and 1.")
    return al, single


class _Univariate:
    """Shared driver: ``_forecast(prefix, alphas)`` gives (lower, upper,
    point) arrays for the steps of a batch, ``prefix`` being the batch's
    values before each step; ``_learn(values)`` takes a revealed batch."""

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha

    def get_params(self, deep: bool = False):
        import inspect

        names = [p for p in inspect.signature(type(self).__init__).parameters if p != "self"]
        return {k: getattr(self, k) for k in names}

    def _check(self):
        if not getattr(self, "_fitted", False):
            raise RuntimeError("Call fit() first.")

    def predict_interval(self, alpha=None):
        """Interval for the next value: shape (2,), or (2, A) for a list of
        levels."""
        self._check()
        al, single = _levels(alpha, self.alpha)
        lo, hi, _ = self._forecast(np.empty(0), al, 1)
        out = np.stack([lo[:, 0], hi[:, 0]])
        return out[:, 0] if single else out

    def predict(self):
        """Point forecast of the next value."""
        self._check()
        return float(self._forecast(np.empty(0), (0.5,), 1)[2][0])

    def update(self, values):
        """Learn newly observed values (one batch)."""
        self._check()
        self._learn(_series(values, "values"))
        return self

    def run(self, y, alpha=None, batch_size: int = 1) -> UnivariateResult:
        """Replay ``y``: intervals for each value issued before it is seen,
        with outcomes revealed ``batch_size`` at a time."""
        self._check()
        y = _series(y)
        b = int(batch_size)
        if b < 1:
            raise ValueError("batch_size must be a positive integer.")
        al, single = _levels(alpha, self.alpha)
        T = y.size
        iv = np.empty((T, 2, len(al)))
        pt = np.empty(T)
        for s in range(0, T, b):
            e = min(s + b, T)
            lo, hi, p = self._forecast(y[s:e], al, e - s)
            iv[s:e, 0, :], iv[s:e, 1, :], pt[s:e] = lo.T, hi.T, p
            self._learn(y[s:e])
        return UnivariateResult(iv[:, :, 0] if single else iv, pt, al, y)


# ----------------------------------------------------------- naive changes


class NaiveDiffInterval(_Univariate):
    """The naive forecast with an interval from past one-step changes.

    With ``d`` the changes ``y_t - y_{t-1}`` seen so far (the last
    ``window`` of them if given) and ``Q`` NumPy's default (linear)
    quantile, the forecast of the next value is ``last + Q(d, 0.5)`` and the
    interval ``[last + Q(d, alpha / 2), last + Q(d, 1 - alpha / 2)]``.

    No guarantee: a reference that any interval method should beat. It is
    the study's ``NaiveDiffInterval`` (21st of 66 configurations, ahead of
    split conformal prediction on a fixed model).

    Parameters
    ----------
    alpha : float, default=0.1
    window : int or None, default=None
        Keep only the last ``window`` changes.
    """

    def __init__(self, alpha: float = 0.1, window=None):
        super().__init__(alpha)
        self.window = window

    def fit(self, y):
        y = _series(y)
        if y.size < 2:
            raise ValueError("NaiveDiffInterval needs at least two values.")
        self._d = SortedWindow(np.diff(y), None if self.window is None else int(self.window))
        self._last = float(y[-1])
        self._fitted = True
        return self

    def _forecast(self, prefix, alphas, n):
        srt = self._d.srt
        base = np.empty(n)
        base[0] = self._last
        base[1:] = prefix[: n - 1]
        med = q_linear(srt, 0.5)
        lo = np.empty((len(alphas), n))
        hi = np.empty((len(alphas), n))
        for j, a in enumerate(alphas):
            lo[j] = base + q_linear(srt, a / 2.0)
            hi[j] = base + q_linear(srt, 1.0 - a / 2.0)
        return lo, hi, base + med

    def _learn(self, v):
        prev = self._last
        for x in v:
            self._d.add(float(x) - prev)
            prev = float(x)
        self._last = prev


class NaiveInterval(_Univariate):
    """Quantiles of the values seen so far: ``[Q(alpha / 2), Q(1 - alpha /
    2)]`` of the series (the last ``window`` values if given), with the
    median as forecast; NumPy's default (linear) quantile.

    The plainest reference: it ignores time altogether. 56th of 66 in the
    conformal forecasting study.

    Parameters
    ----------
    alpha : float, default=0.1
    window : int or None, default=None
    """

    def __init__(self, alpha: float = 0.1, window=None):
        super().__init__(alpha)
        self.window = window

    def fit(self, y):
        y = _series(y)
        self._v = SortedWindow(y, None if self.window is None else int(self.window))
        self._fitted = True
        return self

    def _forecast(self, prefix, alphas, n):
        srt = self._v.srt
        lo = np.empty((len(alphas), n))
        hi = np.empty((len(alphas), n))
        for j, a in enumerate(alphas):
            lo[j], hi[j] = q_linear(srt, a / 2.0), q_linear(srt, 1.0 - a / 2.0)
        return lo, hi, np.full(n, q_linear(srt, 0.5))

    def _learn(self, v):
        for x in v:
            self._v.add(float(x))


class MarginalInterval(_Univariate):
    """Conformal intervals from the values themselves, ignoring time: the
    split-conformal quantiles of past values (the conformal forecasting
    study's SMCI, RMCI and SeMCI).

    For ``n`` values, the interval runs from the ``floor((n + 1) alpha /
    2)``-th to the ``ceil((n + 1) (1 - alpha / 2))``-th smallest value, so
    it covers at least ``1 - alpha`` when the values are exchangeable; a
    rank below 1 or above ``n`` gives an infinite bound.
    ``finite_sample=False`` takes NumPy's linear quantiles at ``alpha / 2``
    and ``1 - alpha / 2`` instead (no guarantee). The forecast is the centre
    of the interval (the median of the values when a bound is infinite).
    Inside a batch nothing is revealed: the intervals use the values known
    at its start.

    Parameters
    ----------
    alpha : float, default=0.1
    mode : {"static", "rolling", "seasonal"}, default="static"
        All values (SMCI, 57th of 66), the last ``window`` (RMCI, 51st), or
        the values at the same position in the season (SeMCI, 52nd; a
        season below 2 means "static").
    window : int, default=200
    season : int, default=24
    finite_sample : bool, default=True
    study : bool, default=False
        True: the study's bounds, NumPy's linear quantiles at
        ``floor((n + 1) alpha / 2) / n`` and ``ceil((n + 1)(1 - alpha / 2)) /
        n`` held in ``[0, 1]``, always finite (they can cover less than
        ``1 - alpha``: [0, 4] for the values 0 to 4 at alpha 0.1); kept to
        reproduce the study's numbers.
    """

    def __init__(self, alpha: float = 0.1, mode: str = "static", window: int = 200, season: int = 24,
                 finite_sample: bool = True, study: bool = False):
        super().__init__(alpha)
        if mode not in ("static", "rolling", "seasonal"):
            raise ValueError("mode must be 'static', 'rolling' or 'seasonal'.")
        if mode == "rolling" and int(window) < 5:
            raise ValueError("window must be at least 5.")
        self.mode, self.window, self.season, self.finite_sample = mode, int(window), int(season), bool(finite_sample)
        self.study = bool(study)

    def fit(self, y):
        y = _series(y)
        self.mode_ = "static" if (self.mode == "seasonal" and self.season < 2) else self.mode
        if self.mode_ == "seasonal":
            S = self.season
            self._b = [SortedWindow(y[k::S], None) for k in range(S)]
        else:
            self._b = [SortedWindow(y if self.mode_ == "static" else y[-self.window:],
                                    self.window if self.mode_ == "rolling" else None)]
        self._pos = y.size
        self._fitted = True
        return self

    def _pair(self, srt, a):
        n = len(srt)
        if n == 0:
            return -math.inf, math.inf
        if self.finite_sample and not self.study:
            half = Fraction(repr(a)) / 2
            kl = _rank(n + 1, half, upper=False)
            kh = _rank(n + 1, 1 - half, upper=True)
            return (srt[kl - 1] if kl >= 1 else -math.inf), (srt[kh - 1] if kh <= n else math.inf)
        if self.finite_sample and n >= 2:
            ql = max(0.0, np.floor((n + 1) * (a / 2.0) + 1e-9) / n)
            qh = min(1.0, np.ceil((n + 1) * (1.0 - a / 2.0) - 1e-9) / n)
        else:
            ql, qh = a / 2.0, 1.0 - a / 2.0
        return q_linear(srt, ql), q_linear(srt, qh)

    def _forecast(self, prefix, alphas, n):
        lo = np.empty((len(alphas), n))
        hi = np.empty((len(alphas), n))
        for k in range(n):
            srt = self._b[(self._pos + k) % self.season].srt if self.mode_ == "seasonal" else self._b[0].srt
            for j, a in enumerate(alphas):
                lo[j, k], hi[j, k] = self._pair(srt, a)
        with np.errstate(invalid="ignore"):
            pt = (lo[0] + hi[0]) / 2.0
        bad = ~np.isfinite(pt)
        if bad.any():
            for k in np.flatnonzero(bad):
                srt = self._b[(self._pos + k) % self.season].srt if self.mode_ == "seasonal" else self._b[0].srt
                pt[k] = q_linear(srt, 0.5) if len(srt) else math.nan
        return lo, hi, pt

    def _learn(self, v):
        for x in v:
            self._b[self._pos % self.season if self.mode_ == "seasonal" else 0].add(float(x))
            self._pos += 1


class SeasonalNaiveInterval(_Univariate):
    """The seasonal naive forecast with an interval from past seasonal
    changes: ``y_{t-S} + [Q(d, alpha / 2), Q(d, 1 - alpha / 2)]`` with ``d``
    the changes ``y_t - y_{t-S}`` seen so far (one-step changes when the
    history is shorter than a season) and ``Q`` NumPy's linear quantile.

    42nd of 66 in the conformal forecasting study, with ``S`` the season of
    each dataset.

    Parameters
    ----------
    alpha : float, default=0.1
    season : int, default=24
    window : int or None, default=None
    """

    def __init__(self, alpha: float = 0.1, season: int = 24, window=None):
        super().__init__(alpha)
        season = int(season)
        if season < 1:
            raise ValueError("season must be at least 1.")
        self.season, self.window = season, window

    def fit(self, y):
        y = _series(y)
        if y.size < 2:
            raise ValueError("SeasonalNaiveInterval needs at least 2 observations.")
        S = self.season
        d = y[S:] - y[:-S] if y.size > S else np.diff(y)
        self._d = SortedWindow(d, None if self.window is None else int(self.window))
        self._hist = deque((float(v) for v in y[-S:]), maxlen=S)
        self._fitted = True
        return self

    def _forecast(self, prefix, alphas, n):
        srt = self._d.srt
        S = self.season
        L = len(self._hist)
        hist = list(self._hist)
        if n > 1:
            hist.extend(float(v) for v in prefix[: n - 1])
        base = np.empty(n)
        for i in range(n):
            idx = L - S + i
            limit = min(len(hist), L + i)
            base[i] = hist[idx] if 0 <= idx < limit else hist[limit - 1]
        lo = np.empty((len(alphas), n))
        hi = np.empty((len(alphas), n))
        for j, a in enumerate(alphas):
            lo[j] = base + q_linear(srt, a / 2.0)
            hi[j] = base + q_linear(srt, 1.0 - a / 2.0)
        return lo, hi, base + q_linear(srt, 0.5)

    def _learn(self, v):
        S = self.season
        for x in v:
            fx = float(x)
            if len(self._hist) >= S:
                self._d.add(fx - self._hist[0])
            self._hist.append(fx)


# ----------------------------------------------------------------- CP-TSD


def _acf_period(y, max_period):
    n = y.size
    if n < 20:
        return None
    t = np.arange(n)
    r = y - np.polyval(np.polyfit(t, y, 1), t)
    r = r - r.mean()
    d = float(np.dot(r, r))
    if d <= 0:
        return None
    best, best_v = None, 0.3
    for k in range(2, min(max_period, n // 3) + 1):
        v = float(np.dot(r[:-k], r[k:]) / d)
        if v > best_v:
            best, best_v = k, v
    return best


def _stl3(y, period):
    """Trend, seasonal and remainder, with statsmodels' STL defaults (robust
    off): pyconformal's own STL, the same numbers to 1e-13."""
    from pyconformal.mstl import stl

    if period is None or period < 2 or y.size < 2 * period + 1:
        r = stl(y, 2, seasonal=7, seasonal_deg=1, low_pass=3, seasonal_jump=1, trend_jump=1, low_pass_jump=1,
                inner_iter=5)
        return np.vstack([r.trend + r.seasonal, np.zeros(y.size), r.remainder])
    lp = period + 1 if period % 2 == 0 else period + 2
    r = stl(y, period, seasonal=7, seasonal_deg=1, low_pass=lp, seasonal_jump=1, trend_jump=1, low_pass_jump=1,
            inner_iter=5)
    return np.vstack([r.trend, r.seasonal, r.remainder])


class _Ridge:
    """Ridge regression with an intercept (penalty on the slopes only)."""

    def __init__(self, alpha=1.0):
        self.alpha = float(alpha)

    def fit(self, X, y):
        xm, ym = X.mean(axis=0), y.mean()
        Xc = X - xm
        A = Xc.T @ Xc
        A[np.diag_indices_from(A)] += self.alpha
        self.coef_ = np.linalg.solve(A, Xc.T @ (y - ym))
        self.intercept_ = float(ym - xm @ self.coef_)
        return self

    def predict(self, X):
        return X @ self.coef_ + self.intercept_


class CPTSD(_Univariate):
    """Conformal prediction with time-series decomposition (Prinzhorn,
    Nijdam, van der Linden and Timans, COPA 2024, arXiv 2406.16766).

    The series is split by STL into trend, seasonal and remainder. Each part
    is forecast one step ahead by a linear model on its own lags and gets a
    split-conformal half-width from its recent absolute errors; the point
    forecast is the sum of the three forecasts, and the interval the sum of
    the three lower and of the three upper bounds.

    As in the study: no look-ahead (each forecast decomposes only the
    values known at its time, the last ``window`` of them); the season
    length is the lag with the highest autocorrelation (at least 0.3) up to
    ``max_period``, and without one the seasonal part is zero; the
    half-widths come from the last ``score_window`` errors of each part.

    Parameters
    ----------
    alpha : float, default=0.1
    n_lags : int, default=12
        Lags of each part used by its model (fewer on short series).
    window : int, default=400
        Values decomposed for each forecast (at least three seasons).
    max_period : int, default=400
    score_window : int, default=500
    cal_fraction : float, default=0.3
        Share of the history held out to collect the first errors.
    estimator : regressor or None, default=None
        Model of each part, cloned three times. None: ridge regression with
        penalty 1 (scikit-learn's ``Ridge(1.0)`` gives the same numbers to
        rounding).

    Notes
    -----
    The coverage guarantee of each part's interval needs exchangeable
    errors, and the sum of three ``1 - alpha`` intervals covers at least
    as often as each of them only when the errors move together; neither
    holds in general, so the coverage is empirical.
    """

    def __init__(self, alpha: float = 0.1, n_lags: int = 12, window: int = 400, max_period: int = 400,
                 score_window: int = 500, cal_fraction: float = 0.3, estimator=None):
        super().__init__(alpha)
        self.n_lags, self.window, self.max_period = int(n_lags), int(window), int(max_period)
        self.score_window, self.cal_fraction = int(score_window), float(cal_fraction)
        self.estimator = estimator

    def _new_model(self):
        if self.estimator is None:
            return _Ridge(1.0)
        import copy

        return copy.deepcopy(self.estimator)

    def _decompose(self, hist):
        p = self.period_
        w = hist[-max(self.window, 3 * p if p else 0):]
        return _stl3(w, p)

    def _rows(self, C):
        L = self._L
        R = C[:, ::-1][:, :L]
        if R.shape[1] < L:
            R = np.concatenate([R, np.repeat(R[:, -1:], L - R.shape[1], axis=1)], axis=1)
        return R

    def _predict_parts(self, C):
        R = self._rows(C)
        return np.array([float(self._models[j].predict(R[j][None, :])[0]) for j in range(3)])

    def fit(self, y, warmup: int = 0):
        """Learn from the history ``y``. The first ``warmup`` values are
        context only: they are decomposed but not counted when the history is
        split into fitting and calibration parts (the study passes the lags of
        its first row this way)."""
        series = _series(y)
        w0 = int(warmup)
        n = series.size - w0
        n_cal = max(20, int(n * self.cal_fraction))
        n_fit = n - n_cal
        if n_fit < 3:
            raise ValueError("The history is too short for CPTSD.")
        head = series[: w0 + n_fit]
        self.period_ = _acf_period(head, self.max_period)
        self._L = int(max(2, min(self.n_lags, (w0 + n_fit) // 5)))
        L = self._L
        C = _stl3(head, self.period_)
        self._models = []
        for c in C:
            Z = np.column_stack([c[L - k - 1: c.size - k - 1] for k in range(L)])
            self._models.append(self._new_model().fit(Z, c[L:]))
        sc = [[], [], []]
        hist = list(head)
        step = max(1, n_cal // 200)
        cache = None
        for i in range(n_fit, n):
            if (i - n_fit) % step == 0:
                Cn = cache if cache is not None else self._decompose(np.asarray(hist))
                F = self._predict_parts(Cn)
                hist.append(float(series[w0 + i]))
                Cnext = self._decompose(np.asarray(hist))
                cache = Cnext if step == 1 else None
                for j in range(3):
                    sc[j].append(abs(float(Cnext[j, -1] - F[j])))
            else:
                hist.append(float(series[w0 + i]))
                cache = None
        self._scores = [SortedWindow(s, self.score_window) for s in sc]
        self._keep = max(self.window * 2, 4 * (self.period_ or 0), 2000)
        self._hist = hist[-self._keep:]
        self._C = cache            # decomposition of the history as it stands, when known
        self._batch_F = None
        self._batch_C = None
        self._fitted = True
        return self

    def _q(self, j, a):
        srt = self._scores[j].srt
        n = len(srt)
        if n == 0:
            return 0.0
        level = min(1.0, math.ceil((n + 1) * (1 - a) - 1e-9) / n)
        return q_inverted(srt, level)

    def _forecast(self, prefix, alphas, n):
        F = np.empty((n, 3))
        self._batch_C = []
        for r in range(n):
            if r == 0 and self._C is not None:
                C = self._C
            else:
                C = self._decompose(np.asarray(self._hist + [float(v) for v in prefix[:r]]))
            self._batch_C.append(C)
            F[r] = self._predict_parts(C)
        self._batch_F = (n, F)
        point = F.sum(axis=1)
        lo = np.empty((len(alphas), n))
        hi = np.empty((len(alphas), n))
        for i, a in enumerate(alphas):
            q = np.array([self._q(j, a) for j in range(3)])
            lo[i] = (F - q[None, :]).sum(axis=1)
            hi[i] = (F + q[None, :]).sum(axis=1)
        return lo, hi, point

    def _learn(self, v):
        n = v.size
        known = getattr(self, "_batch_F", None)
        if known is not None and known[0] == n:
            F, Cs = known[1], self._batch_C
        else:
            F, Cs = None, None
        C = None
        for r in range(n):
            if F is None:
                Cr = self._C if (r == 0 and self._C is not None) else self._decompose(np.asarray(self._hist))
                Fr = self._predict_parts(Cr)
            else:
                Fr = F[r]
            self._hist.append(float(v[r]))
            # the decomposition after this value: the one the next step forecasts from
            C = Cs[r + 1] if (Cs is not None and r + 1 < n) else self._decompose(np.asarray(self._hist))
            for j in range(3):
                self._scores[j].add(abs(float(C[j, -1] - Fr[j])))
        del self._hist[:-self._keep]
        self._C = C
        self._batch_F = None


# ---------------------------------------------------------------- Laplace

try:  # pragma: no cover - exercised when numba is installed
    from numba import njit as _njit

    _HAVE_NUMBA = True
except Exception:  # pragma: no cover
    _HAVE_NUMBA = False


if _HAVE_NUMBA:
    _R2 = math.sqrt(2.0)

    @_njit(cache=True)
    def _gcdf(x, m, s):  # pragma: no cover - compiled
        if s <= 0:
            return 1.0 if x >= m else 0.0
        return 0.5 * (1.0 + math.erf((x - m) / (s * _R2)))

    @_njit(cache=True)
    def _mix_cdf(x, W, M, S):  # pragma: no cover - compiled
        t = 0.0
        for i in range(W.shape[0]):
            t += W[i] * _gcdf(x, M[i], S[i])
        return t

    @_njit(cache=True)
    def _mix_quantile(p, W, M, S, tol, max_iter):  # pragma: no cover - compiled
        """Inverse CDF of a Gaussian mixture: the bisection of
        ``skaters.dist.Dist.quantile`` (MIT licence), step for step. Returns
        nan where that method would raise."""
        k = W.shape[0]
        mu = 0.0
        for i in range(k):
            mu += W[i] * M[i]
        var = 0.0
        for i in range(k):
            var += W[i] * (S[i] * S[i] + (M[i] - mu) * (M[i] - mu))
        sigma = math.sqrt(var) if var >= 0 else np.nan
        if not np.isfinite(sigma):
            return np.nan
        scale = np.inf
        for i in range(k):
            if W[i] > 0 and S[i] > 0 and S[i] < scale:
                scale = S[i]
        if scale == np.inf:
            scale = 1.0
        x_tol = tol * min(1.0, scale)
        lo = mu - 8 * sigma
        hi = mu + 8 * sigma
        seed = max(16 * sigma, 1e-12 * max(1.0, abs(mu)))
        width = seed
        ok = False
        for _ in range(120):
            if _mix_cdf(lo, W, M, S) < p:
                ok = True
                break
            lo -= width
            width *= 2.0
        if not ok:
            return np.nan
        width = seed
        ok = False
        for _ in range(120):
            if _mix_cdf(hi, W, M, S) >= p:
                ok = True
                break
            hi += width
            width *= 2.0
        if not ok or not (np.isfinite(lo) and np.isfinite(hi)):
            return np.nan
        for _ in range(max_iter):
            mid = 0.5 * (lo + hi)
            if not np.isfinite(mid):
                mid = 0.5 * lo + 0.5 * hi
            if not (lo < mid < hi):
                gap = hi - lo
                if 0 < tol <= 2 * gap:
                    lower = 0.0
                    upper = 0.0
                    sl = 0.0
                    su = 0.0
                    for i in range(k):
                        cl = W[i] * _gcdf(lo, M[i], S[i])
                        cu = W[i] * _gcdf(hi, M[i], S[i])
                        lower += cl
                        upper += cu
                        unresolved = W[i] > 0 and S[i] <= gap
                        sl += cu if unresolved else cl
                        su += cl if unresolved else cu
                    if sl == lower and su == upper:
                        return mid
                return hi
            if _mix_cdf(mid, W, M, S) < p:
                lo = mid
            else:
                hi = mid
            if hi - lo < x_tol:
                for i in range(k):
                    if W[i] > 0 and S[i] == 0 and lo <= M[i] <= hi:
                        left = 0.0
                        for j in range(k):
                            left += W[j] * ((1.0 if M[j] < M[i] else 0.0) if S[j] == 0 else _gcdf(M[i], M[j], S[j]))
                        if left < p <= _mix_cdf(M[i], W, M, S):
                            return M[i]
                break
        mid = 0.5 * (lo + hi)
        return mid if np.isfinite(mid) else 0.5 * lo + 0.5 * hi


def _quantiles(d, ps):
    """Quantiles of a skaters predictive distribution, compiled where the
    distribution is a spliced Gaussian mixture; the same numbers as
    ``d.quantile``."""
    if not _HAVE_NUMBA:
        return [d.quantile(p) for p in ps]
    try:
        from skaters import tails as _t
        from skaters.dist import Dist
    except ImportError:  # pragma: no cover
        return [d.quantile(p) for p in ps]
    if isinstance(d, _t.SplicedDist) and type(d.body) is Dist:
        body = d.body
        ub = []
        for p in ps:
            if p < d.zeta_lo:
                z = d.t_lo - _t._gpd_isf(p / d.zeta_lo, d.g_lo, d.s_lo)
            elif p > 1.0 - d.zeta_up:
                z = d.t_up + _t._gpd_isf((1.0 - p) / d.zeta_up, d.g_up, d.s_up)
            else:
                u = d._plo + (p - d.zeta_lo) / d._c
                z = _t._phi_inv(min(max(u, _t._EPS), 1.0 - _t._EPS))
            ub.append(min(max(_t._phi(z), _t._EPS), 1.0 - _t._EPS))
    elif type(d) is Dist:
        body, ub = d, list(ps)
    else:
        return [d.quantile(p) for p in ps]
    c = body.components
    W = np.array([x[0] for x in c], dtype=np.float64)
    M = np.array([x[1] for x in c], dtype=np.float64)
    S = np.array([x[2] for x in c], dtype=np.float64)
    out = []
    for p, u in zip(ps, ub):
        if not 0 < u < 1:
            out.append(d.quantile(p))
            continue
        v = _mix_quantile(u, W, M, S, 1e-9, 2100)
        out.append(float(v) if v == v else d.quantile(p))
    return out


def _mean(d):
    """``d.mean``; for a spliced distribution the mean of its 65-point
    quantile grid, computed through the compiled quantile."""
    try:
        from skaters import tails as _t
    except ImportError:  # pragma: no cover
        return d.mean
    if _HAVE_NUMBA and isinstance(d, _t.SplicedDist) and getattr(d, "_grid", None) is None:
        n = d._GRID_N
        d._grid = _quantiles(d, [(i + 0.5) / n for i in range(n)])
    return d.mean


class LaplaceSkater(_Univariate):
    """Peter Cotton's ``laplace`` forecaster (``skaters`` package, MIT
    licence), one step ahead, under the study's protocol.

    ``laplace`` is a likelihood-weighted Bayesian ensemble of simple
    forecasters with a CRPS-trained terminal leaf; it gives a predictive
    distribution for the next value, whose ``alpha / 2`` and
    ``1 - alpha / 2`` quantiles are the interval. It is not a conformal
    method and has no coverage guarantee; in the study it is the strongest
    model-based reference (24th of 66).

    The forecaster's state moves forward once per value (the study's code
    rolls a copy of the state through each batch and then the state itself
    again), and with numba the quantiles of the predictive mixtures are
    found by a compiled copy of skaters' own bisection: the same numbers,
    several times faster.

    Parameters
    ----------
    alpha : float, default=0.1
    objective : {"crps", "likelihood"}, default="crps"
    sticky : bool, default=True
        Lattice projection for repeating values.
    point : {"mean", "median"}, default="mean"
    """

    def __init__(self, alpha: float = 0.1, objective: str = "crps", sticky: bool = True, point: str = "mean"):
        super().__init__(alpha)
        if point not in ("mean", "median"):
            raise ValueError("point must be 'mean' or 'median'.")
        self.objective, self.sticky, self.point = objective, bool(sticky), point

    def fit(self, y):
        try:
            import skaters
        except ImportError as exc:  # pragma: no cover
            raise ImportError("LaplaceSkater needs the skaters package: pip install skaters") from exc
        y = _series(y)
        self._f = skaters.laplace(k=1, objective=self.objective, sticky=self.sticky)
        self._state = None
        for v in y:
            self._next, self._state = self._f(float(v), self._state)
        self._ahead = []            # values of the current batch already stepped through
        self._fitted = True
        return self

    def _summary(self, dists, alphas):
        n = len(dists)
        lo = np.empty((len(alphas), n))
        hi = np.empty((len(alphas), n))
        ps = []
        for a in alphas:
            ps += [a / 2.0, 1.0 - a / 2.0]
        Q = np.array([_quantiles(d, ps) for d in dists], dtype=np.float64).reshape(n, len(ps))
        for i in range(len(alphas)):
            l_, h_ = Q[:, 2 * i], Q[:, 2 * i + 1]
            lo[i], hi[i] = np.minimum(l_, h_), np.maximum(l_, h_)
        if self.point == "mean":
            p = np.array([_mean(d) for d in dists], dtype=np.float64)
        else:
            p = np.array([_quantiles(d, [0.5])[0] for d in dists], dtype=np.float64)
        return lo, hi, p

    def _forecast(self, prefix, alphas, n):
        if self._ahead:
            raise RuntimeError("update() the values of the previous batch first.")
        dists = [self._next[0]]
        for v in prefix[: n - 1]:
            self._next, self._state = self._f(float(v), self._state)
            dists.append(self._next[0])
            self._ahead.append(float(v))
        out = self._summary(dists, alphas)
        if n == 1 and not self._ahead:
            self._ahead = []
        return out

    def _learn(self, v):
        k = len(self._ahead)
        if k and not np.array_equal(np.asarray(self._ahead), v[:k]):
            raise ValueError("update() got values other than those of the batch forecast.")
        for x in v[k:]:
            self._next, self._state = self._f(float(x), self._state)
        self._ahead = []

    def predict_interval(self, alpha=None):
        self._check()
        al, single = _levels(alpha, self.alpha)
        lo, hi, _ = self._summary([self._next[0]], al)
        out = np.stack([lo[:, 0], hi[:, 0]])
        return out[:, 0] if single else out

    def predict(self):
        self._check()
        return float(self._summary([self._next[0]], (0.5,))[2][0])
