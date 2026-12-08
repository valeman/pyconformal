"""Online intervals from quantile models.

* :class:`QuantileRegressionInterval` - plain quantile regression: the
  model's ``alpha / 2`` and ``1 - alpha / 2`` quantiles, refitted on a
  sliding window as data arrive. No conformal step and no guarantee; the
  reference that conformal corrections are measured against.
* :class:`AdaptiveEnbCQR` - adaptive ensemble conformalized quantile
  regression (Sousa, Tomé and Moreira 2023, arXiv 2207.14219): bootstrap
  quantile models, out-of-bag CQR scores, and an ACI step on the level.

Both take any quantile model with ``fit(X, y)`` and
``predict(X, quantiles=[...])`` returning one column per quantile; the
default is pyconformal's :class:`~pyconformal.QuantileForest`. With
``quantile_forest.RandomForestQuantileRegressor`` (20 trees, leaves of at
least 5, ``max_samples_leaf=None``) they give the intervals of the
conformal forecasting study (Manokhin, Nurmatov, Sreenivas and Liang 2026,
doi:10.5281/zenodo.24715782).

``run(X, y, alpha, batch_size)`` replays a stream with outcomes revealed in
batches: the protocol of the study.
"""

from __future__ import annotations

import copy
import math
from collections import deque
from fractions import Fraction

import numpy as np

from pyconformal._quantile import _rank
from pyconformal._tracker_kernel import SortedWindow, q_linear
from pyconformal.univariate import UnivariateResult, _levels

__all__ = ["QuantileRegressionInterval", "AdaptiveEnbCQR", "EnCQR", "EnsCQR", "HQRWACI"]


def _default_forest(random_state):
    from pyconformal.forest import QuantileForest

    return QuantileForest(n_estimators=20, min_samples_leaf=5, max_features=1.0, random_state=random_state)


def _seeded(template, seed):
    m = copy.deepcopy(template)
    if seed is not None and hasattr(m, "random_state"):
        if hasattr(m, "set_params"):
            m.set_params(random_state=seed)
        else:
            m.random_state = seed
    return m


def _quantiles(model, X, qs):
    out = np.asarray(model.predict(X, quantiles=list(qs)), dtype=np.float64)
    return out.reshape(X.shape[0], len(qs))


def _matrix(X, name="X"):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2:
        raise ValueError(f"{name} must be 2-D.")
    return X


class _Stream:
    alpha = 0.1

    def get_params(self, deep: bool = False):
        import inspect

        names = [p for p in inspect.signature(type(self).__init__).parameters if p != "self"]
        return {k: getattr(self, k) for k in names}

    def _check(self):
        if not getattr(self, "_fitted", False):
            raise RuntimeError("Call fit() first.")

    def predict_interval(self, X, alpha=None):
        """Intervals for the rows of ``X``: (n, 2), or (n, 2, A) for a list
        of levels. Does not change the state."""
        self._check()
        X = _matrix(X)
        al, single = _levels(alpha, self.alpha)
        lo, hi, _ = self._intervals(X, al, remember=False)
        out = np.stack([lo.T, hi.T], axis=1)
        return out[:, :, 0] if single else out

    def run(self, X, y, alpha=None, batch_size: int = 1) -> UnivariateResult:
        """Replay a stream: intervals for each batch of ``batch_size`` rows,
        then the batch's outcomes are revealed."""
        self._check()
        X = _matrix(X)
        y = np.asarray(y, dtype=np.float64).ravel()
        if X.shape[0] != y.size:
            raise ValueError("X and y have different lengths.")
        b = int(batch_size)
        if b < 1:
            raise ValueError("batch_size must be a positive integer.")
        al, single = _levels(alpha, self.alpha)
        T = y.size
        iv = np.empty((T, 2, len(al)))
        pt = np.empty(T)
        for s in range(0, T, b):
            e = min(s + b, T)
            lo, hi, p = self._intervals(X[s:e], al, remember=True)
            iv[s:e, 0, :], iv[s:e, 1, :], pt[s:e] = lo.T, hi.T, p
            self.update(X[s:e], y[s:e])
        return UnivariateResult(iv[:, :, 0] if single else iv, pt, al, y)


class QuantileRegressionInterval(_Stream):
    """Quantile regression intervals, refitted online.

    The interval for a row is ``[Q(alpha / 2), Q(1 - alpha / 2)]`` from a
    quantile model, refitted every ``refit_every`` new observations on the
    last ``window`` rows. No calibration step, so no coverage guarantee: it
    is the study's ``QuantileRegression`` (23rd of 66), the reference that
    conformalized quantile regression improves on.

    Parameters
    ----------
    estimator : quantile model or None, default=None
        ``fit(X, y)`` and ``predict(X, quantiles=[...])``. None:
        ``QuantileForest(20, min_samples_leaf=5, max_features=1.0)``.
    alpha : float, default=0.1
    refit_every : int, default=100
    window : int, "initial" or None, default="initial"
        Rows kept for refitting: as many as the first fit (``"initial"``), a
        number, or all (None).
    random_state : int or None, default=None
        Seed given to the model at every fit.

    Notes
    -----
    ``predictions`` of ``run`` are the centre of the interval at the first
    level asked for.
    """

    def __init__(self, estimator=None, alpha: float = 0.1, refit_every: int = 100, window="initial",
                 random_state=None):
        self.estimator, self.alpha = estimator, alpha
        self.refit_every, self.window, self.random_state = int(refit_every), window, random_state

    def _model(self):
        if self.estimator is None:
            return _default_forest(self.random_state)
        return _seeded(self.estimator, self.random_state)

    def fit(self, X, y):
        X = _matrix(X)
        y = np.asarray(y, dtype=np.float64).ravel()
        if X.shape[0] != y.size or y.size == 0:
            raise ValueError("X and y must be non-empty and of the same length.")
        self.model_ = self._model().fit(X, y)
        cap = X.shape[0] if self.window == "initial" else (None if self.window is None else int(self.window))
        self._Xb = deque(X, maxlen=cap)
        self._yb = deque(y, maxlen=cap)
        self._since = 0
        self._fitted = True
        return self

    def _intervals(self, X, alphas, remember):
        qs = []
        for a in alphas:
            qs += [a / 2.0, 1.0 - a / 2.0]
        Q = _quantiles(self.model_, X, qs)
        lo, hi = np.minimum(Q[:, 0::2], Q[:, 1::2]).T, np.maximum(Q[:, 0::2], Q[:, 1::2]).T
        return lo, hi, (lo[0] + hi[0]) / 2.0

    def predict(self, X, alpha=None):
        """Centre of the interval."""
        iv = self.predict_interval(X, self.alpha if alpha is None else float(alpha))
        return iv.mean(axis=1)

    def update(self, X, y):
        """Add observed rows; refit when ``refit_every`` have arrived."""
        self._check()
        X = _matrix(X)
        y = np.asarray(y, dtype=np.float64).ravel()
        self._Xb.extend(X)
        self._yb.extend(y)
        self._since += y.size
        if self._since >= self.refit_every:
            self.model_ = self._model().fit(np.asarray(self._Xb), np.asarray(self._yb))
            self._since = 0
        return self


class _Level:
    __slots__ = ("target", "a", "gamma", "win")

    def __init__(self, alpha, scores):
        self.target = float(alpha)
        self.a = float(alpha)
        self.win = SortedWindow(scores, len(scores))
        self.gamma = 1.0 / max(len(scores), 1)

    def qhat(self):
        a = min(max(self.a, 0.0), 1.0)
        return q_linear(self.win.srt, 1.0 - a)


class AdaptiveEnbCQR(_Stream):
    """Adaptive ensemble conformalized quantile regression (Sousa, Tomé and
    Moreira 2023, arXiv 2207.14219, ``AEnbMIMOCQR`` at horizon 1).

    ``n_bootstraps`` quantile models are fitted on bootstrap samples; the
    ensemble's quantiles are their mean. Each training row is scored by the
    models that did not see it, with the CQR score
    ``max(lo - y, y - hi)``. The interval is ``[lo - q, hi + q]``, ``q`` the
    ``1 - alpha_t`` quantile of the scores; after each outcome its score
    replaces the oldest and ``alpha_t`` moves by ACI with step
    ``1 / (number of scores)``, held in ``[0, 1]``.

    The authors' quantile models are neural networks for one level each;
    here one quantile forest per bootstrap serves every level, as in the
    study (25th of 66).

    Parameters
    ----------
    estimator : quantile model or None, default=None
        Template, copied for each bootstrap with ``random_state`` set to
        ``random_state + b``. None: ``QuantileForest(20,
        min_samples_leaf=5, max_features=1.0)``.
    alpha : float, default=0.1
    n_bootstraps : int, default=10
    max_rows : int, default=5000
        Last training rows used.
    random_state : int or None, default=42
    study : bool, default=False
        False: each revealed outcome adds its CQR score
        ``max(lo - y, y - hi)`` to the window, the same score as the
        out-of-bag ones, and counts as covered when ``lo - q <= y <= hi + q``.
        True: the study's update, which adds the score less the correction in
        force (``max(lo - y, y - hi) - q``) and counts the bounds as misses;
        kept to reproduce the study's numbers.

    Notes
    -----
    Coverage is approximate: out-of-bag scores are not exchangeable with
    future ones, and holding ``alpha_t`` in ``[0, 1]`` removes ACI's
    long-run guarantee.
    """

    def __init__(self, estimator=None, alpha: float = 0.1, n_bootstraps: int = 10, max_rows: int = 5000,
                 random_state=42, study: bool = False):
        self.estimator, self.alpha, self.study = estimator, alpha, bool(study)
        self.n_bootstraps, self.max_rows, self.random_state = int(n_bootstraps), int(max_rows), random_state

    def fit(self, X, y):
        X = _matrix(X)[-self.max_rows:]
        y = np.asarray(y, dtype=np.float64).ravel()[-self.max_rows:]
        if X.shape[0] != y.size or y.size < 2:
            raise ValueError("X and y must have the same length, at least 2.")
        n = y.size
        rng = np.random.default_rng(self.random_state)
        self.models_, oob = [], []
        for b in range(self.n_bootstraps):
            S = rng.choice(n, n, replace=True)
            seed = None if self.random_state is None else self.random_state + b
            m = _default_forest(seed) if self.estimator is None else _seeded(self.estimator, seed)
            self.models_.append(m.fit(X[S], y[S]))
            mask = np.ones(n, dtype=bool)
            mask[S] = False
            oob.append(mask)
        self._X, self._y, self._oob = X, y, np.vstack(oob)
        self._levels = {}
        self._issued = None
        self._fitted = True
        return self

    def _ens(self, X, qs):
        return np.mean([_quantiles(m, X, qs) for m in self.models_], axis=0)

    def _oob_scores(self, alphas):
        """Out-of-bag CQR scores for several levels, one prediction pass."""
        qs = []
        for a in alphas:
            qs += [a / 2.0, 1.0 - a / 2.0]
        P = np.stack([_quantiles(m, self._X, qs) for m in self.models_])      # B x n x 2A
        w = self._oob[:, :, None].astype(float)
        cnt = w.sum(axis=0)
        ok = cnt[:, 0] > 0
        mean = (P * w).sum(axis=0)[ok] / cnt[ok]
        y = self._y[ok]
        return [np.maximum(mean[:, 2 * j] - y, y - mean[:, 2 * j + 1]) for j in range(len(alphas))]

    def _level(self, alphas):
        new = [a for a in alphas if round(a, 12) not in self._levels]
        if new:
            for a, s in zip(new, self._oob_scores(new)):
                self._levels[round(a, 12)] = _Level(a, s)
        return [self._levels[round(a, 12)] for a in alphas]

    def _intervals(self, X, alphas, remember):
        qs = sorted({0.5} | {a / 2 for a in alphas} | {1 - a / 2 for a in alphas})
        Q = self._ens(X, qs)
        col = {q: i for i, q in enumerate(qs)}
        lo = np.empty((len(alphas), X.shape[0]))
        hi = np.empty_like(lo)
        issued = {}
        for i, (a, c) in enumerate(zip(alphas, self._level(alphas))):
            qh = c.qhat()
            lq, hq = Q[:, col[a / 2]], Q[:, col[1 - a / 2]]
            lo[i], hi[i] = lq - qh, hq + qh
            issued[round(a, 12)] = (lq, hq, qh)
        if remember:
            self._issued = (X.copy(), issued)
        return lo, hi, Q[:, col[0.5]]

    def predict(self, X):
        """Ensemble median."""
        self._check()
        X = _matrix(X)
        return self._ens(X, [0.5])[:, 0]

    def update(self, X, y):
        """Reveal outcomes: each level takes their scores and moves its
        working level, row by row, against the intervals it issued."""
        self._check()
        X = _matrix(X)
        y = np.asarray(y, dtype=np.float64).ravel()
        got = self._issued
        same = got is not None and got[0].shape == X.shape and np.array_equal(got[0], X)
        issued = got[1] if same else {}
        for k, c in self._levels.items():
            g = issued.get(k)
            if g is None:
                Q = self._ens(X, [k / 2, 1 - k / 2])
                g = (Q[:, 0], Q[:, 1], c.qhat())
            lq, hq, qh = g
            for i in range(y.size):
                yi = float(y[i])
                lo_, hi_ = float(lq[i]) - qh, float(hq[i]) + qh
                if self.study:
                    score = max(float(lq[i]) - yi - qh, yi - float(hq[i]) - qh)
                    covered = lo_ < yi < hi_
                else:
                    score = max(float(lq[i]) - yi, yi - float(hq[i]))
                    covered = lo_ <= yi <= hi_
                step = c.target if covered else c.target - 1
                c.a = max(0.0, min(c.a + c.gamma * step, 1.0))
                c.win.add(score)
        self._issued = None
        return self


class EnCQR(_Stream):
    """Ensemble conformalized quantile regression (Jensen, Bianchi and
    Anfinsen 2022, arXiv 2202.08756), as in the authors' MIT-licensed code.

    The training rows are cut, in time order, into ``n_ensemble`` consecutive
    blocks (the last ``gap`` rows of each left out); one quantile model is
    fitted per block. Each block is scored by the mean of the other models,
    with two one-sided scores ``lower - y`` and ``y - upper``. A new interval
    is the mean of all models' quantiles, widened on each side by NumPy's
    linear ``1 - alpha / 2`` quantile of that side's scores. When a batch is
    revealed its scores replace as many of the oldest; the models are not
    refitted.

    Parameters
    ----------
    estimator : quantile model or None, default=None
        Copied per block with ``random_state + b``. None:
        ``QuantileForest(100, min_samples_leaf=5, max_features=1.0)``.
    alpha : float, default=0.1
    n_ensemble : int, default=3
    gap : int or None, default=None
        Rows dropped at the end of each block; None: the number of features,
        at most a fifth of a block.
    random_state : int or None, default=None

    Notes
    -----
    No finite-sample guarantee (plain empirical quantile, blocks of a time
    series). 44th of 66 in the conformal forecasting study.
    """

    def __init__(self, estimator=None, alpha: float = 0.1, n_ensemble: int = 3, gap=None, random_state=None):
        if int(n_ensemble) < 2:
            raise ValueError("n_ensemble must be at least 2.")
        self.estimator, self.alpha, self.n_ensemble, self.gap, self.random_state = (
            estimator, alpha, int(n_ensemble), gap, random_state)

    def _model(self, b):
        seed = None if self.random_state is None else self.random_state + b
        if self.estimator is None:
            from pyconformal.forest import QuantileForest

            return QuantileForest(n_estimators=100, min_samples_leaf=5, max_features=1.0, random_state=seed)
        return _seeded(self.estimator, seed)

    def fit(self, X, y):
        X = _matrix(X)
        y = np.asarray(y, dtype=np.float64).ravel()
        if X.shape[0] != y.size:
            raise ValueError("X and y have different lengths.")
        T, B = X.shape[0], self.n_ensemble
        L = T // B
        gap = min(X.shape[1], L // 5) if self.gap is None else int(self.gap)
        if L - gap < 2:
            raise ValueError("Too few rows for this many blocks.")
        self._blocks = [(X[b * L:(b + 1) * L - gap], y[b * L:(b + 1) * L - gap]) for b in range(B)]
        self.models_ = [self._model(b).fit(Xb, yb) for b, (Xb, yb) in enumerate(self._blocks)]
        self._levels = {}
        self._issued = None
        self._fitted = True
        return self

    def _mean(self, models, X, keys):
        qs = [0.5]
        for a in keys:
            qs += [a / 2.0, 1.0 - a / 2.0]
        acc = np.zeros((X.shape[0], len(qs)))
        for m in models:
            acc += _quantiles(m, X, qs)
        acc /= len(models)
        return {a: (acc[:, 1 + 2 * j], acc[:, 2 + 2 * j]) for j, a in enumerate(keys)}, acc[:, 0]

    def _add_levels(self, keys):
        new = [k for k in keys if k not in self._levels]
        if not new:
            return
        if self._blocks is None:
            raise RuntimeError("Ask for every level before the first update().")
        lo_p = {a: [] for a in new}
        hi_p = {a: [] for a in new}
        for b, (Xb, yb) in enumerate(self._blocks):
            others = [m for j, m in enumerate(self.models_) if j != b]
            bounds, _ = self._mean(others, Xb, new)
            for a in new:
                lo_p[a].append(bounds[a][0] - yb)
                hi_p[a].append(yb - bounds[a][1])
        for a in new:
            lo, hi = np.concatenate(lo_p[a]), np.concatenate(hi_p[a])
            self._levels[a] = (SortedWindow(lo, lo.size), SortedWindow(hi, hi.size))

    def _intervals(self, X, alphas, remember):
        keys = [round(float(a), 12) for a in alphas]
        self._add_levels(keys)
        tracked = list(self._levels)
        bounds, median = self._mean(self.models_, X, tracked)
        lo = np.empty((len(keys), X.shape[0]))
        hi = np.empty_like(lo)
        for i, a in enumerate(keys):
            wl, wh = self._levels[a]
            lo[i] = bounds[a][0] - q_linear(wl.srt, 1.0 - a / 2.0)
            hi[i] = bounds[a][1] + q_linear(wh.srt, 1.0 - a / 2.0)
        if remember:
            self._issued = (X.copy(), bounds)
        return lo, hi, median

    def predict(self, X):
        """Mean of the models' medians."""
        self._check()
        return self._mean(self.models_, _matrix(X), [])[1]

    def update(self, X, y):
        """Reveal a batch: its scores enter, as many of the oldest leave."""
        self._check()
        X = _matrix(X)
        y = np.asarray(y, dtype=np.float64).ravel()
        got = self._issued
        if got is not None and got[0].shape == X.shape and np.array_equal(got[0], X):
            bounds = got[1]
        else:
            bounds, _ = self._mean(self.models_, X, list(self._levels))
        for a, (wl, wh) in self._levels.items():
            lo, hi = bounds[a]
            for v in lo - y:
                wl.add(float(v))
            for v in y - hi:
                wh.add(float(v))
        if self._levels:
            self._blocks = None
        self._issued = None
        return self


def _romano(srt, a):
    n = len(srt)
    if n == 0:
        return 0.0
    level = min(1.0, math.ceil((n + 1.0) * (1.0 - a) - 1e-9) / n)
    return float(max(0.0, q_linear(srt, level)))


class EnsCQR(_Stream):
    """Bagged conformalized quantile regression with an online correction
    (the conformal forecasting study's ``EnsCQR``, 46th of 66; not the
    procedure of Jensen et al., which is :class:`EnCQR`).

    ``n_bootstraps`` quantile models are fitted on bootstrap samples (the
    in-bag rows in time order, the last ``cal_fraction`` of them held back).
    Each model scores its out-of-bag rows with the CQR score
    ``max(lo - y, y - hi)``; the scores are pooled. A new interval is the
    median of the models' lower and of their upper quantiles, widened on
    both sides by the finite-sample quantile of the pooled scores, or of the
    last ``online_window`` scores seen online when that is larger (once
    there are at least ``max(30, 1 / alpha)`` of them).

    Parameters
    ----------
    estimator : quantile model or None, default=None
        Copied per bootstrap with ``random_state + b``. None:
        ``QuantileForest(20, min_samples_leaf=5, max_features=1.0)``.
    alpha : float, default=0.1
    n_bootstraps : int, default=25
    cal_fraction : float, default=0.5
    online_window : int, default=500
    random_state : int or None, default=None

    Notes
    -----
    Coverage: the CQR guarantee for exchangeable data applies to the pooled
    scores only approximately (bootstrap and time dependence).
    """

    def __init__(self, estimator=None, alpha: float = 0.1, n_bootstraps: int = 25, cal_fraction: float = 0.5,
                 online_window: int = 500, random_state=None):
        if int(n_bootstraps) < 2:
            raise ValueError("n_bootstraps must be at least 2.")
        self.estimator, self.alpha, self.n_bootstraps = estimator, alpha, int(n_bootstraps)
        self.cal_fraction, self.online_window, self.random_state = float(cal_fraction), int(online_window), random_state

    def _model(self, b):
        seed = None if self.random_state is None else self.random_state + b
        if self.estimator is None:
            from pyconformal.forest import QuantileForest

            return QuantileForest(n_estimators=20, min_samples_leaf=5, max_features=1.0, random_state=seed)
        return _seeded(self.estimator, seed)

    def fit(self, X, y):
        X = _matrix(X)
        y = np.asarray(y, dtype=np.float64).ravel()
        T = X.shape[0]
        if T != y.size or T < 4:
            raise ValueError("X and y must have the same length, at least 4.")
        rng = np.random.RandomState(self.random_state)
        idx_list = [rng.choice(T, size=T, replace=True) for _ in range(self.n_bootstraps)]
        self.models_, self._score_sets = [], []
        for b, idx in enumerate(idx_list):
            inb = np.zeros(T, dtype=bool)
            inb[idx] = True
            oob = np.where(~inb)[0]
            in_sorted = np.unique(idx)
            n_cal = min(max(2, int(self.cal_fraction * in_sorted.shape[0])), in_sorted.shape[0] - 2)
            fit_idx, cal_idx = in_sorted[:-n_cal], in_sorted[-n_cal:]
            if fit_idx.shape[0] < 2:
                fit_idx, cal_idx = idx, np.array([], dtype=np.intp)
            self.models_.append(self._model(b).fit(X[fit_idx], y[fit_idx]))
            score_idx = oob if oob.shape[0] > 0 else cal_idx
            self._score_sets.append((X[score_idx], y[score_idx]))
        self._levels = {}
        self._issued = None
        self._fitted = True
        return self

    @staticmethod
    def _pairs(model, X, alphas):
        qs = []
        for a in alphas:
            qs += [a / 2.0, 1.0 - a / 2.0]
        Q = _quantiles(model, X, qs)
        return [(np.minimum(Q[:, 2 * j], Q[:, 2 * j + 1]), np.maximum(Q[:, 2 * j], Q[:, 2 * j + 1]))
                for j in range(len(alphas))]

    def _add_levels(self, keys):
        new = [k for k in keys if k not in self._levels]
        if not new:
            return
        parts = {a: [] for a in new}
        for m, (Xs, ys) in zip(self.models_, self._score_sets):
            if ys.shape[0] == 0:
                continue
            for a, (lo, hi) in zip(new, self._pairs(m, Xs, new)):
                parts[a].append(np.maximum(lo - ys, ys - hi))
        for a in new:
            sc = np.concatenate(parts[a]) if parts[a] else np.empty(0)
            self._levels[a] = (np.sort(sc), SortedWindow(np.empty(0), self.online_window))

    def _bare(self, X, keys):
        B, n = len(self.models_), X.shape[0]
        los, his = np.empty((len(keys), B, n)), np.empty((len(keys), B, n))
        for b, m in enumerate(self.models_):
            for j, (lo, hi) in enumerate(self._pairs(m, X, keys)):
                los[j, b], his[j, b] = lo, hi
        return {a: (np.median(los[j], axis=0), np.median(his[j], axis=0)) for j, a in enumerate(keys)}

    def _correction(self, a):
        cal, online = self._levels[a]
        c = _romano(cal, a) if len(cal) else 0.0
        if len(online) >= max(30, int(math.ceil(1.0 / max(a, 1e-6)))):
            c = max(c, _romano(online.srt, a))
        return c

    def _intervals(self, X, alphas, remember):
        keys = [round(float(a), 12) for a in alphas]
        self._add_levels(keys)
        bare = self._bare(X, list(self._levels))
        lo = np.empty((len(keys), X.shape[0]))
        hi = np.empty_like(lo)
        for i, a in enumerate(keys):
            c = self._correction(a)
            lo[i], hi[i] = bare[a][0] - c, bare[a][1] + c
        if remember:
            self._issued = (X.copy(), bare)
        return lo, hi, (lo[0] + hi[0]) / 2.0

    def predict(self, X):
        """Centre of the interval at ``alpha``."""
        return self.predict_interval(X).mean(axis=1)

    def update(self, X, y):
        """Reveal outcomes: their scores against the uncorrected intervals join
        each level's online window."""
        self._check()
        X = _matrix(X)
        y = np.asarray(y, dtype=np.float64).ravel()
        got = self._issued
        if got is not None and got[0].shape == X.shape and np.array_equal(got[0], X):
            bare = got[1]
        else:
            bare = self._bare(X, list(self._levels))
        for a, (_, online) in self._levels.items():
            lo, hi = bare[a]
            for v in np.maximum(np.maximum(lo - y, y - hi), 0.0):
                online.add(float(v))
        self._issued = None
        return self


# ----------------------------------------------------------------- HQR-WACI


def _pinv(a):
    """``numpy.linalg.pinv`` (default tolerance), without its wrapper."""
    u, sv, vt = np.linalg.svd(a.conjugate(), full_matrices=False)
    cutoff = np.asarray(1e-15)[..., np.newaxis] * np.amax(sv, axis=-1, keepdims=True)
    large = sv > cutoff
    sv = np.divide(1, sv, where=large, out=sv)
    sv[~large] = 0
    return np.matmul(np.swapaxes(vt, -1, -2), np.multiply(sv[..., np.newaxis], np.swapaxes(u, -1, -2)))


def _quantreg(Z, y, q, max_iter=2000, p_tol=1e-6):
    """Linear quantile regression coefficients by the iteratively reweighted
    least squares of statsmodels' ``QuantReg.fit`` (the same iterations, so
    the same coefficients), without the covariance it computes afterwards.
    For a window where the iteration fails, the empirical quantile as the
    intercept."""
    try:
        beta = np.ones(Z.shape[1])
        xstar = Z
        hist = []
        n_iter, diff, cycle = 0, 10, False
        while n_iter < max_iter and diff > p_tol and not cycle:
            n_iter += 1
            beta0 = beta
            beta = np.dot(_pinv(np.dot(xstar.T, Z)), np.dot(xstar.T, y))
            resid = y - np.dot(Z, beta)
            mask = np.abs(resid) < 0.000001
            resid[mask] = ((resid[mask] >= 0) * 2 - 1) * 0.000001
            resid = np.abs(np.where(resid < 0, q * resid, (1 - q) * resid))
            xstar = Z / resid[:, np.newaxis]
            diff = np.max(np.abs(beta - beta0))
            hist.append(beta)
            if n_iter >= 300 and n_iter % 100 == 0:
                for ii in range(2, 10):
                    if np.all(beta == hist[-ii]):
                        cycle = True
                        break
        if not np.all(np.isfinite(beta)):
            raise FloatingPointError
        return beta
    except Exception:  # noqa: BLE001 - degenerate windows
        b = np.zeros(Z.shape[1])
        b[0] = float(np.quantile(y, q))
        return b


def _quantreg_many(Z, y, qs, max_iter=2000, p_tol=1e-6):
    """``_quantreg`` for several quantiles at once, in lockstep (same
    arithmetic as one at a time: the products and decompositions are taken
    matrix by matrix)."""
    k, d = len(qs), Z.shape[1]
    out = np.empty((k, d))
    try:
        qv = np.asarray(qs, dtype=np.float64)
        beta = np.ones((k, d))
        XS = np.broadcast_to(Z, (k,) + Z.shape).copy()
        hist = [[] for _ in range(k)]
        active = np.ones(k, dtype=bool)
        n_iter = 0
        while active.any() and n_iter < max_iter:
            n_iter += 1
            idx = np.flatnonzero(active)
            if n_iter == 1:
                # x'x of the first step is Z'Z, which NumPy forms as a symmetric product: keep it so
                A = np.broadcast_to(np.dot(Z.T, Z), (idx.size, d, d)).copy()
                v = np.broadcast_to(np.dot(Z.T, y), (idx.size, d)).copy()
            else:
                XT = XS[idx].transpose(0, 2, 1)
                A, v = np.matmul(XT, Z), np.matmul(XT, y)
            b_new = np.matmul(_pinv(A), v[:, :, None])[:, :, 0]
            fit = np.stack([np.dot(Z, b) for b in b_new])
            resid = y[None, :] - fit
            mask = np.abs(resid) < 0.000001
            resid[mask] = ((resid[mask] >= 0) * 2 - 1) * 0.000001
            q = qv[idx][:, None]
            resid = np.abs(np.where(resid < 0, q * resid, (1 - q) * resid))
            XS[idx] = Z[None, :, :] / resid[:, :, np.newaxis]
            diff = np.max(np.abs(b_new - beta[idx]), axis=1)
            beta[idx] = b_new
            for j, i in enumerate(idx):
                hist[i].append(b_new[j])
                cycle = False
                if n_iter >= 300 and n_iter % 100 == 0:
                    for ii in range(2, 10):
                        if np.all(b_new[j] == hist[i][-ii]):
                            cycle = True
                            break
                if not diff[j] > p_tol or cycle:
                    active[i] = False
        for i in range(k):
            out[i] = beta[i] if np.all(np.isfinite(beta[i])) else _quantreg(Z, y, qs[i])
        return out
    except Exception:  # noqa: BLE001
        return np.stack([_quantreg(Z, y, q) for q in qs])


class _WidthLevels:
    """A grid of working levels indexed by interval width, moved by ACI steps
    with Gaussian weights around the width played."""

    def __init__(self, alpha, gamma, sigma, grid_max, grid_step):
        self.alpha, self.gamma, self.sigma = float(alpha), float(gamma), float(sigma)
        self.widths = np.arange(0.0, grid_max, grid_step)
        self.levels = np.full(self.widths.size, self.alpha)
        # beyond this distance exp(-d^2 / (2 sigma^2)) is exactly 0, so the grid does not move there
        self._reach = math.sqrt(2 * 746.0) * self.sigma

    def _nearest(self, w):
        g = self.widths
        j = int(np.searchsorted(g, w))
        if j <= 0:
            return 0
        if j >= g.size:
            return g.size - 1
        return j - 1 if abs(g[j - 1] - w) <= abs(g[j] - w) else j

    def level_at(self, w):
        return float(self.levels[self._nearest(w)])

    def update(self, w, err):
        g = self.widths
        i0 = int(np.searchsorted(g, w - self._reach))
        i1 = int(np.searchsorted(g, w + self._reach, side="right"))
        if i1 <= i0:
            idx = g.size - 1 if w >= g[-1] else 0
            self.levels[idx] = self.levels[idx] + self.gamma * (self.alpha - err)
            return
        d = np.abs(g[i0:i1] - w)
        u = np.exp(-d ** 2 / (2 * self.sigma ** 2))
        umax = u.max()
        if umax == 0:
            idx = self._nearest(w)
            self.levels[idx] = self.levels[idx] + self.gamma * (self.alpha - err)
            return
        self.levels[i0:i1] = self.levels[i0:i1] + self.gamma * (u / umax) * (self.alpha - err)


class HQRWACI(_Stream):
    """Heteroscedastic quantile regression with width-adaptive conformal
    inference (HQR-WACI; Sebastian, González-Guillén and Juan 2024).

    Several point models are fitted on the first ``fit_fraction`` of the
    training rows; for each new row their mean and spread are the inputs
    of a linear quantile regression at ``alpha / 2`` and ``1 - alpha / 2``,
    refitted after every revealed batch on the last ``hqr_window`` rows. The
    interval is widened by a split-conformal quantile of the last
    ``cal_window`` CQR scores at a working level read off a grid indexed by
    the interval's width (scaled by the median width on the held-out rows);
    after each outcome the grid moves by ``gamma`` times Gaussian weights
    (``sigma``) around that width times ``alpha - miss``.

    Parameters
    ----------
    alpha : float, default=0.1
    gamma : float, default=0.02
    sigma : float, default=0.1
    grid_max, grid_step : float, default=50 and 0.01
        The width grid, in units of the median width.
    hqr_window, cal_window : int, default=500
    fit_fraction : float, default=0.6
    estimators : list or None, default=None
        Point models with ``fit``/``predict``, copied before fitting. None:
        pyconformal's own ridge regression (alpha 1), 10 nearest neighbours
        and 50 extremely randomised trees of depth 8
        (``pyconformal.point_models``; fast with numba, plain Python without
        it). The study's exact intervals need the study's own three models
        passed here.
    solver : {"fast", "statsmodels"}, default="fast"
        Linear quantile regression by statsmodels' iterations either compiled
        with numba ("fast"; coefficients agree with statsmodels' to the
        iteration's tolerance) or in NumPy with statsmodels' exact arithmetic
        ("statsmodels"; the same coefficients bit for bit). Neither needs
        statsmodels.
    random_state : int or None, default=42
    study : bool, default=False
        False: the conformal correction is the exact split-conformal quantile
        of the CQR scores, ``ceil((n + 1)(1 - alpha_t))``-th smallest, and
        infinite when that rank exceeds ``n``. True: the study's formula
        ``ceil(n + 1) (1 - alpha_t) / n`` with a linear quantile, held at the
        largest score (kept to reproduce the study's numbers; it has no
        finite-sample guarantee).

    Notes
    -----
    Needs only NumPy; the defaults are fast with numba. The settings are those
    of the conformal forecasting study (Manokhin, Nurmatov, Sreenivas and Liang 2026, doi:10.5281/zenodo.24715782;
    ``HQR_WACI``, 62nd of 66), which adapted the method from electricity
    prices with external forecasters to lag features. A working level of 0
    or below gives an infinite interval, so the method has long-run coverage
    in the ACI sense but can issue infinite intervals; it has no clipping.
    """

    def __init__(self, alpha: float = 0.1, gamma: float = 0.02, sigma: float = 0.1, grid_max: float = 50.0,
                 grid_step: float = 0.01, hqr_window: int = 500, cal_window: int = 500, fit_fraction: float = 0.6,
                 estimators=None, solver: str = "fast", random_state=42, study: bool = False):
        if solver not in ("fast", "statsmodels"):
            raise ValueError("solver must be 'fast' or 'statsmodels'.")
        self.solver = solver
        self.alpha, self.gamma, self.sigma = alpha, float(gamma), float(sigma)
        self.grid_max, self.grid_step = float(grid_max), float(grid_step)
        self.hqr_window, self.cal_window, self.fit_fraction = int(hqr_window), int(cal_window), float(fit_fraction)
        self.estimators, self.random_state = estimators, random_state
        self.study = bool(study)

    @staticmethod
    def _key(a):
        return round(float(a), 12)

    def _feats(self, X):
        P = np.column_stack([np.asarray(m.predict(X), dtype=np.float64).ravel() for m in self.models_])
        return np.column_stack([P.mean(axis=1), P.std(axis=1, ddof=0)])

    def _fit_hqr(self, k):
        F = np.asarray(self._hF[-self.hqr_window:])
        y = np.asarray(self._hy[-self.hqr_window:])
        Z = np.column_stack([np.ones(len(F)), F])
        B = self._qr(Z, y, [k / 2, 1 - k / 2])
        self._coef[k] = (B[0], B[1])

    def _qr(self, Z, y, qs):
        if self.solver == "fast":
            from pyconformal.point_models import HAVE_NUMBA, linear_quantile_regression

            if HAVE_NUMBA:
                try:
                    B = linear_quantile_regression(Z, y, qs)
                    for i in range(len(qs)):
                        if not np.all(np.isfinite(B[i])):
                            B[i] = _quantreg(Z, y, qs[i])
                    return B
                except Exception:  # noqa: BLE001 - fall back to _quantreg_many on LinAlgError
                    pass
        return _quantreg_many(Z, y, list(qs))

    def _hqr(self, k, F):
        if k not in self._coef:
            self._fit_hqr(k)
        bl, bu = self._coef[k]
        Z = np.column_stack([np.ones(len(F)), F])
        lo, hi = Z @ bl, Z @ bu
        return np.minimum(lo, hi), np.maximum(lo, hi)

    def _warm_cal(self, a):
        F, y = self._wF, self._wy
        h = len(y) // 2
        Z = np.column_stack([np.ones(h), F[:h]])
        bl, bu = self._qr(Z, y[:h], [a / 2, 1 - a / 2])
        Z2 = np.column_stack([np.ones(len(y) - h), F[h:]])
        lo, hi = Z2 @ bl, Z2 @ bu
        rows = [(float(min(l, u)), float(max(l, u)), float(v)) for l, u, v in zip(lo, hi, y[h:])]
        return rows[-self.cal_window:]

    def _level(self, k):
        c = self._ctl.get(k)
        if c is None:
            c = _WidthLevels(k, self.gamma, self.sigma, self.grid_max, self.grid_step)
            self._ctl[k] = c
            self._scores[k] = SortedWindow([max(v - u, l - v) for l, u, v in self._warm_cal(k)], self.cal_window)
        return c

    def fit(self, X, y):
        X = _matrix(X)
        y = np.asarray(y, dtype=np.float64).ravel()
        n = len(y)
        n_fit = max(10, int(n * self.fit_fraction))
        if n - n_fit < 20:
            n_fit = n - 20
        if n_fit < 10:
            raise ValueError(f"HQRWACI needs at least 30 training rows, got {n}.")
        if self.estimators is None:
            from pyconformal.point_models import ExtraTrees, KNeighbors, Ridge

            est = [Ridge(alpha=1.0), KNeighbors(n_neighbors=min(10, n_fit)),
                   ExtraTrees(n_estimators=50, max_depth=8, random_state=self.random_state)]
        elif isinstance(self.estimators, str):
            raise ValueError("estimators must be None or a list of models with fit and predict.")
        else:
            est = self.estimators
        self.models_ = [copy.deepcopy(e).fit(X[:n_fit], y[:n_fit]) for e in est]
        F = self._feats(X[n_fit:])
        self._wF, self._wy = F, y[n_fit:]
        self._hF, self._hy = list(F), list(y[n_fit:])
        self._coef, self._ctl, self._scores = {}, {}, {}
        h = len(self._wy) // 2
        w = np.abs(np.diff(np.quantile(self._wy[h:], [0.25, 0.75])))[0]
        cal = self._warm_cal(float(self.alpha))
        wid = np.median([u - l for l, u, _ in cal]) if cal else w
        self.scale_ = float(wid) if wid > 0 else (float(w) if w > 0 else 1.0)
        self._issued = None
        self._fitted = True
        return self

    def _one(self, k, F, lo_h, hi_h):
        c = self._level(k)
        srt = self._scores[k].srt
        n = len(srt)
        lo = np.empty(len(F))
        hi = np.empty(len(F))
        for i in range(len(F)):
            at = c.level_at((hi_h[i] - lo_h[i]) / self.scale_)
            if 0 < at < 1:
                if self.study:
                    q = min(1.0, max(0.0, math.ceil(n + 1) * (1 - at) / n))
                    qh = q_linear(srt, q)
                else:
                    r = _rank(n + 1, 1 - Fraction(repr(at)), upper=True)
                    qh = srt[r - 1] if 1 <= r <= n else (math.inf if r > n else -math.inf)
                lo[i], hi[i] = lo_h[i] - qh, hi_h[i] + qh
            elif at >= 1:
                lo[i], hi[i] = lo_h[i], hi_h[i]
            else:
                lo[i], hi[i] = -np.inf, np.inf
        return lo, hi

    def _intervals(self, X, alphas, remember):
        F = self._feats(X)
        issued = {}
        lo = np.empty((len(alphas), len(X)))
        hi = np.empty_like(lo)
        for j, a in enumerate(alphas):
            k = self._key(a)
            self._level(k)
            lo_h, hi_h = self._hqr(k, F)
            lo[j], hi[j] = self._one(k, F, lo_h, hi_h)
            issued[k] = (lo_h, hi_h, lo[j].copy(), hi[j].copy())
        if remember:
            self._issued = (X.copy(), F, issued)
        return lo, hi, F[:, 0].copy()

    def predict(self, X):
        """Mean of the point models."""
        self._check()
        return self._feats(_matrix(X))[:, 0]

    def update(self, X, y):
        """Reveal a batch: every level's grid steps through the rows, the
        scores grow, and the quantile regressions are refitted."""
        self._check()
        X = _matrix(X)
        y = np.asarray(y, dtype=np.float64).ravel()
        got = self._issued
        if got is not None and got[0].shape == X.shape and np.array_equal(got[0], X):
            F, issued = got[1], got[2]
        else:
            F, issued = self._feats(X), {}
        for k, c in self._ctl.items():
            if k in issued:
                lo_h, hi_h, lo, hi = issued[k]
            else:
                lo_h, hi_h = self._hqr(k, F)
                lo, hi = self._one(k, F, lo_h, hi_h)
            win = self._scores[k]
            for i in range(len(y)):
                err = 0.0 if lo[i] <= y[i] <= hi[i] else 1.0
                c.update((hi_h[i] - lo_h[i]) / self.scale_, err)
                win.add(max(y[i] - hi_h[i], lo_h[i] - y[i]))
        self._hF.extend(F)
        self._hy.extend(float(v) for v in y)
        del self._hF[:-self.hqr_window]
        del self._hy[:-self.hqr_window]
        keys = list(self._coef)
        if keys:
            F = np.asarray(self._hF[-self.hqr_window:])
            Z = np.column_stack([np.ones(len(F)), F])
            B = self._qr(Z, np.asarray(self._hy[-self.hqr_window:]), [q for k in keys for q in (k / 2, 1 - k / 2)])
            for j, k in enumerate(keys):
                self._coef[k] = (B[2 * j], B[2 * j + 1])
        self._issued = None
        return self
