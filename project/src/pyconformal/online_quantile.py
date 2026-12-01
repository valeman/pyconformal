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
from collections import deque

import numpy as np

from pyconformal._tracker_kernel import SortedWindow, q_linear
from pyconformal.univariate import UnivariateResult, _levels

__all__ = ["QuantileRegressionInterval", "AdaptiveEnbCQR"]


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

    Notes
    -----
    Coverage is approximate: out-of-bag scores are not exchangeable with
    future ones, and holding ``alpha_t`` in ``[0, 1]`` removes ACI's
    long-run guarantee.
    """

    def __init__(self, estimator=None, alpha: float = 0.1, n_bootstraps: int = 10, max_rows: int = 5000,
                 random_state=42):
        self.estimator, self.alpha = estimator, alpha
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
                score = max(float(lq[i]) - yi - qh, yi - float(hq[i]) - qh)
                step = c.target if lo_ < yi < hi_ else c.target - 1
                c.a = max(0.0, min(c.a + c.gamma * step, 1.0))
                c.win.add(score)
        self._issued = None
        return self
