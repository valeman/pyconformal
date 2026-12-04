"""EnbPI and SPCI: prediction intervals for time series from a bootstrap
ensemble, with no data set aside for calibration.

Both train ``B`` copies of the model on bootstrap samples of the training
data. Each training point is then predicted only by the copies that did not
see it, which gives honest residuals for every training point. As new
observations arrive, their residuals replace the oldest ones.

* EnbPI (Xu and Xie, 2021) uses the ``1 - alpha`` quantile of the recent
  absolute residuals as the half-width.
* SPCI (Xu and Xie, 2023) predicts the quantiles of the next residual from
  the residuals just before it, with a quantile regression forest, so the
  interval reacts to runs of large or one-sided errors.

Coverage for both is approximate (it holds as the series grows, under
conditions on the errors), not a finite-sample guarantee.

References
----------
Xu and Xie (2021). Conformal prediction interval for dynamic time-series.
ICML.

Xu and Xie (2023). Sequential predictive conformal inference for time
series. ICML.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from pyconformal._base import _Conformal, _rows
from pyconformal._online_kernel import aci_replay
from pyconformal._quantile import _check_alpha, conformal_quantile

__all__ = ["EnbPI", "SPCI", "KOWCPI", "EnsembleResult"]


@dataclass
class EnsembleResult:
    """Result of replaying a stream: ``intervals`` (T, 2), ``predictions``
    (T,), ``errors`` (T,) and the overall ``coverage``."""

    intervals: np.ndarray
    predictions: np.ndarray
    errors: np.ndarray

    @property
    def coverage(self) -> float:
        return float(1.0 - self.errors.mean()) if self.errors.size else float("nan")


class EnbPI(_Conformal):
    """Ensemble batch prediction intervals (EnbPI).

    From a model::

        enb = EnbPI(model, alpha=0.1, n_bootstraps=30)
        enb.fit(X_train, y_train)            # trains the ensemble and calibrates
        result = enb.run(X_test, y_test)     # one step at a time, residuals sliding
        result.intervals

    or step by step with ``predict_interval(X_next)`` and
    ``update(X_next, y_next)``.

    From predictions, when the ensemble was trained elsewhere: ``calibrate(
    y_pred=member_predictions, y=y, in_bag=in_bag)`` with one column per
    ensemble member, then pass member predictions (n, B) as ``y_pred=``.

    Parameters
    ----------
    estimator : object or None
        A regressor with ``fit`` and ``predict``; copied once per member.
    alpha : float, default=0.1
    n_bootstraps : int, default=30
        Members to train. Every residual must come from members that did
        not see that row, so if some rows are in every bootstrap sample,
        ``fit`` trains extra members until each row has been left out at
        least once (``n_members_`` gives the final number).
    batch_size : int, default=1
        In ``run``, residuals are refreshed after every ``batch_size``
        observations. The position within a batch carries over between
        calls, so splitting a stream into several ``run`` calls gives the
        same intervals as one call.
    random_state : int or None
    quantile : {"conformal", "empirical"}, default="conformal"
        Half-width rule. "conformal": the finite-sample conformal quantile of
        the residual window, never narrower than the plain ``1 - alpha``
        quantile. "empirical": NumPy's default (linear) ``1 - alpha``
        quantile, as in the paper's code and the conformal forecasting study
        (``EnbPI_Ridge`` and ``EnbPI_RF``); slightly narrower on small
        windows.

    Notes
    -----
    The centre of the interval is the mean of all members.
    """

    _signed = False

    def __init__(self, estimator=None, alpha: float = 0.1, n_bootstraps: int = 30, batch_size: int = 1, random_state=None,
                 quantile: str = "conformal"):
        if int(n_bootstraps) < 2 or int(batch_size) < 1:
            raise ValueError("n_bootstraps must be at least 2 and batch_size at least 1.")
        if quantile not in ("conformal", "empirical"):
            raise ValueError("quantile must be 'conformal' or 'empirical'.")
        self.quantile = quantile
        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        self.n_bootstraps = int(n_bootstraps)
        self.batch_size = int(batch_size)
        self.random_state = random_state
        self.estimators_ = None
        self.residuals_ = None

    # ------------------------------------------------------------- training

    def fit(self, X, y, **fit_params):
        """Train the bootstrap ensemble and compute out-of-bag residuals.
        No separate ``calibrate`` call is needed."""
        if self.estimator is None:
            raise TypeError("fit() needs an estimator. With member predictions, use calibrate().")
        X = np.asarray(X)
        y = np.asarray(y, dtype=float).ravel()
        n, B = y.shape[0], self.n_bootstraps
        rng = np.random.default_rng(self.random_state)
        bags, preds, models = [], [], []
        left_out = np.zeros(n, dtype=bool)
        cap = 10 * B + 100
        while len(models) < B or not left_out.all():
            if len(models) >= cap:
                raise ValueError(f"After {cap} members some rows were never left out; use more data.")
            idx = rng.integers(0, n, size=n)
            bag = np.zeros(n, dtype=bool)
            bag[idx] = True
            left_out |= ~bag
            m = copy.deepcopy(self.estimator).fit(X[idx], y[idx], **_rows(fit_params, idx, n))
            preds.append(np.asarray(m.predict(X), dtype=float).ravel())
            bags.append(bag)
            models.append(m)
        self.estimators_ = models
        return self.calibrate(y_pred=np.column_stack(preds), y=y, in_bag=np.column_stack(bags))

    def calibrate(self, X=None, y=None, *, y_pred=None, in_bag=None):
        """Residuals from member predictions on the training rows:
        ``y_pred[i, b]`` is member ``b``'s prediction for row ``i`` and
        ``in_bag[i, b]`` says whether member ``b`` was trained on row ``i``.

        Each residual uses only the members that did not see that row. A
        row that every member saw has no such prediction and is left out of
        the residuals (EnbPI; their number is ``n_starved_``) or is an error
        (SPCI, whose residuals must be consecutive in time).
        """
        if X is not None:
            raise TypeError("With a model, call fit(X, y).")
        if y is None or y_pred is None or in_bag is None:
            raise TypeError("calibrate() needs y_pred=, y= and in_bag=.")
        y = np.asarray(y, dtype=float).ravel()
        P = np.asarray(y_pred, dtype=float)
        bag = np.asarray(in_bag, dtype=bool)
        if P.ndim != 2 or P.shape != bag.shape or P.shape[0] != y.shape[0]:
            raise ValueError("y_pred and in_bag must have shape (n_samples, n_members).")
        if not (np.all(np.isfinite(P)) and np.all(np.isfinite(y))):
            raise ValueError("y_pred and y must be finite.")
        out = ~bag
        count = out.sum(axis=1)
        has = count > 0
        self.n_members_ = P.shape[1]
        self.n_starved_ = int((~has).sum())  # rows every member saw: no out-of-bag prediction
        if self.n_starved_ and self._signed:
            raise ValueError(f"{self.n_starved_} rows were seen by every member; SPCI needs an out-of-bag "
                             "prediction for every row. Use more members.")
        if not has.any():
            raise ValueError("Every row was seen by every member; there are no out-of-bag predictions.")
        loo = (P[has] * out[has]).sum(axis=1) / count[has]
        r = y[has] - loo
        self.residuals_ = r if self._signed else np.abs(r)
        self._phase, self._held = 0, None
        self._after_calibrate()
        return self

    def _after_calibrate(self):
        pass

    # ----------------------------------------------------------- prediction

    def _members(self, X, y_pred):
        if self.residuals_ is None:
            raise RuntimeError("Call fit() or calibrate() first.")
        if y_pred is not None:
            if X is not None:
                raise TypeError("Pass X or y_pred=, not both.")
            P = np.asarray(y_pred, dtype=float)
        else:
            if X is None or self.estimators_ is None:
                raise TypeError("Pass X (after fit) or y_pred= with one column per member.")
            # predict_interval(X) followed by update(X, y) asks for the same
            # rows twice; the members are only run once
            Xa = np.asarray(X)
            last = getattr(self, "_last_members", None)
            if last is not None and last[0] is self.estimators_ and Xa.size <= 4096 and Xa.shape == last[1].shape and np.array_equal(Xa, last[1]):
                P = last[2]
            else:
                P = np.column_stack([np.asarray(m.predict(X), dtype=float).ravel() for m in self.estimators_])
                if Xa.size <= 4096 and Xa.dtype != object:
                    self._last_members = (self.estimators_, Xa.copy(), P)
        if P.ndim != 2 or P.shape[1] != self.n_members_:
            raise ValueError(f"Expected predictions of shape (n_samples, {self.n_members_}).")
        return P

    def predict(self, X=None, *, y_pred=None):
        """Point prediction: the mean of the ensemble."""
        return self._members(X, y_pred).mean(axis=1)

    def predict_interval(self, X=None, alpha=None, *, y_pred=None):
        """Intervals from the current residuals, shape (n_samples, 2), or
        (n_samples, 2, n_levels) for a list of levels."""
        alphas, single = self._alphas(alpha)
        c = self.predict(X, y_pred=y_pred)
        out = np.empty((c.shape[0], 2, len(alphas)))
        for j, a in enumerate(alphas):
            q = self._half_width(a)
            out[:, 0, j], out[:, 1, j] = c - q, c + q
        return out[:, :, 0] if single else out

    def _half_width(self, a):
        if getattr(self, "quantile", "conformal") == "empirical":
            return float(np.quantile(self.residuals_, 1.0 - a))
        return conformal_quantile(self.residuals_, a)

    def update(self, X=None, y=None, *, y_pred=None):
        """Add the residuals of newly observed outcomes and drop as many of
        the oldest ones."""
        if y is None:
            raise TypeError("update() needs the outcomes y.")
        c = self.predict(X, y_pred=y_pred)
        y = np.asarray(y, dtype=float).ravel()
        if y.shape != c.shape:
            raise ValueError("Predictions and y have different lengths.")
        r = y - c
        new = r if self._signed else np.abs(r)
        self.residuals_ = np.concatenate([self.residuals_, new])[new.shape[0] :]
        self._phase, self._held = 0, None  # residuals are fresh now
        return self

    def run(self, X=None, y=None, *, y_pred=None, alpha=None) -> EnsembleResult:
        """Predict a stream one step at a time, refreshing the residuals
        after every ``batch_size`` observations. Leaves the object as if
        ``update`` had been called for the whole stream. With a list of
        levels the members predict once and ``intervals`` is (T, 2, A)."""
        if y is None:
            raise TypeError("run() needs the outcomes y.")
        alphas, single = self._alphas(alpha)
        c = self.predict(X, y_pred=y_pred)
        y = np.asarray(y, dtype=float).ravel()
        if y.shape != c.shape:
            raise ValueError("Predictions and y have different lengths.")
        s = np.abs(y - c)
        phase, held = getattr(self, "_phase", 0), getattr(self, "_held", None)
        held = held if isinstance(held, dict) or held is None else {round(self.alpha, 12): held}
        iv = np.empty((c.shape[0], 2, len(alphas)))
        new_held = {}
        for j, a in enumerate(alphas):
            q = self._q_path(s, a)
            bs = self.batch_size
            if bs > 1:
                t = np.arange(q.shape[0])
                start = t - (phase + t) % bs  # step at which this step's batch began
                q_new = q[np.maximum(start, 0)]
                h = None if held is None else held.get(round(a, 12))
                if h is not None:
                    q_new = np.where(start < 0, h, q_new)  # batch began in an earlier call
                q = q_new
                if q.shape[0] and (phase + q.shape[0]) % bs:
                    new_held[round(a, 12)] = float(q[-1])
            iv[:, 0, j], iv[:, 1, j] = c - q, c + q
            if j == 0:
                q0 = q
        if self.batch_size > 1 and c.shape[0]:
            self._phase = (phase + c.shape[0]) % self.batch_size
            self._held = new_held if self._phase else None
        self.residuals_ = np.concatenate([self.residuals_, s])[s.shape[0] :]
        first = iv[:, :, 0]
        return EnsembleResult(first if single else iv, c, s > q0)

    def _q_path(self, s, a):
        """Half-width before each step of ``s`` (residuals added as they come)."""
        if getattr(self, "quantile", "conformal") == "empirical":
            from pyconformal._tracker_kernel import SortedWindow, q_linear

            win = SortedWindow(self.residuals_, self.residuals_.shape[0])
            q = np.empty(s.shape[0])
            for t in range(s.shape[0]):
                q[t] = q_linear(win.srt, 1.0 - a)
                win.add(s[t])
            return q
        # a sliding-window conformal quantile is ACI with step size 0
        return aci_replay(self.residuals_, s, a, 0.0, a, self.residuals_.shape[0])[0]


class SPCI(EnbPI):
    """Sequential predictive conformal inference (SPCI).

    Same ensemble and out-of-bag residuals as :class:`EnbPI`, but signed.
    To predict step ``t``, a quantile model is fitted on pairs (the
    ``past_window`` residuals before a point, the residual at that point)
    and asked for the quantiles of the next residual given the latest
    window. The interval is ``[centre + Q(beta), centre + Q(1 - alpha +
    beta)]``, with ``beta`` in ``[0, alpha]`` chosen to make it narrowest,
    so it can be asymmetric.

    Parameters
    ----------
    estimator, alpha, n_bootstraps, random_state : as in EnbPI
    past_window : int or None
        Residuals used as inputs. Default: a tenth of the training
        residuals, between 5 and 100.
    beta_bins : int, default=5
        Values of ``beta`` tried.
    refit_every : int, default=1
        Refit the quantile model after this many new observations. 1 follows
        the paper; larger values are faster.
    n_estimators : int, default=20
        Trees in the default quantile forest.
    min_samples_leaf : int, default=5
    batch_size : int, default=1
        In ``run``, outcomes arrive ``batch_size`` at a time. With more than
        one, step ``k`` of a batch (``k + 1`` steps after the last known
        residual) has its own quantile model, as in the authors'
        multi-step code.
    quantile_model : object or None, default=None
        Model with ``fit(X, y)`` and ``predict(X, quantiles=[...])``, copied
        for each fit (``random_state`` set when it has one). None:
        :class:`pyconformal.QuantileForest` with ``n_estimators``,
        ``min_samples_leaf`` and a third of the inputs per split.
    conformalize : bool, default=False
        Hold out the last ``cal_fraction`` of the training pairs and widen
        both ends by the finite-sample CQR quantile of their scores (Romano
        et al. 2019), which restores coverage the quantile model's tails
        lose. Not in the paper; on in the conformal forecasting study.
    cal_fraction : float, default=0.2
    beta_grid : {"open", "closed"}, default="open"
        "open": ``beta`` in ``0, alpha / bins, ..., alpha (bins - 1) /
        bins``. "closed": ``bins`` values from 0 to ``alpha`` inclusive (the
        study's grid).

    Notes
    -----
    The default quantile forest is fast with numba (plain Python, slower,
    without it). The study's ``SPCI_Ridge``
    (29th of 66) is ``SPCI(Ridge(1.0), n_bootstraps=20, batch_size=10,
    refit_every=1000, n_estimators=5, conformalize=True,
    beta_grid="closed", quantile="empirical")`` with
    ``quantile_forest.RandomForestQuantileRegressor`` as the quantile model.
    """

    _signed = True

    def __init__(self, estimator=None, alpha: float = 0.1, n_bootstraps: int = 30, past_window=None,
                 beta_bins: int = 5, refit_every: int = 1, n_estimators: int = 20, min_samples_leaf: int = 5,
                 random_state=None, batch_size: int = 1, quantile_model=None, conformalize: bool = False,
                 cal_fraction: float = 0.2, beta_grid: str = "open", quantile: str = "conformal"):
        super().__init__(estimator, alpha, n_bootstraps, batch_size, random_state, quantile)
        if int(beta_bins) < 1 or int(refit_every) < 1:
            raise ValueError("beta_bins and refit_every must be at least 1.")
        if beta_grid not in ("open", "closed"):
            raise ValueError("beta_grid must be 'open' or 'closed'.")
        if not 0.0 < float(cal_fraction) < 0.9:
            raise ValueError("cal_fraction must be between 0 and 0.9.")
        self.past_window = past_window
        self.beta_bins = int(beta_bins)
        self.refit_every = int(refit_every)
        self.n_estimators = int(n_estimators)
        self.min_samples_leaf = int(min_samples_leaf)
        self.quantile_model = quantile_model
        self.conformalize = bool(conformalize)
        self.cal_fraction = float(cal_fraction)
        self.beta_grid = beta_grid

    def get_params(self, deep: bool = False):
        return {k: getattr(self, k) for k in (
            "estimator", "alpha", "n_bootstraps", "past_window", "beta_bins", "refit_every", "n_estimators",
            "min_samples_leaf", "random_state", "batch_size", "quantile_model", "conformalize", "cal_fraction",
            "beta_grid", "quantile")}

    def _after_calibrate(self):
        n = self.residuals_.shape[0]
        w = min(100, max(5, n // 10)) if self.past_window is None else int(self.past_window)
        if n < w + self.batch_size + 2 * self.min_samples_leaf:
            raise ValueError("Too few training residuals for this past_window.")
        self.past_window_ = w
        self._models = None
        self._since_fit = 0

    # -------------------------------------------------------- quantile models

    def _new_model(self):
        if self.quantile_model is None:
            from pyconformal.forest import QuantileForest

            return QuantileForest(self.n_estimators, min_samples_leaf=self.min_samples_leaf, max_features=1.0 / 3.0,
                                  random_state=self.random_state)
        m = copy.deepcopy(self.quantile_model)
        if self.random_state is not None and hasattr(m, "random_state"):
            if hasattr(m, "set_params"):
                m.set_params(random_state=self.random_state)
            else:
                m.random_state = self.random_state
        return m

    def _fit_one(self, X, y, h):
        return self._new_model().fit(X, y)

    def _fit_forest(self):
        r, w = self.residuals_, self.past_window_
        n = r.shape[0]
        self._models, self._cal, self._corr = [], [], {}
        for h in range(self.batch_size):
            X = np.lib.stride_tricks.sliding_window_view(r[: n - h - 1], w)   # row i: r[i : i + w]
            y = r[w + h:]
            Xc = yc = None
            if self.conformalize and y.shape[0] >= 20:
                k = max(10, int(self.cal_fraction * y.shape[0]))
                k = min(k, y.shape[0] - max(30, 2 * w))
                if k >= 10:
                    X, Xc, y, yc = X[:-k], X[-k:], y[:-k], y[-k:]
            self._models.append(self._fit_one(X, y, h))
            self._cal.append(None if Xc is None else (np.array(Xc), np.array(yc)))
        self._since_fit = 0

    def _corrections(self, alphas, h):
        """CQR widening for each level at step ``h``; the calibration rows
        are run through the model once for all new levels."""
        if not self.conformalize or self._cal[h] is None:
            return [0.0] * len(alphas)
        todo = [a for a in alphas if (round(float(a), 12), h) not in self._corr]
        if todo:
            Xc, yc = self._cal[h]
            qs = []
            for a in todo:
                qs += [a / 2.0, 1.0 - a / 2.0]
            Q = np.asarray(self._models[h].predict(Xc, quantiles=qs), dtype=float).reshape(Xc.shape[0], len(qs))
            for j, a in enumerate(todo):
                sc = np.maximum(Q[:, 2 * j] - yc, yc - Q[:, 2 * j + 1])
                if self.quantile == "conformal":
                    q_val = conformal_quantile(sc, a)
                else:
                    m = sc.shape[0]
                    level = min(1.0, np.ceil((m + 1) * (1.0 - a) - 1e-9) / m)
                    q_val = float(np.quantile(sc, level))
                self._corr[(round(float(a), 12), h)] = float(max(0.0, q_val))
        return [self._corr[(round(float(a), 12), h)] for a in alphas]

    def _betas(self, alpha):
        if self.beta_bins == 1:
            return np.array([alpha / 2])
        if self.beta_grid == "closed":
            return np.linspace(0.0, alpha, self.beta_bins, endpoint=True)
        return np.linspace(0.0, alpha, self.beta_bins + 1)[:-1]

    def _bounds_many(self, alphas, h=0):
        """(lower, upper) offsets for each level, for the step ``h + 1``
        steps after the last known residual."""
        if self._models is None or self._since_fit >= self.refit_every:
            self._fit_forest()
        grids = [self._betas(a) for a in alphas]
        levels = np.concatenate([np.concatenate([np.clip(g, 0, 1), np.clip(1.0 - a + g, 0, 1)])
                                 for a, g in zip(alphas, grids)])
        q = np.asarray(self._models[h].predict(self.residuals_[-self.past_window_:][None, :], quantiles=levels),
                       dtype=float).reshape(-1)
        out, pos = [], 0
        for a, g, c in zip(alphas, grids, self._corrections(alphas, h)):
            lo, hi = q[pos: pos + g.size], q[pos + g.size: pos + 2 * g.size]
            pos += 2 * g.size
            k = int(np.argmin(hi - lo))
            out.append((float(lo[k]) - c, float(hi[k]) + c))
        return out

    def _bounds(self, alpha):
        return self._bounds_many([alpha])[0]

    def predict_interval(self, X=None, alpha=None, *, y_pred=None):
        """Interval for the next step. Every row passed is treated as the
        next step, with the residuals known now; for a stream use ``run``.
        """
        alphas, single = self._alphas(alpha)
        c = self.predict(X, y_pred=y_pred)
        out = np.empty((c.shape[0], 2, len(alphas)))
        for j, (lo, hi) in enumerate(self._bounds_many(list(alphas))):
            out[:, 0, j], out[:, 1, j] = c + lo, c + hi
        return out[:, :, 0] if single else out

    def update(self, X=None, y=None, *, y_pred=None):
        n_before = self.residuals_.shape[0]
        super().update(X, y, y_pred=y_pred)
        self._since_fit += int(np.asarray(y).size)
        assert self.residuals_.shape[0] == n_before
        return self

    def run(self, X=None, y=None, *, y_pred=None, alpha=None):
        """Predict a stream, ``batch_size`` steps at a time: the steps of a
        batch use the residuals known at its start, then its residuals are
        added. With a list of levels the intervals are (T, 2, A)."""
        if y is None:
            raise TypeError("run() needs the outcomes y.")
        alphas, single = self._alphas(alpha)
        c = self.predict(X, y_pred=y_pred)
        y = np.asarray(y, dtype=float).ravel()
        if y.shape != c.shape:
            raise ValueError("Predictions and y have different lengths.")
        T, b = c.shape[0], self.batch_size
        iv = np.empty((T, 2, len(alphas)))
        for s in range(0, T, b):
            e = min(s + b, T)
            for h in range(e - s):
                for j, (lo, hi) in enumerate(self._bounds_many(list(alphas), h)):
                    iv[s + h, 0, j], iv[s + h, 1, j] = c[s + h] + lo, c[s + h] + hi
            self.residuals_ = np.concatenate([self.residuals_, y[s:e] - c[s:e]])[e - s:]
            self._since_fit += e - s
        first = iv[:, :, 0]
        res = EnsembleResult(first if single else iv, c, (y < first[:, 0]) | (y > first[:, 1]))
        return res


class KOWCPI(SPCI):
    """Kernel-based optimally weighted conformal prediction intervals
    (KOWCPI; Lee, Xu and Xie, ICLR 2025).

    SPCI with the quantile forest replaced by weighted Nadaraya-Watson
    quantile regression (:class:`pyconformal.NadarayaWatsonQuantile`): the
    next residual's quantiles are a kernel-weighted empirical quantile of
    past residuals, with the weights tilted to satisfy a local moment
    condition. The bandwidth is chosen by AIC at the first fit and kept.

    Parameters are those of :class:`SPCI`, plus

    bandwidth : float or None, default=None
    bandwidth_grid : array-like or None
        Default ``numpy.linspace(0.1, 3.0, 30)``.
    tilt : bool, default=True

    The study's ``KOWCPI`` (28th of 66) is ``KOWCPI(Ridge(1.0),
    n_bootstraps=20, batch_size=10, refit_every=1000, conformalize=True,
    beta_grid="closed", quantile="empirical")``. Needs numba for speed.
    """

    def __init__(self, estimator=None, alpha: float = 0.1, n_bootstraps: int = 30, past_window=None,
                 beta_bins: int = 5, refit_every: int = 1, random_state=None, batch_size: int = 1,
                 conformalize: bool = False, cal_fraction: float = 0.2, beta_grid: str = "open",
                 quantile: str = "conformal", bandwidth=None, bandwidth_grid=None, tilt: bool = True):
        super().__init__(estimator, alpha, n_bootstraps, past_window, beta_bins, refit_every, 20, 1, random_state,
                         batch_size, None, conformalize, cal_fraction, beta_grid, quantile)
        self.bandwidth, self.bandwidth_grid, self.tilt = bandwidth, bandwidth_grid, bool(tilt)

    def get_params(self, deep: bool = False):
        return {k: getattr(self, k) for k in (
            "estimator", "alpha", "n_bootstraps", "past_window", "beta_bins", "refit_every", "random_state",
            "batch_size", "conformalize", "cal_fraction", "beta_grid", "quantile", "bandwidth", "bandwidth_grid",
            "tilt")}

    def _after_calibrate(self):
        super()._after_calibrate()
        self.bandwidth_ = None if self.bandwidth is None else float(self.bandwidth)

    def _fit_one(self, X, y, h):
        from pyconformal.nwquantile import NadarayaWatsonQuantile

        m = NadarayaWatsonQuantile(self.bandwidth_, self.bandwidth_grid, self.tilt).fit(X, y)
        self.bandwidth_ = m.bandwidth_
        return m
