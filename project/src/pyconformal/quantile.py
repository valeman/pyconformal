"""Conformal regression on top of quantile predictions: CQR, CTI and CIR.

All three start from estimated conditional quantiles of the outcome and
correct them on a calibration set, so the result has guaranteed coverage
whatever the quality of the quantile model.

* CQR widens (or narrows) one lower and one upper quantile by a constant.
* CTI keeps the interquantile intervals that are short, that is, where the
  estimated density is high. The result can be a union of intervals.
* CIR grows one interval outwards from the shortest interquantile interval,
  always taking the shorter neighbour. The result is a single interval that
  follows skewed distributions.

Each works from quantile predictions (``quantiles=``, one row per sample) or
from a quantile model.

References
----------
Romano, Patterson and Candes (2019). Conformalized quantile regression.
NeurIPS.

Luo and Zhou (2025). Conformal thresholded intervals for efficient
regression. AAAI.

Guo, Luo and Zhou (2026). Fast conformal prediction using conditional
interquantile intervals. AAAI. arXiv:2601.02769.
"""

from __future__ import annotations

import warnings

import math

import numpy as np

from pyconformal._base import _Conformal
from pyconformal._quantile import _check_alpha, conformal_quantile

__all__ = [
    "ConformalizedQuantileRegressor",
    "ConformalizedMultiQuantileRegressor",
    "ConformalThresholdedIntervals",
    "ConformalInterquantileRegressor",
]

_ALMOST_ONE = math.nextafter(1.0, 0.0)


class _QuantileBased(_Conformal):
    """Shared input handling: a matrix of quantile predictions per sample."""

    _given = "quantiles"
    _min_columns = 2
    _exact_columns = None

    def _levels(self):
        raise NotImplementedError

    def fit(self, X, y, **fit_params):
        """Train the quantile model(s) on the proper training set."""
        if isinstance(self.estimator, (tuple, list)):
            for m in self.estimator:
                m.fit(X, y, **fit_params)
            self._forget_calibration()
            return self
        return super().fit(X, y, **fit_params)

    def _output(self, X, given):
        if given is None and X is not None and self.estimator is not None:
            est = self.estimator
            if isinstance(est, (tuple, list)):
                Q = np.column_stack([np.asarray(m.predict(X), dtype=float).ravel() for m in est])
            else:
                Q = np.asarray(est.predict(X, quantiles=list(self._levels())), dtype=float)
        else:
            Q = super()._output(X, given)
        if Q.ndim != 2 or Q.shape[1] < self._min_columns:
            raise ValueError(
                f"Quantile predictions must have shape (n_samples, k) with k >= {self._min_columns}."
            )
        if self._exact_columns is not None and Q.shape[1] != self._exact_columns:
            raise ValueError(f"Expected {self._exact_columns} quantile columns, got {Q.shape[1]}.")
        if self._check_finite_here and not np.all(np.isfinite(Q)):
            raise ValueError("Quantile predictions must be finite.")
        return Q

    _check_finite_here = True  # subclasses may fold the check into a kernel

    def calibrate_oob(self, y):
        """Calibrate on the forest's own training rows, using out-of-bag
        predictions, so no data has to be set aside. ``y`` is the training
        outcomes, in the order given to ``fit``.

        Needs an estimator with ``predict_oob`` (``QuantileForest``).
        Out-of-bag predictions use about a third of the trees while new
        predictions use all of them, so coverage is close to the target in
        practice but is not guaranteed in finite samples the way a separate
        calibration set is.
        """
        est = self.estimator
        if est is None or isinstance(est, (tuple, list)) or not hasattr(est, "predict_oob"):
            raise TypeError("calibrate_oob() needs an estimator with predict_oob, such as QuantileForest.")
        Q = np.asarray(est.predict_oob(quantiles=list(self._levels())), dtype=float)
        return self.calibrate(quantiles=Q, y=y)

    @staticmethod
    def _outcomes(y, n):
        if y is None:
            raise TypeError("calibrate() needs the outcomes y.")
        y = np.asarray(y, dtype=float).ravel()
        if y.shape[0] != n:
            raise ValueError("Quantile predictions and y have different numbers of rows.")
        if not np.all(np.isfinite(y)):
            raise ValueError("y must be finite.")
        return y

    def _check(self):
        if getattr(self, "calibration_scores_", None) is None:
            raise RuntimeError("Call calibrate() first.")


# --------------------------------------------------------------------- CQR


class ConformalizedQuantileRegressor(_QuantileBased):
    """Conformalized quantile regression (CQR).

    Starts from a predicted lower and upper quantile and shifts both by a
    constant found on the calibration set. Interval width follows the
    quantile model, so it adapts to how uncertain each sample is.

    From predictions::

        cqr = ConformalizedQuantileRegressor(alpha=0.1)
        cqr.calibrate(quantiles=q_cal, y=y_cal)      # q_cal: (n, 2) lower, upper
        cqr.predict_interval(quantiles=q_test)

    From a model: pass a pair ``(lower_model, upper_model)``, or one model
    whose ``predict(X, quantiles=[...])`` returns one column per level.

    Parameters
    ----------
    estimator : pair of models, quantile model or None
    alpha : float, default=0.1
        Default miscoverage level.
    symmetric : bool, default=True
        True: one correction for both ends (Romano et al.), from the score
        ``max(lower - y, y - upper)``. False: each end gets its own
        correction at level ``alpha / 2``; coverage still holds and the
        miss rate is balanced between the two sides, at the cost of
        slightly wider intervals.
    quantile_levels : (float, float) or None
        Levels asked from a single quantile model. Default
        ``(alpha / 2, 1 - alpha / 2)``.
    """

    _exact_columns = 2

    def __init__(self, estimator=None, alpha: float = 0.1, symmetric: bool = True, quantile_levels=None):
        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        self.symmetric = bool(symmetric)
        self.quantile_levels = quantile_levels
        self.calibration_scores_ = None

    def _levels(self):
        if self.quantile_levels is not None:
            return tuple(self.quantile_levels)
        return (self.alpha / 2.0, 1.0 - self.alpha / 2.0)

    def calibrate(self, X=None, y=None, *, quantiles=None):
        """Compute scores on data not used for training."""
        Q = self._output(X, quantiles)
        y = self._outcomes(y, Q.shape[0])
        if HAVE_NUMBA and y.shape[0] >= _PARALLEL_MIN:
            lo, hi, both = np.empty(y.shape[0]), np.empty(y.shape[0]), np.empty(y.shape[0])
            _cqr_scores_nb(Q[:, 0], Q[:, 1], y, lo, hi, both)
        else:
            lo, hi = Q[:, 0] - y, y - Q[:, 1]
            both = np.maximum(lo, hi)
        self._lo_scores, self._hi_scores = lo, hi
        self.calibration_scores_ = both
        return self

    def corrections(self, alpha: float | None = None):
        """(lower, upper) amounts by which the two quantiles are moved
        outwards. Negative values move them inwards."""
        self._check()
        alpha = self.alpha if alpha is None else _check_alpha(alpha)
        if self.symmetric:
            q = conformal_quantile(self.calibration_scores_, alpha)
            return q, q
        return (
            conformal_quantile(self._lo_scores, alpha / 2.0),
            conformal_quantile(self._hi_scores, alpha / 2.0),
        )

    def predict_interval(self, X=None, alpha=None, *, quantiles=None):
        """Prediction intervals, shape (n_samples, 2), or
        (n_samples, 2, n_levels) for a list of levels.

        When a correction is negative and the two ends cross, the interval
        collapses to the crossing midpoint.
        """
        alphas, single = self._alphas(alpha)
        cs = [self.corrections(a) for a in alphas]
        fast = HAVE_NUMBA and single
        self._check_finite_here = not fast
        try:
            Q = self._output(X, quantiles)
        finally:
            self._check_finite_here = True
        if fast and Q.shape[0] >= _PARALLEL_MIN:
            band = np.empty((Q.shape[0], 2))
            if _cqr_band_nb(Q[:, 0], Q[:, 1], cs[0][0], cs[0][1], band):
                raise ValueError("Quantile predictions must be finite.")
            return band
        if fast and not np.all(np.isfinite(Q)):
            raise ValueError("Quantile predictions must be finite.")
        out = np.empty((Q.shape[0], 2, len(cs)))
        for j, (cl, ch) in enumerate(cs):
            lo, hi = Q[:, 0] - cl, Q[:, 1] + ch
            crossed = lo > hi
            if np.any(crossed):
                mid = 0.5 * (lo + hi)
                lo = np.where(crossed, mid, lo)
                hi = np.where(crossed, mid, hi)
            out[:, 0, j], out[:, 1, j] = lo, hi
        return out[:, :, 0] if single else out


# ------------------------------------------------------- interquantile base


class _Interquantile(_QuantileBased):
    """K + 1 quantile predictions per sample define K interquantile intervals
    ``[q_0, q_1], (q_1, q_2], ..., (q_{K-1}, q_K]`` plus two infinite tails.
    Predicted quantiles are sorted within each sample first, so crossing
    quantiles cannot produce negative lengths."""

    def __init__(self, estimator=None, alpha: float = 0.1, quantile_levels=None):
        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        self.quantile_levels = quantile_levels
        self.calibration_scores_ = None

    def _levels(self):
        if self.quantile_levels is None:
            return np.linspace(0.0, 1.0, 101)
        if np.isscalar(self.quantile_levels):
            return np.linspace(0.0, 1.0, int(self.quantile_levels) + 1)
        return np.asarray(self.quantile_levels, dtype=float)

    _calibration_attrs = ("calibration_scores_", "n_intervals_")
    _check_finite_here = False  # done together with the sortedness check

    def _sorted(self, X, quantiles, *, check_cols: bool = True):
        Q = self._output(X, quantiles)
        if HAVE_NUMBA and Q.shape[0] >= 1000:
            Q = np.ascontiguousarray(Q)
            status = np.empty(Q.shape[0], dtype=np.int8)
            _row_status_nb(Q, status)
            if np.any(status == 2):
                raise ValueError("Quantile predictions must be finite.")
            crossed = np.flatnonzero(status == 1)
            if crossed.size:  # sort only the rows whose quantiles cross
                Q = Q.copy()
                Q[crossed] = np.sort(Q[crossed], axis=1)
        else:
            if not np.all(np.isfinite(Q)):
                raise ValueError("Quantile predictions must be finite.")
            if np.any(Q[:, 1:] < Q[:, :-1]):
                Q = np.sort(Q, axis=1)
        if check_cols and getattr(self, "n_intervals_", None) not in (None, Q.shape[1] - 1):
            raise ValueError("The number of quantile columns differs from calibration.")
        return Q

    @staticmethod
    def _bin(Q, y):
        """Interval holding ``y``: 0 = lower tail, 1..K, K + 1 = upper tail."""
        K = Q.shape[1] - 1
        if HAVE_NUMBA and Q.shape[0] >= 1000:
            b = np.empty(Q.shape[0], dtype=np.int64)
            _bins_nb(Q, y, b)
            return b, K
        b = (Q < y[:, None]).sum(axis=1)  # y in (q_{b-1}, q_b]
        b[(b == 0) & (y >= Q[:, 0])] = 1  # the first interval is closed on the left
        return b, K


# --------------------------------------------------------------------- CTI


class ConformalThresholdedIntervals(_Interquantile):
    """Conformal thresholded intervals (CTI; Luo and Zhou, 2025).

    Each interquantile interval holds about the same probability, so a short
    one means high density. CTI keeps every interval whose length is at most
    a threshold found on the calibration set, which aims for the smallest
    possible prediction set. The set can be a union of separate intervals,
    for example for a bimodal outcome.

    The score of a calibration point is the length of the interval its
    outcome falls in; outcomes beyond the lowest or highest predicted
    quantile fall in a tail of infinite length.

    Parameters
    ----------
    estimator : quantile model or None
        A model whose ``predict(X, quantiles=[...])`` returns one column per
        level. None when working from quantile predictions.
    alpha : float, default=0.1
    quantile_levels : int, array-like or None
        Levels asked from the model: an array, or a number K for K equal
        parts. Default: 100 equal parts (levels 0, 0.01, ..., 1).
    """

    def calibrate(self, X=None, y=None, *, quantiles=None):
        """Compute scores on data not used for training."""
        Q = self._sorted(X, quantiles, check_cols=False)
        y = self._outcomes(y, Q.shape[0])
        b, K = self._bin(Q, y)
        length = np.full(y.shape[0], np.inf)
        inside = (b >= 1) & (b <= K)
        rows = np.flatnonzero(inside)
        length[rows] = Q[rows, b[rows]] - Q[rows, b[rows] - 1]
        self.n_intervals_ = K
        self.calibration_scores_ = length
        return self

    def threshold(self, alpha: float | None = None) -> float:
        """Longest interquantile interval that is kept."""
        self._check()
        alpha = self.alpha if alpha is None else _check_alpha(alpha)
        return conformal_quantile(self.calibration_scores_, alpha, allow_inf=True)

    def predict_set(self, X=None, alpha=None, *, quantiles=None):
        """Which intervals are in the prediction set: a boolean array of
        shape (n_samples, K + 2). Column 0 is the lower tail, columns 1..K
        the interquantile intervals, column K + 1 the upper tail. A list of
        levels adds a last axis."""
        alphas, single = self._alphas(alpha)
        ts = [self.threshold(a) for a in alphas]
        Q = self._sorted(X, quantiles)
        if HAVE_NUMBA and single and Q.shape[0] >= 1000:
            out = np.empty((Q.shape[0], Q.shape[1] + 1), dtype=np.bool_)
            _cti_sets_nb(Q, ts[0], math.isinf(ts[0]), out)
            return out
        L = np.diff(Q, axis=1)
        out = np.empty((Q.shape[0], L.shape[1] + 2, len(ts)), dtype=bool)
        for j, t in enumerate(ts):
            out[:, 1:-1, j] = L <= t
            out[:, 0, j] = out[:, -1, j] = math.isinf(t)
        return out[:, :, 0] if single else out

    def predict_size(self, X=None, alpha=None, *, quantiles=None):
        """Total length of the prediction set per sample, shape (n_samples,)."""
        t = self.threshold(alpha)
        if math.isinf(t):
            return np.full(self._sorted(X, quantiles).shape[0], np.inf)
        L = np.diff(self._sorted(X, quantiles), axis=1)
        return np.where(L <= t, L, 0.0).sum(axis=1)

    def predict_interval(self, X=None, alpha=None, *, quantiles=None):
        """Smallest single interval containing the prediction set, shape
        (n_samples, 2). It covers at least as often as the set, but can be
        much wider when the set has gaps. Rows are NaN when the set is
        empty."""
        t = self.threshold(alpha)
        Q = self._sorted(X, quantiles)
        n, K = Q.shape[0], Q.shape[1] - 1
        if math.isinf(t):
            return np.column_stack([np.full(n, -np.inf), np.full(n, np.inf)])
        keep = np.diff(Q, axis=1) <= t
        any_ = keep.any(axis=1)
        first = np.argmax(keep, axis=1)
        last = K - 1 - np.argmax(keep[:, ::-1], axis=1)
        rows = np.arange(n)
        out = np.column_stack([Q[rows, first], Q[rows, last + 1]])
        out[~any_] = np.nan
        return out


# --------------------------------------------------------------------- CIR


try:  # pragma: no cover - exercised when numba is installed
    from numba import njit, prange

    @njit(cache=True)
    def _grow(q, K, lo, hi):
        """One greedy step for one row. Returns (lo, hi, length added)."""
        left = q[lo] - q[lo - 1] if lo > 0 else np.inf
        right = q[hi + 2] - q[hi + 1] if hi < K - 1 else np.inf
        if left <= right:
            return lo - 1, hi, left
        return lo, hi + 1, right

    @njit(cache=True)
    def _start(q, K):
        best = 0
        shortest = q[1] - q[0]
        for j in range(1, K):
            d = q[j + 1] - q[j]
            if d < shortest:
                shortest = d
                best = j
        return best, shortest

    @njit(parallel=True, cache=True)
    def _cir_scores_nb(Q, b, k_out, len_out):
        n, K = Q.shape[0], Q.shape[1] - 1
        for i in prange(n):
            target = b[i] - 1
            if target < 0 or target >= K:
                k_out[i] = K + 1
                len_out[i] = np.inf
                continue
            lo, added = _start(Q[i], K)
            hi = lo
            k = 1
            while target < lo or target > hi:
                lo, hi, added = _grow(Q[i], K, lo, hi)
                k += 1
            k_out[i] = k
            len_out[i] = added

    @njit(parallel=True, cache=True)
    def _cir_windows_nb(Q, f, plus, s, almost_one, out):
        # f steps for every row; with ``plus``, one more where f + e <= s
        n, K = Q.shape[0], Q.shape[1] - 1
        for i in prange(n):
            q = Q[i]
            lo, added = _start(q, K)
            hi = lo
            if f >= 1:
                for _ in range(f - 1):
                    lo, hi, added = _grow(q, K, lo, hi)
                out[i, 0] = q[lo]
                out[i, 1] = q[hi + 1]
            if plus:
                if f >= 1:
                    lo2, hi2, added = _grow(q, K, lo, hi)
                else:
                    lo2, hi2 = lo, hi
                span = q[K] - q[0]
                e = min(added / span, almost_one) if span > 0 else 0.0
                if f + e <= s:
                    out[i, 0] = q[lo2]
                    out[i, 1] = q[hi2 + 1]

    @njit(parallel=True, cache=True)
    def _row_status_nb(Q, status):
        # 0 = finite and sorted, 1 = finite but not sorted, 2 = not finite
        n, m = Q.shape
        for i in prange(n):
            q = Q[i]
            ok = np.isfinite(q[0]) and np.isfinite(q[m - 1])
            for j in range(m - 1):
                if not (q[j + 1] >= q[j]):
                    ok = False
                    break
            if ok:
                status[i] = 0
            else:
                status[i] = 1
                for j in range(m):
                    if not np.isfinite(q[j]):
                        status[i] = 2
                        break

    @njit(parallel=True, cache=True)
    def _bins_nb(Q, y, b):
        # number of quantiles strictly below y, by binary search
        n, m = Q.shape
        for i in prange(n):
            q = Q[i]
            v = y[i]
            lo = 0
            hi = m
            while lo < hi:
                mid = (lo + hi) >> 1
                if q[mid] < v:
                    lo = mid + 1
                else:
                    hi = mid
            if lo == 0 and v >= q[0]:
                lo = 1
            b[i] = lo

    @njit(parallel=True, cache=True)
    def _cti_sets_nb(Q, t, tails, out):
        n, K = Q.shape[0], Q.shape[1] - 1
        for i in prange(n):
            q = Q[i]
            out[i, 0] = tails
            out[i, K + 1] = tails
            for j in range(K):
                out[i, j + 1] = q[j + 1] - q[j] <= t

    @njit(parallel=True, cache=True)
    def _cqr_scores_nb(q_lo, q_hi, y, lo, hi, both):
        bad = 0
        for i in prange(y.shape[0]):
            a = q_lo[i] - y[i]
            c = y[i] - q_hi[i]
            lo[i] = a
            hi[i] = c
            both[i] = a if a > c else c
            if not (np.isfinite(a) and np.isfinite(c)):
                bad += 1
        return bad

    @njit(parallel=True, cache=True)
    def _cqr_band_nb(q_lo, q_hi, cl, ch, out):
        # the two columns are passed separately, so any memory layout works
        # without a copy
        bad = 0
        for i in prange(q_lo.shape[0]):
            a = q_lo[i] - cl
            c = q_hi[i] + ch
            if not (np.isfinite(q_lo[i]) and np.isfinite(q_hi[i])):
                bad += 1
            if a > c:
                a = c = 0.5 * (a + c)
            out[i, 0] = a
            out[i, 1] = c
        return bad

    @njit(cache=True, parallel=True)
    def _mq_cqr_scores_nb(Q, lo_idx, hi_idx, y, lo_out, hi_out, both_out):
        n = Q.shape[0]
        m = lo_idx.shape[0]
        # Store (m, n) C-contiguous so each level k is a contiguous 1-D slice for conformal_quantile
        for k in prange(m):
            li = lo_idx[k]
            hi = hi_idx[k]
            for i in range(n):
                yi = y[i]
                l = Q[i, li] - yi
                h = yi - Q[i, hi]
                lo_out[k, i] = l
                hi_out[k, i] = h
                both_out[k, i] = l if l > h else h

    @njit(cache=True, parallel=True)
    def _mq_cqr_quantiles_nb(Q, lo_idx, hi_idx, corr_lo, corr_hi, out_q, enforce_mono, use_envelope, nested_order):
        n, K = Q.shape
        m = lo_idx.shape[0]
        for i in prange(n):
            for c in range(K):
                out_q[i, c] = Q[i, c]
            for k in range(m):
                li = lo_idx[k]
                hi = hi_idx[k]
                a = Q[i, li] - corr_lo[k]
                b = Q[i, hi] + corr_hi[k]
                if a > b:
                    mid = 0.5 * (a + b)
                    a = mid
                    b = mid
                out_q[i, li] = a
                out_q[i, hi] = b
            if enforce_mono and K > 1:
                if use_envelope and m > 0:
                    k0 = nested_order[0]
                    cur_lo = out_q[i, lo_idx[k0]]
                    cur_hi = out_q[i, hi_idx[k0]]
                    for j in range(1, m):
                        kj = nested_order[j]
                        li = lo_idx[kj]
                        hi = hi_idx[kj]
                        if out_q[i, li] > cur_lo:
                            out_q[i, li] = cur_lo
                        else:
                            cur_lo = out_q[i, li]
                        if out_q[i, hi] < cur_hi:
                            out_q[i, hi] = cur_hi
                        else:
                            cur_hi = out_q[i, hi]
                else:
                    # Insertion sort: O(K) when already nearly sorted (Chernozhukov rearrangement)
                    for j in range(1, K):
                        key = out_q[i, j]
                        p = j - 1
                        while p >= 0 and out_q[i, p] > key:
                            out_q[i, p + 1] = out_q[i, p]
                            p -= 1
                        out_q[i, p + 1] = key

    HAVE_NUMBA = True
except Exception:
    HAVE_NUMBA = False

_PARALLEL_MIN = 20_000


def _greedy(L, snapshots=(), upto=None):
    """Grow a window from the shortest interval of each row, always adding
    the shorter neighbour (the left one on a tie).

    Returns ``step`` (n, K): the step, counted from 1, at which each interval
    joins; ``added`` (n, K): the length added at each step; and for every
    step listed in ``snapshots`` the window (first, last) at that step.
    With ``upto``, stops after that many steps (later entries are unset).
    """
    n, K = L.shape
    rows = np.arange(n)
    lo = np.argmin(L, axis=1)
    hi = lo.copy()
    step = np.empty((n, K), dtype=np.int32)
    added = np.empty((n, K))
    step[rows, lo] = 1
    added[:, 0] = L[rows, lo]
    snaps = {1: (lo.copy(), hi.copy())} if 1 in snapshots else {}
    for k in range(2, (K if upto is None else min(K, upto)) + 1):
        left = np.where(lo > 0, L[rows, np.maximum(lo - 1, 0)], np.inf)
        right = np.where(hi < K - 1, L[rows, np.minimum(hi + 1, K - 1)], np.inf)
        go_left = left <= right
        lo = lo - go_left
        hi = hi + ~go_left
        step[rows, np.where(go_left, lo, hi)] = k
        added[:, k - 1] = np.minimum(left, right)
        if k in snapshots:
            snaps[k] = (lo.copy(), hi.copy())
    return step, added, snaps


class ConformalInterquantileRegressor(_Interquantile):
    """Conformal interquantile regression (CIR and CIR+; Guo, Luo and Zhou,
    2026).

    For each sample a window starts at the shortest interquantile interval
    (the estimated mode) and grows one interval at a time, always taking the
    shorter neighbour. The score of a calibration point is the number of
    intervals the window needs to reach its outcome. The prediction interval
    for a new sample is its window after ``k`` steps, where ``k`` is the
    conformal quantile of the calibration scores. The result is one
    interval that leans towards the dense side of a skewed distribution,
    which equal-tailed CQR cannot do.

    With ``plus=True`` (CIR+) the score also carries the relative length of
    the last interval added, so the final step is taken only for samples
    where it is cheap. Intervals get slightly shorter.

    Coverage is at least ``1 - alpha`` under exchangeability. Two details
    are fixed here so that this holds exactly:

    * The prediction interval is built with the same growing rule as the
      score. The paper's formula instead takes the shortest run of ``k``
      consecutive intervals, which is not always the same window;
      ``window="shortest"`` gives that variant. It is there to reproduce
      the authors' code and has **no coverage guarantee**: on a two-mode
      outcome it covered 88% at a 90% target, and on a simple example with
      exchangeable data it can cover 0% (calibration counts steps along one
      sequence of windows, prediction can pick a different window of the
      same length). It warns when used.
    * For CIR+ the added length is divided by the sample's full predicted
      range, and the extra step is taken when the resulting score is at
      most the threshold. The authors' code divides by 100 times the
      largest calibration outcome instead, which depends on the units and
      sign of the outcome.

    ``window="shortest"`` returns the same intervals as the authors' code
    (github.com/orince/CIR) when the calibration size is such that the two
    rank rules agree; their rank is one higher when ``(1 - alpha) * (n + 1)``
    is a whole number.

    Parameters
    ----------
    estimator : quantile model or None
        A model whose ``predict(X, quantiles=[...])`` returns one column per
        level. None when working from quantile predictions.
    alpha : float, default=0.1
    plus : bool, default=False
        Use CIR+.
    window : {"greedy", "shortest"}, default="greedy"
        "greedy" carries the coverage guarantee. "shortest" reproduces the
        authors' code, without it.
    quantile_levels : int, array-like or None
        Levels asked from the model: an array, or a number K for K equal
        parts. Default: 100 equal parts (levels 0, 0.01, ..., 1).
    """

    def __init__(
        self,
        estimator=None,
        alpha: float = 0.1,
        plus: bool = False,
        window: str = "greedy",
        quantile_levels=None,
    ):
        super().__init__(estimator, alpha, quantile_levels)
        if window not in ("greedy", "shortest"):
            raise ValueError("window must be 'greedy' or 'shortest'.")
        if plus and window == "shortest":
            raise ValueError("CIR+ is defined for window='greedy' only.")
        if window == "shortest":
            warnings.warn(
                "window='shortest' reproduces the CIR authors' code and has no coverage guarantee; "
                "it can cover far less than 1 - alpha. Use the default window='greedy' for the guarantee.",
                UserWarning, stacklevel=2)
        self.plus = bool(plus)
        self.window = window

    @staticmethod
    def _fraction(added, Q):
        """Added length as a fraction of the full predicted range, in [0, 1)."""
        span = (Q[:, -1] - Q[:, 0])[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            e = np.where(span > 0, added / span, 0.0)
        return np.minimum(e, _ALMOST_ONE)

    def calibrate(self, X=None, y=None, *, quantiles=None):
        """Compute scores on data not used for training."""
        Q = self._sorted(X, quantiles, check_cols=False)
        y = self._outcomes(y, Q.shape[0])
        b, K = self._bin(Q, y)
        inside = (b >= 1) & (b <= K)
        rows = np.flatnonzero(inside)
        if HAVE_NUMBA:
            k = np.empty(y.shape[0], dtype=np.int64)
            last = np.empty(y.shape[0])  # length added at the final step
            _cir_scores_nb(Q, b.astype(np.int64), k, last)
        else:
            step, added, _ = _greedy(np.diff(Q, axis=1))
            k = np.full(y.shape[0], K + 1, dtype=np.int64)  # tails: one step past the last interval
            k[rows] = step[rows, b[rows] - 1]
            last = np.full(y.shape[0], np.inf)
            last[rows] = added[rows, k[rows] - 1]
        if self.plus:
            e = np.full(y.shape[0], _ALMOST_ONE)
            e[rows] = self._fraction(last[rows, None], Q[rows])[:, 0]
            scores = (k - 1) + e
        else:
            scores = k.astype(float)
        self.n_intervals_ = K
        self.calibration_scores_ = scores
        return self

    def threshold(self, alpha: float | None = None) -> float:
        """Conformal quantile of the calibration scores. For CIR this is the
        number of interquantile intervals in every prediction interval."""
        self._check()
        alpha = self.alpha if alpha is None else _check_alpha(alpha)
        return conformal_quantile(self.calibration_scores_, alpha, allow_inf=True)

    def _one(self, Q, s):
        n, K = Q.shape[0], Q.shape[1] - 1
        everything = np.column_stack([np.full(n, -np.inf), np.full(n, np.inf)])
        if math.isinf(s) or s >= K + 1:
            return everything
        rows = np.arange(n)
        L = np.diff(Q, axis=1)
        f = int(math.floor(s))
        if not self.plus:
            if self.window == "shortest":
                width = Q[:, f:] - Q[:, : K + 1 - f]
                l = np.argmin(width, axis=1)
                return np.column_stack([Q[rows, l], Q[rows, l + f]])
            if HAVE_NUMBA:
                out = np.empty((n, 2))
                _cir_windows_nb(np.ascontiguousarray(Q), f, False, s, _ALMOST_ONE, out)
                return out
            lo, hi = _greedy(L, (f,), upto=f)[2][f]
            return np.column_stack([Q[rows, lo], Q[rows, hi + 1]])
        # CIR+: f steps for everyone, one more where the next step is cheap
        if HAVE_NUMBA and f < K:
            out = np.full((n, 2), np.nan)
            _cir_windows_nb(np.ascontiguousarray(Q), f, True, s, _ALMOST_ONE, out)
            return out
        _, added, snaps = _greedy(L, (f, f + 1), upto=f + 1)
        out = np.full((n, 2), np.nan)  # f = 0 and no extra step: empty
        if f >= 1:
            lo, hi = snaps[f]
            out[:, 0], out[:, 1] = Q[rows, lo], Q[rows, hi + 1]
        if f < K:
            more = (f + self._fraction(added, Q)[:, f]) <= s
            lo, hi = snaps[f + 1]
            out[more, 0], out[more, 1] = Q[more, lo[more]], Q[more, hi[more] + 1]
        else:  # f == K: the next step is the tails
            more = (f + _ALMOST_ONE) <= s
            if more:
                return everything
        return out

    def predict_interval(self, X=None, alpha=None, *, quantiles=None):
        """Prediction intervals, shape (n_samples, 2), or
        (n_samples, 2, n_levels) for a list of levels. Bounds are infinite
        when the calibration set is too small for ``alpha`` or too many
        calibration outcomes lie beyond the predicted quantiles."""
        alphas, single = self._alphas(alpha)
        ss = [self.threshold(a) for a in alphas]
        Q = self._sorted(X, quantiles)
        if single:
            return self._one(Q, ss[0])
        return np.stack([self._one(Q, s) for s in ss], axis=2)


# ------------------------------------------------------- Multi-Quantile CQR


class ConformalizedMultiQuantileRegressor(_Conformal):
    """Simultaneous multi-quantile Conformalized Quantile Regression (CQR).

    Calibrates **all** miscoverage levels ``alpha = [alpha_1, ..., alpha_M]``
    in a single vectorized pass against each level's own matched quantile pair
    ``(alpha_k / 2, 1 - alpha_k / 2)`` — eliminating manual loops over
    :class:`ConformalizedQuantileRegressor` when working with multi-quantile
    models such as CatBoost ``MultiQuantile``, XGBoost ``reg:quantileerror``,
    :class:`QuantileBooster`, or :class:`QuantileForest`.

    Works seamlessly with three input styles:

    1. **Multi-quantile model:** pass ``QuantileBooster("catboost", ...)``,
       ``QuantileForest``, or a fitted ``CatBoostRegressor(loss_function=
       "MultiQuantile:alpha=...")`` and call ``calibrate(X_cal, y_cal)``
       (one forward pass).
    2. **Pre-computed multi-quantile matrix:** pass ``multiquantiles=Q_cal``
       (or ``quantiles=Q_cal``) of shape ``(n, Q)``, ordered by ascending
       quantile level.
    3. **Competition dictionary:** pass ``multiquantiles={alpha_k: (n, 2)}``
       mapping each miscoverage level to its ``(lower, upper)`` quantile pair.

    When ``enforce_monotonicity=True`` (the default), applies row-wise monotone
    rearrangement (Chernozhukov, Fernández-Val & Galichon, *Econometrica* 2010)
    across all calibrated quantiles so nested prediction intervals and
    predicted CDF quantiles never cross — ideal for CRPS, pinball loss, and
    Weighted Interval Score (WIS) evaluation.

    Parameters
    ----------
    estimator : quantile estimator or None, default=None
        Model whose ``predict(X, quantiles=...)`` or ``predict(X)`` returns a
        2-D ``(n_samples, n_quantiles)`` array. ``None`` when passing
        ``multiquantiles=`` or ``quantiles=`` directly.
    alpha : sequence of float or float, default=(0.1, 0.2, 0.5)
        Miscoverage levels to calibrate simultaneously (each in ``(0, 1)``).
    symmetric : bool, default=True
        ``True``: Romano et al. (2019) symmetric per-level CQR score
        ``max(q_lo - y, y - q_hi)`` calibrated at ``alpha_k``.
        ``False``: balanced two-sided CQR-r calibrating lower and upper tails
        separately at ``alpha_k / 2``.
    quantile_levels : sequence of float or None, default=None
        Explicit ascending quantile levels matching the columns of a 2-D
        ``multiquantiles`` array (for example ``np.linspace(0.05, 0.95, 19)``
        including the 0.5 median). When ``None``, inferred automatically as the
        sorted unique union of ``alpha_k / 2`` and ``1 - alpha_k / 2``.
    enforce_monotonicity : bool, default=True
        Enforce non-crossing quantiles and properly nested prediction intervals
        after conformal calibration.
    monotonicity_mode : {"envelope", "rearrange"}, default="envelope"
        Strategy used when ``enforce_monotonicity=True``:

        - ``"envelope"`` (default): outward nested-interval hull working from
          innermost (largest ``alpha``) to outermost (smallest ``alpha``)
          intervals, replacing each outer bound by ``min(lo_outer, lo_inner)``
          and ``max(hi_outer, hi_inner)``. Strictly contains every calibrated
          set, mathematically preserving per-level finite-sample coverage
          ``>= 1 - alpha_k`` while guaranteeing 0% crossings.
        - ``"rearrange"``: row-wise Chernozhukov monotone rearrangement
          (sorting all quantiles across columns). Minimizes WIS/CRPS under
          monotone true quantiles but can transfer misses between nested levels.
    scale_mode : {"additive", "multiplicative", "cqr_m", "soft_fixed", "adaptive", "adaptive_full", "spread_kernel"}, default="additive"
        How conformal corrections scale with local predicted interval width
        ``w_k(x) = max(q_hi(x) - q_lo(x), 0)``:

        - ``"additive"``: constant per-level shift (Romano et al., 2019).
        - ``"multiplicative"``: pure width-normalized CQR-r (Sesia & Candès, 2020).
        - ``"cqr_m"``: half-width normalized CQR-m (Kivaranovic et al., 2020;
          Sesia & Candès, 2020), scaling the lower residual by
          ``max(q_med - q_lo, eps_k)`` and the upper residual by
          ``max(q_hi - q_med, eps_k)``.
        - ``"soft_fixed"``: scale-free Papadopoulos-style smoothed scale
          ``(1 - scale_rho) * w_med + scale_rho * w_k(x)`` with fixed ``scale_rho``.
        - ``"adaptive"`` (**AS-MQCQR**, exact finite-sample): when
          ``tune_multiquantiles`` and ``tune_y`` are passed to :meth:`calibrate`
          (for example out-of-fold predictions computed strictly inside the
          training set), selects ``(rho_k, w_med_k)`` on the external tuning
          data and retains 100% of the calibration set for exact split-conformal
          validity. Otherwise reserves the first ``tune_frac`` of calibration
          data for tuning and calibrates on the remaining fold.
        - ``"adaptive_full"``: selects ``rho_k`` via 2-fold calibration CV and
          calibrates on the full calibration set (useful for small calibration sets).
        - ``"spread_kernel"`` (**SpreadKernel-MQCQR**): continuous Gaussian-kernel
          weighted conformal quantiles localized in uniform rank space of the
          pooled multi-quantile spread index ``S(x)`` (zero bin boundaries).
    scale_rho : float, default=0.5
        Blend weight in ``[0, 1]`` used when ``scale_mode`` is ``"soft_fixed"``
        or ``"spread_kernel"``.
    tune_frac : float, default=0.3
        Fraction of calibration data in ``(0, 0.8)`` reserved for tuning
        ``(rho_k, w_med_k)`` (and spread bin edges when ``n_spread_bins > 1``)
        when ``scale_mode="adaptive"`` and no external ``tune_multiquantiles``
        is supplied.
    rho_grid : sequence of float, default=(0.0, 0.25, 0.5, 0.75, 0.9)
        Candidate blend weights searched when ``scale_mode`` is ``"adaptive"``
        or ``"adaptive_full"``.
    n_spread_bins : int, default=1
        Number of pooled-spread Mondrian strata (**MS-MQCQR**). ``1`` disables
        stratification; ``2`` or ``3`` partitions calibration and test rows by
        the pooled multi-quantile spread index ``S(x)`` and calibrates each
        uncertainty stratum separately for tighter conditional coverage.
    strict_mondrian : bool, default=False
        When ``True`` and ``n_spread_bins > 1``, strictly enforces finite-sample
        stratum-conditional validity by never falling back to global calibration
        on under-populated strata (returning ``+inf`` whenever a stratum has
        fewer than ``ceil(1 / alpha_k) - 1`` calibration points). When ``False``
        (default), falls back to global calibration when a stratum has fewer
        than 20 calibration points.
    kernel_bandwidth : float, default=0.22
        Gaussian kernel bandwidth in uniform rank space ``[0, 1]`` used when
        ``scale_mode="spread_kernel"``.

    References
    ----------
    Romano, Patterson and Candès (2019). Conformalized quantile regression.
    NeurIPS.

    Kivaranovic, Johnson and Leeb (2020). Adaptive, distribution-free
    prediction intervals for deep networks. *AISTATS*.

    Sesia and Candès (2020). A comparison of some conformal quantile
    regression methods. *Stat* 9(1), e261.

    Boström and Johansson (2020). Mondrian conformal regressors. *COPA*.

    Boström, Johansson and Löfström (2021). Mondrian conformal predictive
    distributions. *COPA*.

    Gupta, Kuchibhotla and Ramdas (2022). Nested conformal prediction and
    quantile out-of-bag ensemble methods. *Pattern Recognition* 127, 108496.

    Chernozhukov, Fernández-Val and Galichon (2010). Quantile and probability
    curves without crossing. *Econometrica* 78(3), 1093–1125.
    """

    _given = "multiquantiles"
    _calibration_attrs = (
        "calibration_scores_",
        "_lo_scores",
        "_hi_scores",
        "_corr_lo",
        "_corr_hi",
        "_extra_shifts",
        "quantile_levels_",
        "alphas_",
        "scale_rhos_",
        "scale_w_med_",
        "spread_cuts_",
        "spread_w_med_",
        "_bin_params",
        "_kernel_state",
    )

    def __init__(
        self,
        estimator=None,
        alpha=(0.1, 0.2, 0.5),
        *,
        symmetric: bool = True,
        quantile_levels=None,
        enforce_monotonicity: bool = True,
        monotonicity_mode: str = "envelope",
        scale_mode: str = "additive",
        scale_rho: float = 0.5,
        tune_frac: float = 0.3,
        rho_grid: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 0.9),
        n_spread_bins: int = 1,
        strict_mondrian: bool = False,
        kernel_bandwidth: float = 0.22,
    ):
        self.estimator = estimator
        self.alpha = alpha
        self.symmetric = bool(symmetric)
        self.quantile_levels = quantile_levels
        self.enforce_monotonicity = bool(enforce_monotonicity)
        if monotonicity_mode not in ("envelope", "rearrange"):
            raise ValueError("monotonicity_mode must be 'envelope' or 'rearrange'.")
        self.monotonicity_mode = monotonicity_mode
        valid_modes = (
            "additive",
            "multiplicative",
            "cqr_m",
            "soft_fixed",
            "adaptive",
            "adaptive_full",
            "spread_kernel",
        )
        if scale_mode not in valid_modes:
            raise ValueError(
                "scale_mode must be one of 'additive', 'multiplicative', 'cqr_m', "
                "'soft_fixed', 'adaptive', 'adaptive_full', or 'spread_kernel'."
            )
        self.scale_mode = scale_mode
        sr = float(scale_rho)
        if not (0.0 <= sr <= 1.0):
            raise ValueError("scale_rho must lie in [0, 1].")
        self.scale_rho = scale_rho
        self._scale_rho = sr
        tf = float(tune_frac)
        if not (0.0 < tf < 0.8):
            raise ValueError("tune_frac must lie strictly in (0, 0.8).")
        self.tune_frac = tune_frac
        self._tune_frac = tf
        rg = tuple(float(r) for r in rho_grid)
        if not rg or any(not (0.0 <= r <= 1.0) for r in rg):
            raise ValueError("rho_grid must be a non-empty sequence of values in [0, 1].")
        self.rho_grid = rho_grid
        self._rho_grid = rg
        nb = int(n_spread_bins)
        if nb < 1:
            raise ValueError("n_spread_bins must be an integer >= 1.")
        self.n_spread_bins = n_spread_bins
        self._n_spread_bins = nb
        self.strict_mondrian = bool(strict_mondrian)
        kb = float(kernel_bandwidth)
        if not (kb > 0.0 and np.isfinite(kb)):
            raise ValueError("kernel_bandwidth must be a finite positive float.")
        self.kernel_bandwidth = kernel_bandwidth
        self._kernel_bandwidth = kb

        if np.isscalar(alpha):
            alist = [_check_alpha(alpha)]
        else:
            alist = [_check_alpha(a) for a in alpha]
            if len(alist) == 0:
                raise ValueError("alpha must contain at least one miscoverage level.")
            if len(set(round(a, 12) for a in alist)) != len(alist):
                raise ValueError("alpha levels must be distinct.")
        self._alpha_list = tuple(alist)
        self._qlevels_explicit = None
        if quantile_levels is not None:
            ql = np.asarray(quantile_levels, dtype=float).ravel()
            if ql.size < 2 or not np.all(np.isfinite(ql)) or not (ql[0] > 0.0 and ql[-1] < 1.0):
                raise ValueError("quantile_levels must be finite values strictly in (0, 1).")
            if np.any(np.diff(ql) <= 0.0):
                raise ValueError("quantile_levels must be strictly increasing.")
            self._qlevels_explicit = ql

        self.calibration_scores_ = None
        self._lo_scores = None
        self._hi_scores = None
        self._corr_lo = None
        self._corr_hi = None
        self._extra_shifts = None
        self.quantile_levels_ = None
        self.alphas_ = np.asarray(self._alpha_list, dtype=float)
        self.scale_rhos_ = None
        self.scale_w_med_ = None
        self.spread_cuts_ = None
        self.spread_w_med_ = None
        self._bin_params = None
        self._kernel_state = None

    def _target_levels(self) -> np.ndarray:
        if self._qlevels_explicit is not None:
            return self._qlevels_explicit
        pts = []
        for a in self._alpha_list:
            pts.append(round(a / 2.0, 12))
            pts.append(round(1.0 - a / 2.0, 12))
        return np.array(sorted(set(pts)), dtype=float)

    def _pair_indices(self, levels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lo_idx = np.empty(len(self._alpha_list), dtype=np.int64)
        hi_idx = np.empty(len(self._alpha_list), dtype=np.int64)
        for k, a in enumerate(self._alpha_list):
            lo_t, hi_t = a / 2.0, 1.0 - a / 2.0
            i_lo = int(np.argmin(np.abs(levels - lo_t)))
            i_hi = int(np.argmin(np.abs(levels - hi_t)))
            if abs(levels[i_lo] - lo_t) > 1e-6 or abs(levels[i_hi] - hi_t) > 1e-6:
                raise ValueError(
                    f"quantile_levels does not contain the pair ({lo_t:g}, {hi_t:g}) "
                    f"needed for alpha={a:g}."
                )
            lo_idx[k] = i_lo
            hi_idx[k] = i_hi
        return lo_idx, hi_idx

    def _extract_matrix(self, X, multiquantiles, quantiles) -> tuple[np.ndarray, np.ndarray]:
        if multiquantiles is not None and quantiles is not None:
            raise TypeError("Pass multiquantiles= or quantiles=, not both.")
        given = multiquantiles if multiquantiles is not None else quantiles
        levels = self._target_levels()

        if given is not None:
            if X is not None:
                raise TypeError("Pass X or multiquantiles=/quantiles=, not both.")
            if isinstance(given, dict):
                # Map competition dict {alpha_k: (n, 2)} into unified sorted quantile matrix
                lo_idx, hi_idx = self._pair_indices(levels)
                cols: dict[int, np.ndarray] = {}
                n_rows = None
                for k, a in enumerate(self._alpha_list):
                    val = None
                    if a in given:
                        val = given[a]
                    else:
                        for dk, dv in given.items():
                            if abs(float(dk) - a) <= 1e-9:
                                val = dv
                                break
                    if val is None:
                        raise KeyError(f"Missing miscoverage level alpha={a:g} in multiquantiles dict.")
                    arr = np.asarray(val, dtype=float)
                    if arr.ndim != 2 or arr.shape[1] != 2:
                        raise ValueError(f"Entry for alpha={a:g} must have shape (n_samples, 2), got {arr.shape}.")
                    if n_rows is None:
                        n_rows = arr.shape[0]
                    elif arr.shape[0] != n_rows:
                        raise ValueError("All entries in multiquantiles dict must have the same number of rows.")
                    cols[int(lo_idx[k])] = arr[:, 0]
                    cols[int(hi_idx[k])] = arr[:, 1]
                if len(cols) != levels.size:
                    raise ValueError("multiquantiles dict does not cover all configured quantile_levels.")
                Q = np.column_stack([cols[c] for c in range(levels.size)])
            else:
                Q = np.asarray(given, dtype=float)
                if Q.ndim != 2 or Q.shape[1] != levels.size:
                    raise ValueError(
                        f"Expected multiquantiles shape (n_samples, {levels.size}) matching "
                        f"quantile levels {levels.tolist()}, got {Q.shape}."
                    )
        else:
            if X is None:
                raise TypeError("Pass X (with an estimator) or multiquantiles=/quantiles=.")
            if self.estimator is None:
                raise TypeError("No estimator was given; pass multiquantiles= or quantiles=.")
            est = self.estimator
            try:
                Q = np.asarray(est.predict(X, quantiles=list(levels)), dtype=float)
            except TypeError:
                # Raw multi-quantile estimator such as CatBoostRegressor(loss_function="MultiQuantile:...")
                Q = np.asarray(est.predict(X), dtype=float)
            if Q.ndim != 2 or Q.shape[1] != levels.size:
                raise ValueError(
                    f"Estimator returned shape {Q.shape}, expected (n_samples, {levels.size}) "
                    f"for quantile levels {levels.tolist()}."
                )

        if Q.shape[0] == 0 or not np.all(np.isfinite(Q)):
            raise ValueError("Quantile predictions must be non-empty and finite.")
        return np.ascontiguousarray(Q, dtype=np.float64), levels

    def fit(self, X, y, **fit_params):
        """Train the underlying multi-quantile estimator on the proper training set."""
        return super().fit(X, y, **fit_params)

    def calibrate(
        self,
        X=None,
        y=None,
        *,
        multiquantiles=None,
        quantiles=None,
        tune_multiquantiles=None,
        tune_y=None,
    ):
        """Calibrate all miscoverage levels simultaneously in one pass.

        Parameters
        ----------
        X : array-like or None
            Calibration features when using an ``estimator``.
        y : array-like of shape (n_samples,)
            Calibration outcomes.
        multiquantiles : ndarray of shape (n_samples, Q) or dict[float, ndarray], optional
            Pre-computed multi-quantile matrix (ordered by ascending quantile
            level) or dict ``{alpha_k: (n_samples, 2)}``.
        quantiles : ndarray or dict, optional
            Alias for ``multiquantiles``.
        tune_multiquantiles : ndarray of shape (n_tune, Q) or dict[float, ndarray], optional
            External tuning predictions (e.g., out-of-fold predictions computed
            strictly on the training set) used to select ``(rho_k, w_med_k)``
            and spread strata without consuming any calibration observations.
        tune_y : array-like of shape (n_tune,), optional
            Outcomes corresponding to ``tune_multiquantiles``.
        """
        Q, levels = self._extract_matrix(X, multiquantiles, quantiles)
        if y is None:
            raise TypeError("calibrate() needs the outcomes y.")
        yv = np.ascontiguousarray(np.asarray(y, dtype=np.float64).ravel())
        if yv.shape[0] != Q.shape[0] or not np.all(np.isfinite(yv)):
            raise ValueError("y must be finite and match the number of rows in multiquantiles.")

        if (tune_multiquantiles is None) != (tune_y is None):
            raise ValueError("Pass both tune_multiquantiles and tune_y, or neither.")
        Q_ext_tune = None
        y_ext_tune = None
        if tune_multiquantiles is not None:
            Q_ext_tune, _ = self._extract_matrix(None, tune_multiquantiles, None)
            Q_ext_tune = np.sort(Q_ext_tune, axis=1) if Q_ext_tune.shape[1] > 1 else Q_ext_tune
            y_ext_tune = np.ascontiguousarray(np.asarray(tune_y, dtype=np.float64).ravel())
            if y_ext_tune.shape[0] != Q_ext_tune.shape[0] or not np.all(np.isfinite(y_ext_tune)):
                raise ValueError("tune_y must be finite and match the number of rows in tune_multiquantiles.")

        lo_idx, hi_idx = self._pair_indices(levels)
        n = Q.shape[0]
        m = len(self._alpha_list)
        scale_rhos = np.zeros(m, dtype=np.float64)
        scale_w_med = np.ones(m, dtype=np.float64)
        self.spread_cuts_ = None
        self.spread_w_med_ = None
        self._bin_params = None
        self._kernel_state = None

        if self.scale_mode == "additive" and self._n_spread_bins == 1:
            if HAVE_NUMBA and n * m >= 10_000:
                lo_s = np.empty((m, n), dtype=np.float64)
                hi_s = np.empty((m, n), dtype=np.float64)
                both_s = np.empty((m, n), dtype=np.float64)
                _mq_cqr_scores_nb(Q, lo_idx, hi_idx, yv, lo_s, hi_s, both_s)
            else:
                lo_s = np.ascontiguousarray((Q[:, lo_idx] - yv[:, None]).T)
                hi_s = np.ascontiguousarray((yv[:, None] - Q[:, hi_idx]).T)
                both_s = np.maximum(lo_s, hi_s)

            corr_lo = np.empty(m, dtype=np.float64)
            corr_hi = np.empty(m, dtype=np.float64)
            for k, a in enumerate(self._alpha_list):
                if self.symmetric:
                    c = conformal_quantile(both_s[k], a)
                    corr_lo[k] = c
                    corr_hi[k] = c
                else:
                    corr_lo[k] = conformal_quantile(lo_s[k], a / 2.0)
                    corr_hi[k] = conformal_quantile(hi_s[k], a / 2.0)

            paired = set(lo_idx.tolist()) | set(hi_idx.tolist())
            extra_shifts: dict[int, float] = {}
            for c_idx in range(levels.size):
                if c_idx not in paired:
                    tau = float(levels[c_idx])
                    extra_shifts[c_idx] = conformal_quantile(yv - Q[:, c_idx], 1.0 - tau)
        elif self.scale_mode == "spread_kernel":
            Q_s = np.sort(Q, axis=1) if Q.shape[1] > 1 else Q
            w_meds = np.array(
                [max(float(np.median(np.maximum(Q_s[:, int(hi_idx[k])] - Q_s[:, int(lo_idx[k])], 0.0))), 1e-12) for k in range(m)],
                dtype=np.float64,
            )
            S_cal = self._pooled_spread(Q_s, lo_idx, hi_idx, w_meds)
            S_sorted = np.sort(S_cal)
            is_const = float(np.ptp(S_cal)) < 1e-10
            u_cal = np.searchsorted(S_sorted, S_cal, side="right") / max(n, 1)
            u_grid = np.linspace(0.0, 1.0, 21)
            bw = self._kernel_bandwidth
            rho = self._scale_rho
            q_lo_tbl = np.empty((m, u_grid.size), dtype=np.float64)
            q_hi_tbl = np.empty((m, u_grid.size), dtype=np.float64)
            lo_s = np.empty((m, n), dtype=np.float64)
            hi_s = np.empty((m, n), dtype=np.float64)
            both_s = np.empty((m, n), dtype=np.float64)
            corr_lo = np.empty(m, dtype=np.float64)
            corr_hi = np.empty(m, dtype=np.float64)
            for k, a in enumerate(self._alpha_list):
                li, hi = int(lo_idx[k]), int(hi_idx[k])
                sc = w_meds[k] * np.maximum((1.0 - rho) + rho * S_cal, 1e-4)
                lo_k = (Q_s[:, li] - yv) / sc
                hi_k = (yv - Q_s[:, hi]) / sc
                both_k = np.maximum(lo_k, hi_k)
                lo_s[k], hi_s[k], both_s[k] = lo_k, hi_k, both_k
                scale_rhos[k] = rho
                scale_w_med[k] = w_meds[k]
                if is_const:
                    if self.symmetric:
                        c = conformal_quantile(both_k, a)
                        q_lo_tbl[k, :] = c
                        q_hi_tbl[k, :] = c
                    else:
                        q_lo_tbl[k, :] = conformal_quantile(lo_k, a / 2.0)
                        q_hi_tbl[k, :] = conformal_quantile(hi_k, a / 2.0)
                else:
                    for g_i, ug in enumerate(u_grid):
                        wt = np.exp(-0.5 * ((u_cal - ug) / bw) ** 2)
                        if self.symmetric:
                            c = self._weighted_conformal_quantile(both_k, wt, a)
                            q_lo_tbl[k, g_i] = c
                            q_hi_tbl[k, g_i] = c
                        else:
                            q_lo_tbl[k, g_i] = self._weighted_conformal_quantile(lo_k, wt, a / 2.0)
                            q_hi_tbl[k, g_i] = self._weighted_conformal_quantile(hi_k, wt, a / 2.0)
                corr_lo[k] = float(np.median(q_lo_tbl[k]))
                corr_hi[k] = float(np.median(q_hi_tbl[k]))
            paired = set(lo_idx.tolist()) | set(hi_idx.tolist())
            extra_shifts = {}
            for c_idx in range(levels.size):
                if c_idx not in paired:
                    tau = float(levels[c_idx])
                    extra_shifts[c_idx] = conformal_quantile(yv - Q_s[:, c_idx], 1.0 - tau)
            self.spread_w_med_ = w_meds
            self._kernel_state = {
                "S_sorted": S_sorted,
                "u_grid": u_grid,
                "q_lo_tbl": q_lo_tbl,
                "q_hi_tbl": q_hi_tbl,
                "w_meds": w_meds,
                "rho": rho,
                "is_const": is_const,
            }
        elif self._n_spread_bins > 1:
            Q_s = np.sort(Q, axis=1) if Q.shape[1] > 1 else Q
            if Q_ext_tune is not None:
                Q_tune, y_tune = Q_ext_tune, y_ext_tune
                Q_cal2, y_cal2 = Q_s, yv
            else:
                use_split = self.scale_mode == "adaptive" and n >= max(30, 15 * self._n_spread_bins)
                if use_split:
                    n_tune = min(max(int(round(n * self._tune_frac)), 12), n - max(15, 5 * self._n_spread_bins))
                    Q_tune, y_tune = Q_s[:n_tune], yv[:n_tune]
                    Q_cal2, y_cal2 = Q_s[n_tune:], yv[n_tune:]
                else:
                    Q_tune, y_tune = Q_s, yv
                    Q_cal2, y_cal2 = Q_s, yv

            w_meds_pool = np.array(
                [max(float(np.median(np.maximum(Q_tune[:, int(hi_idx[k])] - Q_tune[:, int(lo_idx[k])], 0.0))), 1e-12) for k in range(m)],
                dtype=np.float64,
            )
            S_tune = self._pooled_spread(Q_tune, lo_idx, hi_idx, w_meds_pool)
            S_cal2 = self._pooled_spread(Q_cal2, lo_idx, hi_idx, w_meds_pool)
            is_const = float(np.ptp(S_tune)) < 1e-10
            B = 1 if is_const else self._n_spread_bins
            cuts = np.quantile(S_tune, np.linspace(0.0, 1.0, B + 1)[1:-1]) if B > 1 else np.array([], dtype=np.float64)
            bt = np.zeros(Q_tune.shape[0], dtype=np.int64) if B == 1 else np.digitize(S_tune, cuts)
            bc = np.zeros(Q_cal2.shape[0], dtype=np.int64) if B == 1 else np.digitize(S_cal2, cuts)

            bin_params = []
            for b in range(B):
                mt = bt == b
                mc = bc == b
                Qt_b, yt_b = (Q_tune[mt], y_tune[mt]) if int(mt.sum()) >= 12 else (Q_tune, y_tune)
                if self.strict_mondrian:
                    Qc_b, yc_b = Q_cal2[mc], y_cal2[mc]
                else:
                    Qc_b, yc_b = (Q_cal2[mc], y_cal2[mc]) if int(mc.sum()) >= 20 else (Q_cal2, y_cal2)
                bp = self._calibrate_stratum(Qt_b, yt_b, Qc_b, yc_b, lo_idx, hi_idx, levels)
                bin_params.append(bp)

            self.spread_cuts_ = cuts
            self.spread_w_med_ = w_meds_pool
            self._bin_params = bin_params
            # Aggregate summary attributes across bins for inspection/compatibility
            corr_lo = np.mean([bp["corr_lo"] for bp in bin_params], axis=0)
            corr_hi = np.mean([bp["corr_hi"] for bp in bin_params], axis=0)
            scale_rhos = np.mean([bp["scale_rhos"] for bp in bin_params], axis=0)
            scale_w_med = w_meds_pool
            extra_shifts = bin_params[0]["extra_shifts"]
            non_empty_lo = [bp["lo_s"] for bp in bin_params if bp["lo_s"].shape[1] > 0]
            non_empty_hi = [bp["hi_s"] for bp in bin_params if bp["hi_s"].shape[1] > 0]
            non_empty_both = [bp["both_s"] for bp in bin_params if bp["both_s"].shape[1] > 0]
            lo_s = np.concatenate(non_empty_lo, axis=1) if non_empty_lo else np.empty((m, 0), dtype=np.float64)
            hi_s = np.concatenate(non_empty_hi, axis=1) if non_empty_hi else np.empty((m, 0), dtype=np.float64)
            both_s = np.concatenate(non_empty_both, axis=1) if non_empty_both else np.empty((m, 0), dtype=np.float64)
        else:
            Q_s = np.sort(Q, axis=1) if Q.shape[1] > 1 else Q
            if Q_ext_tune is not None:
                Q_tune, y_tune = Q_ext_tune, y_ext_tune
                Q_cal2, y_cal2 = Q_s, yv
            else:
                use_split = self.scale_mode == "adaptive" and n >= 20
                if use_split:
                    n_tune = min(max(int(round(n * self._tune_frac)), 8), n - 10)
                    Q_tune, y_tune = Q_s[:n_tune], yv[:n_tune]
                    Q_cal2, y_cal2 = Q_s[n_tune:], yv[n_tune:]
                else:
                    Q_tune, y_tune = Q_s, yv
                    Q_cal2, y_cal2 = Q_s, yv
            bp = self._calibrate_stratum(Q_tune, y_tune, Q_cal2, y_cal2, lo_idx, hi_idx, levels)
            corr_lo = bp["corr_lo"]
            corr_hi = bp["corr_hi"]
            scale_rhos = bp["scale_rhos"]
            scale_w_med = bp["scale_w_med"]
            extra_shifts = bp["extra_shifts"]
            lo_s = bp["lo_s"]
            hi_s = bp["hi_s"]
            both_s = bp["both_s"]

        self.quantile_levels_ = levels
        self._lo_idx = lo_idx
        self._hi_idx = hi_idx
        self._lo_scores = lo_s.T
        self._hi_scores = hi_s.T
        self.calibration_scores_ = both_s.T
        self._corr_lo = corr_lo
        self._corr_hi = corr_hi
        self._extra_shifts = extra_shifts
        self.scale_rhos_ = scale_rhos
        self.scale_w_med_ = scale_w_med
        return self

    @staticmethod
    def _pooled_spread(Q_s: np.ndarray, lo_idx: np.ndarray, hi_idx: np.ndarray, w_meds: np.ndarray) -> np.ndarray:
        m = lo_idx.size
        acc = np.zeros(Q_s.shape[0], dtype=np.float64)
        for k in range(m):
            w = np.maximum(Q_s[:, int(hi_idx[k])] - Q_s[:, int(lo_idx[k])], 0.0)
            acc += w / w_meds[k]
        return acc / max(m, 1)

    @staticmethod
    def _weighted_conformal_quantile(scores: np.ndarray, weights: np.ndarray, alpha: float) -> float:
        order = np.argsort(scores, kind="mergesort")
        s_ord = scores[order]
        w_ord = weights[order]
        total = float(np.sum(w_ord)) + 1.0
        cdf = np.cumsum(w_ord) / total
        idx = int(np.searchsorted(cdf, 1.0 - alpha, side="left"))
        idx = min(max(idx, 0), s_ord.size - 1)
        return float(s_ord[idx])

    @staticmethod
    def _median_col(levels: np.ndarray) -> int | None:
        idx = int(np.argmin(np.abs(levels - 0.5)))
        return idx if abs(float(levels[idx]) - 0.5) <= 1e-6 else None

    def _calibrate_stratum(
        self,
        Q_tune: np.ndarray,
        y_tune: np.ndarray,
        Q_cal2: np.ndarray,
        y_cal2: np.ndarray,
        lo_idx: np.ndarray,
        hi_idx: np.ndarray,
        levels: np.ndarray,
    ) -> dict:
        m = len(self._alpha_list)
        n_cal2 = Q_cal2.shape[0]
        lo_s = np.empty((m, n_cal2), dtype=np.float64)
        hi_s = np.empty((m, n_cal2), dtype=np.float64)
        both_s = np.empty((m, n_cal2), dtype=np.float64)
        corr_lo = np.empty(m, dtype=np.float64)
        corr_hi = np.empty(m, dtype=np.float64)
        scale_rhos = np.zeros(m, dtype=np.float64)
        scale_w_med = np.ones(m, dtype=np.float64)
        med_col = self._median_col(levels)

        for k, a in enumerate(self._alpha_list):
            li, hi = int(lo_idx[k]), int(hi_idx[k])
            w_tune = np.maximum(Q_tune[:, hi] - Q_tune[:, li], 0.0)
            w_cal2 = np.maximum(Q_cal2[:, hi] - Q_cal2[:, li], 0.0)
            wm = max(float(np.median(w_tune)), 1e-12)
            eps_k = max(1e-4 * wm, 1e-12)
            scale_w_med[k] = wm

            if self.scale_mode == "additive":
                scale_rhos[k] = 0.0
                sc_lo = np.ones(n_cal2, dtype=np.float64)
                sc_hi = sc_lo
            elif self.scale_mode == "multiplicative":
                scale_rhos[k] = 1.0
                sc_lo = np.maximum(w_cal2, eps_k)
                sc_hi = sc_lo
            elif self.scale_mode == "cqr_m":
                scale_rhos[k] = 1.0
                q_med = Q_cal2[:, med_col] if med_col is not None else 0.5 * (Q_cal2[:, li] + Q_cal2[:, hi])
                sc_lo = np.maximum(q_med - Q_cal2[:, li], eps_k)
                sc_hi = np.maximum(Q_cal2[:, hi] - q_med, eps_k)
            elif self.scale_mode == "soft_fixed":
                rho = self._scale_rho
                scale_rhos[k] = rho
                sc_lo = np.maximum((1.0 - rho) * wm + rho * w_cal2, eps_k)
                sc_hi = sc_lo
            else:
                nt = Q_tune.shape[0]
                half = max(nt // 2, 1)
                best_rho = self._rho_grid[0]
                best_is = float("inf")
                if nt >= 4:
                    ql_t, qh_t = Q_tune[:, li], Q_tune[:, hi]
                    for rho in self._rho_grid:
                        sc_t = np.maximum((1.0 - rho) * wm + rho * w_tune, eps_k)
                        tot_is = 0.0
                        for s_fit, s_val in ((slice(0, half), slice(half, nt)), (slice(half, nt), slice(0, half))):
                            if self.symmetric:
                                e_fit = np.maximum(ql_t[s_fit] - y_tune[s_fit], y_tune[s_fit] - qh_t[s_fit]) / sc_t[s_fit]
                                qf = conformal_quantile(e_fit, a)
                                lo_v = ql_t[s_val] - qf * sc_t[s_val]
                                hi_v = qh_t[s_val] + qf * sc_t[s_val]
                            else:
                                q_lo_f = conformal_quantile((ql_t[s_fit] - y_tune[s_fit]) / sc_t[s_fit], a / 2.0)
                                q_hi_f = conformal_quantile((y_tune[s_fit] - qh_t[s_fit]) / sc_t[s_fit], a / 2.0)
                                lo_v = ql_t[s_val] - q_lo_f * sc_t[s_val]
                                hi_v = qh_t[s_val] + q_hi_f * sc_t[s_val]
                            isc = (
                                (hi_v - lo_v)
                                + (2.0 / a) * np.maximum(lo_v - y_tune[s_val], 0.0)
                                + (2.0 / a) * np.maximum(y_tune[s_val] - hi_v, 0.0)
                            )
                            tot_is += float(np.mean(isc))
                        if tot_is < best_is:
                            best_is = tot_is
                            best_rho = rho
                scale_rhos[k] = best_rho
                sc_lo = np.maximum((1.0 - best_rho) * wm + best_rho * w_cal2, eps_k)
                sc_hi = sc_lo

            if n_cal2 == 0:
                corr_lo[k] = float("inf")
                corr_hi[k] = float("inf")
            else:
                lo_k = (Q_cal2[:, li] - y_cal2) / sc_lo
                hi_k = (y_cal2 - Q_cal2[:, hi]) / sc_hi
                both_k = np.maximum(lo_k, hi_k)
                lo_s[k] = lo_k
                hi_s[k] = hi_k
                both_s[k] = both_k
                if self.symmetric:
                    c = conformal_quantile(both_k, a)
                    corr_lo[k] = c
                    corr_hi[k] = c
                else:
                    corr_lo[k] = conformal_quantile(lo_k, a / 2.0)
                    corr_hi[k] = conformal_quantile(hi_k, a / 2.0)

        paired = set(lo_idx.tolist()) | set(hi_idx.tolist())
        extra_shifts: dict[int, float] = {}
        for c_idx in range(levels.size):
            if c_idx not in paired:
                tau = float(levels[c_idx])
                extra_shifts[c_idx] = 0.0 if n_cal2 == 0 else conformal_quantile(y_cal2 - Q_cal2[:, c_idx], 1.0 - tau)

        return {
            "corr_lo": corr_lo,
            "corr_hi": corr_hi,
            "scale_rhos": scale_rhos,
            "scale_w_med": scale_w_med,
            "extra_shifts": extra_shifts,
            "lo_s": lo_s,
            "hi_s": hi_s,
            "both_s": both_s,
        }

    def corrections(self) -> dict[float, tuple[float, float]]:
        """Mapping ``{alpha_k: (lower_correction, upper_correction)}`` for every
        calibrated miscoverage level."""
        if self.calibration_scores_ is None:
            raise RuntimeError("Call calibrate() first.")
        return {
            float(a): (float(self._corr_lo[k]), float(self._corr_hi[k]))
            for k, a in enumerate(self._alpha_list)
        }

    def _apply_monotonicity(self, out_q: np.ndarray) -> None:
        """Enforce non-crossing monotonicity in-place on ``out_q``."""
        K = out_q.shape[1]
        if not self.enforce_monotonicity or K <= 1:
            return
        if self.monotonicity_mode == "rearrange":
            out_q.sort(axis=1)
            return
        # Outward nested-interval envelope: strictly contains every calibrated interval [a_k, b_k]
        m = len(self._alpha_list)
        if m == 0:
            out_q.sort(axis=1)
            return
        nested_order = np.argsort(np.asarray(self._alpha_list, dtype=np.float64))[::-1]
        k0 = int(nested_order[0])
        cur_lo = out_q[:, int(self._lo_idx[k0])]
        cur_hi = out_q[:, int(self._hi_idx[k0])]
        for idx in nested_order[1:]:
            kj = int(idx)
            li = int(self._lo_idx[kj])
            hi = int(self._hi_idx[kj])
            cur_lo = np.minimum(out_q[:, li], cur_lo)
            cur_hi = np.maximum(out_q[:, hi], cur_hi)
            out_q[:, li] = cur_lo
            out_q[:, hi] = cur_hi
        # Clamp any extra unpaired columns (e.g., 0.5 median) into their enclosing paired bounds
        paired = set(int(i) for i in self._lo_idx) | set(int(i) for i in self._hi_idx)
        if len(paired) < K:
            paired_sorted = sorted(paired)
            c = 0
            while c < K:
                if c in paired:
                    c += 1
                    continue
                c_end = c
                while c_end < K and c_end not in paired:
                    c_end += 1
                left_cols = [p for p in paired_sorted if p < c]
                right_cols = [p for p in paired_sorted if p >= c_end]
                lo_b = out_q[:, left_cols[-1]] if left_cols else None
                hi_b = out_q[:, right_cols[0]] if right_cols else None
                seg = out_q[:, c:c_end]
                if lo_b is not None:
                    seg = np.maximum(seg, lo_b[:, None])
                if hi_b is not None:
                    seg = np.minimum(seg, hi_b[:, None])
                if c_end - c > 1:
                    seg.sort(axis=1)
                out_q[:, c:c_end] = seg
                c = c_end

    def predict_quantiles(self, X=None, *, multiquantiles=None, quantiles=None) -> np.ndarray:
        """Calibrated quantile matrix of shape ``(n_samples, Q)`` ordered by
        ``self.quantile_levels_``, ready for CRPS, pinball loss, or WIS."""
        if self.calibration_scores_ is None:
            raise RuntimeError("Call calibrate() first.")
        Q, _ = self._extract_matrix(X, multiquantiles, quantiles)
        n, K = Q.shape
        out_q = np.empty((n, K), dtype=np.float64)
        if self.scale_mode == "additive" and self._n_spread_bins == 1 and HAVE_NUMBA and n * K >= 10_000 and not self._extra_shifts:
            nested_order = np.argsort(np.asarray(self._alpha_list, dtype=np.float64))[::-1].astype(np.int64)
            _mq_cqr_quantiles_nb(
                Q,
                self._lo_idx,
                self._hi_idx,
                self._corr_lo,
                self._corr_hi,
                out_q,
                self.enforce_monotonicity,
                self.monotonicity_mode == "envelope",
                nested_order,
            )
            return out_q

        if self._kernel_state is not None:
            Q_base = np.sort(Q, axis=1) if K > 1 else Q
            ks = self._kernel_state
            S_te = self._pooled_spread(Q_base, self._lo_idx, self._hi_idx, ks["w_meds"])
            u_te = np.searchsorted(ks["S_sorted"], S_te, side="right") / max(ks["S_sorted"].size, 1)
            out_q[:] = Q_base
            for c_idx, shift in self._extra_shifts.items():
                out_q[:, c_idx] = Q_base[:, c_idx] + shift
            rho = ks["rho"]
            for k in range(len(self._alpha_list)):
                li, hi = int(self._lo_idx[k]), int(self._hi_idx[k])
                sc = ks["w_meds"][k] * np.maximum((1.0 - rho) + rho * S_te, 1e-4)
                ql = np.interp(u_te, ks["u_grid"], ks["q_lo_tbl"][k])
                qh = np.interp(u_te, ks["u_grid"], ks["q_hi_tbl"][k])
                a = Q_base[:, li] - ql * sc
                b = Q_base[:, hi] + qh * sc
                crossed = a > b
                if np.any(crossed):
                    mid = 0.5 * (a + b)
                    a = np.where(crossed, mid, a)
                    b = np.where(crossed, mid, b)
                out_q[:, li] = a
                out_q[:, hi] = b
            self._apply_monotonicity(out_q)
            return out_q

        if self._bin_params is not None:
            Q_base = np.sort(Q, axis=1) if K > 1 else Q
            B = len(self._bin_params)
            if B == 1:
                bins = np.zeros(n, dtype=np.int64)
            else:
                S_te = self._pooled_spread(Q_base, self._lo_idx, self._hi_idx, self.spread_w_med_)
                bins = np.digitize(S_te, self.spread_cuts_)
            out_q[:] = Q_base
            for b_idx, bp in enumerate(self._bin_params):
                mask = bins == b_idx
                if not np.any(mask):
                    continue
                Qb = Q_base[mask]
                ob = Qb.copy()
                for c_idx, shift in bp["extra_shifts"].items():
                    ob[:, c_idx] = Qb[:, c_idx] + shift
                med_col = self._median_col(self.quantile_levels_)
                for k in range(len(self._alpha_list)):
                    li, hi = int(self._lo_idx[k]), int(self._hi_idx[k])
                    if self.scale_mode == "additive":
                        a = Qb[:, li] - bp["corr_lo"][k]
                        b = Qb[:, hi] + bp["corr_hi"][k]
                    elif self.scale_mode == "cqr_m":
                        wm = float(bp["scale_w_med"][k])
                        eps_k = max(1e-4 * wm, 1e-12)
                        q_med = Qb[:, med_col] if med_col is not None else 0.5 * (Qb[:, li] + Qb[:, hi])
                        sc_lo = np.maximum(q_med - Qb[:, li], eps_k)
                        sc_hi = np.maximum(Qb[:, hi] - q_med, eps_k)
                        a = Qb[:, li] - bp["corr_lo"][k] * sc_lo
                        b = Qb[:, hi] + bp["corr_hi"][k] * sc_hi
                    else:
                        w = np.maximum(Qb[:, hi] - Qb[:, li], 0.0)
                        wm = float(bp["scale_w_med"][k])
                        eps_k = max(1e-4 * wm, 1e-12)
                        if self.scale_mode == "multiplicative":
                            sc = np.maximum(w, eps_k)
                        else:
                            rho = float(bp["scale_rhos"][k])
                            sc = np.maximum((1.0 - rho) * wm + rho * w, eps_k)
                        a = Qb[:, li] - bp["corr_lo"][k] * sc
                        b = Qb[:, hi] + bp["corr_hi"][k] * sc
                    crossed = a > b
                    if np.any(crossed):
                        mid = 0.5 * (a + b)
                        a = np.where(crossed, mid, a)
                        b = np.where(crossed, mid, b)
                    ob[:, li] = a
                    ob[:, hi] = b
                out_q[mask] = ob
            self._apply_monotonicity(out_q)
            return out_q

        Q_base = Q if self.scale_mode == "additive" else (np.sort(Q, axis=1) if K > 1 else Q)
        out_q[:] = Q_base
        for c_idx, shift in self._extra_shifts.items():
            out_q[:, c_idx] = Q_base[:, c_idx] + shift
        med_col = self._median_col(self.quantile_levels_)
        for k in range(len(self._alpha_list)):
            li, hi = int(self._lo_idx[k]), int(self._hi_idx[k])
            if self.scale_mode == "additive":
                a = Q_base[:, li] - self._corr_lo[k]
                b = Q_base[:, hi] + self._corr_hi[k]
            elif self.scale_mode == "cqr_m":
                wm = float(self.scale_w_med_[k])
                eps_k = max(1e-4 * wm, 1e-12)
                q_med = Q_base[:, med_col] if med_col is not None else 0.5 * (Q_base[:, li] + Q_base[:, hi])
                sc_lo = np.maximum(q_med - Q_base[:, li], eps_k)
                sc_hi = np.maximum(Q_base[:, hi] - q_med, eps_k)
                a = Q_base[:, li] - self._corr_lo[k] * sc_lo
                b = Q_base[:, hi] + self._corr_hi[k] * sc_hi
            else:
                w = np.maximum(Q_base[:, hi] - Q_base[:, li], 0.0)
                wm = float(self.scale_w_med_[k])
                eps_k = max(1e-4 * wm, 1e-12)
                if self.scale_mode == "multiplicative":
                    sc = np.maximum(w, eps_k)
                else:
                    rho = float(self.scale_rhos_[k])
                    sc = np.maximum((1.0 - rho) * wm + rho * w, eps_k)
                a = Q_base[:, li] - self._corr_lo[k] * sc
                b = Q_base[:, hi] + self._corr_hi[k] * sc
            crossed = a > b
            if np.any(crossed):
                mid = 0.5 * (a + b)
                a = np.where(crossed, mid, a)
                b = np.where(crossed, mid, b)
            out_q[:, li] = a
            out_q[:, hi] = b
        self._apply_monotonicity(out_q)
        return out_q

    def predict_interval(
        self,
        X=None,
        *,
        multiquantiles=None,
        quantiles=None,
        as_dict: bool = False,
    ):
        """Calibrated prediction intervals for all miscoverage levels at once.

        Returns
        -------
        intervals : ndarray of shape (n_samples, 2, n_levels) or dict[float, ndarray]
            When ``as_dict=False`` (default), returns an array of shape
            ``(n_samples, 2, len(alpha))`` (or ``(n_samples, 2)`` if ``alpha``
            was a single float). When ``as_dict=True``, returns
            ``{alpha_k: ndarray of shape (n_samples, 2)}``.
        """
        Q_cal = self.predict_quantiles(X, multiquantiles=multiquantiles, quantiles=quantiles)
        m = len(self._alpha_list)
        if as_dict:
            return {
                float(a): np.column_stack([Q_cal[:, int(self._lo_idx[k])], Q_cal[:, int(self._hi_idx[k])]])
                for k, a in enumerate(self._alpha_list)
            }
        if np.isscalar(self.alpha):
            return np.column_stack([Q_cal[:, int(self._lo_idx[0])], Q_cal[:, int(self._hi_idx[0])]])
        out = np.empty((Q_cal.shape[0], 2, m), dtype=np.float64)
        for k in range(m):
            out[:, 0, k] = Q_cal[:, int(self._lo_idx[k])]
            out[:, 1, k] = Q_cal[:, int(self._hi_idx[k])]
        return out
