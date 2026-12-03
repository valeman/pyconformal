"""Split conformal predictive systems: full predictive distributions for regression.

References
----------
Vovk, Shen, Manokhin and Xie (2019). Nonparametric predictive distributions
based on conformal prediction. Machine Learning 108.

Vovk, Petej, Nouretdinov, Manokhin and Gammerman (2020). Computationally
efficient versions of conformal predictive distributions. Neurocomputing 397.

Jonkers, Van Wallendael, Duchateau and Van Hoecke (2024). Conformal predictive
systems under covariate shift. COPA, PMLR 230 (the weighted version).
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from pyconformal._base import _Conformal
from pyconformal._quantile import _check_alpha
from pyconformal._search import search

__all__ = ["ConformalPredictiveSystem"]


def _rank(n: int, q: float, side: str) -> int:
    """floor or ceil of q * (n + 1), in exact rational arithmetic."""
    x = (n + 1) * Fraction(repr(float(q)))
    return math.floor(x) if side == "lower" else math.ceil(x)


class _Scores:
    """Sorted calibration scores of one group, with what CRPS needs."""

    def __init__(self, a, w=None):
        if w is None:
            self.a = np.sort(a)
        else:
            keep = w > 0                                  # a point of weight zero carries no mass
            if not np.any(keep):
                raise ValueError("All calibration weights (of a group) are zero.")
            order = np.argsort(a[keep], kind="stable")
            self.a = a[keep][order]
            w = w[keep][order]
        n = self.a.size
        self.n = n
        # Sums are taken around a central score, so that adding a large
        # constant to every score (and to the outcome) changes nothing:
        # without it, prefix sums of values near 1e14 lose all the digits
        # that the CRPS depends on.
        self.centre = float(self.a[n // 2])
        self.prefix = np.concatenate([[0.0], np.cumsum(self.a - self.centre)])
        # run_end[i]: index just past the run of equal scores containing i
        ends = np.flatnonzero(self.a[1:] != self.a[:-1]) + 1
        ends = np.concatenate([ends, [n]])
        starts = np.concatenate([[0], ends[:-1]])
        self.run_end = np.repeat(ends, ends - starts)
        # Mean absolute difference between two scores (Gini mean difference),
        # from the gaps between consecutive scores: every term is >= 0, so
        # nothing cancels. Gap k separates k scores from the other n - k.
        k = np.arange(1, n)
        self.gmd = 2.0 * float(np.dot(np.diff(self.a), k * (n - k.astype(float)))) / (n * n)
        self.cw = None
        if w is not None:
            # cw[j]: total weight of the j smallest scores, j = 0 .. n (not normalised: the
            # normalising constant includes the weight of the test point and so differs per point)
            self.cw = np.concatenate([[0.0], np.cumsum(w)])
            p = w / self.cw[-1]
            self.pc = np.concatenate([[0.0], np.cumsum(p)])            # mass of the j smallest, for CRPS
            self.prefix = np.concatenate([[0.0], np.cumsum(p * (self.a - self.centre))])
            self.gmd = 2.0 * float(np.dot(np.diff(self.a), self.pc[1:-1] * (1.0 - self.pc[1:-1])))


class ConformalPredictiveSystem(_Conformal):
    """Split conformal predictive system.

    Turns point predictions into predictive distributions. With calibration
    scores ``a_i = (y_i - y_pred_i) / sigma_i`` sorted in increasing order,
    the distribution for a test point has support

        C_i = y_pred + sigma * a_(i),   i = 1 .. n,

    and its distribution function, for a threshold ``y`` and ``tau`` in
    [0, 1], is

        Q(y, tau) = (#{C_i < y} + tau * (#{C_i = y} + 1)) / (n + 1).

    If the calibration and test data are exchangeable and ``tau`` is uniform
    on [0, 1], ``Q(y_true, tau)`` is uniform on [0, 1]: the distributions are
    calibrated in probability. Intervals between a lower ``alpha / 2`` and a
    higher ``1 - alpha / 2`` quantile cover with probability at least
    ``1 - alpha``.

    Three variants, chosen by what is passed to ``calibrate``:

    * standard: neither ``sigma`` nor ``groups``;
    * normalized: ``sigma`` gives a positive difficulty estimate per sample,
      so harder samples get wider distributions;
    * Mondrian: ``groups`` gives a category per sample, and each category is
      calibrated separately.

    Weights. ``calibrate(..., weights=w)`` gives each calibration point a
    non-negative weight, and every ``predict_*`` call then needs the weight
    of each test point (``weights=``). With total calibration weight ``W``
    and test weight ``w`` the distribution function becomes

        Q(y, tau) = (sum of w_i over C_i < y
                     + tau * (sum of w_i over C_i = y  +  w)) / (W + w),

    which is the predictive system of Jonkers et al. (2024). If the weights
    are the likelihood ratio between the test and the calibration
    distribution of the features (covariate shift), ``Q(y_true, tau)`` is
    again uniform and the intervals keep their coverage. With estimated
    weights this holds approximately; with any other weights (similarity,
    recency) there is no guarantee. Equal weights give the unweighted
    system. Weighted ranks are computed in floating point with a relative
    tolerance of 1e-12, not in exact arithmetic.

    Works from predictions (``calibrate(y_pred=..., y=...)``, then
    ``predict_*(y_pred=...)``) or from a model (``ConformalPredictiveSystem(
    model)``, then ``calibrate(X_cal, y_cal)`` and ``predict_*(X)``).

    Parameters
    ----------
    estimator : object or None
        A regressor with ``predict``. None when working from predictions.
    alpha : float, default=0.1
        Default miscoverage level for ``predict_interval``.
    """

    _calibration_attrs = ("_groups",)

    def __init__(self, estimator=None, alpha: float = 0.1):
        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        self._groups = None

    # ------------------------------------------------------------------ fit

    @staticmethod
    def _sigma(sigma, n, name):
        if sigma is None:
            return None
        s = np.asarray(sigma, dtype=float).ravel()
        if s.shape[0] != n:
            raise ValueError(f"{name} has the wrong length.")
        if not np.all(np.isfinite(s)) or np.any(s <= 0):
            raise ValueError(f"{name} must be finite and strictly positive.")
        return s

    @staticmethod
    def _w(weights, n, name):
        w = np.asarray(weights, dtype=float)
        w = np.full(n, float(w)) if w.ndim == 0 else w.ravel()
        if w.shape[0] != n:
            raise ValueError(f"{name} has the wrong length.")
        if not np.all(np.isfinite(w)) or np.any(w < 0):
            raise ValueError(f"{name} must be finite and non-negative.")
        return w

    def calibrate(self, X=None, y=None, *, y_pred=None, sigma=None, groups=None, weights=None):
        """Calibrate on data not used to train the model. ``weights``: one
        non-negative weight per calibration point (see the class notes)."""
        if y is None:
            raise TypeError("calibrate() needs the outcomes y.")
        sigma_cal, groups_cal = sigma, groups
        y = np.asarray(y, dtype=float).ravel()
        p = self._output(X, y_pred).ravel()
        if y.shape != p.shape:
            raise ValueError("Predictions and y have different lengths.")
        if y.size == 0:
            raise ValueError("The calibration set is empty.")
        if not (np.all(np.isfinite(y)) and np.all(np.isfinite(p))):
            raise ValueError("Predictions and y must be finite.")
        s = self._sigma(sigma_cal, y.size, "sigma")
        a = (y - p) if s is None else (y - p) / s
        w = None if weights is None else self._w(weights, y.size, "weights")
        if w is not None and not np.any(w > 0):
            raise ValueError("All calibration weights are zero.")
        if groups_cal is None:
            keys = None
            groups_map = {None: _Scores(a, w)}
        else:
            g = np.asarray(groups_cal).ravel()
            if g.shape[0] != y.size:
                raise ValueError("groups has the wrong length.")
            keys = np.unique(g)
            groups_map = {k: _Scores(a[g == k], None if w is None else w[g == k]) for k in keys.tolist()}
        self.normalized_ = s is not None
        self.mondrian_ = groups_cal is not None
        self.weighted_ = w is not None
        if keys is not None:
            self._keys = keys
        self._groups = groups_map
        return self

    # ------------------------------------------------------------- plumbing

    def _test_weights(self, weights, n):
        """Weight of each test point, or None for an unweighted system."""
        if not getattr(self, "weighted_", False):
            if weights is not None:
                raise ValueError("This system was calibrated without weights; do not pass weights.")
            return None
        if weights is None:
            raise ValueError("This system was calibrated with weights; pass the weight of each test point.")
        return self._w(weights, n, "weights")

    def _prepare(self, X, y_pred, sigma, groups):
        if self._groups is None:
            raise RuntimeError("Call calibrate() first.")
        p = self._output(X, y_pred).ravel()
        if self.normalized_ and sigma is None:
            raise ValueError("This system was calibrated with sigma; pass sigma.")
        if not self.normalized_ and sigma is not None:
            raise ValueError("This system was calibrated without sigma; do not pass sigma.")
        s = self._sigma(sigma, p.size, "sigma")
        if self.mondrian_:
            if groups is None:
                raise ValueError("This system was calibrated with groups; pass groups.")
            g = np.asarray(groups).ravel()
            if g.shape[0] != p.size:
                raise ValueError("groups has the wrong length.")
            # Code each sample by its calibration group (one search in a short
            # sorted key list), then bring equal codes together with one
            # stable sort of small integers.
            keys = self._keys
            try:
                codes = np.searchsorted(keys, g)
                seen = keys[np.minimum(codes, keys.shape[0] - 1)] == g
            except TypeError:
                seen = np.zeros(g.shape[0], dtype=bool)
            if not np.all(seen):
                bad = np.asarray(g)[~np.asarray(seen)][0]
                raise ValueError(f"Group {bad!r} was not seen in calibration.")
            small = np.int16 if keys.shape[0] < 32_000 else np.int64
            order = np.argsort(codes.astype(small), kind="stable")
            bounds = np.concatenate([[0], np.cumsum(np.bincount(codes, minlength=keys.shape[0]))])
            parts = [
                (self._groups[k], order[bounds[j] : bounds[j + 1]])
                for j, k in enumerate(keys.tolist())
                if bounds[j + 1] > bounds[j]
            ]
        else:
            if groups is not None:
                raise ValueError("This system was calibrated without groups; do not pass groups.")
            parts = [(self._groups[None], slice(None))]
        return p, (np.ones(p.size) if s is None else s), parts

    # ------------------------------------------------------------ quantiles

    def predict_quantile(self, X=None, q=0.5, *, y_pred=None, sigma=None, groups=None, weights=None, side="higher"):
        """Quantiles of the predictive distributions.

        ``side="lower"`` returns ``C_(floor(q (n + 1)))`` and ``side="higher"``
        returns ``C_(ceil(q (n + 1)))``, with ``C_(0) = -inf`` and
        ``C_(n + 1) = +inf``. The two differ by at most one calibration score;
        use "lower" for lower bounds and "higher" for upper bounds to keep the
        coverage guarantee.

        With weights the ranks become weighted: "higher" is the smallest
        support point with weight at or below it of at least ``q (W + w)``,
        and "lower" the largest one with weight at or above it of at least
        ``(1 - q) (W + w)``.

        Returns an array of shape (n_samples, n_quantiles), or (n_samples,)
        when ``q`` is a single number.
        """
        if side not in ("lower", "higher"):
            raise ValueError("side must be 'lower' or 'higher'.")
        scalar = np.isscalar(q)
        qs = np.atleast_1d(np.asarray(q, dtype=float))
        if np.any(qs < 0) or np.any(qs > 1) or not np.all(np.isfinite(qs)):
            raise ValueError("q must be between 0 and 1.")
        p, s, parts = self._prepare(X, y_pred, sigma, groups)
        wt = self._test_weights(weights, p.size)
        out = np.empty((p.size, qs.size))
        for sc, rows in parts:
            if wt is not None:
                tot = sc.cw[-1] + wt[rows]                             # W + w, one per test point
                t = qs[None, :] * tot[:, None]; tol = 1e-12 * tot[:, None]
                if side == "higher":                                   # smallest k with cw[k] >= q (W + w)
                    k = np.searchsorted(sc.cw, (t - tol).ravel(), "left").reshape(t.shape)
                else:                                                  # largest k with cw[k - 1] + w <= q (W + w)
                    k = np.searchsorted(sc.cw, (t - wt[rows][:, None] + tol).ravel(), "right").reshape(t.shape)
                ext = np.concatenate([[-np.inf], sc.a, [np.inf]])      # C_(0) and C_(n + 1)
                a_q = ext[k]
                with np.errstate(invalid="ignore"):
                    out[rows] = p[rows, None] + s[rows, None] * a_q
                continue
            # C_(0) = -inf and C_(n + 1) = +inf, read without copying the scores
            r = [_rank(sc.n, t, side) for t in qs]
            a_q = np.array([-np.inf if k <= 0 else (np.inf if k > sc.n else sc.a[k - 1]) for k in r])
            with np.errstate(invalid="ignore"):
                out[rows] = p[rows, None] + s[rows, None] * a_q[None, :]
        return out[:, 0] if scalar else out

    def predict_interval(self, X=None, alpha=None, *, y_pred=None, sigma=None, groups=None, weights=None):
        """Central prediction intervals of shape (n_samples, 2).

        Covers with probability at least ``1 - alpha``. A bound is infinite
        when the calibration set (of that group) has fewer than
        ``2 / alpha - 1`` points.
        """
        alphas, single = self._alphas(alpha)
        p = self._output(X, y_pred).ravel()  # call the model once
        kw = dict(y_pred=p, sigma=sigma, groups=groups, weights=weights)
        out = np.empty((p.size, 2, len(alphas)))
        out[:, 0, :] = self.predict_quantile(q=[a / 2.0 for a in alphas], side="lower", **kw)
        out[:, 1, :] = self.predict_quantile(q=[1.0 - a / 2.0 for a in alphas], side="higher", **kw)
        return out[:, :, 0] if single else out

    # ------------------------------------------------------------------ cdf

    def predict_cdf(self, X=None, y=None, *, y_pred=None, sigma=None, groups=None, weights=None, tau=0.5):
        """Value ``Q(y, tau)`` of each predictive distribution at ``y``.

        ``y`` is one threshold per sample, or a single number for all.
        ``tau`` is a number or an array in [0, 1]. Pass uniform random numbers
        to get exactly uniform values at the true outcomes; the default 0.5
        is the deterministic midpoint. A missing threshold (NaN) gives NaN;
        ``-inf`` and ``inf`` give the values at the two ends.
        """
        if y is None:
            raise TypeError("predict_cdf() needs the thresholds y.")
        p, s, parts = self._prepare(X, y_pred, sigma, groups)
        yv = np.broadcast_to(np.asarray(y, dtype=float), p.shape)
        tv = np.broadcast_to(np.asarray(tau, dtype=float), p.shape)
        if not np.all(np.isfinite(tv)) or np.any(tv < 0) or np.any(tv > 1):
            raise ValueError("tau must be between 0 and 1.")
        z = (yv - p) / s
        wt = self._test_weights(weights, p.size)
        out = np.empty(p.size)
        for sc, rows in parts:
            zz = z[rows]
            lt = search(sc.a, zz, "left")
            at = np.minimum(lt, sc.n - 1)
            if wt is not None:                                         # weights in place of counts
                hi = np.where(sc.a[at] == zz, sc.run_end[at], lt)
                with np.errstate(invalid="ignore", divide="ignore"):
                    out[rows] = (sc.cw[lt] + tv[rows] * (sc.cw[hi] - sc.cw[lt] + wt[rows])) / (sc.cw[-1] + wt[rows])
                continue
            # number of calibration scores equal to z, from one search
            eq = np.where(sc.a[at] == zz, sc.run_end[at] - lt, 0)
            out[rows] = (lt + tv[rows] * (eq + 1)) / (sc.n + 1)
        out[np.isnan(z)] = np.nan  # a missing value is not a tail probability
        return out

    def predict_distribution(self, X=None, *, y_pred=None, sigma=None):
        """Support points ``C_1 <= ... <= C_n`` of each distribution, as an
        array of shape (n_samples, n_calibration). Not available for Mondrian
        systems, whose groups can differ in size. For a weighted system the
        points of weight zero are left out and the points do not carry equal
        mass; use predict_quantile or predict_cdf."""
        if self._groups is not None and self.mondrian_:
            raise NotImplementedError(
                "predict_distribution is not available for Mondrian systems; "
                "use predict_quantile or predict_cdf."
            )
        p, s, parts = self._prepare(X, y_pred, sigma, None)
        return p[:, None] + s[:, None] * parts[0][0].a[None, :]

    # ----------------------------------------------------------------- crps

    def crps(self, X=None, y=None, *, y_pred=None, sigma=None, groups=None):
        """Continuous ranked probability score per sample (lower is better).

        Scores the distribution that puts mass ``1 / n`` on each support
        point, or mass ``w_i / W`` for a weighted system (not the randomised
        distribution ``Q(y, tau)``, so no test weight is needed). Computed in
        closed form from prefix sums, in O(log n) per sample, without
        building the distributions. A missing outcome (NaN) gives NaN.
        """
        if y is None:
            raise TypeError("crps() needs the outcomes y.")
        p, s, parts = self._prepare(X, y_pred, sigma, groups)
        yt = np.asarray(y, dtype=float).ravel()
        if yt.shape != p.shape:
            raise ValueError("Predictions and y have different lengths.")
        z = (yt - p) / s
        out = np.empty(p.size)
        for sc, rows in parts:
            zz = z[rows]
            k = search(sc.a, zz, "right")
            below = sc.prefix[k]
            zc = zz - sc.centre
            # sum over i of |a_i - z|, with everything measured from the centre
            with np.errstate(invalid="ignore"):
                if sc.cw is not None:                                  # masses w_i / W in place of 1 / n
                    mean_abs = zc * sc.pc[k] - below + (sc.prefix[-1] - below) - zc * (1.0 - sc.pc[k])
                    out[rows] = s[rows] * (mean_abs - 0.5 * sc.gmd)
                else:
                    abs_sum = zc * k - below + (sc.prefix[-1] - below) - zc * (sc.n - k)
                    out[rows] = s[rows] * (abs_sum / sc.n - 0.5 * sc.gmd)
        out[np.isinf(z)] = np.inf
        out[np.isnan(z)] = np.nan
        return out
