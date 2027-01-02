"""Online conformal prediction for time series and other streams."""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

import numpy as np

from pyconformal._base import _Conformal

from pyconformal._online_kernel import (
    _decimal,
    _rank,
    _agaci_combine,
    _agaci_learn,
    _dtaci_step,
    aci_replay,
    agaci_replay,
    dtaci_replay,
    nexcp_replay,
    pid_replay,
)
from pyconformal._quantile import _check_alpha

__all__ = ["AdaptiveConformalInference", "ACIResult", "BarrierCP"]


@dataclass
class ACIResult:
    """Output of replaying a stream.

    Attributes
    ----------
    thresholds : ndarray of shape (T,)
        Score threshold used at each step, fixed before that step's outcome
        was seen. ``inf`` means "cover everything"; a negative threshold
        (including ``-inf``) means the empty set.
    errors : ndarray of bool, shape (T,)
        True where the observed score exceeded the threshold (a miss).
    alphas : ndarray of shape (T,)
        Working miscoverage level used at each step.
    intervals : ndarray of shape (T, 2) or None
        Lower and upper bounds, when predictions were supplied. An empty set
        is the row ``(nan, nan)``, which contains no outcome. With the
        absolute-error score an outcome is inside the issued interval
        exactly when ``errors`` is False, so ``coverage`` is also the share
        of outcomes inside the issued intervals.
    """

    thresholds: np.ndarray
    errors: np.ndarray
    alphas: np.ndarray
    intervals: np.ndarray | None = None

    @property
    def coverage(self) -> float:
        return float(1.0 - self.errors.mean())


def _band(p, q):
    """``p -/+ q`` for the absolute-error score; a negative threshold is the
    empty set, returned as NaN bounds."""
    q = np.asarray(q, dtype=float)
    h = np.where(q < 0.0, np.nan, q)
    return np.column_stack([p - h, p + h])


class AdaptiveConformalInference(_Conformal):
    """Adaptive conformal inference (Gibbs and Candes, 2021).

    Split conformal prediction with a miscoverage level that reacts to past
    errors. At each step the threshold is the conformal quantile of the
    current calibration scores at the working level ``alpha_t``; after the
    outcome is seen,

        alpha_{t+1} = alpha_t + gamma * (alpha - err_t),

    where ``err_t`` is 1 for a miss and 0 otherwise, and the new score joins
    the calibration set.

    Guarantee (no assumption on the data, not even exchangeability): over
    any ``T`` steps the average miss rate differs from ``alpha`` by at most
    ``(max(alpha_1, 1 - alpha_1) + gamma) / (gamma * T)``. This holds because
    the working level is not clipped: when ``alpha_t <= 0`` the interval is
    infinite, and when ``alpha_t >= 1`` the prediction set is empty.

    Works on nonconformity scores (``scores=``), on predictions and
    outcomes (``y_pred=``, ``y=``; the score is the absolute error), or on a
    model (``X``, ``y``). The model is called once per batch, never inside
    the update loop.

    Parameters
    ----------
    estimator : object or None
        A model with ``predict``. None when working from scores or
        predictions.
    alpha : float, default=0.1
        Target miscoverage level.
    gamma : float, default=0.005
        Step size. 0 gives plain online split conformal. Larger values
        adapt faster but make the intervals less stable.
    window : int or None, default=None
        Keep only the most recent ``window`` scores for calibration.
        None keeps all scores.
    clip : bool, default=False
        Hold the working level in ``[eps, 1 - eps]`` and use the plain
        empirical quantile (``np.quantile``) of the window, so every
        interval is finite. This is ACI as many libraries implement it, and
        as the large-scale study of conformal forecasting ran it
        (``ACI_EnbPI``, 6th of 66; Manokhin et al. 2026,
        doi:10.5281/zenodo.24715782). Effect: **the guarantee above no
        longer holds.** When the data need an infinite interval (a run of
        misses pushes ``alpha_t`` below 0) the clipped method issues the
        largest kept error instead, so the long-run miss rate can stay
        above ``alpha``; the plain quantile is also narrower than the
        conformal one for small windows. In exchange there are no infinite
        intervals, which matters where they cannot be used or are scored as
        failures (the study's unclipped ACI ranked 63rd for that reason).
        ``run(..., batch_size=k)`` is available with ``clip=True``.
    eps : float, default=1e-4
        Clip margin for ``clip=True``.

    Attributes
    ----------
    alpha_t_ : float
        Current working level.
    """

    def __init__(
        self, estimator=None, alpha: float = 0.1, gamma: float = 0.005, window: int | None = None,
        clip: bool = False, eps: float = 1e-4,
    ):
        self.estimator = estimator
        self.clip = bool(clip)
        self.eps = float(eps)
        self.alpha = _check_alpha(alpha)
        gamma = float(gamma)
        if not gamma >= 0.0 or math.isinf(gamma):
            raise ValueError(f"gamma must be a finite number >= 0, got {gamma}.")
        if window is not None:
            if int(window) != window or window < 1:
                raise ValueError(f"window must be a positive integer or None, got {window}.")
            window = int(window)
        self.gamma = gamma
        self.window = window
        self.alpha_t_ = self.alpha
        self._scores = np.empty(0)
        self._sorted = None
        self._clipped = None
        if self.clip:
            from pyconformal.trackers import _ClippedACI

            if not gamma > 0:
                raise ValueError("clip=True needs gamma > 0.")
            self._clipped = _ClippedACI(estimator, self.alpha, gamma, self.eps, window)

    # ------------------------------------------------------------- scores

    @staticmethod
    def _as_scores(scores, name="scores"):
        s = np.asarray(scores, dtype=float).ravel()
        if not np.all(np.isfinite(s)):
            raise ValueError(f"{name} must be finite.")
        return s

    def _trim(self):
        if self.window is not None and self._scores.shape[0] > self.window:
            self._scores = self._scores[-self.window :]

    def _stream(self, X, y, y_pred, scores):
        """(scores, predictions or None) from whichever inputs were given."""
        if scores is not None:
            if X is not None or y is not None or y_pred is not None:
                raise TypeError("Pass scores= alone, or predictions with y.")
            return self._as_scores(scores), None
        if y is None:
            raise TypeError("Pass scores=, or the outcomes y with X or y_pred=.")
        p = self._output(X, y_pred).ravel()
        yv = np.asarray(y, dtype=float).ravel()
        if p.shape != yv.shape:
            raise ValueError("Predictions and y have different lengths.")
        return self._as_scores(np.abs(yv - p)), p

    def _forget_calibration(self):
        if getattr(self, "_clipped", None) is not None:
            self._clipped._ready = False
            return
        self.calibrate()

    def set_params(self, **params):
        out = super().set_params(**params)
        if getattr(self, "_clipped", None) is not None and "alpha" in params:
            self._clipped.alpha = self.alpha
        return out

    def calibrate(self, X=None, y=None, *, y_pred=None, scores=None, residuals=None):
        """Start from an initial calibration set. Calling it with no
        arguments starts from nothing. ``residuals=`` (signed errors) may be
        given instead of ``scores=``.

        Resets the working level to ``alpha``.
        """
        if getattr(self, "_clipped", None) is not None:
            self._clipped.estimator = self.estimator
            self._clipped.alpha = self.alpha
            self._clipped.calibrate(X, y, y_pred=y_pred, scores=scores, residuals=residuals)
            return self
        if residuals is not None:
            if scores is not None:
                raise TypeError("Pass scores= or residuals=, not both.")
            scores = np.abs(np.asarray(residuals, dtype=float))
        if X is None and y is None and y_pred is None and scores is None:
            scores = ()
        self._scores = self._stream(X, y, y_pred, scores)[0].copy()
        self._sorted = None
        self._trim()
        self._reset()
        return self

    @property
    def calibration_scores_(self):
        self._sync()
        return self._scores.copy()

    def _online(self):
        """Sorted copy and arrival-ordered list of the calibration scores,
        kept only while stepping one observation at a time."""
        if self._sorted is None:
            self._arrival = self._scores.tolist()
            self._sorted = sorted(self._arrival)
            self._head = 0
        return self._sorted

    def _sync(self):
        if self._sorted is not None:
            self._scores = np.asarray(self._arrival[self._head :], dtype=float)
            self._sorted = None

    @property
    def _decimal_alpha(self):
        """(numerator, denominator) of the decimal value of ``alpha``."""
        cache = getattr(self, "_dec_cache", None)
        if cache is None or cache[0] != self.alpha:
            cache = (self.alpha, *_decimal(self.alpha))
            self._dec_cache = cache
        return cache[1], cache[2]

    def threshold(self) -> float:
        """Score threshold for the next step."""
        if getattr(self, "_clipped", None) is not None:
            return self._clipped.threshold()
        srt = self._online()
        n = len(srt)
        if self.alpha_t_ <= 0.0:
            return math.inf
        k = _rank(n, self.alpha_t_, self.alpha, *self._decimal_alpha)
        if k > n:
            return math.inf
        if k < 1:
            return -math.inf
        return srt[k - 1]

    def _parse_one(self, X, y, y_pred, score, residual) -> float:
        if residual is not None:
            if score is not None:
                raise TypeError("Pass score= or residual=, not both.")
            score = abs(float(residual))
        if score is None:
            score = self._stream(X, y, y_pred, None)[0]
            if score.shape[0] != 1:
                raise ValueError("update() takes one step; use run() for a stream.")
            score = score[0]
        elif X is not None or y is not None or y_pred is not None:
            raise TypeError("Pass score= alone, or a prediction with y.")
        score = float(score)
        if not math.isfinite(score):
            raise ValueError("score must be finite.")
        return score

    def update(self, X=None, y=None, *, y_pred=None, score=None, residual=None) -> bool:
        """Observe the step just predicted: its score, or its prediction and
        outcome. Returns True on a miss."""
        if getattr(self, "_clipped", None) is not None:
            return self._clipped.update(X, y, y_pred=y_pred, score=score, residual=residual)
        score = self._parse_one(X, y, y_pred, score, residual)
        miss = self._adapt(score)
        srt = self._sorted
        bisect.insort(srt, score)
        self._arrival.append(score)
        if self.window is not None and len(srt) > self.window:
            old = self._arrival[self._head]
            del srt[bisect.bisect_left(srt, old)]
            self._head += 1
            if self._head > 4096 and self._head * 2 > len(self._arrival):
                del self._arrival[: self._head]
                self._head = 0
        return miss

    def _adapt(self, score) -> bool:
        """Compare the score with the current threshold and move the working
        level. Called before the score joins the calibration set."""
        miss = score > self.threshold()
        self.alpha_t_ = self.alpha_t_ + self.gamma * (self.alpha - (1.0 if miss else 0.0))
        return miss

    def _replay(self, s, use_numba):
        q, err, alphas, final = aci_replay(
            self._scores, s, self.alpha, self.gamma, self.alpha_t_, self.window or 0, use_numba
        )
        self.alpha_t_ = final
        return q, err, alphas

    def _reset(self):
        self.alpha_t_ = self.alpha

    def run(self, X=None, y=None, *, y_pred=None, scores=None, residuals=None, use_numba=None,
            batch_size: int = 1) -> ACIResult:
        """Replay a whole stream in one call.

        Equivalent to calling ``threshold()`` then ``update(...)`` for each
        step in turn, and leaves the object in the same state, but runs in
        O(log n) per step. With predictions, the result also carries the
        intervals ``y_pred -/+ threshold``; the interval at step ``t`` uses
        only outcomes before ``t``.
        """
        if getattr(self, "_clipped", None) is not None:
            return self._clipped.run(X, y, y_pred=y_pred, scores=scores, residuals=residuals, batch_size=batch_size)
        if int(batch_size) != 1:
            raise ValueError("batch_size > 1 is available with clip=True and in pyconformal.trackers.")
        if residuals is not None:
            if scores is not None:
                raise TypeError("Pass scores= or residuals=, not both.")
            scores = np.abs(np.asarray(residuals, dtype=float))
        s, p = self._stream(X, y, y_pred, scores)
        self._sync()
        q, err, alphas = self._replay(s, use_numba)
        self._scores = np.concatenate([self._scores, s])
        self._trim()
        res = ACIResult(q, err, alphas)
        if p is not None:
            res.intervals = _band(p, q)
        return res

    # ---------------------------------------------- regression convenience

    def predict_interval(self, X=None, *, y_pred=None):
        """Interval(s) for the next step, shape (n, 2).

        Uses the absolute-error score: ``y_pred -/+ threshold``. When the
        threshold is negative the prediction set is empty and the row is
        ``(nan, nan)``.
        """
        if getattr(self, "_clipped", None) is not None:
            return self._clipped.predict_interval(X, y_pred=y_pred)
        p = self._output(X, y_pred).ravel()
        return _band(p, np.full(p.shape[0], self.threshold()))


class DtACI(AdaptiveConformalInference):
    """Dynamically-tuned adaptive conformal inference (Gibbs and Candes, 2022).

    ACI needs a step size ``gamma``, and the right value depends on how fast
    the data drift. DtACI runs ACI with several step sizes at once and
    combines their working levels with weights that follow which step size
    has been doing best lately. There is no step size to choose.

    Same calls as :class:`AdaptiveConformalInference`. With a single step
    size it gives exactly the same results as ACI.

    Parameters
    ----------
    estimator : object or None
    alpha : float, default=0.1
    gammas : sequence of float or None
        Candidate step sizes. Default: 0.001, 0.002, 0.004, ..., 0.128.
    interval : int, default=500
        Length of the stretch over which the method should adapt; sets how
        fast the weights move (the paper's ``I``).
    window : int or None
        Keep only the most recent scores.
    clip : bool, default=False
        Hold every expert's level in [0, 1] and use the empirical quantile
        of the past errors, as ``FACI`` in salesforce/online_conformal
        (Apache 2.0) and the ``DtACI`` column of the large-scale study of
        conformal forecasting (8th of 66; Manokhin et al. 2026,
        doi:10.5281/zenodo.24715782). Effect: **the guarantee of Gibbs and
        Candes no longer holds**; the widest interval is the largest past
        error, so under strong drift misses can exceed ``alpha`` for long
        stretches (the 26 Nov comparison: 15% against 11.8% misses at a 10%
        target when errors grow 1% a step). No infinite intervals (the
        study's unclipped DtACI ranked 60th because its infinite intervals
        count as failures). ``interval`` defaults to 500 here; the study
        used 100. ``run(..., batch_size=k)`` is available with ``clip=True``.

    Reference
    ---------
    Gibbs and Candes (2022). Conformal inference for online prediction with
    arbitrary distribution shifts. arXiv:2208.08401.
    """

    def __init__(self, estimator=None, alpha: float = 0.1, gammas=None, interval: int = 500, window: int | None = None,
                 clip: bool = False):
        super().__init__(estimator, alpha, 0.0, window)
        self.clip = bool(clip)
        if self.clip:
            from pyconformal.trackers import _ClippedDtACI

            if gammas is not None:
                raise ValueError("clip=True uses the eight steps of salesforce/online_conformal; gammas must be None.")
            self._clipped = _ClippedDtACI(estimator, self.alpha, int(interval), window)
        g = 0.001 * 2.0 ** np.arange(8) if gammas is None else np.asarray(gammas, dtype=float).ravel()
        if g.size == 0 or not np.all(np.isfinite(g)) or np.any(g < 0):
            raise ValueError("gammas must be finite numbers >= 0.")
        if int(interval) < 1:
            raise ValueError("interval must be at least 1.")
        self.gammas = tuple(float(x) for x in g) if gammas is None else gammas
        self._gammas = g
        self.interval = int(interval)
        self._reset()

    def get_params(self, deep: bool = False):
        return {
            "estimator": self.estimator,
            "alpha": self.alpha,
            "gammas": None if self.clip else self.gammas,
            "interval": self.interval,
            "window": self.window,
            "clip": self.clip,
        }

    @property
    def _rates(self):
        a, I, k = self.alpha, self.interval, self._gammas.size
        denom = ((1 - a) ** 2 * a**3 + a**2 * (1 - a) ** 3) / 3.0
        eta = math.sqrt(3.0 / I) * math.sqrt((math.log(I * k) + 2.0) / denom)
        return eta, 1.0 / (2.0 * I)

    def _reset(self):
        if not hasattr(self, "_gammas"):
            self.alpha_t_ = self.alpha
            return
        self.expert_alphas_ = np.full(self._gammas.size, self.alpha)
        self.weights_ = np.full(self._gammas.size, 1.0 / self._gammas.size)
        self.alpha_t_ = self.alpha

    def _adapt(self, score) -> bool:
        srt = self._online()
        n = len(srt)
        miss = score > self.threshold()
        r = bisect.bisect_left(srt, score)  # past scores strictly below
        eta, sigma = self._rates
        self.alpha_t_ = _dtaci_step(self.expert_alphas_, self.weights_, self._gammas, self.alpha,
                                    *self._decimal_alpha, eta, sigma, r, n)
        return miss

    def _replay(self, s, use_numba):
        eta, sigma = self._rates
        q, err, alphas, final = dtaci_replay(
            self._scores, s, self.alpha, self._gammas, self.expert_alphas_, self.weights_, eta, sigma,
            self.alpha_t_, self.window or 0, use_numba,
        )
        self.alpha_t_ = final
        return q, err, alphas


class NonexchangeableConformal(AdaptiveConformalInference):
    """Non-exchangeable conformal prediction with recency weights (NexCP;
    Barber, Candes, Ramdas and Tibshirani, 2023).

    Recent scores count more: the score seen ``d`` steps ago has weight
    ``rho ** d``. The threshold is the weighted ``1 - alpha`` quantile of
    the past scores, with the point being predicted counted at +infinity.
    Under drift, old data lose their say gradually, without a hard window.
    The coverage gap is bounded by how much the data distribution moves,
    weighted the same way; with ``rho=1`` this is split conformal
    prediction on all past scores.

    Same calls as :class:`AdaptiveConformalInference` (``calibrate``,
    ``run``, ``threshold``, ``update``, ``predict_interval``).

    Parameters
    ----------
    estimator : object or None
    alpha : float, default=0.1
    rho : float in (0, 1], default=0.99
        Decay per step.

    Reference
    ---------
    Barber, Candes, Ramdas and Tibshirani (2023). Conformal prediction
    beyond exchangeability. Annals of Statistics 51(2), 816-845.
    """

    def __init__(self, estimator=None, alpha: float = 0.1, rho: float = 0.99):
        super().__init__(estimator, alpha, 0.0, None)
        rho = float(rho)
        if not 0.0 < rho <= 1.0:
            raise ValueError("rho must be in (0, 1].")
        self.rho = rho
        self._ns = None
        self._nw = None
        self._nex_thr = None
        self._nex_thr_alpha = None

    def get_params(self, deep: bool = False):
        return {k: getattr(self, k) for k in ("estimator", "alpha", "rho")}

    def _reset(self):
        super()._reset()
        self._ns = None
        self._nw = None
        self._nex_thr = None
        self._nex_thr_alpha = None

    def _sync(self):
        if getattr(self, "_ns", None) is not None:
            self._scores = np.asarray(self._arrival, dtype=float)
            self._ns = None
            self._nw = None
            self._nex_thr = None
        super()._sync()

    def _nex_ensure(self):
        if self._ns is not None:
            return
        s = self._scores
        n = s.shape[0]
        cap = max(64, n * 2)
        ns = np.empty(cap, dtype=float)
        nw = np.empty(cap, dtype=float)
        lg = 0.0 if self.rho == 1.0 else -math.log(self.rho)
        if n > 0:
            order = np.argsort(s, kind="stable")
            ns[:n] = s[order]
            if lg == 0.0:
                nw[:n] = 1.0
                total = float(n)
            else:
                w = np.exp((np.arange(n, dtype=float) - n) * lg)
                nw[:n] = w[order]
                total = float(nw[:n].sum())
        else:
            total = 0.0
        self._arrival = s.tolist()
        self._ns = ns
        self._nw = nw
        self._nn = n
        self._lg = lg
        self._base = n
        self._total = total
        self._nex_thr = None

    def threshold(self) -> float:
        self._nex_ensure()
        if self._nex_thr is not None and self._nex_thr_alpha == self.alpha:
            return self._nex_thr
        n = self._nn
        if n == 0:
            thr = math.inf
        elif self._lg == 0.0:
            k = _rank(n, self.alpha, self.alpha, *self._decimal_alpha)
            thr = math.inf if k > n else (-math.inf if k < 1 else float(self._ns[k - 1]))
        else:
            w_new = math.exp((n - self._base) * self._lg)
            need = (1.0 - self.alpha) * (self._total + w_new) * (1.0 + 1e-12)
            if self._total < need:
                thr = math.inf
            else:
                cum = np.cumsum(self._nw[:n])
                pos = int(np.searchsorted(cum, need, side="left"))
                thr = math.inf if pos >= n else float(self._ns[pos])
        self._nex_thr = thr
        self._nex_thr_alpha = self.alpha
        return thr

    def update(self, X=None, y=None, *, y_pred=None, score=None, residual=None) -> bool:
        score = self._parse_one(X, y, y_pred, score, residual)
        miss = score > self.threshold()
        n = self._nn
        if n == self._ns.shape[0]:
            cap = n * 2
            ns = np.empty(cap, dtype=float)
            nw = np.empty(cap, dtype=float)
            ns[:n] = self._ns[:n]
            nw[:n] = self._nw[:n]
            self._ns, self._nw = ns, nw
        w = 1.0 if self._lg == 0.0 else math.exp((n - self._base) * self._lg)
        pos = int(np.searchsorted(self._ns[:n], score, side="right"))
        if pos < n:
            self._ns[pos + 1 : n + 1] = self._ns[pos:n]
            self._nw[pos + 1 : n + 1] = self._nw[pos:n]
        self._ns[pos] = score
        self._nw[pos] = w
        n += 1
        self._nn = n
        self._total += w
        self._arrival.append(score)
        if self._lg > 0.0 and (n - self._base) * self._lg > 300.0:
            f = math.exp(-(n - self._base) * self._lg)
            self._nw[:n] *= f
            self._total *= f
            self._base = n
        self._nex_thr = None
        return miss

    def _adapt(self, score) -> bool:
        return score > self.threshold()

    def _replay(self, s, use_numba):
        q, err = nexcp_replay(self._scores, s, self.alpha, self.rho, use_numba)
        return q, err, np.full(s.shape[0], self.alpha)


_AGACI_GAMMAS = (
    0.0, 5e-6, 5e-5,
    1e-4, 2e-4, 3e-4, 4e-4, 5e-4, 6e-4, 7e-4, 8e-4, 9e-4,
    1e-3, 2e-3, 3e-3, 4e-3, 5e-3, 6e-3, 7e-3, 8e-3, 9e-3,
    1e-2, 2e-2, 3e-2, 4e-2, 5e-2, 6e-2, 7e-2, 8e-2, 9e-2,
)  # fmt: skip


class AgACI(AdaptiveConformalInference):
    """Aggregated adaptive conformal inference (Zaffran et al., 2022).

    Runs ACI with many step sizes and combines the thresholds they propose,
    with weights learned online by Bernstein online aggregation (BOA) on the
    pinball loss. Where DtACI combines working levels, AgACI combines the
    thresholds themselves, which is steadier when some experts ask for
    infinite intervals. There is no step size to choose.

    Works on scores (for intervals, the absolute error), so one threshold is
    aggregated at pinball level ``1 - alpha``; the paper aggregates the lower
    and upper bounds separately, which is the same thing for symmetric
    intervals. An expert that asks for an infinite threshold is counted at
    the largest score seen so far.

    Same calls as :class:`AdaptiveConformalInference`.

    Parameters
    ----------
    estimator : object or None
    alpha : float, default=0.1
    gammas : sequence of float or None
        Step sizes of the experts. Default: the paper's 30 values from 0 to
        0.09.
    window : int or None
    clip : bool, default=False
        The authors' form, as the large-scale study of conformal forecasting
        ran it (``AgACI_EnbPI``, 3rd of 66; Manokhin et al. 2026,
        doi:10.5281/zenodo.24715782): every expert's level held in
        ``[eps, 1 - eps]`` with the empirical quantile of the errors, and the
        lower and upper bounds aggregated separately by BOA (as ``BOA.R`` of
        the R package opera), so intervals can be asymmetric. Needs signed
        errors (``residuals=``, or predictions with ``y``). Effect: **no
        expert can ask for an infinite interval, so ACI's guarantee does not
        carry over** to the experts; misses can exceed ``alpha`` under
        strong drift. ``run(..., batch_size=k)`` is available with
        ``clip=True``.
    eps : float, default=1e-4

    References
    ----------
    Zaffran, Feron, Goude, Josse and Dieuleveut (2022). Adaptive conformal
    predictions for time series. ICML.

    Wintenberger (2017). Optimal learning with Bernstein online aggregation.
    Machine Learning 106.
    """

    def __init__(self, estimator=None, alpha: float = 0.1, gammas=None, window: int | None = None,
                 clip: bool = False, eps: float = 1e-4):
        super().__init__(estimator, alpha, 0.0, window)
        self.clip, self.eps = bool(clip), float(eps)
        if self.clip:
            from pyconformal.trackers import _ClippedAgACI

            self._clipped = _ClippedAgACI(estimator, self.alpha, gammas, self.eps, window)
        g = np.asarray(_AGACI_GAMMAS if gammas is None else gammas, dtype=float).ravel()
        if g.size == 0 or not np.all(np.isfinite(g)) or np.any(g < 0):
            raise ValueError("gammas must be finite numbers >= 0.")
        self.gammas = _AGACI_GAMMAS if gammas is None else gammas
        self._gammas = g
        self._reset()

    def get_params(self, deep: bool = False):
        return {k: getattr(self, k) for k in ("estimator", "alpha", "gammas", "window", "clip", "eps")}

    def _reset(self):
        self.alpha_t_ = self.alpha
        if not hasattr(self, "_gammas"):
            return
        K = self._gammas.size
        self.expert_alphas_ = np.full(K, self.alpha)
        self._eta_inv2 = np.zeros(K)
        self._R = np.zeros(K)
        self._R_reg = np.zeros(K)
        self.weights_ = np.full(K, 1.0 / K)
        self._cap = float(np.max(self._scores)) if self._scores.size else -math.inf

    def _experts(self, srt):
        """Each expert's own threshold on the current calibration set."""
        n = len(srt)
        out = np.empty(self._gammas.size)
        for k, a in enumerate(self.expert_alphas_):
            if a <= 0.0:
                out[k] = math.inf
                continue
            kk = _rank(n, a, self.alpha, *self._decimal_alpha)
            out[k] = math.inf if kk > n else (-math.inf if kk < 1 else srt[kk - 1])
        return out

    def threshold(self) -> float:
        if getattr(self, "_clipped", None) is not None:
            return self._clipped.threshold()
        srt = self._online()
        if not srt:
            return math.inf
        return _agaci_combine(self.alpha, self._experts(srt), self._eta_inv2, self._R_reg, self.weights_, self._cap)

    def _adapt(self, score) -> bool:
        srt = self._sorted if self._sorted is not None else self._online()
        raw = self._experts(srt)
        miss_k = score > raw
        if srt:
            pred = _agaci_combine(self.alpha, raw, self._eta_inv2, self._R_reg, self.weights_, self._cap)
            _agaci_learn(self.alpha, self._gammas, self.expert_alphas_, raw, self._eta_inv2, self._R, self._R_reg,
                         score, pred, miss_k)
        else:
            pred = math.inf
            self.expert_alphas_ += self._gammas * (self.alpha - miss_k)
        self._cap = max(self._cap, score)
        return score > pred

    def _replay(self, s, use_numba):
        q, err, self._cap = agaci_replay(
            self._scores, s, self.alpha, self._gammas, self.expert_alphas_, self._eta_inv2, self._R, self._R_reg,
            self._cap, self.window or 0, use_numba, weights=self.weights_,
        )
        return q, err, np.full(s.shape[0], self.alpha)


class ConformalPID(AdaptiveConformalInference):
    """Conformal PID control (Angelopoulos, Candes and Tibshirani, 2023):
    quantile tracking, with an optional integrator.

    The threshold itself is moved, not a working level: up by
    ``lr * (1 - alpha)`` after a miss and down by ``lr * alpha`` after a
    cover (the P term, "quantile tracking"). On its own this never asks for
    an infinite interval and needs no stored scores. With ``KI > 0`` an
    integrator adds a correction that grows with the running coverage error
    (the I term) and can become infinite when coverage has drifted far.
    The D term of the paper, a forecast of the next score, is not included;
    forecast the scores yourself and add the forecast to the threshold.

    Long-run coverage converges to ``1 - alpha`` for any sequence with
    bounded scores.

    Parameters
    ----------
    estimator : object or None
    alpha : float, default=0.1
    lr : float, default=0.1
        Step size. With ``proportional_lr`` it is multiplied by the range of
        the last ``burn_in`` scores, so it adapts to the scale of the data.
        When two or more recent scores are held and all are equal, the
        range is zero and the step would vanish, leaving the threshold stuck
        (for example on a constant series); the largest absolute recent
        score is used instead, and 1 if that is zero too. This departs from
        the authors' code only in that case.
    KI : float, default=0.0
        Integrator gain; 0 turns the integrator off.
    Csat : float, default=1.0
        Integrator saturation constant.
    burn_in : int, default=100
    proportional_lr : bool, default=True
    unit_free : bool, default=False
        Make no step before the first score. The authors' code steps by the
        bare ``lr`` there (there is no score yet to scale it), a move of
        ``0.1 (1 - alpha)`` in the unit of the data that on small-unit series
        keeps the intervals far too wide for a long time. True gives the
        same result in any unit: the setting of the conformal forecasting
        study, where the quantile tracker (``KI=0``) came 33rd and conformal
        PI 55th of 66.

    Notes
    -----
    ``calibrate`` replays the calibration scores through the controller, so
    the threshold starts warmed up.
    """

    def __init__(self, estimator=None, alpha: float = 0.1, lr: float = 0.1, KI: float = 0.0, Csat: float = 1.0,
                 burn_in: int = 100, proportional_lr: bool = True, unit_free: bool = False):
        super().__init__(estimator, alpha, 0.0, None)
        if (
            not (math.isfinite(lr) and lr > 0)
            or burn_in < 1
            or not (math.isfinite(Csat) and Csat > 0)
            or not (math.isfinite(KI) and KI >= 0)
        ):
            raise ValueError("lr and Csat must be positive finite numbers, burn_in at least 1, and KI finite non-negative.")
        self.lr, self.KI, self.Csat = float(lr), float(KI), float(Csat)
        self.burn_in = int(burn_in)
        self.proportional_lr = bool(proportional_lr)
        self.unit_free = bool(unit_free)
        self._reset()

    def get_params(self, deep: bool = False):
        return {k: getattr(self, k) for k in ("estimator", "alpha", "lr", "KI", "Csat", "burn_in", "proportional_lr",
                                              "unit_free")}

    def _reset(self):
        self.alpha_t_ = self.alpha
        if not hasattr(self, "lr"):
            return
        # [threshold part q, integrator, misses so far, steps so far, recent scores held]
        self._state = np.zeros(5)
        self._recent = np.zeros(self.burn_in)
        if getattr(self, "_scores", None) is not None and self._scores.size:
            warm, self._scores = self._scores, np.empty(0)
            self._replay_pid(warm, None)

    def calibrate(self, X=None, y=None, *, y_pred=None, scores=None):
        """Warm the controller up on past scores (optional)."""
        out = super().calibrate(X, y, y_pred=y_pred, scores=scores)
        self._sorted = None
        return out

    def threshold(self) -> float:
        return float(self._state[0] + self._state[1])

    def _replay_pid(self, s, use_numba, batch_size=1):
        return pid_replay(
            np.ascontiguousarray(s, dtype=float), self.alpha, self.lr, self.KI, self.Csat, self.burn_in,
            self.proportional_lr, self._state, self._recent, use_numba, getattr(self, "unit_free", False),
            batch_size,
        )

    def update(self, X=None, y=None, *, y_pred=None, score=None) -> bool:
        if score is None:
            score = self._stream(X, y, y_pred, None)[0]
            if score.shape[0] != 1:
                raise ValueError("update() takes one step; use run() for a stream.")
            score = score[0]
        elif X is not None or y is not None or y_pred is not None:
            raise TypeError("Pass score= alone, or a prediction with y.")
        if not math.isfinite(float(score)):
            raise ValueError("score must be finite.")
        return bool(self._replay_pid(np.array([float(score)]), False)[1][0])

    def run(self, X=None, y=None, *, y_pred=None, scores=None, use_numba=None, batch_size: int = 1) -> ACIResult:
        """Replay a whole stream; same result as stepping through it. With
        ``batch_size=k`` outcomes arrive ``k`` at a time: the threshold of the
        batch's first step is used for all of its steps."""
        if int(batch_size) < 1:
            raise ValueError("batch_size must be a positive integer.")
        s, p = self._stream(X, y, y_pred, scores)
        q, err = self._replay_pid(s, use_numba, int(batch_size))
        res = ACIResult(q, err, np.full(s.shape[0], self.alpha))
        if p is not None:
            res.intervals = _band(p, q)
        return res


class BarrierCP(AdaptiveConformalInference):
    """Barrier-adjusted Conformal Prediction (Liang, Ren and Chen, 2026).

    Achieves the provably optimal Pareto tradeoff between:
    - **Long-term adversarial coverage** on arbitrary data streams:
      ``|cum_miscvg(1, t)| / t <= c * t^(-a_lt)`` for every ``t >= 1``
      (Theorem 3.2), and
    - **Training-conditional coverage** on i.i.d. streams:
      ``RMSE(tc_miscvg(t) - alpha) = O(t^(-min(1/2, 1 - a_lt)))``
      (Theorem 3.3).

    Standard ACI fails to reach the sharp phase-transition boundary
    ``a_tc <= 1/2, a_lt + a_tc <= 1`` established in Theorem 3.1.
    ``BarrierCP`` regulates cumulative coverage error
    ``x = sum_{j=1}^{t-1} (alpha - err_j)`` proactively via a smooth barrier
    at ``|x| = c * t^(1 - a_lt)`` (Algorithm 1, Eq. 14-17):

        eta_t(x) = 1 / (c_eta * c^2 * t^(2*(1 - a_lt)) * (1 - (x / (c * t^(1 - a_lt)))^2)),
        v_t      = 1 - alpha - x * eta_t(x),
        q_t      = quantile_t(v_t)  on  S_t = {s_1, ..., s_{t-1}, +inf}.

    Parameters
    ----------
    estimator : object or None, default=None
        Optional model with ``predict``.
    alpha : float, default=0.1
        Target miscoverage level.
    a_lt : float, default=0.75
        Target long-term coverage rate exponent in ``[0, 1]``. Higher values
        tighten worst-case adversarial long-term error ``O(t^(-a_lt))`` while
        trading off i.i.d. training-conditional rate ``O(t^(-min(1/2, 1-a_lt)))``.
        ``a_lt = 0.5`` attains ``O(t^(-1/2))`` for both simultaneously.
    c : float, default=1.0
        Long-term barrier scale constant (must satisfy ``c >= 1``).
    c_eta : float, default=1.0
        Barrier step-scale denominator constant (must satisfy ``c_eta >= 1``).
    window : int or None, default=None
        Optional sliding window for historical scores. ``None`` (default) uses
        the exact full-history multiset ``S_t = {s_1, ..., s_{t-1}, +inf}`` of
        Algorithm 1.

    Attributes
    ----------
    cum_error_ : float
        Cumulative coverage error ``sum_{j=1}^{t-1} (alpha - err_j)``.
    step_ : int
        Number of online steps processed so far (``t - 1``).
    alpha_t_ : float
        Most recently applied working miscoverage level ``1 - v_t``.

    Reference
    ---------
    Liang, J., Ren, Z. and Chen, Y. (2026). Tradeoff between long-term and
    training-conditional coverage in online conformal prediction.
    arXiv:2612.42565.
    """

    def __init__(
        self,
        estimator=None,
        alpha: float = 0.1,
        a_lt: float = 0.75,
        c: float = 1.0,
        c_eta: float = 1.0,
        window: int | None = None,
    ):
        a_lt_f = float(a_lt)
        c_f = float(c)
        c_eta_f = float(c_eta)
        if not (0.0 <= a_lt_f <= 1.0):
            raise ValueError(f"a_lt must lie in [0, 1], got {a_lt}.")
        if not (math.isfinite(c_f) and c_f >= 1.0):
            raise ValueError(f"c must be finite and >= 1, got {c}.")
        if not (math.isfinite(c_eta_f) and c_eta_f >= 1.0):
            raise ValueError(f"c_eta must be finite and >= 1, got {c_eta}.")
        super().__init__(estimator=estimator, alpha=alpha, gamma=0.0, window=window)
        self.a_lt = a_lt_f
        self.c = c_f
        self.c_eta = c_eta_f
        self._reset_barrier()

    def get_params(self, deep: bool = False):
        return {
            "estimator": self.estimator,
            "alpha": self.alpha,
            "a_lt": self.a_lt,
            "c": self.c,
            "c_eta": self.c_eta,
            "window": self.window,
        }

    def _reset_barrier(self):
        self.cum_error_ = 0.0
        self.step_ = 0
        self.alpha_t_ = self.alpha
        self._hist: list[float] = []
        self._sorted_hist: list[float] = []

    def calibrate(self, X=None, y=None, *, y_pred=None, scores=None) -> "BarrierCP":
        """Warm-start the historical score pool with initial calibration scores
        without modifying ``cum_error_`` (keeps exact barrier state at 0)."""
        s, _ = self._stream(X, y, y_pred, scores)
        self._reset_barrier()
        if self.window is not None and s.size > self.window:
            s = s[-self.window:]
        self._hist = s.tolist()
        self._sorted_hist = sorted(self._hist)
        return self

    def _barrier_v(self, t: int, x: float) -> float:
        """Compute adjusted quantile level ``v_t = 1 - alpha - x * eta_t(x)`` (Eq. 16-17)."""
        bt = self.c * (float(t) ** (1.0 - self.a_lt))
        if abs(x) >= bt:
            return -math.inf if x > 0.0 else math.inf
        ratio = x / bt
        denom = 1.0 - ratio * ratio
        if denom <= 0.0:
            return -math.inf if x > 0.0 else math.inf
        eta = 1.0 / (self.c_eta * (bt * bt) * denom)
        return 1.0 - self.alpha - x * eta

    def _augmented_quantile(self, v: float) -> float:
        """Exact augmented quantile ``quantile_t(v)`` on ``S_t = {s_1, ..., s_m, +inf}`` (Eq. 14)."""
        if v <= 0.0:
            return -math.inf
        if v >= 1.0:
            return math.inf
        n_pool = len(self._sorted_hist) + 1  # includes +inf
        k = int(math.ceil(n_pool * v))
        if k <= 0:
            return -math.inf
        if k >= n_pool:
            return math.inf
        return float(self._sorted_hist[k - 1])

    def threshold(self) -> float:
        """Current BarrierCP score threshold ``q_t`` for the next step."""
        t = self.step_ + 1
        v = self._barrier_v(t, self.cum_error_)
        return self._augmented_quantile(v)

    def _push_score(self, s: float) -> None:
        self._hist.append(s)
        bisect.insort(self._sorted_hist, s)
        if self.window is not None and len(self._hist) > self.window:
            old = self._hist.pop(0)
            idx = bisect.bisect_left(self._sorted_hist, old)
            if idx < len(self._sorted_hist):
                self._sorted_hist.pop(idx)

    def update(self, X=None, y=None, *, y_pred=None, score=None) -> bool:
        """Observe one outcome, return whether it was a miss, and update state."""
        if score is None:
            sc_arr = self._stream(X, y, y_pred, None)[0]
            if sc_arr.shape[0] != 1:
                raise ValueError("update() takes one step; use run() for a stream.")
            s = float(sc_arr[0])
        elif X is not None or y is not None or y_pred is not None:
            raise TypeError("Pass score= alone, or a prediction with y.")
        else:
            s = float(score)
        if not math.isfinite(s):
            raise ValueError("score must be finite.")

        t = self.step_ + 1
        v = self._barrier_v(t, self.cum_error_)
        q = self._augmented_quantile(v)
        miss = bool(s > q)
        self.alpha_t_ = float(1.0 - v)
        self.cum_error_ += self.alpha - (1.0 if miss else 0.0)
        self.step_ = t
        self._push_score(s)
        return miss

    def run(self, X=None, y=None, *, y_pred=None, scores=None, use_numba=None) -> ACIResult:
        """Replay a sequential stream and return ``ACIResult``."""
        s, p = self._stream(X, y, y_pred, scores)
        T = s.shape[0]
        qs = np.empty(T, dtype=float)
        errs = np.empty(T, dtype=bool)
        alphas_eff = np.empty(T, dtype=float)
        for i in range(T):
            t = self.step_ + 1
            v = self._barrier_v(t, self.cum_error_)
            q = self._augmented_quantile(v)
            si = float(s[i])
            miss = bool(si > q)
            qs[i] = q
            errs[i] = miss
            alphas_eff[i] = 1.0 - v
            self.alpha_t_ = float(1.0 - v)
            self.cum_error_ += self.alpha - (1.0 if miss else 0.0)
            self.step_ = t
            self._push_score(si)
        res = ACIResult(qs, errs, alphas_eff)
        if p is not None:
            res.intervals = _band(p, qs)
        return res
