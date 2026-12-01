"""Online trackers of the interval radius for time series.

Each method here turns a stream of forecast errors into the half-width of
the next prediction interval, ``prediction -/+ radius``. They share the
interface of :class:`~pyconformal.AdaptiveConformalInference`:

* ``calibrate(...)`` starts the tracker from calibration errors;
* ``threshold()`` is the radius for the next step;
* ``update(...)`` observes one outcome and returns True on a miss;
* ``run(...)`` replays a whole stream and returns an :class:`ACIResult`.

Errors can be given as absolute errors (``scores=``), as signed errors
(``residuals=``, ``y - prediction``), or as predictions and outcomes
(``y_pred=``, ``y``). :class:`BCACI` re-centres the interval and needs
signed errors.

``run(..., batch_size=k)`` issues one radius for each block of ``k`` steps
and only then reveals the block, as a forecaster does when outcomes arrive
in batches; ``batch_size=1`` (the default) is the published algorithm.

The methods:

SAOCP                   Bhatnagar, Wang, Xiong and Bai (ICML 2023).
DecayOCP                Angelopoulos, Barber and Bates (ICML 2024).
LinearQuantileTracker   Areces, Mohri, Hashimoto and Duchi (ICML 2025).
ACIBet                  Podkopaev, Xu and Lee (2024).
BCACI                   Lade et al. (2026), bias-corrected ACI.
RollingOriginCP         Halkiewicz (2026).
DriftOCP                Liang, Ren and Chen (2026).
RCI                     Feldman, Bates and Romano (2023), rolling conformal inference.

Clipped and plain-quantile variants (no finite-sample guarantee; they
reproduce rules found in widely used software and in the large-scale study
of Manokhin et al. 2026, doi:10.5281/zenodo.24715782):

ClippedACI                ACI with the working level held in [eps, 1 - eps]
                          and the plain empirical quantile.
ClippedDtACI              DtACI with expert levels held in [0, 1], as in
                          salesforce/online_conformal (FACI).
WeightedQuantileConformal Recency-weighted empirical quantile of past errors,
                          with no weight on the test point.

None of these is clipped to a finite interval unless it says so: where a
method's rule gives the whole line, the radius is ``inf``.

Third-party code: ``SAOCP`` and ``ClippedDtACI`` follow ``saocp.py`` and
``faci.py`` of salesforce/online_conformal, Copyright (c) 2023
salesforce.com, inc., licensed under the Apache License 2.0
(https://www.apache.org/licenses/LICENSE-2.0); changes: written as score
trackers with batch reveal, NumPy only. ``LinearQuantileTracker`` follows
the linear quantile tracker of conformalopt 0.1.0 (Areces et al., MIT
licence). ``DecayOCP`` follows ``get_online_quantile`` of
aangelopoulos/online-conformal-decaying (MIT licence). See
THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from pyconformal._base import _Conformal
from pyconformal._quantile import _check_alpha
from pyconformal.online import ACIResult

__all__ = [
    "SAOCP",
    "DecayOCP",
    "LinearQuantileTracker",
    "ACIBet",
    "BCACI",
    "RollingOriginCP",
    "DriftOCP",
    "RCI",
    "ClippedACI",
    "ClippedDtACI",
    "WeightedQuantileConformal",
]


def _finite(v, name):
    a = np.asarray(v, dtype=float).ravel()
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite.")
    return a


def _inv_cdf(values, q):
    """``np.quantile(values, q, method="inverted_cdf")`` with ``q`` clipped to
    [0, 1]; 0 for an empty set."""
    q = float(min(max(q, 0.0), 1.0))
    a = np.asarray(values, dtype=float)
    if a.size == 0:
        return 0.0
    return float(np.quantile(a, q, method="inverted_cdf"))


def _pinball_loss(y, yhat, q):
    return np.maximum(q * (y - yhat), (1 - q) * (yhat - y))


def _pinball_grad(y, yhat, q):
    return -q * (y > yhat) + (1 - q) * (y < yhat)


def _band(p, r, shift=0.0):
    """Interval ``p + shift -/+ r``; a negative radius is the empty set
    (``nan`` bounds)."""
    r = np.asarray(r, dtype=float)
    c = np.asarray(p, dtype=float) + shift
    h = np.where(r < 0.0, np.nan, r)
    return np.column_stack([c - h, c + h])


def _lse(a):
    """log(sum(exp(a))) for a 1-D array, with the operations of
    ``scipy.special.logsumexp`` (same numbers)."""
    a_max = np.max(a)
    mask = a == a_max
    m = np.sum(mask.astype(a.dtype))
    s = np.sum(np.exp(np.where(mask, -np.inf, a) - a_max))
    if s != 0:
        s = s / m
    return np.log1p(s) + np.log(m) + a_max


def _lse_mix(wbar, L, b0, b1):
    """``logsumexp([wbar, full(L)], b=[[b0], [b1]], axis=0)`` with the
    operations of scipy (same numbers)."""
    a = np.stack([wbar, np.full(wbar.shape, L)])
    b = np.array([[b0], [b1]])
    a_max = np.max(a, axis=0, keepdims=True)
    mask = a == a_max
    m = np.sum(b * mask.astype(a.dtype), axis=0, keepdims=True)
    e = b * np.exp(np.where(mask, -np.inf, a) - a_max)
    s = np.sum(e, axis=0, keepdims=True)
    s = np.where(s == 0, s, s / m)
    return (np.log1p(s) + np.log(m) + a_max)[0]


class _Tracker(_Conformal):
    """Shared plumbing. A subclass provides ``_start(values)``,
    ``_play()`` -> (radius, shift, state) and ``_observe(value, played)``."""

    _signed = False  # True: works on signed errors y - prediction

    def __init__(self, estimator=None, alpha: float = 0.1):
        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        self._ready = False

    # ------------------------------------------------------------ inputs

    def _values(self, X, y, y_pred, scores, residuals):
        """(errors, predictions or None): absolute errors, or signed ones for
        a signed method."""
        if scores is not None and residuals is not None:
            raise TypeError("Pass scores= or residuals=, not both.")
        if scores is not None or residuals is not None:
            if X is not None or y is not None or y_pred is not None:
                raise TypeError("Pass scores= (or residuals=) alone, or predictions with y.")
            if scores is not None:
                if self._signed:
                    raise TypeError(
                        f"{type(self).__name__} re-centres the interval and needs signed errors: "
                        "pass residuals= (y - prediction), or y with predictions."
                    )
                v = _finite(scores, "scores")
                if np.any(v < 0):
                    raise ValueError("scores are absolute errors and must be >= 0.")
                return v, None
            v = _finite(residuals, "residuals")
            return (v if self._signed else np.abs(v)), None
        if y is None:
            raise TypeError("Pass scores=, residuals=, or the outcomes y with X or y_pred=.")
        p = self._output(X, y_pred).ravel()
        yv = np.asarray(y, dtype=float).ravel()
        if p.shape != yv.shape:
            raise ValueError("Predictions and y have different lengths.")
        r = _finite(yv - p, "y - prediction")
        return (r if self._signed else np.abs(r)), p

    # ------------------------------------------------------------- API

    def calibrate(self, X=None, y=None, *, y_pred=None, scores=None, residuals=None):
        """Start the tracker from calibration errors (absolute errors, signed
        errors, or predictions with outcomes)."""
        v, _ = self._values(X, y, y_pred, scores, residuals)
        self._start(v)
        self._ready = True
        return self

    def _check(self):
        if not self._ready:
            raise RuntimeError(f"Call calibrate() before using {type(self).__name__}.")

    def threshold(self) -> float:
        """Radius for the next step (``inf``: the whole line)."""
        self._check()
        return float(self._play()[0])

    @property
    def shift(self) -> float:
        """Amount added to the prediction to centre the next interval."""
        self._check()
        return float(self._play()[1])

    def _level(self) -> float:
        """Working miscoverage level, for methods that keep one; else nan."""
        return math.nan

    @staticmethod
    def _missed(v, r, sh, signed):
        return (abs(v - sh) if signed else v) > r

    def update(self, X=None, y=None, *, y_pred=None, score=None, residual=None) -> bool:
        """Observe the step just predicted: its absolute error (``score=``),
        signed error (``residual=``), or prediction and outcome. Returns True
        on a miss."""
        self._check()
        if score is None and residual is None:
            v = self._values(X, y, y_pred, None, None)[0]
            if v.shape[0] != 1:
                raise ValueError("update() takes one step; use run() for a stream.")
        else:
            v = self._values(None, None, None, None if score is None else [score],
                             None if residual is None else [residual])[0]
        played = self._play()
        miss = self._missed(float(v[0]), played[0], played[1], self._signed)
        self._observe(float(v[0]), played)
        return bool(miss)

    def run(self, X=None, y=None, *, y_pred=None, scores=None, residuals=None,
            batch_size: int = 1) -> ACIResult:
        """Replay a stream. With ``batch_size=k`` one radius is issued for
        each block of ``k`` steps, and the block is revealed afterwards.

        The result carries the radius used at each step (``thresholds``),
        the misses, the working level where the method has one (else
        ``nan``), and with predictions the intervals."""
        self._check()
        b = int(batch_size)
        if b < 1:
            raise ValueError("batch_size must be a positive integer.")
        v, p = self._values(X, y, y_pred, scores, residuals)
        T = v.shape[0]
        q = np.empty(T)
        c = np.zeros(T)
        lev = np.full(T, math.nan)
        err = np.zeros(T, dtype=bool)
        for s in range(0, T, b):
            e = min(s + b, T)
            played = self._play()
            r, sh = float(played[0]), float(played[1])
            q[s:e], c[s:e], lev[s:e] = r, sh, self._level()
            for i in range(s, e):
                err[i] = self._missed(v[i], r, sh, self._signed)
                self._observe(float(v[i]), played)
        res = ACIResult(q, err, lev)
        res.shifts = c
        if p is not None:
            res.intervals = _band(p, q, c)
        return res

    def predict_interval(self, X=None, *, y_pred=None):
        """Interval(s) for the next step, shape (n, 2)."""
        p = self._output(X, y_pred).ravel()
        played = self._play() if self._ready else None
        if played is None:
            self._check()
        return _band(p, np.full(p.shape[0], float(played[0])), float(played[1]))


# ---------------------------------------------------------------- SAOCP


class _SAOCPExpert:
    def __init__(self, t, scale, alpha, yhat_0, g=8):
        self.scale = scale
        self.base_lr = scale / np.sqrt(3)
        self.alpha = alpha
        self.yhat = yhat_0
        self.grad_norm = 0.0
        u = 0
        while t % 2 == 0:
            t /= 2
            u += 1
        self.lifetime = g * 2**u
        self.z = 0.0
        self.wz = 0.0
        self.s_t = 0

    @property
    def expired(self):
        return self.s_t > self.lifetime

    def loss(self, y):
        return _pinball_loss(y, self.yhat, 1 - self.alpha)

    @property
    def w(self):
        return 0.0 if self.s_t == 0 else self.z / self.s_t * (1 + self.wz)

    def update(self, y, meta_loss):
        w = self.w
        g = np.clip(
            (meta_loss - self.loss(y)) / self.scale / max(self.alpha, 1 - self.alpha),
            -1 * (w > 0), 1,
        )
        self.z += g
        self.wz += g * w
        self.s_t += 1
        grad = _pinball_grad(y, self.yhat, 1 - self.alpha)
        self.grad_norm += grad**2
        if self.grad_norm != 0:
            self.yhat = max(0, self.yhat - self.base_lr / np.sqrt(self.grad_norm) * grad)


class SAOCP(_Tracker):
    """Strongly adaptive online conformal prediction (Bhatnagar, Wang, Xiong
    and Bai, ICML 2023).

    A set of experts, each running scale-free online gradient descent on the
    quantile loss over its own lifetime, combined by coin-betting weights.
    Follows ``saocp`` in salesforce/online_conformal.

    Parameters
    ----------
    alpha : float, default=0.1
    lifetime : int, default=8
        Lifetime multiplier ``g`` of the experts.
    max_scale : float or None, default=None
        Scale ``D`` of the scores; None takes ``sqrt(3)`` times the largest
        calibration score.

    Notes
    -----
    The experts' weights switch on and off at zero, so
    changes at the level of rounding (the same data in other units, or
    point forecasts computed in batches instead of all at once) can move
    later radii by 10% to 25%. Coverage and average width are not
    affected, but results are reproducible only digit for digit with the
    same arithmetic.
    """

    def __init__(self, estimator=None, alpha: float = 0.1, lifetime: int = 8, max_scale=None):
        super().__init__(estimator, alpha)
        self.lifetime = int(lifetime)
        self.max_scale = max_scale

    def _start(self, s):
        self._scale = (
            float(self.max_scale) if self.max_scale is not None
            else (1.0 if s.size == 0 else float(np.max(np.abs(s)) * np.sqrt(3)))
        )
        self._t = 1
        self._experts = {}
        for v in s:
            self._observe(float(v), None)

    def _radius(self):
        ex = self._experts
        prior = {t: 1 / (t**2 * (1 + np.floor(np.log2(t)))) for t in ex}
        z = sum(prior.values())
        prior = {t: v / z for t, v in prior.items()}
        p = {t: prior[t] * max(0, e.w) for t, e in ex.items()}
        sp = sum(p.values())
        p = {t: v / sp for t, v in p.items()} if sp > 0 else prior
        return float(sum(p[t] * e.yhat for t, e in ex.items()))

    def _play(self):
        return self._radius(), 0.0, None

    def _observe(self, s, played):
        coverage = 1.0 - self.alpha
        if self._scale == 0:
            # every score so far was 0: nothing to learn until one is not
            if abs(s) == 0:
                self._t += 1
                return
            self._scale = abs(s) * float(np.sqrt(3))
        s = abs(s)
        s_hat = self._radius()
        for t in [k for k, e in self._experts.items() if e.expired]:
            self._experts.pop(t)
        self._experts[self._t] = _SAOCPExpert(self._t, self._scale, self.alpha, yhat_0=s_hat, g=self.lifetime)
        meta_loss = _pinball_loss(s, self._radius(), coverage)
        for e in self._experts.values():
            e.update(s, meta_loss)
        self._t += 1


# ------------------------------------------------------------- DecayOCP


class DecayOCP(_Tracker):
    """Online conformal prediction with decaying step sizes (Angelopoulos,
    Barber and Bates, ICML 2024).

    The quantile tracker ``q_{t+1} = q_t + eta_t (1{s_t > q_t} - alpha)``
    with ``eta_t = c t^-(1/2 + epsilon)``. Follows ``get_online_quantile`` in
    the authors' release.

    Parameters
    ----------
    alpha : float, default=0.1
    epsilon : float, default=0.1
        Decay exponent beyond 1/2; in (0, 1/2).
    step : float or None, default=None
        Step constant ``c``. None takes the largest calibration score, so the
        result does not depend on the unit of the data; the authors use 1 on
        data scaled to [0, 1].

    Notes
    -----
    The tracker starts at the first calibration score and runs through all
    of them, keeping its clock, before going online.
    """

    def __init__(self, estimator=None, alpha: float = 0.1, epsilon: float = 0.1, step=None):
        super().__init__(estimator, alpha)
        if not 0.0 < epsilon < 0.5:
            raise ValueError("epsilon must be in (0, 1/2).")
        self.epsilon = float(epsilon)
        self.step = step

    def _start(self, s):
        if s.size == 0:
            raise ValueError("DecayOCP needs at least one calibration score.")
        self._q = float(s[0])
        self._c = float(s.max()) if self.step is None else float(self.step)
        self._t = 0
        for v in s:
            self._observe(float(v), (self._q, 0.0, None))

    def _play(self):
        return self._q, 0.0, None

    def _observe(self, s, played):
        self._t += 1
        eta = self._c / self._t ** (0.5 + self.epsilon)
        self._q = self._q - eta * (self.alpha - float(s > played[0]))


# -------------------------------------------------------------- LQT

_LQT_LR = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2, 1e3, 1e4, 1e5)
_LQT_P = (0, 1, 2)
_LQT_BIAS = (1e-1, 1e0, 5, 1e1, 200, 1e2, 1e3)
_PMAX = 2


class _LQTBank:
    def __init__(self, alpha, lr, p, bias, lr_type):
        self.alpha, self.lr_type = float(alpha), lr_type
        self.lr = np.atleast_1d(np.asarray(lr, dtype=np.float64))
        self.p = np.atleast_1d(np.asarray(p, dtype=int))
        self.bias = np.atleast_1d(np.asarray(bias, dtype=np.float64))
        G = len(self.lr)
        self.theta = np.zeros((G, _PMAX + 1))
        self.mask = np.zeros((G, _PMAX + 1))
        for g in range(G):
            k = self.p[g]
            self.mask[g, _PMAX - k :] = 1.0
            self.theta[g, _PMAX - k :] = 1.0 / k if k > 0 else 1.0
        self.hist = []

    def covariate(self):
        n = len(self.hist)
        Z = np.zeros_like(self.theta)
        last = np.zeros(_PMAX)
        m = min(n, _PMAX)
        if m:
            last[_PMAX - m :] = self.hist[-m:]
        Z[:, :_PMAX] = last
        Z[:, _PMAX] = self.bias
        Z *= self.mask
        Z[self.p > n] = 0.0
        return Z

    def step(self, score, played=None, Z=None):
        if Z is None:
            Z = self.covariate()
        if played is None:
            played = np.einsum("gk,gk->g", self.theta, Z)
        t = len(self.hist) + 1
        eta = self.lr * (t**-0.6 if self.lr_type == "decaying" else 1.0)
        self.theta += (eta * ((score > played).astype(float) - self.alpha))[:, None] * Z
        self.hist.append(float(score))

    def take(self, g):
        b = _LQTBank(self.alpha, self.lr[g], self.p[g], self.bias[g], self.lr_type)
        b.theta, b.hist = self.theta[g : g + 1].copy(), list(self.hist)
        return b


class LinearQuantileTracker(_Tracker):
    """Linear quantile tracker, LQT (Areces, Mohri, Hashimoto and Duchi,
    "Online Conformal Prediction via Online Optimization", ICML 2025).

    The radius is a linear function of the last ``p`` scores and a bias,
    ``q_t = theta_t . (s_{t-p}, ..., s_{t-1}, bias)``, updated by
    ``theta_{t+1} = theta_t + eta_t (1{s_t > q_t} - alpha) Z_t`` with
    ``eta_t = lr`` (``lr_type="fixed"``) or ``lr t^-0.6`` (``"decaying"``).

    When ``lr``, ``p`` and ``bias`` are not all given, they are chosen on the
    calibration scores from the authors' grid (``lr`` 1e-5 to 1e5, ``p`` 0 to
    2, seven biases): the smallest quantile loss among settings whose
    coverage is at least ``1 - alpha - 0.01`` (``selection="paper"``), or
    within 0.01 of ``1 - alpha`` as in the authors' package conformalopt
    0.1.0 (``selection="code"``, including its rule of using the constraint
    only when the last grid setting met it).

    Parameters
    ----------
    alpha : float, default=0.1
    lr_type : {"decaying", "fixed"}, default="decaying"
    lr, p, bias : optional
        A fixed setting instead of the grid search.
    selection : {"paper", "code"}, default="paper"
    unit_free : bool, default=True
        Run on scores divided by the mean calibration score (the grid is in
        absolute numbers), and scale the radius back.
    warm_start : bool, default=True
        Keep the state reached on the calibration scores; False restarts the
        chosen setting, as the authors do.
    max_val : int, default=5000
        Use at most this many of the latest calibration scores.

    Notes
    -----
    A negative linear prediction is issued as radius 0 (the point); the
    update uses the prediction itself.
    """

    def __init__(self, estimator=None, alpha: float = 0.1, lr_type: str = "decaying", lr=None, p=None, bias=None,
                 selection: str = "paper", unit_free: bool = True, warm_start: bool = True, max_val: int = 5000):
        super().__init__(estimator, alpha)
        if lr_type not in ("fixed", "decaying"):
            raise ValueError("lr_type must be 'fixed' or 'decaying'.")
        if selection not in ("paper", "code"):
            raise ValueError("selection must be 'paper' or 'code'.")
        self.lr_type, self.lr, self.p, self.bias = lr_type, lr, p, bias
        self.selection, self.unit_free, self.warm_start, self.max_val = selection, bool(unit_free), bool(warm_start), int(max_val)

    def _tune(self, s):
        combos = list(itertools.product(_LQT_LR, _LQT_P, _LQT_BIAS))
        bank = _LQTBank(self.alpha, [c[0] for c in combos], [c[1] for c in combos], [c[2] for c in combos], self.lr_type)
        loss = np.zeros(len(combos))
        cover = np.zeros(len(combos))
        q = 1.0 - self.alpha
        for v in s:
            Z = bank.covariate()
            pred = np.einsum("gk,gk->g", bank.theta, Z)
            e = v - pred
            loss += np.where(e >= 0, q * e, (q - 1.0) * e)
            cover += pred >= v
            bank.step(float(v), pred, Z)
        loss /= len(s)
        cover /= len(s)
        if self.selection == "paper":
            ok = cover >= q - 0.01
            use_ok = bool(ok.any())
        else:
            ok = np.abs(cover - q) <= 0.01
            use_ok = bool(ok[-1])
        g = int(np.argmin(np.where(ok, loss, np.inf))) if use_ok else int(np.argmin(loss))
        return {"lr": combos[g][0], "p": combos[g][1], "bias": combos[g][2]}, bank.take(g)

    def _start(self, s):
        s = s[-self.max_val :]
        m = float(s.mean()) if s.size else 0.0
        self._scale = m if (self.unit_free and m > 0) else 1.0
        if self.lr is not None and self.p is not None and self.bias is not None:
            self.setting_ = {"lr": float(self.lr), "p": int(self.p), "bias": float(self.bias)}
            self._bank = _LQTBank(self.alpha, self.lr, self.p, self.bias, self.lr_type)
            for v in s / self._scale:
                self._bank.step(float(v))
        else:
            if s.size == 0:
                raise ValueError("LinearQuantileTracker needs calibration scores to choose its setting.")
            self.setting_, self._bank = self._tune(s / self._scale)
            if not self.warm_start:
                h = self.setting_
                self._bank = _LQTBank(self.alpha, h["lr"], h["p"], h["bias"], self.lr_type)

    def _play(self):
        Z = self._bank.covariate()
        q = float(np.einsum("gk,gk->g", self._bank.theta, Z)[0])
        return max(0.0, q) * self._scale, 0.0, (q, Z)

    def _observe(self, s, played):
        q, Z = played[2]
        self._bank.step(s / self._scale, np.array([q]), Z)


# --------------------------------------------------------------- ACIBet


class ACIBet(_Tracker):
    """Adaptive conformal inference by betting (Podkopaev, Xu and Lee 2024,
    arXiv 2412.19318, Algorithm 1, Krichevsky-Trofimov strategy).

    The radius is a bet ``lambda_t W_t``: the wealth ``W`` grows when the
    coverage indicator moves against the bet. No step size to choose.

    Parameters
    ----------
    alpha : float, default=0.1
    initial_wealth : float, default=1.0
        Starting wealth. The paper uses 1 on scores of order 1.
    unit_free : bool, default=True
        Multiply the starting wealth by the mean calibration score, so the
        result does not depend on the unit of the data.
    """

    def __init__(self, estimator=None, alpha: float = 0.1, initial_wealth: float = 1.0, unit_free: bool = True):
        super().__init__(estimator, alpha)
        self.initial_wealth = float(initial_wealth)
        self.unit_free = bool(unit_free)

    def _start(self, s):
        w = self.initial_wealth
        if self.unit_free:
            sc = float(np.mean(s)) if s.size else 1.0
            w = w * (sc if sc > 0 and np.isfinite(sc) else 1.0)
        self._W, self._lam, self._s, self._t = w, 0.0, 0.0, 1
        for v in s:
            self._observe(float(v), self._play())

    def _play(self):
        return self._s, 0.0, None

    def _observe(self, s, played):
        issued = played[0]
        g = (1.0 if s <= issued else 0.0) - (1 - self.alpha)
        self._W = self._W - g * issued
        self._lam = self._t / (self._t + 1) * self._lam - g / (self._t + 1)
        self._s = self._lam * self._W
        self._t += 1


# ----------------------------------------------------------------- BCACI


class BCACI(_Tracker):
    """Bias-corrected adaptive conformal inference (Lade et al. 2026, arXiv
    2604.13253, Algorithm 1).

    ACI on a window of signed errors that also re-centres the interval on an
    exponentially smoothed bias ``b`` once ``|b|`` exceeds ``k`` times the
    median absolute deviation of the window. Needs signed errors.

    Parameters
    ----------
    alpha : float, default=0.1
    gamma : float, default=0.005
        ACI step on the working level.
    lam : float, default=0.05
        Smoothing of the bias.
    k : float, default=0.5
    window : int, default=200
    n0 : int, default=50
        Errors seen before the bias is first estimated.
    clip : bool, default=False
        False follows the algorithm: the radius is ``inf`` when the conformal
        rank exceeds the window and 0 when the working level reaches 1. True
        holds the working level in ``[1e-4, 1 - 1e-4]`` and caps the rank,
        so the widest interval is the largest past error; the method's
        guarantee does not cover that rule.
    """

    _signed = True

    def __init__(self, estimator=None, alpha: float = 0.1, gamma: float = 0.005, lam: float = 0.05, k: float = 0.5,
                 window: int = 200, n0: int = 50, clip: bool = False):
        super().__init__(estimator, alpha)
        self.gamma, self.lam, self.k = float(gamma), float(lam), float(k)
        self.window, self.n0, self.clip = int(window), int(n0), bool(clip)

    def _start(self, e):
        self._alpha_t = self.alpha
        self._b = 0.0
        self._init = False
        self._buf = []
        self._cache = None
        for v in e:
            self._observe(float(v), self._play())

    def _state(self):
        if self._cache is None:
            B = np.asarray(self._buf, dtype=np.float64)
            if len(B) == 0:
                self._cache = (0.0, 0.0)
                return self._cache
            tau = self.k * float(np.median(np.abs(B - np.median(B))))
            if self._init and abs(self._b) > tau:
                sc, sh = np.abs(B - self._b), self._b
            else:
                sc, sh = np.abs(B), 0.0
            n = len(sc)
            if self.clip:
                a = float(np.clip(self._alpha_t, 1e-4, 1 - 1e-4))
                level = min(1.0, math.ceil((n + 1) * (1 - a) - 1e-9) / n)
                self._cache = (float(np.quantile(sc, level, method="inverted_cdf")), float(sh))
                return self._cache
            a = float(self._alpha_t)
            if a >= 1.0:
                self._cache = (0.0, float(sh))
                return self._cache
            level = math.ceil((n + 1) * (1 - a) - 1e-9) / n if a > 0 else math.inf
            if level > 1.0:
                self._cache = (math.inf, float(sh))
            else:
                self._cache = (float(np.quantile(sc, level, method="inverted_cdf")), float(sh))
        return self._cache

    def _level(self):
        return float(self._alpha_t)

    def _play(self):
        r, sh = self._state()
        return r, sh, None

    def _observe(self, e, played):
        self._buf.append(float(e))
        if len(self._buf) > self.window:
            del self._buf[0]
        err = 1.0 if abs(e - played[1]) > played[0] else 0.0
        self._alpha_t = self._alpha_t + self.gamma * (self.alpha - err)
        if not self._init and len(self._buf) >= self.n0:
            self._b = float(np.mean(self._buf))
            self._init = True
        elif self._init:
            self._b = (1 - self.lam) * self._b + self.lam * float(e)
        self._cache = None


# -------------------------------------------------------- RollingOriginCP


class RollingOriginCP(_Tracker):
    """Rolling-origin conformal prediction (Halkiewicz 2026, arXiv
    2605.08422, Algorithm 1).

    The radius is the empirical ``1 - alpha`` quantile of the ``m`` most
    recent errors. Unless ``m`` is given, it is chosen at calibration by
    Winkler cross-validation over 30 candidates in ``[0.1, 4] T^(2/3)``,
    scored on the later half of the calibration scores.

    Parameters
    ----------
    alpha : float, default=0.1
    m : int or None, default=None
    grid_points : int, default=30
    """

    def __init__(self, estimator=None, alpha: float = 0.1, m=None, grid_points: int = 30):
        super().__init__(estimator, alpha)
        self.m = m
        self.grid_points = int(grid_points)

    def _q(self, hist):
        return _inv_cdf(hist, 1 - self.alpha) if len(hist) else 0.0

    def _start(self, s):
        self._scores = [float(v) for v in s]
        self.m_ = self.m
        if self.m_ is None:
            T = len(self._scores)
            if T < 8:
                self.m_ = max(T, 1)
                return
            base = T ** (2 / 3)
            cands = sorted({int(min(max(round(c * base), 2), T)) for c in np.linspace(0.1, 4.0, self.grid_points)})
            start = T // 2
            arr = np.asarray(self._scores)
            best, best_w = cands[0], np.inf
            for m in cands:
                w = 0.0
                for t in range(start, T):
                    q = self._q(arr[max(0, t - m) : t])
                    w += 2 * q + (2 / self.alpha) * max(arr[t] - q, 0.0)
                if w < best_w:
                    best, best_w = m, w
            self.m_ = best

    def _play(self):
        m = self.m_ or max(len(self._scores), 1)
        return self._q(self._scores[-m:]), 0.0, None

    def _observe(self, s, played):
        self._scores.append(float(s))
        keep = 4 * (self.m_ or 1) + 10
        if len(self._scores) > keep:
            del self._scores[: len(self._scores) - keep]


# --------------------------------------------------------------- DriftOCP


def _exceedance_quantile(scores, alpha):
    """The score ``q`` for which the share of scores above ``q`` is closest to
    alpha (the larger ``q`` on a tie)."""
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = s.size
    target = alpha * n
    k = int(math.floor(target))
    if target - k > 0.5 + 1e-12:
        k += 1
    k = min(max(k, 0), n - 1)
    return float(s[n - 1 - k])


class DriftOCP(_Tracker):
    """Online conformal prediction with drift detection (Liang, Ren and Chen
    2026, arXiv 2602.16537, Algorithms 1 and 2, pretrained-score case).

    Time is cut into stages, each into rounds of 3, 9, 27, ... steps. The
    radius is fixed during a round; at the end of a round it is set to the
    score whose exceedance share is closest to ``alpha``. A drift test on the
    running coverage error restarts the rounds.

    Parameters
    ----------
    alpha : float, default=0.1
    sigma : float, default=4.0
        Threshold of the drift test (the paper's experiments).
    min_window : int, default=10
        No test on stretches shorter than this.
    base : int, default=3
    """

    def __init__(self, estimator=None, alpha: float = 0.1, sigma: float = 4.0, min_window: int = 10, base: int = 3):
        super().__init__(estimator, alpha)
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be in (0, 1).")
        self.sigma, self.min_window, self.base = float(sigma), int(min_window), int(base)

    def _start(self, s):
        if s.size == 0:
            raise ValueError("DriftOCP needs calibration scores for its first radius.")
        self._q = _exceedance_quantile(s, self.alpha)
        self.round_, self.n_drifts_ = 1, 0
        self._cover, self._round_scores = [], []

    def _drift(self):
        c = np.asarray(self._cover)
        m = c.size
        if m < self.min_window:
            return False
        tail = np.cumsum(c[::-1])[::-1]
        length = np.arange(m, 0, -1)
        ok = length >= self.min_window
        return bool(np.any(np.abs(tail[ok]) / np.sqrt(length[ok]) > self.sigma))

    def _play(self):
        return self._q, 0.0, None

    def _observe(self, s, played):
        self._round_scores.append(float(s))
        self._cover.append((1.0 if s <= self._q else 0.0) - (1.0 - self.alpha))
        if self._drift():
            self.round_ = 1
            self.n_drifts_ += 1
            self._cover, self._round_scores = [], []
        elif len(self._round_scores) == self.base**self.round_:
            self._q = _exceedance_quantile(self._round_scores, self.alpha)
            self.round_ += 1
            self._cover, self._round_scores = [], []


# -------------------------------------------------------------------- RCI


class RCI(_Tracker):
    """Rolling conformal inference (Feldman, Bates and Romano, "Achieving
    Risk Control in Online Learning Settings", 2023; reference code
    Shai128/rci).

    No hold-out set: the radius starts at the finite-sample ``1 - alpha``
    quantile of the calibration errors (with the reference's setup, the
    in-sample errors of the model fitted on all training data) and then
    moves by ``q_{t+1} = q_t + lr (1{s_t > q_t} - alpha)``.

    Parameters
    ----------
    alpha : float, default=0.1
    lr : float, default=0.05
        Step size. With ``unit_free=True`` (default) it is multiplied by the
        mean calibration error, so the result does not depend on the unit.
    init_quantile : {"empirical", "zero"}, default="empirical"
    eps_q : float, default=1e-6
        Floor of the radius (also scaled with ``unit_free``).

    Notes
    -----
    Within a batch the update compares each outcome with the current radius,
    not the one issued, as in the reference.
    """

    def __init__(self, estimator=None, alpha: float = 0.1, lr: float = 0.05, init_quantile: str = "empirical",
                 eps_q: float = 1e-6, unit_free: bool = True):
        super().__init__(estimator, alpha)
        if lr <= 0:
            raise ValueError("lr must be > 0.")
        if init_quantile not in ("empirical", "zero"):
            raise ValueError("init_quantile must be 'empirical' or 'zero'.")
        self.lr, self.init_quantile, self.eps_q, self.unit_free = float(lr), init_quantile, float(eps_q), bool(unit_free)

    def _start(self, s):
        sc = float(np.mean(s)) if (self.unit_free and s.size) else 1.0
        self._scale = sc if (np.isfinite(sc) and sc > 0) else (0.0 if self.unit_free else 1.0)
        floor = self.eps_q * self._scale
        if self.init_quantile == "empirical":
            if s.size == 0:
                raise ValueError("RCI needs calibration scores with init_quantile='empirical'.")
            n = s.shape[0]
            level = min(1.0, np.ceil((n + 1.0) * (1.0 - self.alpha) - 1e-9) / n)
            self._q = float(max(floor, np.quantile(s, level)))
        else:
            self._q = float(floor)

    def _play(self):
        return self._q, 0.0, None

    def _observe(self, s, played):
        err = 1.0 if s > self._q else 0.0
        self._q = max(self.eps_q * self._scale, self._q + self.lr * self._scale * (err - self.alpha))


# ------------------------------------------------------- clipped variants


class ClippedACI(_Tracker):
    """Adaptive conformal inference with a clipped working level and the
    plain empirical quantile.

    ``alpha_{t+1} = clip(alpha_t + gamma (alpha - err_t), eps, 1 - eps)`` and
    the radius is ``np.quantile(window, 1 - alpha_t)`` (linear
    interpolation) of the last ``window`` errors, so it is always finite.
    This is ACI as many libraries implement it, and as the large-scale study
    ran it (``ACI_EnbPI``, on the residual window of EnbPI). The clip removes
    the guarantee of Gibbs and Candes; for that use
    :class:`pyconformal.AdaptiveConformalInference`.

    Parameters
    ----------
    alpha : float, default=0.1
    gamma : float, default=0.005
    eps : float, default=1e-4
    window : int or None, default=None
        Errors kept; None keeps all the calibration errors and adds new ones
        without dropping any. The study used the EnbPI window (as many
        errors as training rows).
    """

    def __init__(self, estimator=None, alpha: float = 0.1, gamma: float = 0.005, eps: float = 1e-4, window=None):
        super().__init__(estimator, alpha)
        if not gamma > 0:
            raise ValueError("gamma must be > 0.")
        if not 0 < eps < 0.5:
            raise ValueError("eps must be in (0, 0.5).")
        self.gamma, self.eps, self.window = float(gamma), float(eps), window

    def _start(self, s):
        if s.size == 0:
            raise ValueError("ClippedACI needs calibration scores.")
        w = s.size if self.window is None else int(self.window)
        self._win = list(s[-w:]) if self.window is not None else list(s)
        self._alpha_t = self.alpha

    def _level(self):
        return float(self._alpha_t)

    def _play(self):
        a = float(np.clip(self._alpha_t, self.eps, 1.0 - self.eps))
        return float(np.quantile(np.asarray(self._win), 1 - a)), 0.0, None

    def _observe(self, s, played):
        err = 1.0 if s > played[0] else 0.0
        self._alpha_t = float(np.clip(self._alpha_t + self.gamma * (self.alpha - err), self.eps, 1.0 - self.eps))
        self._win.append(float(s))
        if self.window is not None and len(self._win) > int(self.window):
            del self._win[0]


class ClippedDtACI(_Tracker):
    """Dynamically-tuned ACI with expert levels clipped to [0, 1].

    Follows ``FACI`` in salesforce/online_conformal: eight ACI experts with
    steps ``0.001 * 2^k``, exponential weights with step ``eta`` and mixing
    ``sigma = 1 / (2 I)``; the radius is the empirical quantile (inverted
    CDF) of the past errors at one minus the weighted mean level; no update
    until more than ``1 / alpha`` errors have been seen. Because the levels
    cannot leave [0, 1] the widest interval is the largest past error, and
    the guarantee of Gibbs and Candes does not hold; for that use
    :class:`pyconformal.DtACI`. This is the study's ``DtACI`` column.

    Parameters
    ----------
    alpha : float, default=0.1
    interval : int, default=100
        Horizon ``I`` that sets ``eta`` and ``sigma``.
    window : int or None, default=None
    """

    def __init__(self, estimator=None, alpha: float = 0.1, interval: int = 100, window=None):
        super().__init__(estimator, alpha)
        self.interval, self.window = int(interval), window

    def _start(self, s):
        a = self.alpha
        self._gammas = np.asarray([0.001 * 2**k for k in range(8)])
        self._k = len(self._gammas)
        I = self.interval
        self._sigma = 1 / (2 * I)
        denom = ((1 - a) ** 2 * a**3 + a**2 * (1 - a) ** 3) / 3
        self._eta = np.sqrt(3 / I) * np.sqrt((np.log(I * self._k) + 2) / denom)
        self._alphas = np.full(self._k, a)
        self._log_w = np.zeros(self._k)
        self._res = []
        for v in s:
            self._observe(float(v), None)

    def _working(self):
        return float(np.dot(np.exp(self._log_w - _lse(self._log_w)), self._alphas))

    def _level(self):
        return self._working()

    def _play(self):
        return _inv_cdf(np.abs(self._res), 1 - self._working()), 0.0, None

    def _observe(self, s, played):
        s = abs(s)
        res = self._res
        coverage = 1 - self.alpha
        if len(res) > math.floor(1 / (1 - coverage)):
            beta = float(np.mean(np.asarray(res) >= s))
            losses = _pinball_loss(beta, self._alphas, 1 - coverage)
            wbar = self._log_w - self._eta * losses
            self._log_w = _lse_mix(wbar, _lse(wbar), 1 - self._sigma, self._sigma / self._k)
            self._log_w = self._log_w - _lse(self._log_w)
            err = self._alphas > beta
            self._alphas = np.clip(self._alphas + self._gammas * ((1 - coverage) - err), 0, 1)
        res.append(s)
        if self.window is not None and len(res) > int(self.window):
            del res[0]


class WeightedQuantileConformal(_Tracker):
    """Recency-weighted empirical quantile of past errors.

    The radius is the weighted ``1 - alpha`` quantile of the kept errors,
    with weight ``decay^d`` on the error seen ``d`` steps ago and no weight
    on the point being predicted. Simple and always finite, but without the
    finite-sample bound of non-exchangeable conformal prediction (Barber et
    al. 2023), which puts weight on the test point; for that use
    :class:`pyconformal.NonexchangeableConformal`.

    The large-scale study ran it as ``WeightedConformal`` (``decay=0.95``,
    every error kept) and as ``NexCP`` (``decay=0.99``, a window as long as
    the calibration set).

    Parameters
    ----------
    alpha : float, default=0.1
    decay : float, default=0.95
    window : int or None, default=None
        None keeps every error; ``"calibration"`` keeps as many as there
        were calibration errors.
    """

    def __init__(self, estimator=None, alpha: float = 0.1, decay: float = 0.95, window=None):
        super().__init__(estimator, alpha)
        if not 0 < decay <= 1:
            raise ValueError("decay must be in (0, 1].")
        self.decay, self.window = float(decay), window

    def _start(self, s):
        if s.size == 0:
            raise ValueError("WeightedQuantileConformal needs calibration scores.")
        self._win = list(s)
        if self.window is None:
            self._cap = None
        elif self.window == "calibration":
            self._cap = s.size
        else:
            self._cap = int(self.window)
            self._win = self._win[-self._cap:]

    def _play(self):
        v = np.asarray(self._win, dtype=np.float64)
        n = v.size
        w = self.decay ** (n - 1 - np.arange(n, dtype=np.float64))
        w = w / w.sum()
        idx = np.argsort(v)
        sv, sw = v[idx], w[idx]
        c = np.cumsum(sw)
        if c[-1] <= 0:
            return float(np.quantile(v, 1 - self.alpha)), 0.0, None
        c = c / c[-1]
        pos = min(int(np.searchsorted(c, 1 - self.alpha)), n - 1)
        return float(sv[pos]), 0.0, None

    def _observe(self, s, played):
        self._win.append(float(s))
        if self._cap is not None and len(self._win) > self._cap:
            del self._win[0]

