"""Conformal Decision Theory (Lekeufack, Angelopoulos, Bajcsy, Jordan and
Malik, 2024): online calibration of downstream decision rules with provable
long-run risk control for arbitrary non-exchangeable streams.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from pyconformal._base import _Conformal

__all__ = ["ConformalDecisionControl", "DecisionResult"]


@dataclass
class DecisionResult:
    """Output of :meth:`ConformalDecisionControl.run`.

    Attributes
    ----------
    lambdas : ndarray of shape (T,)
        Decision parameter ``lambda_t`` applied at each step before observing
        the outcome.
    losses : ndarray of shape (T,)
        Realized bounded decision loss ``L_t(lambda_t)`` at each step.
    mean_loss : float
        Empirical average decision loss over the stream.
    """

    lambdas: np.ndarray
    losses: np.ndarray
    mean_loss: float


class ConformalDecisionControl(_Conformal):
    """Online Conformal Decision Theory controller
    (Lekeufack, Angelopoulos, Bajcsy, Jordan and Malik, 2024).

    Directly calibrates a scalar decision conservatism parameter ``lambda_t``
    on an online stream (for example safety margin in control, abstention
    threshold in triage, or inventory buffer) via online gradient feedback on
    realized decision loss ``L_t(lambda_t) in [0, B]``::

        lambda_{t+1} = lambda_t + lr * (L_t(lambda_t) - alpha)

    (or subtracted when ``direction="increasing"``). When ``lambda_t`` is
    eventually safe (i.e. sufficiently large ``lambda`` yields loss
    ``<= alpha``), this achieves distribution-free long-run decision risk
    control::

        (1 / T) * sum_{t=1}^T L_t(lambda_t) <= alpha + O(1 / T)

    for **any** deterministic or adversarial sequence, without requiring
    exchangeability or intermediate prediction sets.

    Parameters
    ----------
    alpha : float, default=0.1
        Target long-run average decision loss in ``(0, B)``.
    lr : float, default=0.05
        Positive step size ``eta`` for updating ``lambda_t``.
    B : float, default=1.0
        Upper bound on the per-step decision loss ``L_t``.
    init_lambda : float, default=0.0
        Initial decision parameter ``lambda_0``.
    direction : {"decreasing", "increasing"}, default="decreasing"
        ``"decreasing"`` means larger ``lambda`` is safer (lower loss);
        ``"increasing"`` means smaller ``lambda`` is safer.
    bounds : tuple of (float, float) or None, default=None
        Optional ``(lo, hi)`` clamping on ``lambda_t``. Note: clamping breaks
        the worst-case guarantee if the safe region lies outside ``bounds``.

    Reference
    ---------
    Lekeufack, Angelopoulos, Bajcsy, Jordan and Malik (2024). Conformal
    decision theory: safe autonomous decisions from imperfect predictions.
    arXiv:2310.05921.
    """

    _calibration_attrs = ("lambda_t_", "n_steps_", "cum_loss_")

    def __init__(
        self,
        alpha: float = 0.1,
        lr: float = 0.05,
        B: float = 1.0,
        init_lambda: float = 0.0,
        direction: str = "decreasing",
        bounds: tuple[float, float] | None = None,
    ):
        B = float(B)
        if not (math.isfinite(B) and B > 0.0):
            raise ValueError("B must be a positive finite float.")
        self.B = B
        a = float(alpha)
        if not (math.isfinite(a) and 0.0 < a < B):
            raise ValueError(f"alpha must lie strictly between 0 and B={B}.")
        self.alpha = a
        lr = float(lr)
        if not (math.isfinite(lr) and lr > 0.0):
            raise ValueError("lr must be a positive finite float.")
        self.lr = lr
        il = float(init_lambda)
        if not math.isfinite(il):
            raise ValueError("init_lambda must be finite.")
        self.init_lambda = il
        if direction not in ("decreasing", "increasing"):
            raise ValueError("direction must be 'decreasing' or 'increasing'.")
        self.direction = direction
        if bounds is not None:
            lo, hi = float(bounds[0]), float(bounds[1])
            if not (lo <= hi):
                raise ValueError("bounds must satisfy lo <= hi.")
            self.bounds = bounds
            self._bounds = (lo, hi)
        else:
            self.bounds = None
            self._bounds = None
        self.reset()

    def reset(self):
        """Reset online controller to ``init_lambda``."""
        self.lambda_t_ = self.init_lambda
        self.n_steps_ = 0
        self.cum_loss_ = 0.0
        return self

    def calibrate(self, losses=None, *, loss_fn=None, data=None):
        """Optionally warm up the controller on historical losses or a
        ``(loss_fn, data)`` stream."""
        self.reset()
        if losses is not None:
            for lv in np.asarray(losses, dtype=float).ravel():
                self.update(float(lv))
        elif loss_fn is not None and data is not None:
            self.run(loss_fn=loss_fn, data=data)
        return self

    def threshold(self) -> float:
        """Current decision parameter ``lambda_t`` for the next step."""
        return float(self.lambda_t_)

    def update(self, loss: float) -> float:
        """Observe realized decision loss ``loss in [0, B]`` and update
        ``lambda_t``; returns the updated ``lambda_t``."""
        lv = float(loss)
        if not math.isfinite(lv) or lv < -1e-12 or lv > self.B + 1e-12:
            raise ValueError(f"loss must lie in [0, B={self.B}], got {lv}.")
        lv = min(max(lv, 0.0), self.B)
        sign = 1.0 if self.direction == "decreasing" else -1.0
        nxt = self.lambda_t_ + sign * self.lr * (lv - self.alpha)
        if self._bounds is not None:
            nxt = min(max(nxt, self._bounds[0]), self._bounds[1])
        self.lambda_t_ = nxt
        self.n_steps_ += 1
        self.cum_loss_ += lv
        return float(self.lambda_t_)

    def run(self, loss_fn, data) -> DecisionResult:
        """Replay a stream of observations ``data``, calling
        ``loss_fn(item, lambda_t) -> float`` at each step."""
        items = list(data)
        T = len(items)
        if T == 0:
            raise ValueError("data must be non-empty.")
        lams = np.empty(T, dtype=float)
        losses = np.empty(T, dtype=float)
        for t, item in enumerate(items):
            lam = self.threshold()
            lams[t] = lam
            lv = float(loss_fn(item, lam))
            losses[t] = lv
            self.update(lv)
        return DecisionResult(lambdas=lams, losses=losses, mean_loss=float(losses.mean()))
