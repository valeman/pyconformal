"""Conformal risk control (CRC) and Learn Then Test (LTT).

* :class:`ConformalRiskControl` controls the expected value of any bounded,
  monotone loss ``L(lambda) in [0, B]`` at level ``alpha`` in finite samples
  under exchangeability (Angelopoulos et al., ICLR 2024).
* :class:`LearnThenTest` controls any bounded (possibly non-monotone) risk
  with high probability ``1 - delta`` via finite-sample p-values and
  multiple-testing control (Angelopoulos et al., JACM 2025).
"""

from __future__ import annotations

import math

import numpy as np

from pyconformal._base import _Conformal
from pyconformal._quantile import _check_alpha

__all__ = ["ConformalRiskControl", "LearnThenTest"]


def _check_B(B: float) -> float:
    B = float(B)
    if not (math.isfinite(B) and B > 0.0):
        raise ValueError(f"B must be a positive finite number, got {B}.")
    return B


def _check_alpha_risk(alpha: float, B: float) -> float:
    alpha = float(alpha)
    if not (math.isfinite(alpha) and 0.0 < alpha < B):
        raise ValueError(f"alpha must lie strictly between 0 and B={B}, got {alpha}.")
    return alpha


def _binom_cdf(k: int, n: int, p: float) -> float:
    """Exact P(Bin(n, p) <= k) computed in log-space (no SciPy)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    # Use upper tail if summing fewer terms improves speed/precision
    if k > n - k - 1:
        return max(0.0, 1.0 - _binom_sf(k, n, p))
    log_p = math.log(p)
    log_q = math.log1p(-p)
    lg_n1 = math.lgamma(n + 1)
    # Exact log-space PMF sum in double precision
    log_pmf = np.fromiter(
        (lg_n1 - math.lgamma(int(j) + 1) - math.lgamma(n - int(j) + 1) + int(j) * log_p + (n - int(j)) * log_q
         for j in range(k + 1)),
        dtype=np.float64,
        count=k + 1,
    )
    m = float(np.max(log_pmf))
    if not math.isfinite(m):
        return 0.0
    s = float(np.sum(np.exp(log_pmf - m)))
    return min(1.0, math.exp(m) * s)


def _binom_sf(k: int, n: int, p: float) -> float:
    """Exact P(Bin(n, p) > k) = P(Bin(n, 1-p) <= n - 1 - k)."""
    return _binom_cdf(n - 1 - k, n, 1.0 - p)


def _eval_loss_matrix(self_obj, X, y, y_pred, losses, lambdas, B: float):
    """Validate and return ``(loss_matrix, lambdas_1d)`` of shapes ``(n, m)`` and ``(m,)``."""
    if lambdas is None:
        raise TypeError("calibrate() needs the candidate parameter grid lambdas.")
    lam = np.asarray(lambdas, dtype=float).ravel()
    if lam.size == 0 or not np.all(np.isfinite(lam)):
        raise ValueError("lambdas must be a non-empty array of finite numbers.")

    if losses is not None:
        if X is not None or y is not None or y_pred is not None:
            raise TypeError("Pass losses= alone, or predictions/X with y and loss_fn.")
        L = np.asarray(losses, dtype=float)
        if L.ndim != 2:
            raise ValueError("losses must be a 2-D array of shape (n_cal, n_lambdas).")
        if L.shape[0] == 0 or L.shape[1] != lam.size:
            raise ValueError(f"losses must have shape (n_cal, {lam.size}) with n_cal >= 1.")
    else:
        if self_obj.loss_fn is None:
            raise TypeError("Pass losses=, or supply loss_fn=... when calibrating from predictions and y.")
        if y is None:
            raise TypeError("calibrate() needs outcomes y when losses= is not given.")
        preds = self_obj._output(X, y_pred)
        yv = np.asarray(y)
        n = yv.shape[0]
        if preds.shape[0] != n or n == 0:
            raise ValueError("Predictions and y must be non-empty with the same length.")
        cols = []
        for lv in lam:
            col = np.asarray(self_obj.loss_fn(preds, yv, float(lv)), dtype=float).ravel()
            if col.shape[0] != n:
                raise ValueError("loss_fn(y_pred, y, lam) must return a 1-D array of length n_cal.")
            cols.append(col)
        L = np.column_stack(cols)

    if not np.all(np.isfinite(L)):
        raise ValueError("losses must be finite.")
    if np.any(L < -1e-12) or np.any(L > B + 1e-12):
        raise ValueError(f"losses must lie in [0, B={B}].")
    L = np.clip(L, 0.0, B)
    return L, lam


class ConformalRiskControl(_Conformal):
    """Conformal risk control (Angelopoulos, Bates, Fisch, Lei and Schuster, ICLR 2024).

    Extends split conformal prediction from binary miscoverage to any bounded,
    monotone loss ``L_i(lambda) in [0, B]`` (for example false negative rate
    in multi-label classification, F1-score surrogates, or segmentation IoU
    loss).

    When ``direction="decreasing"`` (the default, meaning larger ``lambda``
    produces smaller or equal losses), the calibrated threshold is::

        lambda_hat = min { lambda in lambdas : (sum_i L_i(lambda) + B) / (n + 1) <= alpha }

    Under exchangeability of the calibration set and the test point, this
    guarantees::

        E[ L_{n+1}(lambda_hat) ] <= alpha

    at any finite calibration size ``n``. If no value on the grid satisfies
    the bound (for example when ``B / (n + 1) > alpha``), :meth:`threshold`
    returns ``+inf`` (or ``-inf`` when ``direction="increasing"``).

    Works directly from a precomputed ``(n_cal, n_lambdas)`` loss matrix::

        crc = ConformalRiskControl(alpha=0.1, B=1.0)
        crc.calibrate(losses=loss_matrix, lambdas=grid)
        lam = crc.threshold()

    or from predictions / an estimator together with ``loss_fn(y_pred, y, lam)``.

    Parameters
    ----------
    estimator : object or None, default=None
        Optional model with ``predict`` (or ``predict_proba`` if ``model_method``
        is overridden by a subclass). None when calibrating from ``losses=`` or
        ``y_pred=``.
    alpha : float, default=0.1
        Target risk level in ``(0, B)``.
    B : float, default=1.0
        Upper bound on the per-sample loss (losses must lie in ``[0, B]``).
    loss_fn : callable or None, default=None
        Optional callable ``loss_fn(y_pred, y, lam) -> (n_cal,)`` returning
        per-sample losses in ``[0, B]``.
    direction : {"decreasing", "increasing"}, default="decreasing"
        Monotonicity of the loss with respect to ``lambda``:
        ``"decreasing"`` selects the smallest ``lambda`` satisfying the risk
        bound; ``"increasing"`` selects the largest.
    check_monotone : bool, default=True
        Verify that the calibration losses are monotone along the sorted
        ``lambdas`` grid (within ``1e-12``).

    Reference
    ---------
    Angelopoulos, Bates, Fisch, Lei and Schuster (2024). Conformal risk
    control. ICLR 2024. arXiv:2208.02814.
    """

    _calibration_attrs = ("lambdas_", "empirical_risks_", "upper_bounds_", "lambda_hat_", "n_cal_")

    def __init__(
        self,
        estimator=None,
        alpha: float = 0.1,
        B: float = 1.0,
        loss_fn=None,
        direction: str = "decreasing",
        check_monotone: bool = True,
    ):
        self.estimator = estimator
        self.B = _check_B(B)
        self.alpha = _check_alpha_risk(alpha, self.B)
        self.loss_fn = loss_fn
        if direction not in ("decreasing", "increasing"):
            raise ValueError("direction must be 'decreasing' or 'increasing'.")
        self.direction = direction
        self.check_monotone = bool(check_monotone)
        self.lambdas_ = None
        self.empirical_risks_ = None
        self.upper_bounds_ = None
        self.lambda_hat_ = None
        self.n_cal_ = None

    def calibrate(self, X=None, y=None, *, y_pred=None, losses=None, lambdas=None):
        """Calibrate the risk-controlling parameter on a held-out set."""
        L, lam = _eval_loss_matrix(self, X, y, y_pred, losses, lambdas, self.B)
        order = np.argsort(lam, kind="mergesort")
        lam = lam[order]
        L = L[:, order]
        if self.check_monotone and lam.size > 1:
            diffs = np.diff(L, axis=1)
            if self.direction == "decreasing" and np.any(diffs > 1e-10):
                raise ValueError(
                    "losses must be non-increasing in lambda when direction='decreasing' "
                    "(use LearnThenTest for non-monotone losses, or set check_monotone=False)."
                )
            if self.direction == "increasing" and np.any(diffs < -1e-10):
                raise ValueError(
                    "losses must be non-decreasing in lambda when direction='increasing' "
                    "(use LearnThenTest for non-monotone losses, or set check_monotone=False)."
                )
        n = L.shape[0]
        emp = L.mean(axis=0)
        ub = (L.sum(axis=0) + self.B) / (n + 1)
        self.lambdas_ = lam
        self.empirical_risks_ = emp
        self.upper_bounds_ = ub
        self.n_cal_ = n
        self.lambda_hat_ = self.threshold(self.alpha)
        return self

    def threshold(self, alpha: float | None = None) -> float:
        """Return the risk-controlling parameter ``lambda_hat`` for level ``alpha``.

        Returns ``+inf`` (``-inf`` for ``direction="increasing"``) when no
        candidate on the grid satisfies ``(sum L_i(lambda) + B) / (n + 1) <= alpha``.
        """
        if self.lambdas_ is None:
            raise RuntimeError("Call calibrate() before threshold().")
        a = self.alpha if alpha is None else _check_alpha_risk(alpha, self.B)
        ok = np.flatnonzero(self.upper_bounds_ <= a + 1e-15)
        if ok.size == 0:
            return math.inf if self.direction == "decreasing" else -math.inf
        idx = int(ok[0]) if self.direction == "decreasing" else int(ok[-1])
        return float(self.lambdas_[idx])

    def set_params(self, **params):
        """Change parameters; changing only ``alpha`` updates ``lambda_hat_``
        without discarding calibration."""
        if set(params) <= {"alpha"} and self.lambdas_ is not None:
            self.alpha = _check_alpha_risk(params["alpha"], self.B)
            self.lambda_hat_ = self.threshold(self.alpha)
            return self
        return super().set_params(**params)


class LearnThenTest(_Conformal):
    """Learn Then Test (Angelopoulos, Bates, Candes, Jordan and Lei, JACM 2025).

    Selects a subset of candidate hyperparameters ``lambdas`` whose true
    risk ``R(lambda) = E[L(lambda)]`` is guaranteed to satisfy::

        P( forall lambda in valid_lambdas_,  R(lambda) <= alpha ) >= 1 - delta

    Unlike :class:`ConformalRiskControl`, Learn Then Test does **not** require
    the loss to be monotone in ``lambda``, and provides a high-probability
    guarantee across all selected configurations simultaneously via valid
    finite-sample p-values and family-wise error rate (FWER) control.

    Parameters
    ----------
    estimator : object or None, default=None
        Optional model used with ``loss_fn`` when ``losses=`` is not given.
    alpha : float, default=0.1
        Target risk upper bound in ``(0, B)``.
    delta : float, default=0.05
        Error probability in ``(0, 1)`` for the high-probability guarantee
        (FWER level).
    B : float, default=1.0
        Upper bound on the per-sample loss.
    loss_fn : callable or None, default=None
        Optional callable ``loss_fn(y_pred, y, lam) -> (n_cal,)``.
    bound : {"hb", "binomial", "hoeffding", "bentkus"}, default="hb"
        Finite-sample p-value bound for testing ``H0: R(lambda) > alpha``:

        * ``"hb"``: minimum of the Hoeffding and Bentkus p-values (valid for
          any loss in ``[0, B]``).
        * ``"binomial"``: exact Binomial tail p-value ``P(Bin(n, alpha) <= sum L_i)``
          (strictly sharper; requires binary ``{0, 1}`` losses with ``B=1``).
        * ``"hoeffding"``: Hoeffding's inequality p-value.
        * ``"bentkus"``: Bentkus's inequality p-value.
    correction : {"bonferroni", "holm", "fixed_sequence"}, default="bonferroni"
        Multiple-testing FWER control procedure:

        * ``"bonferroni"``: accept every ``lambda`` with ``p <= delta / m``.
        * ``"holm"``: Holm-Bonferroni step-down procedure (uniformly at least
          as powerful as Bonferroni, exact FWER control).
        * ``"fixed_sequence"``: test candidates in the order given and stop at
          the first candidate with ``p > delta`` (order must be chosen without
          peeking at calibration data).

    Reference
    ---------
    Angelopoulos, Bates, Candes, Jordan and Lei (2025). Learn then test:
    calibrating predictive algorithms to achieve risk control. Journal of the
    ACM. arXiv:2110.01052.
    """

    _calibration_attrs = ("lambdas_", "empirical_risks_", "p_values_", "valid_mask_", "valid_lambdas_", "n_cal_")

    def __init__(
        self,
        estimator=None,
        alpha: float = 0.1,
        delta: float = 0.05,
        B: float = 1.0,
        loss_fn=None,
        bound: str = "hb",
        correction: str = "bonferroni",
    ):
        self.estimator = estimator
        self.B = _check_B(B)
        self.alpha = _check_alpha_risk(alpha, self.B)
        self.delta = _check_alpha(delta)
        self.loss_fn = loss_fn
        if bound not in ("hb", "binomial", "hoeffding", "bentkus"):
            raise ValueError("bound must be 'hb', 'binomial', 'hoeffding', or 'bentkus'.")
        self.bound = bound
        if correction not in ("bonferroni", "holm", "fixed_sequence"):
            raise ValueError("correction must be 'bonferroni', 'holm', or 'fixed_sequence'.")
        self.correction = correction
        self.lambdas_ = None
        self.empirical_risks_ = None
        self.p_values_ = None
        self.valid_mask_ = None
        self.valid_lambdas_ = None
        self.n_cal_ = None
        self._losses = None

    def _pvalues_for(self, L: np.ndarray, alpha: float) -> np.ndarray:
        n, m = L.shape
        p_target = alpha / self.B
        r_hat = L.mean(axis=0) / self.B
        pvals = np.empty(m, dtype=float)
        cdf_cache: dict[int, float] = {}
        for j in range(m):
            rj = float(r_hat[j])
            if self.bound == "binomial":
                k = int(round(float(L[:, j].sum())))
                pv = cdf_cache.get(k)
                if pv is None:
                    pv = _binom_cdf(k, n, p_target)
                    cdf_cache[k] = pv
                pvals[j] = pv
            else:
                gap = max(p_target - rj, 0.0)
                p_h = math.exp(-2.0 * n * gap * gap) if rj < p_target else 1.0
                if self.bound == "hoeffding":
                    pvals[j] = p_h
                else:
                    k_ceil = int(math.ceil(n * rj - 1e-12))
                    bc = cdf_cache.get(k_ceil)
                    if bc is None:
                        bc = _binom_cdf(k_ceil, n, p_target)
                        cdf_cache[k_ceil] = bc
                    p_b = min(1.0, math.e * bc)
                    pvals[j] = p_b if self.bound == "bentkus" else min(p_h, p_b)
        return pvals

    def _apply_correction(self, pvals: np.ndarray, delta: float) -> np.ndarray:
        m = pvals.size
        mask = np.zeros(m, dtype=bool)
        if self.correction == "bonferroni":
            mask = pvals <= delta / m
        elif self.correction == "holm":
            order = np.argsort(pvals, kind="mergesort")
            for rank, idx in enumerate(order):
                if pvals[idx] <= delta / (m - rank):
                    mask[idx] = True
                else:
                    break
        else:  # fixed_sequence
            for j in range(m):
                if pvals[j] <= delta:
                    mask[j] = True
                else:
                    break
        return mask

    def calibrate(self, X=None, y=None, *, y_pred=None, losses=None, lambdas=None):
        """Evaluate finite-sample p-values and select risk-controlling ``lambdas``."""
        L, lam = _eval_loss_matrix(self, X, y, y_pred, losses, lambdas, self.B)
        if self.bound == "binomial":
            if abs(self.B - 1.0) > 1e-12 or not np.all((L == 0.0) | (L == 1.0)):
                raise ValueError("bound='binomial' requires binary {0, 1} losses and B=1.0.")
        pvals = self._pvalues_for(L, self.alpha)
        mask = self._apply_correction(pvals, self.delta)
        self._losses = L
        self.lambdas_ = lam
        self.empirical_risks_ = L.mean(axis=0)
        self.p_values_ = pvals
        self.valid_mask_ = mask
        self.valid_lambdas_ = lam[mask]
        self.n_cal_ = L.shape[0]
        return self

    def select(self, alpha: float | None = None, delta: float | None = None) -> np.ndarray:
        """Return the valid risk-controlling ``lambdas`` at ``(alpha, delta)``."""
        if self._losses is None:
            raise RuntimeError("Call calibrate() before select().")
        a = self.alpha if alpha is None else _check_alpha_risk(alpha, self.B)
        d = self.delta if delta is None else _check_alpha(delta)
        pvals = self.p_values_ if a == self.alpha else self._pvalues_for(self._losses, a)
        mask = self._apply_correction(pvals, d)
        return self.lambdas_[mask]
