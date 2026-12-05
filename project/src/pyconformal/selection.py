"""Conformal selection with finite-sample False Discovery Rate (FDR) control
(Jin and Candes, JMLR 2023).

Given a regression/scoring model and a held-out calibration set, selects test
candidates whose unobserved outcome satisfies ``Y_j > threshold`` (or
``Y_j < threshold``) while rigorously controlling the finite-sample FDR at
level ``fdr`` via clipped monotone conformal p-values and Benjamini-Hochberg.
"""

from __future__ import annotations

import numpy as np

from pyconformal._base import _Conformal
from pyconformal._quantile import _check_alpha

__all__ = ["ConformalSelector"]


class ConformalSelector(_Conformal):
    """Selection by prediction with conformal p-values (Jin and Candes, JMLR 2023).

    Designed for screening and shortlisting pipelines (drug discovery, credit
    underwriting, hiring, lead scoring): selects test candidates whose
    unobserved continuous outcome ``Y_j`` exceeds a target threshold ``c_j``
    (or falls below ``c_j`` with ``direction="below"``) while controlling the
    **False Discovery Rate (FDR)** in finite samples::

        FDR = E[ #{selected j with Y_j <= c_j} / max(#{selected}, 1) ] <= fdr

    For ``direction="above"`` (testing ``H0_j: Y_j <= c_j`` against
    ``Y_j > c_j``), the clipped monotone score is::

        V_i = c_i - y_pred_i   if Y_i <= c_i   (null calibration point)
        V_i = +inf             if Y_i > c_i    (non-null calibration point)

    and the exact conformal p-value for a test candidate with ``V_hat_j = c_j - y_pred_j`` is::

        p_j = (1 + #{i : V_i <= V_hat_j}) / (n + 1)

    Applying Benjamini-Hochberg at level ``fdr`` to ``(p_1, ..., p_m)``
    guarantees exact finite-sample ``FDR <= fdr`` under exchangeability.

    Parameters
    ----------
    estimator : object or None, default=None
        Optional regressor with ``predict`` (and ``fit``). None when working
        from predictions ``y_pred=``.
    fdr : float, default=0.1
        Target False Discovery Rate in ``(0, 1)``.
    threshold : float, default=0.0
        Default scalar threshold ``c`` defining the target event ``Y > c``
        (or ``Y < c`` when ``direction="below"``). Per-sample thresholds can
        also be passed to ``calibrate(..., threshold=...)`` and
        ``select(..., threshold=...)``.
    direction : {"above", "below"}, default="above"
        ``"above"`` selects candidates with ``Y > threshold``;
        ``"below"`` selects candidates with ``Y < threshold``.
    randomized : bool, default=False
        If True, break ties randomly (smoothed conformal p-values).
    random_state : int, np.random.Generator or None, default=None
        Seed used when ``randomized=True``.

    Reference
    ---------
    Jin and Candes (2023). Selection by prediction with conformal p-values.
    Journal of Machine Learning Research 24(244), 1-41. arXiv:2210.01408.
    """

    _calibration_attrs = ("calibration_scores_", "_null_sorted", "_n_cal")

    def __init__(
        self,
        estimator=None,
        fdr: float = 0.1,
        threshold: float = 0.0,
        direction: str = "above",
        randomized: bool = False,
        random_state=None,
    ):
        self.estimator = estimator
        self.fdr = _check_alpha(fdr)
        self.threshold = float(threshold)
        if direction not in ("above", "below"):
            raise ValueError("direction must be 'above' or 'below'.")
        self.direction = direction
        self.randomized = bool(randomized)
        self.random_state = random_state
        self.calibration_scores_ = None
        self._null_sorted = None
        self._n_cal = None

    def _parse_threshold(self, threshold, n: int) -> np.ndarray:
        c = self.threshold if threshold is None else threshold
        if np.isscalar(c):
            val = float(c)
            if not np.isfinite(val):
                raise ValueError("threshold must be finite.")
            return np.full(n, val, dtype=float)
        arr = np.asarray(c, dtype=float).ravel()
        if arr.shape[0] != n or not np.all(np.isfinite(arr)):
            raise ValueError("threshold must be finite and match sample length.")
        return arr

    def calibrate(self, X=None, y=None, *, y_pred=None, threshold=None):
        """Compute clipped monotone scores on held-out calibration data."""
        if y is None:
            raise TypeError("calibrate() needs the calibration outcomes y.")
        yv = np.asarray(y, dtype=float).ravel()
        yhat = self._output(X, y_pred).ravel()
        n = yv.shape[0]
        if n == 0 or yhat.shape != yv.shape:
            raise ValueError("Predictions and y must be non-empty with the same length.")
        if not (np.all(np.isfinite(yv)) and np.all(np.isfinite(yhat))):
            raise ValueError("Predictions and y must be finite.")
        c = self._parse_threshold(threshold, n)
        if self.direction == "above":
            is_null = yv <= c
            v_all = np.where(is_null, c - yhat, np.inf)
        else:
            is_null = yv >= c
            v_all = np.where(is_null, yhat - c, np.inf)
        null_vals = np.sort(v_all[is_null])
        self._null_sorted = null_vals
        self._n_cal = n
        self.calibration_scores_ = v_all
        return self

    def predict_pvalue(self, X=None, *, y_pred=None, threshold=None) -> np.ndarray:
        """Conformal selection p-values of shape ``(m,)``."""
        if self._null_sorted is None:
            raise RuntimeError("Call calibrate() before predict_pvalue().")
        yhat = self._output(X, y_pred).ravel()
        m = yhat.shape[0]
        if m == 0 or not np.all(np.isfinite(yhat)):
            raise ValueError("Predictions must be non-empty and finite.")
        c = self._parse_threshold(threshold, m)
        v_test = (c - yhat) if self.direction == "above" else (yhat - c)
        ns = self._null_sorted
        n = self._n_cal
        if not self.randomized:
            le_count = np.searchsorted(ns, v_test, side="right")
            return (1.0 + le_count) / (n + 1.0)
        lt_count = np.searchsorted(ns, v_test, side="left")
        le_count = np.searchsorted(ns, v_test, side="right")
        eq_count = le_count - lt_count
        rng = (
            self.random_state
            if isinstance(self.random_state, np.random.Generator)
            else np.random.default_rng(self.random_state)
        )
        tau = rng.random(m)
        return (lt_count + tau * (1.0 + eq_count)) / (n + 1.0)

    def select(self, X=None, *, y_pred=None, threshold=None, fdr: float | None = None) -> np.ndarray:
        """Boolean selection mask of shape ``(m,)`` with exact finite-sample
        FDR control via Benjamini-Hochberg."""
        q = self.fdr if fdr is None else _check_alpha(fdr)
        pvals = self.predict_pvalue(X, y_pred=y_pred, threshold=threshold)
        m = pvals.size
        order = np.argsort(pvals, kind="mergesort")
        ps = pvals[order]
        thresholds = q * np.arange(1, m + 1, dtype=float) / m
        passed = np.flatnonzero(ps <= thresholds)
        mask = np.zeros(m, dtype=bool)
        if passed.size > 0:
            mask[order[: int(passed[-1]) + 1]] = True
        return mask
