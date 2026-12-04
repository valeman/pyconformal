"""Conformal anomaly detection and online exchangeability test martingales.

* :class:`ConformalAnomalyDetector` turns any anomaly score (larger = more
  anomalous) into exact finite-sample conformal p-values, with guaranteed
  false-alarm control ``P(p <= alpha) <= alpha`` under exchangeability,
  optional Mondrian (group-conditional) calibration, and Benjamini-Hochberg
  conformal FDR control (Bates et al., 2023).
* :class:`ConformalMartingale` runs Vovk's online exchangeability test
  martingales (Simple Jumper, Power, or Power Mixture) over a stream of
  conformal p-values or raw scores, controlling the all-time false-alarm
  probability via Ville's inequality: ``P(sup_t M_t >= C) <= 1 / C``.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

import numpy as np

from pyconformal._base import _Conformal
from pyconformal._quantile import _check_alpha

__all__ = ["ConformalAnomalyDetector", "ConformalMartingale", "MartingaleResult"]

_MIXTURE_EPS = (0.1, 0.3, 0.5, 0.7, 0.9)


@dataclass
class MartingaleResult:
    """Output of :meth:`ConformalMartingale.run`.

    Attributes
    ----------
    log_martingale : ndarray of shape (T,)
        Natural logarithm of the martingale ``log(M_t)`` after each step.
    martingale : ndarray of shape (T,)
        Martingale value ``M_t = exp(log_martingale)`` (clipped at ``inf`` if
        ``log_martingale`` overflows float64).
    pvalues : ndarray of shape (T,)
        Conformal p-values fed to the martingale at each step.
    alarm_step : int or None
        First 0-based index ``t`` where ``log_martingale[t] >= log(threshold)``,
        or None if no alarm fired.
    """

    log_martingale: np.ndarray
    martingale: np.ndarray
    pvalues: np.ndarray
    alarm_step: int | None


def _conformal_pvalues(sorted_cal: np.ndarray, test_scores: np.ndarray, randomized: bool, rng) -> np.ndarray:
    """Exact conformal p-values for ``test_scores`` against ``sorted_cal``
    (larger score = more anomalous)."""
    n = sorted_cal.size
    if n == 0:
        return np.ones(test_scores.size, dtype=float)
    # idx_lo = count of cal scores strictly < s; idx_hi = count <= s
    idx_lo = np.searchsorted(sorted_cal, test_scores, side="left")
    if not randomized:
        ge_count = n - idx_lo
        return (1.0 + ge_count) / (n + 1.0)
    idx_hi = np.searchsorted(sorted_cal, test_scores, side="right")
    gt_count = n - idx_hi
    eq_count = idx_hi - idx_lo
    tau = rng.random(test_scores.size)
    return (gt_count + tau * (1.0 + eq_count)) / (n + 1.0)


class ConformalAnomalyDetector(_Conformal):
    """Exact finite-sample conformal anomaly (novelty) detector.

    Calibrates on nonconformity scores from clean (inlier) calibration data,
    where larger scores indicate more anomalous observations. For each test
    point with score ``s``, the deterministic conformal p-value is::

        p(s) = (1 + #{i : s_i >= s}) / (n + 1)

    Under exchangeability between the calibration inliers and a test inlier,
    ``P(p(s) <= alpha) <= alpha`` holds exactly for every sample size ``n``
    and every level ``alpha in (0, 1)``. With ``randomized=True``, ties are
    broken uniformly at random so ``p(s)`` is exact ``Uniform(0, 1)``.

    Passing ``groups=`` computes Mondrian (group-conditional) p-values within
    each category.

    Parameters
    ----------
    estimator : object or None, default=None
        Optional scorer whose ``predict`` (or ``score_method``) returns 1-D
        nonconformity scores (larger = more anomalous; set ``negate=True`` for
        scikit-learn's ``decision_function`` or ``score_samples`` where
        smaller means more anomalous).
    alpha : float, default=0.05
        Default false-alarm (Type-I error) level for :meth:`predict_anomaly`.
    randomized : bool, default=False
        If True, use smoothed conformal p-values (exact Uniform(0, 1) under
        exchangeability).
    score_method : str, default="predict"
        Method called on ``estimator`` when ``X`` is passed.
    negate : bool, default=False
        If True, negate scores returned by ``estimator`` (useful when wrapping
        models whose ``score_samples`` / ``decision_function`` gives lower
        values to anomalies).
    random_state : int, np.random.Generator or None, default=None
        Random seed used when ``randomized=True``.

    References
    ----------
    Laxhammar and Falkman (2011). Sequential conformal anomaly detection in
    trajectories based on Hausdorff distance. FUSION 2011.

    Bates, Candes, Lei, Romano and Sesia (2023). Testing for outliers with
    conformal p-values. Annals of Statistics 51(1), 149-178.
    """

    _given = "scores"
    _calibration_attrs = ("calibration_scores_", "_sorted_scores", "_group_sorted")

    def __init__(
        self,
        estimator=None,
        alpha: float = 0.05,
        randomized: bool = False,
        score_method: str = "predict",
        negate: bool = False,
        random_state=None,
    ):
        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        self.randomized = bool(randomized)
        if not isinstance(score_method, str) or not score_method:
            raise ValueError("score_method must be a non-empty string.")
        self.score_method = score_method
        self.negate = bool(negate)
        self.random_state = random_state
        self.calibration_scores_ = None
        self._sorted_scores = None
        self._group_sorted = None

    def _scores_from(self, X, scores) -> np.ndarray:
        if scores is not None:
            if X is not None:
                raise TypeError("Pass X or scores=, not both.")
            s = np.asarray(scores, dtype=float).ravel()
        else:
            if X is None:
                raise TypeError("Pass X (with an estimator) or scores=.")
            if self.estimator is None:
                raise TypeError("No estimator was given; pass scores= by keyword.")
            raw = getattr(self.estimator, self.score_method)(X)
            s = np.asarray(raw, dtype=float).ravel()
            if self.negate:
                s = -s
        if s.size == 0 or not np.all(np.isfinite(s)):
            raise ValueError("scores must be non-empty and finite.")
        return s

    def calibrate(self, X=None, *, scores=None, groups=None):
        """Store sorted inlier calibration scores (optionally per group)."""
        s = self._scores_from(X, scores)
        n = s.size
        group_sorted = None
        if groups is not None:
            g = np.asarray(groups).ravel()
            if g.shape[0] != n:
                raise ValueError("groups has the wrong length.")
            keys, codes = np.unique(g, return_inverse=True)
            order = np.argsort(codes, kind="stable")
            bounds = np.concatenate([[0], np.cumsum(np.bincount(codes, minlength=keys.shape[0]))])
            group_sorted = {
                k: np.sort(s[order[bounds[j] : bounds[j + 1]]]) for j, k in enumerate(keys.tolist())
            }
        self._group_sorted = group_sorted
        self._sorted_scores = np.sort(s)
        self.calibration_scores_ = s.copy()
        return self

    def predict_pvalue(self, X=None, *, scores=None, groups=None) -> np.ndarray:
        """Compute exact conformal p-values for test observations, shape ``(n,)``."""
        if self._sorted_scores is None:
            raise RuntimeError("Call calibrate() before predict_pvalue().")
        s = self._scores_from(X, scores)
        n = s.size
        rng = np.random.default_rng(self.random_state) if self.randomized else None
        if self._group_sorted is None:
            if groups is not None:
                raise ValueError("groups= was passed, but calibrate() was called without groups=.")
            return _conformal_pvalues(self._sorted_scores, s, self.randomized, rng)
        if groups is None:
            raise ValueError("This detector was calibrated with groups=; pass groups= here too.")
        g = np.asarray(groups).ravel()
        if g.shape[0] != n:
            raise ValueError("groups has the wrong length.")
        pvals = np.ones(n, dtype=float)
        for k, cal_k in self._group_sorted.items():
            mask = g == k
            if np.any(mask):
                pvals[mask] = _conformal_pvalues(cal_k, s[mask], self.randomized, rng)
        return pvals

    def predict_anomaly(self, X=None, *, scores=None, alpha: float | None = None, groups=None) -> np.ndarray:
        """Flag anomalies as ``True`` where ``p <= alpha`` (guarantees false-alarm rate <= ``alpha``)."""
        a = self.alpha if alpha is None else _check_alpha(alpha)
        return self.predict_pvalue(X, scores=scores, groups=groups) <= a

    @staticmethod
    def bh_select(pvalues, fdr: float = 0.1) -> np.ndarray:
        """Benjamini-Hochberg conformal outlier selection (Bates et al., 2023).

        Returns a boolean mask of shape ``(m,)`` selecting discoveries with
        finite-sample false discovery rate controlled at ``fdr`` when
        ``pvalues`` are conformal p-values from a shared calibration set.
        """
        q = _check_alpha(fdr)
        p = np.asarray(pvalues, dtype=float).ravel()
        m = p.size
        if m == 0 or not np.all(np.isfinite(p)):
            raise ValueError("pvalues must be non-empty and finite.")
        order = np.argsort(p, kind="mergesort")
        ps = p[order]
        thresholds = q * np.arange(1, m + 1, dtype=float) / m
        passed = np.flatnonzero(ps <= thresholds)
        mask = np.zeros(m, dtype=bool)
        if passed.size > 0:
            k_max = int(passed[-1])
            mask[order[: k_max + 1]] = True
        return mask


class ConformalMartingale(_Conformal):
    """Online conformal test martingale for testing exchangeability / drift
    (Vovk, Nouretdinov and Gammerman, 2003; Vovk et al., 2021).

    Processes a stream of smoothed conformal p-values ``p_1, p_2, ...`` in
    ``(0, 1]`` (or raw nonconformity scores, converted online to smoothed
    conformal p-values). Under exchangeability, the p-values are i.i.d.
    ``Uniform(0, 1)`` and ``M_t`` is a nonnegative test martingale starting at
    ``M_0 = 1``, so Ville's inequality gives an anytime-valid guarantee::

        P( sup_{t >= 1} M_t >= threshold ) <= 1 / threshold

    For example ``threshold=20.0`` controls the all-time false-alarm rate at
    5% regardless of stream length or stopping rule.

    Parameters
    ----------
    betting : {"jumper", "power", "mixture"}, default="jumper"
        Betting martingale family:

        * ``"jumper"``: Simple Jumper Martingale (Vovk et al., 2021), which
          switches between betting slopes ``{-1, 0, +1}`` with jump rate ``J``
          and adapts quickly when drift begins after a long stationary prefix.
        * ``"power"``: Power Martingale ``f_eps(p) = eps * p^(eps - 1)``.
        * ``"mixture"``: uniform mixture of Power Martingales over
          ``eps in (0.1, 0.3, 0.5, 0.7, 0.9)``.
    threshold : float, default=20.0
        Alarm threshold ``C > 1``; false-alarm probability is at most ``1 / C``.
    jump_prob : float, default=0.01
        Jump probability ``J in (0, 1)`` for ``betting="jumper"``.
    eps : float, default=0.92
        Exponent in ``(0, 1)`` for ``betting="power"``.
    random_state : int, np.random.Generator or None, default=None
        Seed for smoothed conformal p-values when feeding raw ``scores=``.

    References
    ----------
    Vovk, Nouretdinov and Gammerman (2003). Testing exchangeability on-line.
    ICML 2003.

    Vovk, Petej, Nouretdinov, Ahlberg, Carlsson and Gammerman (2021).
    Retrain or not retrain: conformal test martingales for change-point
    detection. COPA 2021.
    """

    _calibration_attrs = ()

    def __init__(
        self,
        betting: str = "jumper",
        threshold: float = 20.0,
        jump_prob: float = 0.01,
        eps: float = 0.92,
        random_state=None,
    ):
        if betting not in ("jumper", "power", "mixture"):
            raise ValueError("betting must be 'jumper', 'power', or 'mixture'.")
        self.betting = betting
        threshold = float(threshold)
        if not (math.isfinite(threshold) and threshold > 1.0):
            raise ValueError("threshold must be a finite number strictly greater than 1.")
        self.threshold = threshold
        jump_prob = float(jump_prob)
        if not (0.0 < jump_prob < 1.0):
            raise ValueError("jump_prob must lie strictly between 0 and 1.")
        self.jump_prob = jump_prob
        eps = float(eps)
        if not (0.0 < eps < 1.0):
            raise ValueError("eps must lie strictly between 0 and 1.")
        self.eps = eps
        self.random_state = random_state
        self.reset()

    def reset(self):
        """Reset martingale state to ``M_0 = 1``."""
        self.log_martingale_ = 0.0
        self.n_steps_ = 0
        self.alarm_step_ = None
        self._log_threshold = math.log(self.threshold)
        self._rng = np.random.default_rng(self.random_state)
        self._past_sorted: list[float] = []
        if self.betting == "jumper":
            # Normalized state weights over slopes (-1, 0, +1) plus shared log scale
            self._c = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=float)
            self._slopes = np.array([-1.0, 0.0, 1.0], dtype=float)
        elif self.betting == "mixture":
            self._log_comp = np.zeros(len(_MIXTURE_EPS), dtype=float)
        return self

    @property
    def martingale_(self) -> float:
        """Current martingale value ``M_t``."""
        if self.log_martingale_ > 709.0:
            return math.inf
        return math.exp(self.log_martingale_)

    @property
    def alarm_(self) -> bool:
        """Whether the martingale has reached or exceeded ``threshold``."""
        return self.log_martingale_ >= self._log_threshold

    def _score_to_pvalue(self, score: float) -> float:
        s = float(score)
        if not math.isfinite(s):
            raise ValueError("score must be finite.")
        srt = self._past_sorted
        n_prev = len(srt)
        lo = bisect.bisect_left(srt, s)
        hi = bisect.bisect_right(srt, s)
        gt = n_prev - hi
        eq = (hi - lo) + 1  # includes the new point itself
        srt.insert(hi, s)
        tau = float(self._rng.random())
        p = (gt + tau * eq) / (n_prev + 1)
        return max(p, 1e-15)

    def _step_pvalue(self, p: float) -> float:
        p = float(p)
        if not (math.isfinite(p) and 0.0 <= p <= 1.0):
            raise ValueError(f"pvalue must lie in [0, 1], got {p}.")
        p_safe = max(p, 1e-15)
        if self.betting == "power":
            self.log_martingale_ += math.log(self.eps) + (self.eps - 1.0) * math.log(p_safe)
        elif self.betting == "mixture":
            lp = math.log(p_safe)
            for j, e in enumerate(_MIXTURE_EPS):
                self._log_comp[j] += math.log(e) + (e - 1.0) * lp
            m = float(np.max(self._log_comp))
            self.log_martingale_ = m + math.log(float(np.mean(np.exp(self._log_comp - m))))
        else:  # Simple Jumper: exact Markov transition then linear betting f_e(p) = 1 + e*(p - 0.5)
            J = self.jump_prob
            # Each state retains (1 - J) of its capital and receives J/3 of total capital (=1.0 normalized)
            c = (1.0 - J) * self._c + (J / 3.0)
            factors = 1.0 + self._slopes * (p_safe - 0.5)
            c_new = c * factors
            total = float(c_new.sum())
            if total <= 0.0:
                self.log_martingale_ = -math.inf
                self._c = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=float)
            else:
                self.log_martingale_ += math.log(total)
                self._c = c_new / total
        if self.alarm_step_ is None and self.log_martingale_ >= self._log_threshold:
            self.alarm_step_ = self.n_steps_
        self.n_steps_ += 1
        return self.log_martingale_

    def update(self, pvalue: float | None = None, *, score: float | None = None) -> float:
        """Ingest one conformal p-value (or one raw nonconformity score) and
        return the updated ``log_martingale_``."""
        if (pvalue is None) == (score is None):
            raise TypeError("Pass either pvalue or score=, not both.")
        p = self._score_to_pvalue(score) if score is not None else pvalue
        return self._step_pvalue(p)

    def run(self, pvalues=None, *, scores=None) -> MartingaleResult:
        """Process a stream of p-values or raw scores and return a :class:`MartingaleResult`."""
        if (pvalues is None) == (scores is None):
            raise TypeError("Pass either pvalues or scores=, not both.")
        if scores is not None:
            arr = np.asarray(scores, dtype=float).ravel()
            if arr.size == 0 or not np.all(np.isfinite(arr)):
                raise ValueError("scores must be non-empty and finite.")
            T = arr.size
            p_out = np.empty(T, dtype=float)
            lm_out = np.empty(T, dtype=float)
            for t in range(T):
                p_t = self._score_to_pvalue(float(arr[t]))
                p_out[t] = p_t
                lm_out[t] = self._step_pvalue(p_t)
        else:
            arr = np.asarray(pvalues, dtype=float).ravel()
            if arr.size == 0 or not np.all(np.isfinite(arr)):
                raise ValueError("pvalues must be non-empty and finite.")
            T = arr.size
            p_out = arr.copy()
            lm_out = np.empty(T, dtype=float)
            for t in range(T):
                lm_out[t] = self._step_pvalue(float(arr[t]))
        with np.errstate(over="ignore"):
            m_out = np.where(lm_out > 709.0, np.inf, np.exp(lm_out))
        return MartingaleResult(
            log_martingale=lm_out,
            martingale=m_out,
            pvalues=p_out,
            alarm_step=self.alarm_step_,
        )
