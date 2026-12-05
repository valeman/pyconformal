"""Conformal factuality filtering for LLM outputs (Mohri and Hashimoto,
ICML 2024; Quach et al., ICLR 2024).

Zero-dependency pure-NumPy post-processing wrapper for claim-level LLM
factuality calibration: given per-response claim confidence scores and
binary factuality annotations on a calibration set, calibrates a retention
threshold ``tau_hat`` so that filtering each new response to claims with
``score >= tau_hat`` controls either:

* ``guarantee="all_factual"`` (Mohri & Hashimoto, ICML 2024): probability at
  least ``1 - alpha`` that **every retained claim** in a new response is
  factual (zero hallucinated claims retained), or
* ``guarantee="fdr"`` (Conformal Risk Control): expected false-claim rate
  (fraction of non-factual claims among retained claims) at most ``alpha``.
"""

from __future__ import annotations

import math

import numpy as np

from pyconformal._base import _Conformal
from pyconformal._quantile import _check_alpha, conformal_quantile

__all__ = ["ConformalLanguageFilter"]


def _as_claim_lists(claim_scores, factual=None):
    """Normalize ragged lists of 1-D arrays (or 2-D arrays) into lists of 1-D float/bool arrays."""
    if isinstance(claim_scores, np.ndarray) and claim_scores.ndim == 2:
        sc_list = [np.asarray(row, dtype=float) for row in claim_scores]
    else:
        sc_list = [np.asarray(row, dtype=float).ravel() for row in claim_scores]
    if len(sc_list) == 0:
        raise ValueError("claim_scores must contain at least one response.")
    for s in sc_list:
        if s.size > 0 and not np.all(np.isfinite(s)):
            raise ValueError("claim_scores must contain finite numbers.")
    if factual is None:
        return sc_list, None
    if isinstance(factual, np.ndarray) and factual.ndim == 2:
        fa_list = [np.asarray(row, dtype=bool) for row in factual]
    else:
        fa_list = [np.asarray(row, dtype=bool).ravel() for row in factual]
    if len(fa_list) != len(sc_list):
        raise ValueError("factual and claim_scores must have the same number of responses.")
    for s, f in zip(sc_list, fa_list):
        if s.shape != f.shape:
            raise ValueError("Each response's factual mask must match its claim_scores length.")
    return sc_list, fa_list


class ConformalLanguageFilter(_Conformal):
    """Claim-level conformal factuality filter for LLM responses
    (Mohri and Hashimoto, ICML 2024).

    Works directly on ragged lists of per-claim confidence scores (higher =
    more confident the claim is factual) — completely decoupled from any LLM
    SDK or tokenizer:

    * ``guarantee="all_factual"`` (default, Mohri & Hashimoto, ICML 2024):
      for each calibration response ``i``, computes the score
      ``s_i = max({score_ij : claim ij is NOT factual}, default=-inf)``.
      Calibrating ``tau_hat = conformal_quantile(s, alpha)`` guarantees::

          P( every claim with score > tau_hat is factual ) >= 1 - alpha

      in finite samples under exchangeability (filtering out all claims when
      ``tau_hat = +inf`` if ``n`` is too small for ``alpha``).
    * ``guarantee="fdr"`` (Conformal Risk Control): chooses the smallest
      threshold ``tau_hat`` on the observed score grid whose CRC upper bound
      on the per-response false-claim rate (fraction of retained claims that
      are non-factual; 0 when no claims are retained) is ``<= alpha``,
      guaranteeing ``E[false_claim_rate(tau_hat)] <= alpha``.

    Parameters
    ----------
    alpha : float, default=0.1
        Target risk level in ``(0, 1)`` (probability of retaining any
        hallucinated claim for ``"all_factual"``, or expected false-claim rate
        for ``"fdr"``).
    guarantee : {"all_factual", "fdr"}, default="all_factual"
        Risk criterion controlled by the calibrated retention threshold.

    Reference
    ---------
    Mohri and Hashimoto (2024). Language models with conformal factuality
    guarantees. ICML 2024. arXiv:2402.10978.
    """

    _calibration_attrs = ("calibration_scores_", "threshold_", "_fdr_grid", "_fdr_ub")

    def __init__(self, alpha: float = 0.1, guarantee: str = "all_factual"):
        self.alpha = _check_alpha(alpha)
        if guarantee not in ("all_factual", "fdr"):
            raise ValueError("guarantee must be 'all_factual' or 'fdr'.")
        self.guarantee = guarantee
        self.calibration_scores_ = None
        self.threshold_ = None
        self._fdr_grid = None
        self._fdr_ub = None

    def calibrate(self, claim_scores, factual):
        """Calibrate claim retention threshold on annotated calibration responses.

        Parameters
        ----------
        claim_scores : sequence of 1-D arrays or 2-D array
            Confidence scores for each claim in each calibration response
            (higher = more likely factual).
        factual : sequence of 1-D bool arrays or 2-D bool array
            ``True`` for factual claims, ``False`` for hallucinated/unsupported
            claims.
        """
        sc_list, fa_list = _as_claim_lists(claim_scores, factual)
        n = len(sc_list)

        if self.guarantee == "all_factual":
            # Highest score among FALSE claims in each response (-inf if all claims are factual)
            max_false = np.empty(n, dtype=float)
            for i, (s, f) in enumerate(zip(sc_list, fa_list)):
                bad = s[~f]
                max_false[i] = float(np.max(bad)) if bad.size > 0 else -math.inf
            # conformal_quantile rejects -inf; shift finite values cleanly via manual exact rank
            self.calibration_scores_ = max_false
            self._fdr_grid = None
            self._fdr_ub = None
            self.threshold_ = self.threshold(self.alpha)
        else:
            # Build sorted candidate grid of thresholds from all observed scores
            all_sc = np.concatenate([s for s in sc_list if s.size > 0]) if any(s.size > 0 for s in sc_list) else np.array([0.0])
            uniq = np.unique(all_sc)
            # Include a threshold strictly below min (keep all) and strictly above max (keep none)
            grid = np.concatenate([[uniq[0] - 1.0], uniq, [uniq[-1] + 1.0]])
            # Note: false-claim rate = #{false & s > tau} / max(#{s > tau}, 1) is NOT always strictly
            # monotone in tau if a single high-score claim is false, so we use the exact monotone
            # upper envelope L_bar_i(tau) = max_{t >= tau} FCR_i(t) (Angelopoulos et al. ICLR 2024)!
            m = grid.size
            loss_sum = np.zeros(m, dtype=float)
            for s, f in zip(sc_list, fa_list):
                if s.size == 0:
                    continue
                # Vectorized over grid: kept[j] = s > grid[j]
                kept = s[None, :] > grid[:, None]
                n_kept = kept.sum(axis=1)
                n_false = (kept & (~f[None, :])).sum(axis=1)
                fcr = np.where(n_kept > 0, n_false / np.maximum(n_kept, 1), 0.0)
                # Monotone non-increasing upper envelope from right to left (valid CRC bound!)
                fcr_env = np.maximum.accumulate(fcr[::-1])[::-1]
                loss_sum += fcr_env
            ub = (loss_sum + 1.0) / float(n + 1)
            self.calibration_scores_ = loss_sum / float(n)
            self._fdr_grid = grid
            self._fdr_ub = ub
            self.threshold_ = self.threshold(self.alpha)
        return self

    def threshold(self, alpha: float | None = None) -> float:
        """Calibrated score cutoff ``tau_hat`` (retain claims with ``score > tau_hat``)."""
        if self.calibration_scores_ is None:
            raise RuntimeError("Call calibrate() before threshold().")
        a = self.alpha if alpha is None else _check_alpha(alpha)
        if self.guarantee == "all_factual":
            # Exact rank handling -inf cleanly (responses with 0 hallucinations have score -inf)
            sc = self.calibration_scores_
            n = sc.size
            # Offset -inf to a finite sentinel strictly below all finite scores, run exact conformal_quantile
            finite_mask = np.isfinite(sc)
            if not np.any(finite_mask):
                # All calibration responses had 0 false claims: check if k <= n
                from fractions import Fraction

                k = math.ceil((n + 1) * (1 - Fraction(repr(a))))
                return math.inf if k > n else -math.inf
            low_sentinel = float(np.min(sc[finite_mask])) - 1.0
            q = conformal_quantile(np.where(finite_mask, sc, low_sentinel), a)
            return -math.inf if q == low_sentinel else q
        ok = np.flatnonzero(self._fdr_ub <= a + 1e-15)
        if ok.size == 0:
            return math.inf
        return float(self._fdr_grid[int(ok[0])])

    def filter_claims(self, claim_scores, *, alpha: float | None = None) -> list[np.ndarray]:
        """Return a list of boolean masks (one per response) indicating which
        claims are retained (``score > threshold``)."""
        sc_list, _ = _as_claim_lists(claim_scores)
        tau = self.threshold(alpha)
        return [s > tau for s in sc_list]
