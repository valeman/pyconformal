"""Anytime-valid Sample Ratio Mismatch (SRM) detection using exact Beta-Binomial e-values."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SRMResult:
    """Result of an anytime-valid Sample Ratio Mismatch (SRM) check.

    Attributes
    ----------
    n_treated : int
        Observed number of treated units.
    n_control : int
        Observed number of control units.
    observed_ratio : float
        Observed treatment assignment fraction ``n_treated / (n_treated + n_control)``.
    target_ratio : float
        Expected treatment assignment probability ``pi``.
    e_value : float
        Exact anytime-valid Beta-Binomial mixture e-value testing ``H0: P(T=1) = target_ratio``.
        Valid under arbitrary continuous monitoring (``P_{H0}(exists n: E_n >= 1/alpha) <= alpha``).
    p_value_anytime : float
        Anytime-valid p-value ``min(1.0, 1.0 / e_value)``.
    p_value_chi2 : float
        Fixed-horizon two-sided Pearson chi-square p-value (for reference only; not peeking-safe).
    alpha : float
        Significance threshold used to flag ``is_srm``.
    is_srm : bool
        ``True`` if ``e_value >= 1.0 / alpha`` (anytime-valid SRM alert triggered).
    """

    n_treated: int
    n_control: int
    observed_ratio: float
    target_ratio: float
    e_value: float
    p_value_anytime: float
    p_value_chi2: float
    alpha: float
    is_srm: bool

    def summary(self) -> str:
        """Return a concise human-readable summary of the SRM diagnostic."""
        status = "SRM DETECTED" if self.is_srm else "OK (no SRM)"
        n_tot = self.n_treated + self.n_control
        return (
            f"SRM Check [{status}] | n={n_tot} (T={self.n_treated}, C={self.n_control}) | "
            f"obs={self.observed_ratio:.4f} vs target={self.target_ratio:.4f} | "
            f"e-value={self.e_value:.3g} (p_anytime={self.p_value_anytime:.4g}, "
            f"p_chi2={self.p_value_chi2:.4g}, alpha={self.alpha})"
        )


def check_srm(
    n_treated: int,
    n_control: int,
    target_ratio: float = 0.5,
    alpha: float = 0.001,
    prior_strength: float = 10.0,
) -> SRMResult:
    """Run an exact non-asymptotic anytime-valid Sample Ratio Mismatch (SRM) test.

    Computes the exact Beta-Binomial mixture likelihood ratio (Bayes factor) against
    the null hypothesis ``T_i ~ Bernoulli(target_ratio)``:

    .. math::
        E_n = \\frac{B(n_1 + a, n_0 + b)}{B(a, b)\\,\\pi_0^{n_1}(1 - \\pi_0)^{n_0}},
        \\quad a = \\kappa\\pi_0,\\; b = \\kappa(1 - \\pi_0).

    Because ``E_n`` is a nonnegative supermartingale with ``E_{H0}[E_n] = 1``, Ville's
    inequality guarantees ``P_{H0}(exists n >= 1: E_n >= 1/alpha) <= alpha`` under
    arbitrary continuous peeking.

    Parameters
    ----------
    n_treated : int
        Count of units assigned to treatment.
    n_control : int
        Count of units assigned to control.
    target_ratio : float, default=0.5
        Intended treatment assignment probability in ``(0, 1)``.
    alpha : float, default=0.001
        Anytime-valid false-alarm budget (default 0.001 matches industry experimentation standards).
    prior_strength : float, default=10.0
        Concentration ``kappa > 0`` of the Beta mixture prior centered at ``target_ratio``.

    Returns
    -------
    SRMResult
        Structured diagnostic containing e-value, anytime p-value, chi-square p-value, and flag.
    """
    n1 = int(n_treated)
    n0 = int(n_control)
    if n1 < 0 or n0 < 0:
        raise ValueError("n_treated and n_control must be non-negative integers.")
    if not (0.0 < float(target_ratio) < 1.0):
        raise ValueError("target_ratio must lie strictly in (0, 1).")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1).")
    if float(prior_strength) <= 0.0:
        raise ValueError("prior_strength must be positive.")

    pi = float(target_ratio)
    kappa = float(prior_strength)
    n = n1 + n0
    if n == 0:
        return SRMResult(
            n_treated=0,
            n_control=0,
            observed_ratio=float("nan"),
            target_ratio=pi,
            e_value=1.0,
            p_value_anytime=1.0,
            p_value_chi2=1.0,
            alpha=float(alpha),
            is_srm=False,
        )

    a = kappa * pi
    b = kappa * (1.0 - pi)
    log_beta_post = math.lgamma(n1 + a) + math.lgamma(n0 + b) - math.lgamma(n + a + b)
    log_beta_prior = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    log_null = n1 * math.log(pi) + n0 * math.log(1.0 - pi)
    log_e = log_beta_post - log_beta_prior - log_null

    if log_e > 700.0:
        e_val = float("inf")
        p_any = 0.0
    else:
        e_val = math.exp(log_e)
        p_any = min(1.0, 1.0 / max(e_val, 1e-300))

    # Fixed-horizon Pearson chi-square p-value (1 df -> two-sided normal z-test)
    sd = math.sqrt(n * pi * (1.0 - pi))
    z = abs(n1 - n * pi) / max(sd, 1e-18)
    p_chi2 = math.erfc(z / math.sqrt(2.0))

    return SRMResult(
        n_treated=n1,
        n_control=n0,
        observed_ratio=n1 / n,
        target_ratio=pi,
        e_value=e_val,
        p_value_anytime=p_any,
        p_value_chi2=p_chi2,
        alpha=float(alpha),
        is_srm=bool(e_val >= 1.0 / float(alpha)),
    )
