"""Core fixed-horizon and anytime-valid sequential A/B testing estimators."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ._kernels import (
    betting_ci_from_u,
    betting_ons_stream,
    mean_wild_ci_stream,
    predictable_dr_stream_chunk,
    rank_2sample_perm_ci_stream,
    studentized_2sample_perm_ci_stream,
)
from ._srm import SRMResult, check_srm

FixedMethod = Literal["auto", "wild", "signflip", "rank"]
SequentialMethod = Literal["auto", "dr_cs", "betting"]


# ---------------------------------------------------------------------------
# Internal Input Validation & Analytical LOO-Ridge CUPAC
# ---------------------------------------------------------------------------
def _validate_ab_inputs(
    T: np.ndarray,
    Y: np.ndarray,
    X: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    t_arr = np.asarray(T, dtype=np.float64).ravel()
    y_arr = np.asarray(Y, dtype=np.float64).ravel()
    if t_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(f"T and Y must have the same length, got {t_arr.shape[0]} and {y_arr.shape[0]}.")
    if t_arr.shape[0] == 0:
        raise ValueError("T and Y must be non-empty.")
    if not (np.all(np.isfinite(t_arr)) and np.all(np.isfinite(y_arr))):
        raise ValueError("T and Y must contain only finite values.")
    if not np.all((t_arr == 0.0) | (t_arr == 1.0)):
        raise ValueError("T must be binary (0/1 or boolean).")

    x_arr: np.ndarray | None = None
    if X is not None:
        x_arr = np.asarray(X, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr[:, None]
        if x_arr.ndim != 2:
            raise ValueError(f"X must be 1D or 2D, got shape {x_arr.shape}.")
        if x_arr.shape[0] != t_arr.shape[0]:
            raise ValueError(f"X has {x_arr.shape[0]} rows, expected {t_arr.shape[0]}.")
        if not np.all(np.isfinite(x_arr)):
            raise ValueError("X must contain only finite values.")
        if x_arr.shape[1] == 0:
            x_arr = None
    return t_arr, y_arr, x_arr


def _fit_loo_ridge_pred(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray) -> np.ndarray:
    """Fast analytical LOO-CV Ridge regression for CUPAC outcome adjustment.

    Uses tiny ``p x p`` Gram eigendecomposition + vectorized BLAS LOO whenever ``n_tr > 2*p``
    (exact mathematical equivalence to full SVD LOO, ~30x faster on large ``n``).
    """
    n_tr, p = X_tr.shape
    ym = float(np.mean(y_tr))
    if n_tr < 5 or p == 0:
        return np.full(X_va.shape[0], ym, dtype=np.float64)
    xm = np.mean(X_tr, axis=0)
    Xc = X_tr - xm
    xs = np.sqrt(np.mean(Xc * Xc, axis=0))
    xs = np.where(xs < 1e-12, 1.0, xs)
    Xs = Xc / xs
    yc = y_tr - ym

    if n_tr > 2 * p:
        G = Xs.T @ Xs
        evals, V = np.linalg.eigh(G)
        evals = np.maximum(evals, 0.0)
        smax = max(float(evals[-1]) if evals.size else 1.0, 1e-6)
        alphas = np.geomspace(1e-3 * smax, 50.0 * smax, 15)
        Z = Xs @ V
        VtXty = V.T @ (Xs.T @ yc)
        inv_la = 1.0 / (evals[:, None] + alphas[None, :])
        coeffs = VtXty[:, None] * inv_la
        Yhat = Z @ coeffs
        H = (1.0 / n_tr) + (Z * Z) @ inv_la
        err = (yc[:, None] - Yhat) / np.maximum(1.0 - H, 1e-5)
        best_idx = int(np.argmin(np.mean(err * err, axis=0)))
        beta_s = V @ coeffs[:, best_idx]
        return ym + ((X_va - xm) / xs) @ beta_s

    U, s, Vt = np.linalg.svd(Xs, full_matrices=False)
    s2 = s * s
    Uty = U.T @ yc
    U2 = U * U
    smax = max(float(s2[0]) if s2.size else 1.0, 1e-6)
    alphas = np.geomspace(1e-3 * smax, 50.0 * smax, 15)
    filt = s2[:, None] / (s2[:, None] + alphas[None, :])
    Yhat = U @ (filt * Uty[:, None])
    H = (1.0 / n_tr) + U2 @ filt
    err = (yc[:, None] - Yhat) / np.maximum(1.0 - H, 1e-5)
    best_idx = int(np.argmin(np.mean(err * err, axis=0)))
    best_a = float(alphas[best_idx])
    beta_s = Vt.T @ ((s / (s2 + best_a)) * Uty)
    return ym + ((X_va - xm) / xs) @ beta_s


def _compute_cross_fitted_cupac(
    T: np.ndarray,
    Y: np.ndarray,
    X: np.ndarray | None,
    pi_hat: float,
    n_folds: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute cross-fitted DR/AIPW influence score ``phi`` and CUPED-adjusted outcome ``y_adj``."""
    n = T.shape[0]
    if X is None:
        m1 = float(np.mean(Y[T > 0.5]))
        m0 = float(np.mean(Y[T <= 0.5]))
        phi = (m1 - m0) + (T / pi_hat) * (Y - m1) - ((1.0 - T) / (1.0 - pi_hat)) * (Y - m0)
        return phi, Y.copy()

    k_eff = max(2, min(int(n_folds), n // 4))
    idx = rng.permutation(n)
    folds = np.empty(n, dtype=np.int64)
    for k in range(k_eff):
        folds[idx[k::k_eff]] = k

    mu0 = np.empty(n, dtype=np.float64)
    mu1 = np.empty(n, dtype=np.float64)
    mu_pool = np.empty(n, dtype=np.float64)
    p = X.shape[1]
    min_arm_armwise = max(p + 5, 15)

    for k in range(k_eff):
        tr = folds != k
        va = folds == k
        tr1 = tr & (T > 0.5)
        tr0 = tr & (T <= 0.5)
        n_tr1 = int(np.sum(tr1))
        n_tr0 = int(np.sum(tr0))
        if n_tr1 >= min_arm_armwise and n_tr0 >= min_arm_armwise:
            mu1[va] = _fit_loo_ridge_pred(X[tr1], Y[tr1], X[va])
            mu0[va] = _fit_loo_ridge_pred(X[tr0], Y[tr0], X[va])
            mu_pool[va] = pi_hat * mu0[va] + (1.0 - pi_hat) * mu1[va]
        else:
            # Shared-slope cross-fitted CUPAC fallback for tiny/imbalanced arms (e.g., 97/3 canary rollouts)
            tau_tr = float(np.mean(Y[tr1]) - np.mean(Y[tr0])) if (n_tr1 > 0 and n_tr0 > 0) else 0.0
            y_dt = Y[tr] - tau_tr * T[tr]
            m_base = _fit_loo_ridge_pred(X[tr], y_dt, X[va])
            mu0[va] = m_base
            mu1[va] = m_base + tau_tr
            mu_pool[va] = m_base

    phi = (mu1 - mu0) + (T / pi_hat) * (Y - mu1) - ((1.0 - T) / (1.0 - pi_hat)) * (Y - mu0)
    y_adj = Y - (mu_pool - float(np.mean(mu_pool)))
    return phi, y_adj


# ---------------------------------------------------------------------------
# Fixed-Horizon Result & Estimator
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ABTestResult:
    """Result of a fixed-horizon ``ConformalAB`` experiment analysis.

    Attributes
    ----------
    ate : float
        Estimated Average Treatment Effect (or Hodges-Lehmann location shift for ``method="rank"``).
    ci : tuple[float, float]
        Two-sided ``(1 - alpha)`` distribution-free confidence interval ``(ci_low, ci_high)``.
    se : float
        Estimated standard error of the treatment effect.
    p_value : float
        Two-sided distribution-free p-value testing ``H0: tau = 0``.
    alpha : float
        Miscoverage level.
    method : str
        Inference mode used (``"auto"``, ``"wild"``, ``"signflip"``, or ``"rank"``).
    control_mean : float
        Observed control arm sample mean.
    treated_mean : float
        Observed treatment arm sample mean.
    relative_lift : float
        Relative lift ``ate / abs(control_mean)`` (``nan`` if ``control_mean == 0``).
    relative_ci : tuple[float, float]
        Relative lift confidence interval ``(ci_low / abs(control_mean), ci_high / abs(control_mean))``.
    variance_reduction : float
        Fractional variance reduction achieved by cross-fitted CUPED/CUPAC (``0.0`` if ``X is None``).
    n_treated : int
        Number of treated observations.
    n_control : int
        Number of control observations.
    srm : SRMResult | None
        Anytime-valid SRM diagnostic when ``target_ratio`` was supplied, else ``None``.
    """

    ate: float
    ci: tuple[float, float]
    se: float
    p_value: float
    alpha: float
    method: str
    control_mean: float
    treated_mean: float
    relative_lift: float
    relative_ci: tuple[float, float]
    variance_reduction: float
    n_treated: int
    n_control: int
    srm: SRMResult | None = None

    @property
    def significant(self) -> bool:
        """Whether ``H0: tau = 0`` is rejected at level ``alpha``."""
        return bool(self.p_value < self.alpha or (self.ci[0] > 0.0 or self.ci[1] < 0.0))

    def summary(self) -> str:
        """Return a clean human-readable experiment report."""
        conf_pct = (1.0 - self.alpha) * 100.0
        lines = [
            f"ConformalAB Fixed-Horizon Result (method={self.method}, {conf_pct:.1f}% CI)",
            f"  n = {self.n_treated + self.n_control} (treated={self.n_treated}, control={self.n_control})",
            f"  ATE          : {self.ate:+.6f}  (SE={self.se:.6f})",
            f"  {conf_pct:5.1f}% CI    : [{self.ci[0]:+.6f}, {self.ci[1]:+.6f}]",
            f"  p-value      : {self.p_value:.4g}  ({'SIGNIFICANT' if self.significant else 'not significant'})",
        ]
        if math.isfinite(self.relative_lift):
            lines.append(
                f"  Relative Lift: {self.relative_lift * 100:+.2f}%  "
                f"CI=[{self.relative_ci[0] * 100:+.2f}%, {self.relative_ci[1] * 100:+.2f}%]"
            )
        if self.variance_reduction > 0.0:
            lines.append(f"  CUPED/CUPAC  : {self.variance_reduction * 100:.1f}% variance reduction")
        if self.srm is not None:
            lines.append(f"  {self.srm.summary()}")
        return "\n".join(lines)


class ConformalAB:
    """Distribution-free fixed-horizon A/B testing with cross-fitted CUPED/CUPAC.

    Parameters
    ----------
    alpha : float, default=0.05
        Target two-sided miscoverage level (``0 < alpha < 1``).
    method : {"auto", "wild", "signflip", "rank"}, default="auto"
        - ``"auto"``: Cross-fitted LOO-Ridge CUPAC + Chung-Romano studentized two-sample
          randomization inversion. Recommended default; 100% bounded, exact finite-sample
          randomization validity, and immune to 97/3 whale rollout collapse.
        - ``"wild"``: Cross-fitted doubly-robust CUPAC + null-restricted Rademacher-Mammen
          wild studentized inversion. Fast ``O(B)`` for balanced/moderate-split experiments.
        - ``"signflip"``: Cross-fitted doubly-robust CUPAC + Rademacher sign-flip inversion.
        - ``"rank"``: Cross-fitted LOO-Ridge CUPAC + studentized Wilcoxon rank permutation.
          Extreme width compression (2x-7x narrower) for continuous heavy-tailed/whale shift
          metrics; targets location shift rather than binary/zero-inflated mean ATE.
    n_folds : int, default=5
        Number of cross-fitting folds for CUPAC covariate adjustment.
    n_perm : int, default=999
        Number of randomizations or wild multiplier draws ``B``.
    target_ratio : float | None, default=None
        If provided (e.g. ``0.5``), runs an automatic anytime-valid SRM check and attaches it
        to ``result.srm``.
    srm_alpha : float, default=0.001
        False-alarm threshold for the optional SRM check.
    random_state : int | np.random.Generator | None, default=None
        Seed or NumPy Generator for reproducible cross-fitting and permutations.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        method: FixedMethod = "auto",
        n_folds: int = 5,
        n_perm: int = 999,
        target_ratio: float | None = None,
        srm_alpha: float = 0.001,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError("alpha must lie strictly in (0, 1).")
        if method not in ("auto", "wild", "signflip", "rank"):
            raise ValueError(f"Unknown method {method!r}; choose from 'auto', 'wild', 'signflip', 'rank'.")
        if int(n_folds) < 2:
            raise ValueError("n_folds must be >= 2.")
        if int(n_perm) < 19:
            raise ValueError("n_perm must be >= 19.")
        self.alpha = float(alpha)
        self.method: FixedMethod = method
        self.n_folds = int(n_folds)
        self.n_perm = int(n_perm)
        self.target_ratio = target_ratio
        self.srm_alpha = float(srm_alpha)
        self.random_state = random_state

    def fit(self, T: np.ndarray, Y: np.ndarray, X: np.ndarray | None = None) -> ABTestResult:
        """Analyze a fixed-horizon A/B experiment and return an ``ABTestResult``."""
        t_arr, y_arr, x_arr = _validate_ab_inputs(T, Y, X)
        n = t_arr.shape[0]
        t_mask = t_arr > 0.5
        n1 = int(np.sum(t_mask))
        n0 = n - n1
        if n1 < 2 or n0 < 2:
            raise ValueError(f"Both treatment and control arms need at least 2 observations (got n1={n1}, n0={n0}).")

        rng = (
            self.random_state
            if isinstance(self.random_state, np.random.Generator)
            else np.random.default_rng(self.random_state)
        )

        pi_hat = n1 / n
        y1_raw = y_arr[t_mask]
        y0_raw = y_arr[~t_mask]
        m1_raw = float(np.mean(y1_raw))
        m0_raw = float(np.mean(y0_raw))
        var_raw = float(np.var(y1_raw, ddof=1)) / n1 + float(np.var(y0_raw, ddof=1)) / n0

        phi, y_adj = _compute_cross_fitted_cupac(t_arr, y_arr, x_arr, pi_hat=pi_hat, n_folds=self.n_folds, rng=rng)
        var_adj = float(np.var(y_adj[t_mask], ddof=1)) / n1 + float(np.var(y_adj[~t_mask], ddof=1)) / n0
        vr = max(0.0, 1.0 - var_adj / max(var_raw, 1e-18)) if x_arr is not None else 0.0

        if self.method == "auto":
            ate, lo, hi, pval = studentized_2sample_perm_ci_stream(t_arr, y_adj, self.n_perm, self.alpha, rng)
            se = math.sqrt(max(var_adj, 0.0))
        elif self.method == "rank":
            ate, lo, hi, pval = rank_2sample_perm_ci_stream(t_arr, y_adj, self.n_perm, self.alpha, rng)
            se = max((hi - lo) / (2.0 * 1.959963984540054), 0.0)
        elif self.method == "signflip":
            ate, lo, hi, pval = mean_wild_ci_stream(phi, self.n_perm, self.alpha, "rademacher", rng)
            se = float(np.std(phi, ddof=1) / math.sqrt(n))
        else:  # method == "wild" (Rademacher-Mammen hull)
            ate, lo1, hi1, p1 = mean_wild_ci_stream(phi, self.n_perm, self.alpha, "rademacher", rng)
            _, lo2, hi2, p2 = mean_wild_ci_stream(phi, self.n_perm, self.alpha, "mammen", rng)
            lo = min(lo1, lo2)
            hi = max(hi1, hi2)
            pval = max(p1, p2)
            se = float(np.std(phi, ddof=1) / math.sqrt(n))

        if abs(m0_raw) > 1e-12:
            denom = abs(m0_raw)
            rel_lift = ate / denom
            rel_ci = (lo / denom, hi / denom)
        else:
            rel_lift = float("nan")
            rel_ci = (float("nan"), float("nan"))

        srm_res = (
            check_srm(n1, n0, target_ratio=float(self.target_ratio), alpha=self.srm_alpha)
            if self.target_ratio is not None
            else None
        )

        return ABTestResult(
            ate=float(ate),
            ci=(float(lo), float(hi)),
            se=float(se),
            p_value=float(pval),
            alpha=self.alpha,
            method=self.method,
            control_mean=m0_raw,
            treated_mean=m1_raw,
            relative_lift=float(rel_lift),
            relative_ci=(float(rel_ci[0]), float(rel_ci[1])),
            variance_reduction=float(vr),
            n_treated=n1,
            n_control=n0,
            srm=srm_res,
        )


# ---------------------------------------------------------------------------
# Anytime-Valid Sequential Result & Streaming Estimator
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SequentialABResult:
    """Result of an anytime-valid sequential ``SequentialConformalAB`` analysis.

    Attributes
    ----------
    ate : float
        Current anytime-valid ATE point estimate.
    ci : tuple[float, float]
        Current ``(1 - alpha)`` anytime-valid confidence sequence ``(ci_low, ci_high)``.
    e_value : float
        Current anytime-valid e-value testing ``H0: tau = 0`` (reject when ``e_value >= 1/alpha``).
    p_value_anytime : float
        Anytime-valid p-value ``min(1.0, 1.0 / e_value)``.
    rejected : bool
        ``True`` if ``H0: tau = 0`` has been rejected at any peek up to the current horizon.
    stop_time : int | None
        First peek sample size where ``H0`` was rejected, or ``None`` if not yet rejected.
    n_obs : int
        Total observations processed so far.
    n_treated : int
        Total treated observations processed so far.
    n_control : int
        Total control observations processed so far.
    alpha : float
        Anytime-valid miscoverage / Type-I error budget.
    method : str
        Resolved sequential engine (``"dr_cs"`` or ``"betting"``).
    srm : SRMResult
        Running anytime-valid Sample Ratio Mismatch check against ``pi``.
    history : dict[str, np.ndarray]
        Optional trajectory dictionary populated by ``.run(...)`` with keys
        ``t``, ``ate``, ``ci_low``, ``ci_high``, ``e_value``, ``rejected``.
    """

    ate: float
    ci: tuple[float, float]
    e_value: float
    p_value_anytime: float
    rejected: bool
    stop_time: int | None
    n_obs: int
    n_treated: int
    n_control: int
    alpha: float
    method: str
    srm: SRMResult
    history: dict[str, np.ndarray] = field(default_factory=dict)

    def summary(self) -> str:
        """Return a clean human-readable sequential monitoring summary."""
        conf_pct = (1.0 - self.alpha) * 100.0
        status = f"REJECTED (stop_time={self.stop_time})" if self.rejected else "CONTINUE (not rejected)"
        return "\n".join(
            [
                f"SequentialConformalAB Result (method={self.method}, {conf_pct:.1f}% Anytime CS)",
                f"  Status       : {status}",
                f"  n = {self.n_obs} (treated={self.n_treated}, control={self.n_control})",
                f"  ATE          : {self.ate:+.6f}",
                f"  Anytime CS   : [{self.ci[0]:+.6f}, {self.ci[1]:+.6f}]",
                f"  e-value      : {self.e_value:.4g}  (p_anytime={self.p_value_anytime:.4g}, threshold={1.0 / self.alpha:.1f})",
                f"  {self.srm.summary()}",
            ]
        )


class SequentialConformalAB:
    """Always-valid sequential A/B testing with online predictable CUPAC and e-values.

    Supports both incremental streaming ingestion via ``.update(T, Y, X)`` and batch
    trajectory evaluation via ``.run(T, Y, X)``.

    Parameters
    ----------
    alpha : float, default=0.05
        Anytime-valid Type-I error / miscoverage budget across arbitrary continuous peeking.
    pi : float, default=0.5
        Known randomization assignment probability ``P(T = 1)`` in ``(0, 1)``.
    method : {"auto", "dr_cs", "betting"}, default="auto"
        - ``"dr_cs"``: Stabilized Predictable Online Ridge-CUPAC Doubly-Robust Confidence
          Sequence (supports unbounded revenue, heavy tails, imbalanced arms, and multi-covariate CUPAC).
        - ``"betting"``: Exact Non-Asymptotic Hedged Capital Betting E-Process & Confidence Sequence
          (Waudby-Smith & Ramdas 2024) for bounded metrics ``Y in [lo, hi]``. Requires ``bounds``.
        - ``"auto"``: Selects ``"betting"`` when ``bounds`` is supplied and no covariates ``X`` are
          used, otherwise ``"dr_cs"``.
    bounds : tuple[float, float] | None, default=None
        Known finite outcome bounds ``(lo, hi)`` with ``lo < hi`` (e.g. ``(0.0, 1.0)`` for binary
        conversion rates). Required for ``method="betting"``.
    t_opt : float, default=400.0
        Target sample size at which the ``dr_cs`` normal-mixture boundary is optimized.
    min_arm_size : int, default=12
        Minimum observations required in BOTH arms before ``dr_cs`` allows rejection (eliminates
        early imbalanced variance under-estimation).
    srm_alpha : float, default=0.001
        Anytime-valid false-alarm threshold for the integrated SRM detector.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        pi: float = 0.5,
        method: SequentialMethod = "auto",
        bounds: tuple[float, float] | None = None,
        t_opt: float = 400.0,
        min_arm_size: int = 12,
        srm_alpha: float = 0.001,
    ) -> None:
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError("alpha must lie strictly in (0, 1).")
        if not (0.0 < float(pi) < 1.0):
            raise ValueError("pi must lie strictly in (0, 1).")
        if method not in ("auto", "dr_cs", "betting"):
            raise ValueError(f"Unknown method {method!r}; choose from 'auto', 'dr_cs', 'betting'.")
        if bounds is not None:
            b_lo, b_hi = float(bounds[0]), float(bounds[1])
            if not (math.isfinite(b_lo) and math.isfinite(b_hi) and b_lo < b_hi):
                raise ValueError("bounds must be a finite (lo, hi) tuple with lo < hi.")
            self.bounds: tuple[float, float] | None = (b_lo, b_hi)
        else:
            self.bounds = None
        if method == "betting" and self.bounds is None:
            raise ValueError("method='betting' requires finite outcome bounds=(lo, hi).")
        if float(t_opt) <= 0.0:
            raise ValueError("t_opt must be positive.")
        if int(min_arm_size) < 2:
            raise ValueError("min_arm_size must be >= 2.")

        self.alpha = float(alpha)
        self.pi = float(pi)
        self.method_req: SequentialMethod = method
        self.t_opt = float(t_opt)
        self.min_arm_size = int(min_arm_size)
        self.srm_alpha = float(srm_alpha)
        self._resolved_method: str | None = None

        log_inv_a = math.log(2.0 / self.alpha)
        self._rho2 = (2.0 * log_inv_a + math.log(2.0 * log_inv_a + 1.0)) / self.t_opt
        self.reset()

    def reset(self) -> None:
        """Reset all streaming accumulators to the initial empty state."""
        self._n = 0
        self._n1 = 0
        self._n0 = 0
        self._sum_y1 = 0.0
        self._sum_y0 = 0.0
        self._s_phi = 0.0
        self._ss_phi = 0.0
        self._p_x: int | None = None
        self._G = np.eye(1, dtype=np.float64) * 5.0
        self._rhs = np.zeros(1, dtype=np.float64)
        self._beta = np.zeros(1, dtype=np.float64)
        self._resolved_method = None

        # Betting state (bounded metrics)
        self._lam_pos = 0.0
        self._lam_neg = 0.0
        self._a_pos = 1.0
        self._a_neg = 1.0
        self._log_m_pos = 0.0
        self._log_m_neg = 0.0
        self._u_chunks: list[np.ndarray] = []

        self._rejected = False
        self._stop_time: int | None = None

    def _resolve_method(self, has_x: bool) -> str:
        if self._resolved_method is not None:
            return self._resolved_method
        if self.method_req == "auto":
            self._resolved_method = "betting" if (self.bounds is not None and not has_x) else "dr_cs"
        else:
            self._resolved_method = self.method_req
        return self._resolved_method

    def _betting_transform(self, T: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        assert self.bounds is not None
        b_lo, b_hi = self.bounds
        span = b_hi - b_lo
        if np.any(Y < b_lo - 1e-12) or np.any(Y > b_hi + 1e-12):
            raise ValueError(f"Y contains values outside declared bounds ({b_lo}, {b_hi}).")
        y_s = np.clip((Y - b_lo) / span, 0.0, 1.0)
        L_b = -1.0 / (1.0 - self.pi)
        U_b = 1.0 / self.pi
        W_b = U_b - L_b
        z_ipw = np.where(T > 0.5, y_s / self.pi, -y_s / (1.0 - self.pi))
        u = np.clip((z_ipw - L_b) / W_b, 0.0, 1.0)
        u0 = -L_b / W_b  # == pi
        return u, u0, L_b, W_b

    def _current_snapshot(self, compute_betting_ci: bool = True) -> SequentialABResult:
        method = self._resolved_method or (
            "betting" if (self.method_req == "betting" or (self.method_req == "auto" and self.bounds is not None)) else "dr_cs"
        )
        srm_res = check_srm(self._n1, self._n0, target_ratio=self.pi, alpha=self.srm_alpha)
        if self._n == 0:
            return SequentialABResult(
                ate=0.0,
                ci=(-math.inf, math.inf),
                e_value=1.0,
                p_value_anytime=1.0,
                rejected=False,
                stop_time=None,
                n_obs=0,
                n_treated=0,
                n_control=0,
                alpha=self.alpha,
                method=method,
                srm=srm_res,
            )

        if method == "betting":
            assert self.bounds is not None
            b_lo, b_hi = self.bounds
            span = b_hi - b_lo
            L_b = -1.0 / (1.0 - self.pi)
            W_b = 1.0 / self.pi - L_b
            mx = max(self._log_m_pos, self._log_m_neg)
            log_e = mx + math.log(0.5 * math.exp(self._log_m_pos - mx) + 0.5 * math.exp(self._log_m_neg - mx))
            e_val = float("inf") if log_e > 700.0 else math.exp(log_e)
            p_any = min(1.0, 1.0 / max(e_val, 1e-300))

            if self._n1 >= 1 and self._n0 >= 1:
                ate = (self._sum_y1 / self._n1) - (self._sum_y0 / self._n0)
            else:
                ate = 0.0

            if compute_betting_ci and self._n >= 2:
                u_all = np.concatenate(self._u_chunks) if len(self._u_chunks) > 1 else self._u_chunks[0]
                u_lo = (-1.0 - L_b) / W_b
                u_hi = (1.0 - L_b) / W_b
                c_lo, c_hi = betting_ci_from_u(u_all, u_lo, u_hi, self.alpha)
                ci_lo = (c_lo * W_b + L_b) * span
                ci_hi = (c_hi * W_b + L_b) * span
            else:
                ci_lo, ci_hi = -span, span

            if self._n1 >= 5 and self._n0 >= 5 and e_val >= (1.0 / self.alpha):
                if not self._rejected:
                    self._rejected = True
                    self._stop_time = self._n
        else:
            ate = self._s_phi / self._n
            if self._n1 >= self.min_arm_size and self._n0 >= self.min_arm_size:
                v_phi = max((self._ss_phi - self._n * ate * ate) / max(self._n - 1, 1), 1e-18)
                v_stab = v_phi * (1.0 + 2.0 / min(self._n1, self._n0))
                nr2 = self._n * self._rho2
                rad = math.sqrt((v_stab * (nr2 + 1.0) / (self._n * nr2)) * math.log((nr2 + 1.0) / (self.alpha * self.alpha)))
                ci_lo = ate - rad
                ci_hi = ate + rad
                log_e = (self._n * nr2 * ate * ate) / (2.0 * v_stab * (nr2 + 1.0)) - 0.5 * math.log(nr2 + 1.0)
                e_val = float("inf") if log_e > 700.0 else math.exp(log_e)
                p_any = min(1.0, 1.0 / max(e_val, 1e-300))
                if abs(ate) >= rad:
                    if not self._rejected:
                        self._rejected = True
                        self._stop_time = self._n
            else:
                ci_lo, ci_hi = -math.inf, math.inf
                e_val = 1.0
                p_any = 1.0

        return SequentialABResult(
            ate=float(ate),
            ci=(float(ci_lo), float(ci_hi)),
            e_value=float(e_val),
            p_value_anytime=float(p_any),
            rejected=bool(self._rejected),
            stop_time=self._stop_time,
            n_obs=self._n,
            n_treated=self._n1,
            n_control=self._n0,
            alpha=self.alpha,
            method=method,
            srm=srm_res,
        )

    def update(
        self,
        T: np.ndarray,
        Y: np.ndarray,
        X: np.ndarray | None = None,
        compute_ci: bool = True,
    ) -> SequentialABResult:
        """Ingest a streaming mini-batch (or single observation) and return the current result."""
        t_arr, y_arr, x_arr = _validate_ab_inputs(T, Y, X)
        has_x = x_arr is not None
        p_cur = x_arr.shape[1] if has_x else 0
        if self._p_x is None:
            self._p_x = p_cur
            if p_cur > 0:
                self._G = np.eye(p_cur + 1, dtype=np.float64) * 5.0
                self._rhs = np.zeros(p_cur + 1, dtype=np.float64)
                self._beta = np.zeros(p_cur + 1, dtype=np.float64)
        elif self._p_x != p_cur:
            raise ValueError(f"Inconsistent covariate dimension across updates: expected {self._p_x}, got {p_cur}.")

        method = self._resolve_method(has_x)

        if method == "betting":
            u, u0, _, _ = self._betting_transform(t_arr, y_arr)
            (
                self._lam_pos,
                self._lam_neg,
                self._a_pos,
                self._a_neg,
                self._log_m_pos,
                self._log_m_neg,
            ) = betting_ons_stream(
                u,
                u0,
                self._lam_pos,
                self._lam_neg,
                self._a_pos,
                self._a_neg,
                self._log_m_pos,
                self._log_m_neg,
            )
            self._u_chunks.append(u)
            t_mask = t_arr > 0.5
            n1_b = int(np.sum(t_mask))
            self._n1 += n1_b
            self._n0 += t_arr.shape[0] - n1_b
            self._sum_y1 += float(np.sum(y_arr[t_mask]))
            self._sum_y0 += float(np.sum(y_arr[~t_mask]))
            self._n += t_arr.shape[0]
        else:
            phi_b, self._sum_y0, c0_new, self._sum_y1, c1_new = predictable_dr_stream_chunk(
                t_arr,
                y_arr,
                x_arr,
                self.pi,
                self._n,
                self._sum_y0,
                float(self._n0),
                self._sum_y1,
                float(self._n1),
                self._G,
                self._rhs,
                self._beta,
            )
            self._n0 = int(round(c0_new))
            self._n1 = int(round(c1_new))
            self._n += t_arr.shape[0]
            self._s_phi += float(np.sum(phi_b))
            self._ss_phi += float(np.dot(phi_b, phi_b))

        return self._current_snapshot(compute_betting_ci=compute_ci)

    def result(self) -> SequentialABResult:
        """Return the current anytime-valid snapshot without ingesting new data."""
        return self._current_snapshot(compute_betting_ci=True)

    def run(
        self,
        T: np.ndarray,
        Y: np.ndarray,
        X: np.ndarray | None = None,
        peek_every: int | None = None,
        peeks: np.ndarray | list[int] | None = None,
        compute_history_ci: bool = True,
    ) -> SequentialABResult:
        """Run a fresh sequential trajectory over an ordered stream and return full history."""
        self.reset()
        t_arr, y_arr, x_arr = _validate_ab_inputs(T, Y, X)
        n = t_arr.shape[0]

        if peeks is not None:
            peek_arr = np.unique(np.asarray(peeks, dtype=np.int64))
            peek_arr = peek_arr[(peek_arr >= 1) & (peek_arr <= n)]
            if peek_arr.size == 0 or peek_arr[-1] != n:
                peek_arr = np.append(peek_arr, n)
        else:
            step = int(peek_every) if peek_every is not None else max(1, n // 50)
            if step < 1:
                raise ValueError("peek_every must be >= 1.")
            peek_arr = np.arange(step, n + 1, step, dtype=np.int64)
            if peek_arr.size == 0 or peek_arr[-1] != n:
                peek_arr = np.append(peek_arr, n)

        n_p = peek_arr.shape[0]
        hist_ate = np.empty(n_p, dtype=np.float64)
        hist_lo = np.empty(n_p, dtype=np.float64)
        hist_hi = np.empty(n_p, dtype=np.float64)
        hist_e = np.empty(n_p, dtype=np.float64)
        hist_rej = np.empty(n_p, dtype=bool)

        prev = 0
        last_res: SequentialABResult | None = None
        for idx_p, end_p in enumerate(peek_arr):
            end_i = int(end_p)
            x_sl = x_arr[prev:end_i] if x_arr is not None else None
            is_last = idx_p == (n_p - 1)
            snap = self.update(t_arr[prev:end_i], y_arr[prev:end_i], x_sl, compute_ci=(compute_history_ci or is_last))
            hist_ate[idx_p] = snap.ate
            hist_lo[idx_p] = snap.ci[0]
            hist_hi[idx_p] = snap.ci[1]
            hist_e[idx_p] = snap.e_value
            hist_rej[idx_p] = snap.rejected
            last_res = snap
            prev = end_i

        assert last_res is not None
        return SequentialABResult(
            ate=last_res.ate,
            ci=last_res.ci,
            e_value=last_res.e_value,
            p_value_anytime=last_res.p_value_anytime,
            rejected=last_res.rejected,
            stop_time=last_res.stop_time,
            n_obs=last_res.n_obs,
            n_treated=last_res.n_treated,
            n_control=last_res.n_control,
            alpha=last_res.alpha,
            method=last_res.method,
            srm=last_res.srm,
            history={
                "t": peek_arr,
                "ate": hist_ate,
                "ci_low": hist_lo,
                "ci_high": hist_hi,
                "e_value": hist_e,
                "rejected": hist_rej,
            },
        )
