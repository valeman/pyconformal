"""Extreme conformal prediction using L-moment estimation of the GPD tail.

Implements Park, Shin and Park (2026), *Learning from Few Extremes: Conformal
Prediction Using L-Moments* (arXiv:2612.44624).

Standard split conformal prediction requires at least ``ceil(1 / alpha) - 1``
calibration samples to produce a finite upper bound (for ``alpha = 0.001``,
that is 999 samples; for ``alpha = 1e-4``, 9,999 samples). Below that sample
size—or deep in the tail where only a handful of exceedances exist—ordinary
split conformal returns ``+inf`` or highly unstable bounds, while GPD
maximum-likelihood profile-likelihood and bootstrap bounds are slow and
often strongly overconservative.

``LMomentExtremeConformal`` fits a Generalized Pareto Distribution (GPD) to
the ``n_u`` largest calibration score exceedances in closed form using sample
L-moments (Hosking & Wallis, 1987), computes the nonparametric Hájek-projection
delta-method standard error ``se(z_hat_a)``, and applies the precomputed
table-lookup multiplier ``omega(k_hat; n_u, a)`` via exact bilinear
interpolation in ``(-n_u^(-1/2), log(a))`` and piecewise-linear spline
interpolation across shape knots ``(-0.5, -0.1, 0.2, 0.5)``:

    U_T = u + z_hat_a + omega(k_hat; n_u, a) * se(z_hat_a).

Supports both raw / residual scores and Algorithm 1 normalized heteroscedastic
quantile scores ``(Y - Q_{1-alpha}(X)) / (Q_{1-alpha}(X) - Q_ref(X))``.
Pure NumPy, zero external dependencies, sub-millisecond evaluation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from pyconformal._base import _Conformal
from pyconformal._quantile import _check_alpha

__all__ = ["LMomentExtremeConformal", "ExtremeResult"]


# Precomputed Table 3 knot values omega_j(n_u, a) from Park, Shin & Park (2026),
# Supplementary Material Table 3 (arXiv:2612.44624).
# Axes: (n_u index [9], a index [14], k-knot index [4]).
_NU_GRID = np.array([20, 30, 50, 75, 100, 150, 200, 300, 500], dtype=float)
_X_GRID = -np.power(_NU_GRID, -0.5)  # ascending in n_u

_A_GRID = np.array(
    [
        0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001,
        5e-4, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5,
    ],
    dtype=float,
)
_Y_GRID = np.log(_A_GRID)  # descending in index

_K_KNOTS = np.array([-0.5, -0.1, 0.2, 0.5], dtype=float)

# Shape (9, 14, 4) — exact verified values from Table 3 of arXiv:2612.44624.
_OMEGA_TABLE = np.array(
    [
        # nu = 20
        [
            [1.38, 1.03, 0.86, 0.72],
            [2.05, 0.99, 0.94, 0.47],
            [2.91, 1.61, 0.68, 0.54],
            [4.73, 2.60, 1.36, 0.79],
            [4.91, 4.52, 1.76, 1.26],
            [4.18, 4.59, 3.82, 4.03],
            [3.63, 5.97, 5.20, 8.16],
            [3.88, 6.30, 7.31, 12.36],
            [3.15, 6.78, 11.15, 17.32],
            [14.51, 6.74, 16.68, 23.30],
            [1.72, 5.63, 47.85, 44.05],
            [0.52, 8.26, 28.92, 104.72],
            [0.75, 9.96, 37.65, 139.65],
            [0.57, 9.75, 69.75, 168.31],
        ],
        # nu = 30
        [
            [1.42, 1.04, 0.97, 0.82],
            [1.90, 0.82, 1.11, 0.48],
            [3.05, 0.76, 1.04, 0.42],
            [3.30, 1.77, 0.60, 0.87],
            [4.01, 2.43, 1.03, 0.99],
            [4.53, 3.48, 1.32, 1.48],
            [4.92, 4.44, 3.12, 2.22],
            [5.12, 4.95, 5.49, 2.92],
            [2.54, 7.42, 7.01, 4.85],
            [1.68, 8.38, 11.44, 10.55],
            [1.12, 9.57, 14.87, 18.18],
            [0.98, 10.45, 18.88, 31.83],
            [0.65, 12.27, 31.34, 38.88],
            [28.25, 12.98, 30.56, 61.65],
        ],
        # nu = 50
        [
            [1.53, 1.22, 1.04, 1.37],
            [1.63, 1.18, 0.52, 1.95],
            [2.25, 0.57, 1.72, 0.24],
            [2.32, 1.44, 0.20, 1.76],
            [2.18, 2.25, 0.35, 1.22],
            [4.52, 1.49, 1.02, 1.13],
            [2.65, 3.60, 0.97, 2.13],
            [3.11, 4.22, 1.64, 2.25],
            [4.98, 4.63, 2.33, 2.71],
            [6.21, 6.31, 3.47, 3.57],
            [1.71, 8.12, 7.62, 4.35],
            [2.57, 8.90, 10.76, 5.25],
            [1.63, 14.64, 11.77, 6.93],
            [1.11, 14.41, 21.93, 8.89],
        ],
        # nu = 75
        [
            [2.03, 1.33, 1.36, 1.16],
            [1.86, 1.07, 1.08, 0.80],
            [1.78, 0.93, 0.85, 0.49],
            [2.06, 0.91, 0.56, 1.93],
            [3.06, 0.95, 0.70, 0.70],
            [2.07, 1.86, 0.60, 1.19],
            [2.63, 2.09, 0.77, 2.15],
            [3.57, 2.12, 1.28, 1.89],
            [3.95, 2.69, 1.61, 2.33],
            [4.18, 3.75, 2.19, 2.95],
            [5.13, 4.45, 2.86, 3.44],
            [1.62, 7.33, 3.50, 4.13],
            [2.51, 8.72, 4.93, 5.21],
            [2.55, 10.63, 6.29, 6.19],
        ],
        # nu = 100
        [
            [1.83, 1.55, 1.45, 1.34],
            [1.69, 1.25, 1.06, 1.19],
            [2.00, 0.94, 0.90, 0.54],
            [1.85, 0.81, 0.70, 1.57],
            [2.55, 0.73, 0.83, 0.63],
            [2.14, 1.10, 0.75, 0.89],
            [2.61, 1.25, 0.93, 1.33],
            [2.59, 1.82, 1.07, 1.72],
            [2.59, 2.42, 1.31, 2.14],
            [3.39, 2.74, 1.78, 2.73],
            [3.95, 3.23, 2.15, 3.46],
            [3.32, 4.48, 2.67, 3.69],
            [5.64, 5.08, 3.53, 4.40],
            [2.20, 7.99, 4.22, 5.14],
        ],
        # nu = 150
        [
            [2.11, 1.82, 1.73, 1.60],
            [1.82, 1.40, 1.27, 1.62],
            [1.98, 1.02, 1.01, 0.61],
            [1.80, 0.85, 0.66, 0.45],
            [1.99, 0.77, 0.63, 0.53],
            [1.82, 0.90, 0.65, 0.75],
            [2.59, 0.91, 0.85, 1.13],
            [2.86, 1.07, 0.97, 1.48],
            [3.07, 1.26, 1.16, 1.82],
            [3.08, 1.57, 1.47, 2.48],
            [3.52, 1.83, 1.77, 2.74],
            [3.99, 2.19, 2.10, 3.14],
            [4.45, 2.91, 2.61, 3.70],
            [3.23, 4.54, 3.00, 4.33],
        ],
        # nu = 200
        [
            [2.34, 2.08, 1.96, 1.84],
            [1.99, 1.54, 1.46, 1.27],
            [1.98, 1.15, 1.04, 0.73],
            [1.97, 0.87, 0.69, 0.46],
            [1.87, 0.79, 0.61, 0.50],
            [1.64, 0.78, 0.63, 0.71],
            [1.78, 0.85, 0.75, 1.01],
            [1.92, 0.98, 0.82, 2.07],
            [2.38, 1.08, 1.04, 1.66],
            [2.40, 1.32, 1.27, 2.83],
            [2.66, 1.52, 1.50, 3.10],
            [2.96, 1.77, 1.76, 3.80],
            [3.46, 2.11, 2.23, 3.39],
            [2.77, 3.46, 2.39, 4.11],
        ],
        # nu = 300
        [
            [2.75, 2.65, 2.34, 2.23],
            [2.18, 1.83, 1.72, 1.52],
            [1.81, 1.34, 1.16, 1.67],
            [1.86, 0.95, 0.73, 0.50],
            [1.81, 0.81, 0.60, 0.49],
            [1.53, 1.17, 0.55, 0.62],
            [1.81, 0.77, 0.66, 0.93],
            [1.67, 1.11, 0.72, 1.21],
            [1.80, 0.89, 0.90, 1.52],
            [2.01, 1.02, 1.11, 3.21],
            [2.20, 1.14, 1.29, 2.28],
            [2.40, 1.29, 1.49, 4.01],
            [2.12, 2.48, 1.76, 3.05],
            [3.02, 1.72, 2.11, 3.99],
        ],
        # nu = 500
        [
            [3.46, 3.15, 3.02, 2.94],
            [2.69, 2.24, 2.21, 1.92],
            [1.99, 1.61, 1.69, 1.03],
            [1.58, 1.16, 0.85, 0.58],
            [1.75, 0.87, 0.70, 0.45],
            [1.64, 0.80, 0.59, 0.53],
            [1.61, 0.72, 0.62, 0.77],
            [1.59, 0.84, 0.67, 1.02],
            [1.42, 0.76, 0.81, 1.30],
            [1.51, 0.85, 0.95, 1.70],
            [1.60, 0.92, 1.09, 3.11],
            [1.70, 1.01, 1.27, 3.46],
            [1.85, 1.14, 1.52, 4.14],
            [1.98, 1.26, 1.72, 4.96],
        ],
    ],
    dtype=float,
)


@dataclass
class ExtremeResult:
    """Calibration diagnostics for ``LMomentExtremeConformal``.

    Attributes
    ----------
    alpha : float
        Target exceedance probability ``alpha`` (coverage ``1 - alpha``).
    threshold : float
        POT threshold ``u`` (the ``(n_u + 1)``-th largest calibration score).
    n_exceedances : int
        Number of tail excesses ``n_u``.
    conditional_level : float
        Conditional exceedance probability ``a = alpha * (n_cal + 1) / (n_u + 1)``.
    k_hat : float
        L-moment GPD shape estimate ``k_L`` (Hosking convention: ``k = -xi``,
        so ``k < 0`` is heavy-tailed Pareto and ``k > 0`` is light-tailed).
    sigma_hat : float
        L-moment GPD scale estimate ``sigma_L = (1 + k_L) * l_1``.
    z_hat : float
        Plug-in L-moment excess quantile ``z_hat_a = sigma_L * g_a(k_L)``.
    se_z : float
        Nonparametric Hájek-projection delta-method standard error of ``z_hat_a``.
    omega : float
        Interpolated table-lookup standard-error multiplier ``omega(k_hat; n_u, a)``.
    bound : float
        Final upper score bound ``U_T = u + z_hat + omega * se_z``.
    """

    alpha: float
    threshold: float
    n_exceedances: int
    conditional_level: float
    k_hat: float
    sigma_hat: float
    z_hat: float
    se_z: float
    omega: float
    bound: float


def _g_and_deriv(k: float, a: float) -> tuple[float, float]:
    """Compute ``g_a(k) = (1 - a^k) / k`` and ``g_a'(k)`` safely near ``k = 0``."""
    la = math.log(a)
    if abs(k) < 1e-8:
        g = -la - 0.5 * k * (la * la) - (k * k) * (la ** 3) / 6.0
        gp = -0.5 * (la * la) - k * (la ** 3) / 3.0
        return g, gp
    ak = math.exp(k * la)
    g = (1.0 - ak) / k
    gp = (-k * la * ak - (1.0 - ak)) / (k * k)
    return g, gp


def _lookup_omega(k_hat: float, nu: int, a: float) -> float:
    """Bilinear interpolation in ``(-nu^(-1/2), log a)`` (Eq. F.2) followed by
    piecewise-linear hat interpolation across shape knots (Eq. 3.8)."""
    x = -float(nu) ** (-0.5)
    y = math.log(a)

    # Clamp to grid range for lookup (Section F.2)
    x_cl = min(max(x, float(_X_GRID[0])), float(_X_GRID[-1]))
    y_cl = min(max(y, float(_Y_GRID[-1])), float(_Y_GRID[0]))

    # Find s with _X_GRID[s] <= x_cl <= _X_GRID[s+1]
    s = int(np.searchsorted(_X_GRID, x_cl, side="right")) - 1
    s = min(max(s, 0), len(_X_GRID) - 2)
    psi_s = (_X_GRID[s + 1] - x_cl) / (_X_GRID[s + 1] - _X_GRID[s])
    psi_s1 = 1.0 - psi_s

    # _Y_GRID is strictly descending: _Y_GRID[t+1] <= y_cl <= _Y_GRID[t]
    y_asc = _Y_GRID[::-1]
    idx = int(np.searchsorted(y_asc, y_cl, side="right")) - 1
    idx = min(max(idx, 0), len(y_asc) - 2)
    t1 = (len(_Y_GRID) - 1) - idx      # lower y index (smaller a)
    t = t1 - 1                          # higher y index (larger a)
    chi_t = (y_cl - _Y_GRID[t1]) / (_Y_GRID[t] - _Y_GRID[t1])
    chi_t1 = 1.0 - chi_t

    knots = (
        psi_s * chi_t * _OMEGA_TABLE[s, t]
        + psi_s * chi_t1 * _OMEGA_TABLE[s, t1]
        + psi_s1 * chi_t * _OMEGA_TABLE[s + 1, t]
        + psi_s1 * chi_t1 * _OMEGA_TABLE[s + 1, t1]
    )

    k_bar = min(max(float(k_hat), float(_K_KNOTS[0])), float(_K_KNOTS[-1]))
    return float(np.interp(k_bar, _K_KNOTS, knots))


def _fit_lme_bound(scores: np.ndarray, alpha: float, n_exceedances: int | None = None,
                   c_rule: float = 1.2) -> ExtremeResult:
    """Core L-moment GPD + Hájek-projection SE + Table-3 lookup (Algorithm 1)."""
    s = np.asarray(scores, dtype=float).ravel()
    if s.size < 10 or not np.all(np.isfinite(s)):
        raise ValueError("Need at least 10 finite calibration scores for extreme tail fitting.")
    n_cal = s.size

    if n_exceedances is not None:
        nu = int(n_exceedances)
        if nu < 5 or nu >= n_cal:
            raise ValueError(f"n_exceedances must satisfy 5 <= n_exceedances < n_cal ({n_cal}), got {nu}.")
    else:
        # Threshold rule (Eq. 3.9 & Section F.8)
        nu = int(round(c_rule * math.sqrt(n_cal)))
        max_nu = max(5, int(math.floor(0.05 * n_cal)))
        nu = min(nu, max_nu)
        nu = max(nu, min(20, n_cal - 1))
        # Ensure conditional level a <= 0.2 when possible (Section 3.4)
        min_nu_for_a = int(math.ceil(alpha * (n_cal + 1) / 0.2 - 1.0))
        if min_nu_for_a > nu:
            nu = min(max(min_nu_for_a, nu), max(max_nu, min(min_nu_for_a, n_cal - 1)))
        nu = min(max(nu, 5), n_cal - 1)

    a = alpha * (n_cal + 1.0) / (nu + 1.0)
    if a >= 1.0:
        raise ValueError(
            f"Conditional exceedance level a={a:.4g} >= 1 (alpha={alpha} is not extreme for n_cal={n_cal}, n_u={nu}). "
            "Use SplitConformalRegressor for moderate alpha."
        )

    s_sorted = np.sort(s)
    # u is the (nu + 1)-th largest score -> index n_cal - nu - 1
    u = float(s_sorted[n_cal - nu - 1])
    z = s_sorted[n_cal - nu:] - u  # ascending excesses Z_(1) <= ... <= Z_(nu), all >= 0

    # Degenerate zero-tail guard (constant/tied tail)
    l1 = float(np.mean(z))
    if l1 <= 0.0:
        return ExtremeResult(
            alpha=alpha, threshold=u, n_exceedances=nu, conditional_level=a,
            k_hat=0.0, sigma_hat=0.0, z_hat=0.0, se_z=0.0, omega=0.0, bound=u,
        )

    idx = np.arange(nu, dtype=float)
    w_l2 = (2.0 * idx) / (nu - 1.0) - 1.0
    l2 = float(np.mean(w_l2 * z))
    if l2 <= 1e-15:
        return ExtremeResult(
            alpha=alpha, threshold=u, n_exceedances=nu, conditional_level=a,
            k_hat=0.0, sigma_hat=0.0, z_hat=l1, se_z=0.0, omega=0.0, bound=u + l1,
        )

    k_hat = l1 / l2 - 2.0
    sigma_hat = (1.0 + k_hat) * l1
    # Guard against numerical edge where k_hat <= -1 (impossible for non-negative z, safe clamp)
    if k_hat <= -0.999:
        k_hat = -0.999
        sigma_hat = (1.0 + k_hat) * l1

    g_val, g_prime = _g_and_deriv(k_hat, a)
    z_hat = sigma_hat * g_val

    # Vectorized O(nu) Hájek-projection covariance V_hat (Eq. 3.5):
    # For sorted z, sum_j |z_i - z_j| = (2*i + 1 - nu)*z_i - prefix_before_i + suffix_after_i
    csum = np.cumsum(z)
    total = float(csum[-1])
    prefix_before = np.empty(nu, dtype=float)
    prefix_before[0] = 0.0
    prefix_before[1:] = csum[:-1]
    suffix_after = total - csum
    abs_sum = (2.0 * idx + 1.0 - nu) * z - prefix_before + suffix_after
    h = abs_sum / (2.0 * (nu - 1.0))

    w1 = z - l1
    w2 = 2.0 * (h - l2)
    v11 = float(np.dot(w1, w1)) / (nu * nu)
    v12 = float(np.dot(w1, w2)) / (nu * nu)
    v22 = float(np.dot(w2, w2)) / (nu * nu)

    # Delta-method standard error se(z_hat_a) (Eq. 3.6)
    D = 1.0 / (1.0 + k_hat) + g_prime / g_val
    d1 = z_hat * (1.0 / l1 + D / l2)
    d2 = -z_hat * (D * l1 / (l2 * l2))
    var_z = d1 * d1 * v11 + 2.0 * d1 * d2 * v12 + d2 * d2 * v22
    se_z = math.sqrt(max(var_z, 0.0))

    omega = _lookup_omega(k_hat, nu, a)
    bound = u + z_hat + omega * se_z

    return ExtremeResult(
        alpha=alpha,
        threshold=u,
        n_exceedances=nu,
        conditional_level=a,
        k_hat=float(k_hat),
        sigma_hat=float(sigma_hat),
        z_hat=float(z_hat),
        se_z=float(se_z),
        omega=float(omega),
        bound=float(bound),
    )


class LMomentExtremeConformal(_Conformal):
    """Extreme conformal prediction using L-moment GPD table-lookup bounds
    (Park, Shin and Park, 2026).

    Designed for very high coverage levels (e.g. ``alpha = 0.005, 0.001, 1e-4``)
    where standard split conformal returns ``+inf`` because
    ``alpha < 1 / (n_cal + 1)``, or relies on only 1--2 extreme order
    statistics. Fits a Generalized Pareto Distribution (GPD) to the right tail
    of calibration scores in closed form via sample L-moments and adds an
    exact table-calibrated multiple of the Hájek-projection delta-method
    standard error.

    Supports three calibration modes:
    1. **Raw scores:** ``calibrate(scores=s_cal)`` — computes upper tail bound
       ``U_T`` directly on the nonconformity scores.
    2. **Point-prediction residuals:** ``calibrate(X_cal, y_cal)`` or
       ``calibrate(y_pred=yhat, y=y_cal)`` — uses either signed upper residuals
       ``y - y_pred`` (``two_sided=False``, default) or absolute residuals
       ``|y - y_pred|`` (``two_sided=True``).
    3. **Normalized heteroscedastic extreme quantiles (Algorithm 1):**
       ``calibrate(y=y_cal, q_high=q_high_cal, q_ref=q_ref_cal)`` where
       ``S_tilde = (y - q_high) / (q_high - q_ref)`` and predictions map back
       to ``B(x) = q_high(x) + U_T * (q_high(x) - q_ref(x))``.

    Parameters
    ----------
    estimator : object or None, default=None
        Optional point regressor with ``predict``.
    alpha : float, default=0.001
        Target exceedance probability (e.g. ``0.001`` for 99.9% coverage).
    two_sided : bool, default=False
        If ``False`` (default, matching Algorithm 1), calibrates an upper-tail
        prediction bound ``(-inf, B(x)]`` using signed residuals ``y - y_pred``.
        If ``True``, uses absolute residuals ``|y - y_pred|`` and outputs
        two-sided intervals ``[y_pred - U_T, y_pred + U_T]``.
    n_exceedances : int or None, default=None
        Number of tail exceedances ``n_u``. When ``None`` (default), uses
        Park et al. (2026) Eq. (3.9): ``round(1.2 * sqrt(n_cal))`` capped at
        ``0.05 * n_cal`` and adjusted so ``a <= 0.2``.
    c_rule : float, default=1.2
        Constant ``c`` in the threshold rule ``n_u = round(c * sqrt(n_cal))``.

    Attributes
    ----------
    calibration_scores_ : ndarray of shape (n_cal,)
        Calibration nonconformity scores.
    result_ : ExtremeResult
        Diagnostic summary for the default ``alpha``.
    bound_ : float
        Upper score bound ``U_T`` for the default ``alpha``.

    Reference
    ---------
    Park, J., Shin, Y. and Park, J.-S. (2026). Learning from Few Extremes:
    Conformal Prediction Using L-Moments. arXiv:2612.44624.
    """

    _calibration_attrs = ("calibration_scores_", "result_", "bound_", "_normalized_mode")

    def __init__(
        self,
        estimator=None,
        alpha: float = 0.001,
        two_sided: bool = False,
        n_exceedances: int | None = None,
        c_rule: float = 1.2,
    ):
        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        self.two_sided = bool(two_sided)
        if n_exceedances is not None and (not isinstance(n_exceedances, (int, np.integer)) or int(n_exceedances) < 5):
            raise ValueError("n_exceedances must be an integer >= 5 or None.")
        self.n_exceedances = None if n_exceedances is None else int(n_exceedances)
        cr = float(c_rule)
        if not (math.isfinite(cr) and cr > 0.0):
            raise ValueError("c_rule must be a positive finite float.")
        self.c_rule = cr
        self.calibration_scores_ = None
        self.result_ = None
        self.bound_ = None
        self._normalized_mode = False
        self._cache: dict[float, ExtremeResult] = {}

    def get_params(self, deep: bool = False):
        return {
            "estimator": self.estimator,
            "alpha": self.alpha,
            "two_sided": self.two_sided,
            "n_exceedances": self.n_exceedances,
            "c_rule": self.c_rule,
        }

    def calibrate(
        self,
        X=None,
        y=None,
        *,
        y_pred=None,
        scores=None,
        q_high=None,
        q_ref=None,
    ) -> "LMomentExtremeConformal":
        """Fit the L-moment GPD tail model on calibration data."""
        if scores is not None:
            if any(v is not None for v in (X, y, y_pred, q_high, q_ref)):
                raise TypeError("Pass scores= alone, without X/y/y_pred/q_high/q_ref.")
            s = np.asarray(scores, dtype=float).ravel()
            self._normalized_mode = False
        elif q_high is not None or q_ref is not None:
            if q_high is None or q_ref is None or y is None:
                raise TypeError("Normalized extreme mode requires y=, q_high=, and q_ref=.")
            if X is not None or y_pred is not None:
                raise TypeError("Do not combine X/y_pred with q_high=/q_ref=.")
            yv = np.asarray(y, dtype=float).ravel()
            qh = np.asarray(q_high, dtype=float).ravel()
            qr = np.asarray(q_ref, dtype=float).ravel()
            if not (yv.size == qh.size == qr.size):
                raise ValueError("y, q_high, and q_ref must have the same length.")
            scale = qh - qr
            if np.any(scale <= 0.0) or not np.all(np.isfinite(scale)):
                raise ValueError("q_high must be strictly greater than q_ref everywhere (Eq. 3.10).")
            s = (yv - qh) / scale
            self._normalized_mode = True
        else:
            if y is None:
                raise TypeError("y is required when calibrating with X or y_pred=.")
            p = self._output(X, y_pred).ravel()
            yv = np.asarray(y, dtype=float).ravel()
            if p.size != yv.size:
                raise ValueError("y and predictions must have the same length.")
            resid = yv - p
            s = np.abs(resid) if self.two_sided else resid
            self._normalized_mode = False

        if not np.all(np.isfinite(s)):
            raise ValueError("Calibration scores must be finite.")
        self.calibration_scores_ = s
        self._cache = {}
        res = self._result_for(self.alpha)
        self.result_ = res
        self.bound_ = res.bound
        return self

    def _result_for(self, alpha: float) -> ExtremeResult:
        if self.calibration_scores_ is None:
            raise RuntimeError("Call calibrate() before predicting.")
        cached = self._cache.get(alpha)
        if cached is None:
            cached = _fit_lme_bound(
                self.calibration_scores_,
                alpha=alpha,
                n_exceedances=self.n_exceedances,
                c_rule=self.c_rule,
            )
            self._cache[alpha] = cached
        return cached

    def score_bound(self, alpha: float | None = None) -> float:
        """Return the L-moment table-lookup score bound ``U_T`` for ``alpha``."""
        a = self.alpha if alpha is None else _check_alpha(alpha)
        return self._result_for(a).bound

    def diagnose(self, alpha: float | None = None) -> ExtremeResult:
        """Return full ``ExtremeResult`` diagnostics for ``alpha``."""
        a = self.alpha if alpha is None else _check_alpha(alpha)
        return self._result_for(a)

    def predict(
        self,
        X=None,
        *,
        y_pred=None,
        q_high=None,
        q_ref=None,
        alpha=None,
    ) -> np.ndarray:
        """Predict extreme conformal bounds or intervals of shape ``(n, 2)``.

        - In normalized extreme mode (``q_high=``, ``q_ref=``): returns
          ``[-inf, q_high + U_T * (q_high - q_ref)]``.
        - With ``two_sided=False`` (default): returns ``[-inf, y_pred + U_T]``.
        - With ``two_sided=True``: returns ``[y_pred - U_T, y_pred + U_T]``.
        """
        if self.calibration_scores_ is None:
            raise RuntimeError("Call calibrate() before predict().")
        alphas, single = self._alphas(alpha)

        if self._normalized_mode:
            if q_high is None or q_ref is None:
                raise TypeError("Calibrated in normalized mode; pass q_high= and q_ref= to predict().")
            qh = np.asarray(q_high, dtype=float).ravel()
            qr = np.asarray(q_ref, dtype=float).ravel()
            if qh.size != qr.size:
                raise ValueError("q_high and q_ref must have the same length.")
            scale = qh - qr
            if np.any(scale <= 0.0) or not np.all(np.isfinite(scale)):
                raise ValueError("q_high must be strictly greater than q_ref everywhere.")
            outs = []
            for a in alphas:
                ut = self._result_for(a).bound
                hi = qh + ut * scale
                lo = np.full_like(hi, -np.inf)
                outs.append(np.column_stack([lo, hi]))
            return outs[0] if single else np.stack(outs, axis=-1)

        p = self._output(X, y_pred).ravel()
        outs = []
        for a in alphas:
            ut = self._result_for(a).bound
            if self.two_sided:
                h = max(ut, 0.0)
                outs.append(np.column_stack([p - h, p + h]))
            else:
                lo = np.full_like(p, -np.inf)
                outs.append(np.column_stack([lo, p + ut]))
        return outs[0] if single else np.stack(outs, axis=-1)
