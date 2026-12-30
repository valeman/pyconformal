"""Conformal inference for causal inference and econometrics.

Implements:

* :class:`ConformalITE` (Lei and Candes, JRSS-B 2021): inverse-propensity-weighted
  distribution-free intervals for counterfactuals ``Y(1)``, ``Y(0)`` and
  Individual Treatment Effects ``ITE = Y(1) - Y(0)``, supporting homoscedastic
  and heteroscedastic normalized residuals, Weighted CQR per arm, one-sided
  lower/upper bounds, Lei--Candes nested ITE intervals, and Benjamini--Yekutieli
  FCR-adjusted positive-uplift selection.
* :class:`ConformalMetaITE` (Alaa, Ahmad and van der Laan, NeurIPS 2023):
  conformal doubly-robust (DR) meta-learner wrapping any CATE/uplift model
  (S/T/X/DR-learner, causal forest) with homoscedastic, normalized, or CQR
  scores, one-sided bounds, and FCR-adjusted targeting.
* :class:`ConformalSensitivityITE` (Jin, Ren and Candes, Biometrika 2023):
  sharp finite-sample sensitivity intervals for counterfactuals and ITE under
  unobserved confounding bounded by Marginal Sensitivity Model ``gamma >= 1``.
* :class:`Sieve2SLS`: pure-NumPy regularized polynomial-sieve Two-Stage Least
  Squares (NPIV) with Chen--Christensen (Econometrica 2018) wild multiplier
  bootstrap uniform confidence bands for structural curves ``h_0(X)`` and
  marginal elasticities ``d h_0(X) / d X_j``.
* :class:`ConformalIVRegressor` (Kato, arXiv:2603.25509, 2026): IV-Conditional
  Conformal Prediction (IV-CCP) providing finite-sample coverage for future
  outcomes ``Y`` under endogeneity and shifts in the IV distribution.
* :class:`ConformalIVParameter` (Anderson and Rubin, 1949; Imbens and Rosenbaum,
  2005; Chernozhukov and Hansen, 2008): weak-IV-proof exact finite-sample
  permutation/conformal and heteroscedasticity-robust Anderson--Rubin confidence
  sets for structural parameters / elasticities ``beta``.
* :class:`ConformalSyntheticControl` (Chernozhukov, Wuthrich and Zhu, JASA 2021):
  exact finite-sample moving-block conformal inference for Synthetic Control,
  Difference-in-Differences, and Ridge panel counterfactuals.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import NormalDist

import numpy as np

from pyconformal._base import _Conformal
from pyconformal._causal_kernel import (
    HAVE_NUMBA as _HAVE_NUMBA,
    fista_simplex_numba as _fista_simplex_numba,
    perm_ar_quadratics_numba as _perm_ar_quadratics_numba,
    rademacher_multiplier_numba as _rademacher_multiplier_numba,
)
from pyconformal._quantile import _check_alpha, conformal_quantile
from pyconformal.point_models import linear_quantile_regression

__all__ = [
    "ConformalITE",
    "ConformalMetaITE",
    "ConformalSensitivityITE",
    "Sieve2SLS",
    "ConformalIVRegressor",
    "ConformalIVParameter",
    "IVParameterResult",
    "ConformalSyntheticControl",
    "SyntheticControlResult",
]


def _weighted_quantile_vec(
    scores: np.ndarray,
    weights: np.ndarray,
    test_weights: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Scale-invariant vectorized weighted conformal quantile for an array of test weights.

    Sorts calibration scores once (O(n log n + m log n)) and normalizes weights by
    total calibration mass so arbitrary positive rescaling of weights is exact.
    """
    w_te = np.asarray(test_weights, dtype=float)
    order = np.argsort(scores, kind="mergesort")
    s_ord = scores[order]
    w_ord = np.asarray(weights, dtype=float)[order]
    total_cal = float(w_ord.sum())
    if total_cal <= 0.0:
        return np.full(w_te.shape, math.inf, dtype=float)
    w_norm = w_ord / total_cal
    w_te_norm = w_te / total_cal
    cum = np.cumsum(w_norm)
    rhs = (1.0 - alpha) * (1.0 + w_te_norm) - 1e-15
    pos = np.searchsorted(cum, rhs, side="left")
    out = np.full(w_te.shape, math.inf, dtype=float)
    ok = (rhs <= 1.0) & (pos < s_ord.size)
    out[ok] = s_ord[pos[ok]]
    return out


def _weighted_quantile(scores: np.ndarray, weights: np.ndarray, test_weight: float, alpha: float) -> float:
    res = _weighted_quantile_vec(scores, weights, np.array([float(test_weight)], dtype=float), alpha)
    return float(res[0])


def _validate_binary_indicator(arr, name: str) -> np.ndarray:
    """Validate strictly binary {0, 1} (or bool) indicator before integer casting."""
    raw = np.asarray(arr)
    if raw.dtype == np.bool_:
        return raw.astype(np.int64).ravel()
    flt = np.asarray(raw, dtype=float).ravel()
    if not np.all(np.isfinite(flt)) or not np.all((flt == 0.0) | (flt == 1.0)):
        raise ValueError(f"{name} must contain only binary 0/1 (or boolean) values.")
    return flt.astype(np.int64)


def _harmonic_number(m: int) -> float:
    if m <= 1:
        return 1.0
    if m <= 10_000:
        return float(np.sum(1.0 / np.arange(1, m + 1, dtype=float)))
    # Euler-Maclaurin expansion accurate to < 1e-12 for m > 10,000
    return math.log(m) + 0.5772156649015329 + 1.0 / (2.0 * m) - 1.0 / (12.0 * m * m)


def _check_positive_scale(arr, n: int, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=float).ravel()
    if a.shape[0] != n or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a finite 1-D array of length {n}.")
    if np.any(a <= 0.0):
        raise ValueError(f"{name} must be strictly positive.")
    return a


def _check_1d_matching(arr, n: int, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=float).ravel()
    if a.shape[0] != n or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a finite 1-D array of length {n}.")
    return a


def _fit_ridge_predictor(X: np.ndarray, y: np.ndarray, reg: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy standardized ridge regression returning (mean_x, std_x, beta_with_intercept)."""
    X2 = np.asarray(X, dtype=float)
    if X2.ndim == 1:
        X2 = X2[:, None]
    mu = np.mean(X2, axis=0)
    sd = np.std(X2, axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z = (X2 - mu) / sd
    n, d = Z.shape
    A = np.column_stack([np.ones(n, dtype=float), Z])
    G = A.T @ A
    # Do not penalize intercept
    pen = np.eye(d + 1, dtype=float) * max(float(reg), 1e-8)
    pen[0, 0] = 0.0
    beta = np.linalg.solve(G + pen, A.T @ y)
    return mu, sd, beta


def _eval_ridge_predictor(X: np.ndarray, mu: np.ndarray, sd: np.ndarray, beta: np.ndarray) -> np.ndarray:
    X2 = np.asarray(X, dtype=float)
    if X2.ndim == 1:
        X2 = X2[:, None]
    Z = (X2 - mu) / sd
    return float(beta[0]) + Z @ beta[1:]


class ConformalITE(_Conformal):
    """Conformal inference for counterfactuals and Individual Treatment
    Effects (Lei and Candes, JRSS-B 2021).

    Under observational or randomized treatment assignment ``T in {0, 1}``
    with propensity scores ``e(x) = P(T = 1 | X = x) in (0, 1)``, the treated
    calibration units (``T = 1``) follow a covariate-shifted distribution
    relative to the target population with likelihood ratio ``1 / e(x)``, and
    the control units (``T = 0``) have likelihood ratio ``1 / (1 - e(x))``.

    Supports three calibration score modes:

    1. **Standard split:** pass ``mu0_pred, mu1_pred``.
    2. **Locally normalized (heteroscedastic):** pass ``mu0_pred, mu1_pred``
       plus strictly positive ``sigma0_pred, sigma1_pred``.
    3. **Weighted CQR per arm (Lei & Candes 2021 headline estimator):** pass
       predicted arm quantiles ``q0_low, q0_high, q1_low, q1_high``.

    Prediction & selection methods:

    * :meth:`predict_counterfactual`: exact weighted conformal interval for
      ``Y(1)`` or ``Y(0)`` at level ``1 - alpha`` (``side="two-sided" | "lower" | "upper"``).
    * :meth:`predict_ite`: exact finite-sample interval for ``ITE = Y(1) - Y(0)``
      via ``method="naive"`` (Bonferroni combination, supporting ``side="lower"``
      which cuts tail waste in half when testing ``ITE > 0``) or
      ``method="nested"`` (Lei & Candes 2021 nested ITE when ``X`` is provided
      to ``calibrate()`` and ``predict_ite()``).
    * :meth:`select_positive_ite`: Benjamini--Yekutieli (2005) FCR-adjusted
      selective ITE screening controlling false coverage among picked units
      (``lo > threshold``).

    Parameters
    ----------
    alpha : float, default=0.1
        Default miscoverage level; 0.1 gives 90% ITE / counterfactual bounds.
    min_propensity : float or None, default=0.02
        Clip floor/ceiling ``[min_propensity, 1 - min_propensity]`` on
        propensity scores to regularize extreme inverse weights. Set to
        ``None`` or ``0.0`` for exact untruncated inverse-propensity weighting
        (required for exact finite-sample guarantees when true propensities
        approach 0 or 1). When clipping modifies any propensity, the count is
        recorded in ``self.n_clipped_``.

    Reference
    ---------
    Lei and Candes (2021). Conformal inference of counterfactuals and
    individual treatment effects. JRSS-B 83(5), 911-938. arXiv:2006.06138.
    """

    _calibration_attrs = (
        "_scores0",
        "_scores0_lo",
        "_scores0_hi",
        "_weights0",
        "_scores1",
        "_scores1_lo",
        "_scores1_hi",
        "_weights1",
        "_mode",
        "_nested_state",
        "n_clipped_",
    )

    def __init__(self, alpha: float = 0.1, min_propensity: float | None = 0.02):
        self.alpha = _check_alpha(alpha)
        if min_propensity is None:
            self.min_propensity: float | None = None
        else:
            mp = float(min_propensity)
            if not (0.0 <= mp < 0.5):
                raise ValueError("min_propensity must lie in [0, 0.5) or be None.")
            self.min_propensity = None if mp == 0.0 else mp
        self._scores0 = None
        self._scores0_lo = None
        self._scores0_hi = None
        self._weights0 = None
        self._scores1 = None
        self._scores1_lo = None
        self._scores1_hi = None
        self._weights1 = None
        self._mode: str | None = None
        self._nested_state: dict | None = None
        self.n_clipped_ = 0

    def _check_propensity(self, e, n: int) -> tuple[np.ndarray, int]:
        arr = np.asarray(e, dtype=float).ravel()
        if arr.shape[0] != n or not np.all(np.isfinite(arr)):
            raise ValueError("propensity must be a finite 1-D array matching sample length.")
        if np.any(arr <= 0.0) or np.any(arr >= 1.0):
            raise ValueError("propensity must lie strictly in (0, 1).")
        if self.min_propensity is None:
            return arr, 0
        clipped = np.clip(arr, self.min_propensity, 1.0 - self.min_propensity)
        n_clip = int(np.sum(clipped != arr))
        return clipped, n_clip

    def calibrate(
        self,
        *,
        y,
        treatment,
        propensity,
        mu0_pred=None,
        mu1_pred=None,
        sigma0_pred=None,
        sigma1_pred=None,
        q0_low=None,
        q0_high=None,
        q1_low=None,
        q1_high=None,
        X=None,
        nested_split: float = 0.5,
        nested_reg: float = 1.0,
        random_state: int = 0,
    ):
        """Calibrate weighted potential-outcome scores on held-out data.

        Provide either ``(mu0_pred, mu1_pred)`` (with optional positive
        ``sigma0_pred, sigma1_pred`` for heteroscedastic scaling) OR arm
        quantile predictions ``(q0_low, q0_high, q1_low, q1_high)`` for
        Weighted CQR. Optionally supply feature matrix ``X`` to enable
        Lei & Candes (2021) nested ITE prediction via ``method="nested"``.
        """
        yv = np.asarray(y, dtype=float).ravel()
        t = _validate_binary_indicator(treatment, "treatment")
        n = yv.shape[0]
        if n == 0 or t.shape[0] != n or not np.all(np.isfinite(yv)):
            raise ValueError("y and treatment must be non-empty finite 1-D arrays of equal length.")
        e, n_clip = self._check_propensity(propensity, n)

        mask0 = t == 0
        mask1 = t == 1
        if not (np.any(mask0) and np.any(mask1)):
            raise ValueError("Calibration set must contain both treated (1) and control (0) units.")

        has_cqr = any(v is not None for v in (q0_low, q0_high, q1_low, q1_high))
        has_mu = (mu0_pred is not None) or (mu1_pred is not None)
        if has_cqr and has_mu:
            raise ValueError("Pass either (mu0_pred, mu1_pred) or (q0_low, q0_high, q1_low, q1_high), not both.")
        if not has_cqr and not has_mu:
            raise ValueError("Provide either (mu0_pred, mu1_pred) or (q0_low, q0_high, q1_low, q1_high).")

        if has_cqr:
            if any(v is None for v in (q0_low, q0_high, q1_low, q1_high)):
                raise ValueError("Weighted CQR mode requires all four of q0_low, q0_high, q1_low, q1_high.")
            q0l = _check_1d_matching(q0_low, n, "q0_low")
            q0h = _check_1d_matching(q0_high, n, "q0_high")
            q1l = _check_1d_matching(q1_low, n, "q1_low")
            q1h = _check_1d_matching(q1_high, n, "q1_high")
            if np.any(q0l > q0h) or np.any(q1l > q1h):
                raise ValueError("Lower quantile predictions must not exceed upper quantile predictions.")
            s0_lo = q0l[mask0] - yv[mask0]
            s0_hi = yv[mask0] - q0h[mask0]
            s0 = np.maximum(s0_lo, s0_hi)
            s1_lo = q1l[mask1] - yv[mask1]
            s1_hi = yv[mask1] - q1h[mask1]
            s1 = np.maximum(s1_lo, s1_hi)
            mode = "cqr"
            center0 = 0.5 * (q0l + q0h)
            center1 = 0.5 * (q1l + q1h)
            cqr_pack = (q0l, q0h, q1l, q1h)
            sig_pack = None
        else:
            if mu0_pred is None or mu1_pred is None:
                raise ValueError("Both mu0_pred and mu1_pred are required.")
            m0 = _check_1d_matching(mu0_pred, n, "mu0_pred")
            m1 = _check_1d_matching(mu1_pred, n, "mu1_pred")
            if (sigma0_pred is None) != (sigma1_pred is None):
                raise ValueError("Provide both sigma0_pred and sigma1_pred together, or neither.")
            if sigma0_pred is not None:
                sig0 = _check_positive_scale(sigma0_pred, n, "sigma0_pred")
                sig1 = _check_positive_scale(sigma1_pred, n, "sigma1_pred")
                mode = "normalized"
            else:
                sig0 = np.ones(n, dtype=float)
                sig1 = np.ones(n, dtype=float)
                mode = "point"
            s0_lo = (m0[mask0] - yv[mask0]) / sig0[mask0]
            s0_hi = (yv[mask0] - m0[mask0]) / sig0[mask0]
            s0 = np.abs(yv[mask0] - m0[mask0]) / sig0[mask0]
            s1_lo = (m1[mask1] - yv[mask1]) / sig1[mask1]
            s1_hi = (yv[mask1] - m1[mask1]) / sig1[mask1]
            s1 = np.abs(yv[mask1] - m1[mask1]) / sig1[mask1]
            center0, center1 = m0, m1
            cqr_pack = None
            sig_pack = (sig0, sig1) if mode == "normalized" else None

        self._scores0 = s0
        self._scores0_lo = s0_lo
        self._scores0_hi = s0_hi
        self._weights0 = 1.0 / (1.0 - e[mask0])
        self._scores1 = s1
        self._scores1_lo = s1_lo
        self._scores1_hi = s1_hi
        self._weights1 = 1.0 / e[mask1]
        self._mode = mode
        self.n_clipped_ = n_clip

        # Optional Lei & Candes (2021) nested split state when X is provided
        if X is not None:
            X2 = _as_2d_finite(X, "X")
            if X2.shape[0] != n:
                raise ValueError(f"X must have {n} rows; got {X2.shape[0]}.")
            ns = float(nested_split)
            if not (0.2 <= ns <= 0.8):
                raise ValueError("nested_split must lie in [0.2, 0.8].")
            rng = np.random.default_rng(random_state)
            idx0 = np.flatnonzero(mask0)
            idx1 = np.flatnonzero(mask1)
            rng.shuffle(idx0)
            rng.shuffle(idx1)
            n0_cf = max(1, int(round(idx0.size * ns)))
            n1_cf = max(1, int(round(idx1.size * ns)))
            cf_idx = np.concatenate([idx0[:n0_cf], idx1[:n1_cf]])
            nest_idx = np.concatenate([idx0[n0_cf:], idx1[n1_cf:]])
            if nest_idx.size >= 6:
                self._nested_state = {
                    "X_nest": X2[nest_idx],
                    "y_nest": yv[nest_idx],
                    "t_nest": t[nest_idx],
                    "e_nest": e[nest_idx],
                    "center0_nest": center0[nest_idx],
                    "center1_nest": center1[nest_idx],
                    "cqr_nest": tuple(arr[nest_idx] for arr in cqr_pack) if cqr_pack is not None else None,
                    "sig_nest": tuple(arr[nest_idx] for arr in sig_pack) if sig_pack is not None else None,
                    "cf_sub": self._build_cf_sub(
                        yv[cf_idx], t[cf_idx], e[cf_idx],
                        center0[cf_idx], center1[cf_idx],
                        tuple(arr[cf_idx] for arr in cqr_pack) if cqr_pack is not None else None,
                        tuple(arr[cf_idx] for arr in sig_pack) if sig_pack is not None else None,
                    ),
                    "reg": float(nested_reg),
                    "cache": {},
                }
            else:
                self._nested_state = None
        else:
            self._nested_state = None
        return self

    def _build_cf_sub(self, yv, t, e, c0, c1, cqr_sub, sig_sub) -> ConformalITE:
        sub = ConformalITE(alpha=self.alpha, min_propensity=self.min_propensity)
        if cqr_sub is not None:
            sub.calibrate(
                y=yv, treatment=t, propensity=e,
                q0_low=cqr_sub[0], q0_high=cqr_sub[1], q1_low=cqr_sub[2], q1_high=cqr_sub[3],
            )
        elif sig_sub is not None:
            sub.calibrate(
                y=yv, treatment=t, propensity=e,
                mu0_pred=c0, mu1_pred=c1, sigma0_pred=sig_sub[0], sigma1_pred=sig_sub[1],
            )
        else:
            sub.calibrate(y=yv, treatment=t, propensity=e, mu0_pred=c0, mu1_pred=c1)
        return sub

    def predict_counterfactual(
        self,
        *,
        propensity,
        arm: int,
        mu_pred=None,
        sigma_pred=None,
        q_low=None,
        q_high=None,
        alpha: float | None = None,
        side: str = "two-sided",
    ) -> np.ndarray:
        """Weighted conformal interval for ``Y(arm)`` (``arm in {0, 1}``), shape ``(n, 2)``.

        Parameters
        ----------
        side : {"two-sided", "lower", "upper"}, default="two-sided"
            - ``"two-sided"``: exact ``[L, U]`` covering ``Y(arm)`` with prob ``>= 1 - alpha``.
            - ``"lower"``: exact one-sided ``[L, +inf]`` covering ``Y(arm) >= L`` with prob ``>= 1 - alpha``.
            - ``"upper"``: exact one-sided ``[-inf, U]`` covering ``Y(arm) <= U`` with prob ``>= 1 - alpha``.
        """
        if self._scores0 is None or self._mode is None:
            raise RuntimeError("Call calibrate() before predict_counterfactual().")
        if arm not in (0, 1):
            raise ValueError("arm must be 0 or 1.")
        if side not in ("two-sided", "lower", "upper"):
            raise ValueError("side must be 'two-sided', 'lower', or 'upper'.")

        if self._mode == "cqr":
            if q_low is None or q_high is None:
                raise ValueError("CQR-calibrated ConformalITE requires q_low and q_high.")
            ql = np.asarray(q_low, dtype=float).ravel()
            n = ql.shape[0]
            if n == 0 or not np.all(np.isfinite(ql)):
                raise ValueError("q_low must be non-empty and finite.")
            qh = _check_1d_matching(q_high, n, "q_high")
            if np.any(ql > qh):
                raise ValueError("q_low must not exceed q_high.")
            sig = None
            mu = None
        else:
            if mu_pred is None:
                raise ValueError("mu_pred is required.")
            mu = np.asarray(mu_pred, dtype=float).ravel()
            n = mu.shape[0]
            if n == 0 or not np.all(np.isfinite(mu)):
                raise ValueError("mu_pred must be non-empty and finite.")
            if self._mode == "normalized":
                if sigma_pred is None:
                    raise ValueError("Normalized ConformalITE requires sigma_pred.")
                sig = _check_positive_scale(sigma_pred, n, "sigma_pred")
            else:
                sig = np.ones(n, dtype=float)
            ql = qh = None

        e, n_clip = self._check_propensity(propensity, n)
        self.n_clipped_ = int(self.n_clipped_) + n_clip
        a = self.alpha if alpha is None else _check_alpha(alpha)

        if arm == 1:
            w_cal, w_te = self._weights1, 1.0 / e
            sc_map = {"two-sided": self._scores1, "lower": self._scores1_lo, "upper": self._scores1_hi}
        else:
            w_cal, w_te = self._weights0, 1.0 / (1.0 - e)
            sc_map = {"two-sided": self._scores0, "lower": self._scores0_lo, "upper": self._scores0_hi}

        sc = sc_map[side]
        if np.all(w_te == w_te[0]):
            q = _weighted_quantile(sc, w_cal, float(w_te[0]), a)
            rad = np.full(n, q, dtype=float)
        else:
            rad = _weighted_quantile_vec(sc, w_cal, w_te, a)

        if self._mode == "cqr":
            if side == "two-sided":
                return np.column_stack([ql - rad, qh + rad])
            if side == "lower":
                return np.column_stack([ql - rad, np.full(n, math.inf, dtype=float)])
            return np.column_stack([np.full(n, -math.inf, dtype=float), qh + rad])

        if side == "two-sided":
            return np.column_stack([mu - rad * sig, mu + rad * sig])
        if side == "lower":
            return np.column_stack([mu - rad * sig, np.full(n, math.inf, dtype=float)])
        return np.column_stack([np.full(n, -math.inf, dtype=float), mu + rad * sig])

    def _fit_nested_level(self, alpha: float, side: str) -> dict:
        key = (round(alpha, 10), side)
        st = self._nested_state
        assert st is not None
        if key in st["cache"]:
            return st["cache"][key]

        cf: ConformalITE = st["cf_sub"]
        y_n = st["y_nest"]
        t_n = st["t_nest"]
        e_n = st["e_nest"]
        c0_n = st["center0_nest"]
        c1_n = st["center1_nest"]
        cqr_n = st["cqr_nest"]
        sig_n = st["sig_nest"]
        X_n = st["X_nest"]
        n_nest = y_n.size

        # Exact nested alpha split: 70% to arm counterfactual, 30% to outer conformal envelope
        # (guaranteed P(ITE in [L_nest, U_nest]) >= 1 - alpha by union bound!)
        alpha_cf = 0.70 * alpha
        alpha_env = 0.30 * alpha

        if cqr_n is not None:
            iv0 = cf.predict_counterfactual(
                propensity=e_n, arm=0, q_low=cqr_n[0], q_high=cqr_n[1],
                alpha=alpha_cf, side=("upper" if side == "lower" else ("lower" if side == "upper" else "two-sided")),
            )
            iv1 = cf.predict_counterfactual(
                propensity=e_n, arm=1, q_low=cqr_n[2], q_high=cqr_n[3],
                alpha=alpha_cf, side=("lower" if side == "lower" else ("upper" if side == "upper" else "two-sided")),
            )
        elif sig_n is not None:
            iv0 = cf.predict_counterfactual(
                propensity=e_n, arm=0, mu_pred=c0_n, sigma_pred=sig_n[0],
                alpha=alpha_cf, side=("upper" if side == "lower" else ("lower" if side == "upper" else "two-sided")),
            )
            iv1 = cf.predict_counterfactual(
                propensity=e_n, arm=1, mu_pred=c1_n, sigma_pred=sig_n[1],
                alpha=alpha_cf, side=("lower" if side == "lower" else ("upper" if side == "upper" else "two-sided")),
            )
        else:
            iv0 = cf.predict_counterfactual(
                propensity=e_n, arm=0, mu_pred=c0_n,
                alpha=alpha_cf, side=("upper" if side == "lower" else ("lower" if side == "upper" else "two-sided")),
            )
            iv1 = cf.predict_counterfactual(
                propensity=e_n, arm=1, mu_pred=c1_n,
                alpha=alpha_cf, side=("lower" if side == "lower" else ("upper" if side == "upper" else "two-sided")),
            )

        # Observed-arm pseudo-ITE intervals: baseline Y(0) cancels out!
        # T=1: [Y - U0, Y - L0]; T=0: [L1 - Y, U1 - Y]
        C_lo = np.where(t_n == 1, y_n - iv0[:, 1], iv1[:, 0] - y_n)
        C_hi = np.where(t_n == 1, y_n - iv0[:, 0], iv1[:, 1] - y_n)

        tau_hat = c1_n - c0_n
        feats = np.column_stack([X_n, tau_hat])
        mid = max(2, n_nest // 2)
        F_fit, F_env = feats[:mid], feats[mid:]

        out: dict = {}
        if side in ("two-sided", "lower"):
            if np.all(np.isfinite(C_lo)):
                mu_l, sd_l, b_l = _fit_ridge_predictor(F_fit, C_lo[:mid], reg=st["reg"])
                pred_l_env = _eval_ridge_predictor(F_env, mu_l, sd_l, b_l)
                # Ensure pred_l - q_l <= C_lo on >= 1 - alpha_env_l
                a_l = alpha_env / 2.0 if side == "two-sided" else alpha_env
                q_l = conformal_quantile(pred_l_env - C_lo[mid:], a_l)
                out["lo"] = (mu_l, sd_l, b_l, float(q_l))
            else:
                out["lo"] = None
        if side in ("two-sided", "upper"):
            if np.all(np.isfinite(C_hi)):
                mu_h, sd_h, b_h = _fit_ridge_predictor(F_fit, C_hi[:mid], reg=st["reg"])
                pred_h_env = _eval_ridge_predictor(F_env, mu_h, sd_h, b_h)
                a_h = alpha_env / 2.0 if side == "two-sided" else alpha_env
                q_h = conformal_quantile(C_hi[mid:] - pred_h_env, a_h)
                out["hi"] = (mu_h, sd_h, b_h, float(q_h))
            else:
                out["hi"] = None

        st["cache"][key] = out
        return out

    def predict_ite(
        self,
        *,
        propensity,
        mu0_pred=None,
        mu1_pred=None,
        sigma0_pred=None,
        sigma1_pred=None,
        q0_low=None,
        q0_high=None,
        q1_low=None,
        q1_high=None,
        alpha: float | None = None,
        side: str = "two-sided",
        method: str = "naive",
        X=None,
    ) -> np.ndarray:
        """Distribution-free interval for ``ITE = Y(1) - Y(0)``, shape ``(n, 2)``.

        Parameters
        ----------
        side : {"two-sided", "lower", "upper"}, default="two-sided"
            ``"lower"`` returns ``[L, +inf]`` with exact ``P(ITE >= L) >= 1 - alpha``
            (optimal for testing positive uplift ``L > 0``).
        method : {"naive", "nested"}, default="naive"
            ``"naive"`` combines exact weighted arm bounds at ``alpha / 2`` each.
            ``"nested"`` applies Lei & Candes (2021) nested conformal ITE (requires
            ``X`` passed to both ``calibrate()`` and ``predict_ite()``).
        """
        if self._scores0 is None or self._mode is None:
            raise RuntimeError("Call calibrate() before predict_ite().")
        if side not in ("two-sided", "lower", "upper"):
            raise ValueError("side must be 'two-sided', 'lower', or 'upper'.")
        if method not in ("naive", "nested"):
            raise ValueError("method must be 'naive' or 'nested'.")
        a = self.alpha if alpha is None else _check_alpha(alpha)

        if method == "nested":
            if self._nested_state is None:
                raise ValueError("method='nested' requires X (with >= 12 calibration rows) passed to calibrate().")
            if X is None:
                raise ValueError("method='nested' requires feature matrix X in predict_ite().")
            X2 = _as_2d_finite(X, "X")
            n = X2.shape[0]
            if self._mode == "cqr":
                c0 = 0.5 * (_check_1d_matching(q0_low, n, "q0_low") + _check_1d_matching(q0_high, n, "q0_high"))
                c1 = 0.5 * (_check_1d_matching(q1_low, n, "q1_low") + _check_1d_matching(q1_high, n, "q1_high"))
            else:
                c0 = _check_1d_matching(mu0_pred, n, "mu0_pred")
                c1 = _check_1d_matching(mu1_pred, n, "mu1_pred")
            feats = np.column_stack([X2, c1 - c0])
            nst = self._fit_nested_level(a, side)
            if side == "lower":
                if nst.get("lo") is None:
                    lo = np.full(n, -math.inf, dtype=float)
                else:
                    mu_l, sd_l, b_l, q_l = nst["lo"]
                    lo = _eval_ridge_predictor(feats, mu_l, sd_l, b_l) - q_l
                return np.column_stack([lo, np.full(n, math.inf, dtype=float)])
            if side == "upper":
                if nst.get("hi") is None:
                    hi = np.full(n, math.inf, dtype=float)
                else:
                    mu_h, sd_h, b_h, q_h = nst["hi"]
                    hi = _eval_ridge_predictor(feats, mu_h, sd_h, b_h) + q_h
                return np.column_stack([np.full(n, -math.inf, dtype=float), hi])
            if nst.get("lo") is None or nst.get("hi") is None:
                return np.column_stack([np.full(n, -math.inf, dtype=float), np.full(n, math.inf, dtype=float)])
            mu_l, sd_l, b_l, q_l = nst["lo"]
            mu_h, sd_h, b_h, q_h = nst["hi"]
            lo = _eval_ridge_predictor(feats, mu_l, sd_l, b_l) - q_l
            hi = _eval_ridge_predictor(feats, mu_h, sd_h, b_h) + q_h
            return np.column_stack([np.minimum(lo, hi), np.maximum(lo, hi)])

        # method == "naive"
        if side == "lower":
            iv1 = self.predict_counterfactual(
                propensity=propensity, arm=1, mu_pred=mu1_pred, sigma_pred=sigma1_pred,
                q_low=q1_low, q_high=q1_high, alpha=a / 2.0, side="lower",
            )
            iv0 = self.predict_counterfactual(
                propensity=propensity, arm=0, mu_pred=mu0_pred, sigma_pred=sigma0_pred,
                q_low=q0_low, q_high=q0_high, alpha=a / 2.0, side="upper",
            )
            return np.column_stack([iv1[:, 0] - iv0[:, 1], np.full(iv1.shape[0], math.inf, dtype=float)])
        if side == "upper":
            iv1 = self.predict_counterfactual(
                propensity=propensity, arm=1, mu_pred=mu1_pred, sigma_pred=sigma1_pred,
                q_low=q1_low, q_high=q1_high, alpha=a / 2.0, side="upper",
            )
            iv0 = self.predict_counterfactual(
                propensity=propensity, arm=0, mu_pred=mu0_pred, sigma_pred=sigma0_pred,
                q_low=q0_low, q_high=q0_high, alpha=a / 2.0, side="lower",
            )
            return np.column_stack([np.full(iv1.shape[0], -math.inf, dtype=float), iv1[:, 1] - iv0[:, 0]])

        iv1 = self.predict_counterfactual(
            propensity=propensity, arm=1, mu_pred=mu1_pred, sigma_pred=sigma1_pred,
            q_low=q1_low, q_high=q1_high, alpha=a / 2.0, side="two-sided",
        )
        iv0 = self.predict_counterfactual(
            propensity=propensity, arm=0, mu_pred=mu0_pred, sigma_pred=sigma0_pred,
            q_low=q0_low, q_high=q0_high, alpha=a / 2.0, side="two-sided",
        )
        return np.column_stack([iv1[:, 0] - iv0[:, 1], iv1[:, 1] - iv0[:, 0]])

    def select_positive_ite(
        self,
        *,
        propensity,
        threshold: float = 0.0,
        alpha: float | None = None,
        fcr: bool = True,
        by_correction: bool = False,
        side: str = "lower",
        method: str = "naive",
        **predict_kwargs,
    ) -> dict[str, object]:
        """Select test units with ``ITE > threshold`` using optional Benjamini--Yekutieli FCR control.

        When ``fcr=True``, runs the exact monotone step-down FCR fixed-point
        ``alpha_eff = alpha * R / m`` (or ``alpha * R / (m * H_m)`` under
        ``by_correction=True`` for arbitrary dependence) so the expected False
        Coverage Rate among the ``R`` selected units is controlled at ``alpha``.
        """
        a = self.alpha if alpha is None else _check_alpha(alpha)
        thr = float(threshold)
        if not math.isfinite(thr):
            raise ValueError("threshold must be finite.")
        n = np.asarray(propensity, dtype=float).ravel().shape[0]
        if n == 0:
            raise ValueError("propensity must be non-empty.")

        if not fcr:
            iv = self.predict_ite(propensity=propensity, alpha=a, side=side, method=method, **predict_kwargs)
            sel = iv[:, 0] > thr
            return {
                "selected": sel,
                "lower": iv[:, 0],
                "upper": iv[:, 1],
                "n_selected": int(np.sum(sel)),
                "alpha_eff": float(a),
                "threshold": thr,
            }

        denom = float(n) * (_harmonic_number(n) if by_correction else 1.0)
        R = n
        iv = None
        alpha_eff = a
        for _ in range(30):
            alpha_eff = max(min(a * float(R) / denom, 1.0 - 1e-12), 1e-12)
            iv = self.predict_ite(propensity=propensity, alpha=alpha_eff, side=side, method=method, **predict_kwargs)
            sel = iv[:, 0] > thr
            R_new = int(np.sum(sel))
            if R_new == 0:
                return {
                    "selected": np.zeros(n, dtype=bool),
                    "lower": iv[:, 0],
                    "upper": iv[:, 1],
                    "n_selected": 0,
                    "alpha_eff": float(alpha_eff),
                    "threshold": thr,
                }
            if R_new == R:
                return {
                    "selected": sel,
                    "lower": iv[:, 0],
                    "upper": iv[:, 1],
                    "n_selected": R_new,
                    "alpha_eff": float(alpha_eff),
                    "threshold": thr,
                }
            R = R_new

        assert iv is not None
        sel = iv[:, 0] > thr
        return {
            "selected": sel,
            "lower": iv[:, 0],
            "upper": iv[:, 1],
            "n_selected": int(np.sum(sel)),
            "alpha_eff": float(alpha_eff),
            "threshold": thr,
        }


class ConformalMetaITE(_Conformal):
    """Conformal doubly-robust (DR) meta-learner for ITE / uplift intervals
    (Alaa, Ahmad & van der Laan, NeurIPS 2023).

    Directly calibrates any uplift / CATE predictor (S-learner, T-learner,
    X-learner, DR-learner, Causal Forest) against doubly-robust pseudo-outcomes:

    .. code-block:: text

        psi_i = (mu1_i - mu0_i)
                + T_i * (Y_i - mu1_i) / e_i
                - (1 - T_i) * (Y_i - mu0_i) / (1 - e_i)

    Because the baseline potential outcome ``Y(0)`` cancels out inside ``psi_i``
    whenever ``mu0_i`` is accurate, ``ConformalMetaITE`` eliminates the ~2x
    Bonferroni baseline-variance penalty of naive two-arm interval subtraction.

    Supports homoscedastic split residuals, heteroscedastic normalized
    residuals (``sigma_pred``), quantile CQR bounds (``tau_low, tau_high``),
    one-sided lower/upper intervals (``side="lower" | "upper"``), and
    Benjamini--Yekutieli FCR-adjusted positive-uplift selection
    (:meth:`select_positive_ite`).

    Parameters
    ----------
    alpha : float, default=0.1
        Default miscoverage level.
    min_propensity : float or None, default=0.02
        Optional clipping floor/ceiling on propensity scores.

    Reference
    ---------
    Alaa, Ahmad and van der Laan (2023). Conformal Meta-learners for Predictive
    Inference of Individual Treatment Effects. NeurIPS 2023. arXiv:2308.14895.
    """

    _calibration_attrs = ("calibration_scores_", "_scores_lo", "_scores_hi", "_mode", "n_clipped_")

    def __init__(self, alpha: float = 0.1, min_propensity: float | None = 0.02):
        self.alpha = _check_alpha(alpha)
        if min_propensity is None:
            self.min_propensity: float | None = None
        else:
            mp = float(min_propensity)
            if not (0.0 <= mp < 0.5):
                raise ValueError("min_propensity must lie in [0, 0.5) or be None.")
            self.min_propensity = None if mp == 0.0 else mp
        self.calibration_scores_ = None
        self._scores_lo = None
        self._scores_hi = None
        self._mode: str | None = None
        self.n_clipped_ = 0

    @staticmethod
    def dr_pseudo_outcome(
        *,
        y,
        treatment,
        mu0_pred,
        mu1_pred,
        propensity,
        min_propensity: float | None = 0.02,
    ) -> np.ndarray:
        """Compute exact AIPW / doubly-robust pseudo-outcomes ``psi_i``."""
        yv = np.asarray(y, dtype=float).ravel()
        t = _validate_binary_indicator(treatment, "treatment")
        n = yv.shape[0]
        if n == 0 or t.shape[0] != n or not np.all(np.isfinite(yv)):
            raise ValueError("y and treatment must be finite 1-D arrays of equal length.")
        m0 = _check_1d_matching(mu0_pred, n, "mu0_pred")
        m1 = _check_1d_matching(mu1_pred, n, "mu1_pred")
        e = _check_1d_matching(propensity, n, "propensity")
        if np.any(e <= 0.0) or np.any(e >= 1.0):
            raise ValueError("propensity must lie strictly in (0, 1).")
        if min_propensity is not None and min_propensity > 0.0:
            e = np.clip(e, min_propensity, 1.0 - min_propensity)
        return (m1 - m0) + t * (yv - m1) / e - (1.0 - t) * (yv - m0) / (1.0 - e)

    def calibrate(
        self,
        *,
        tau_pred=None,
        sigma_pred=None,
        tau_low=None,
        tau_high=None,
        pseudo_outcome=None,
        y=None,
        treatment=None,
        mu0_pred=None,
        mu1_pred=None,
        propensity=None,
    ):
        """Calibrate meta-learner residuals against DR pseudo-outcomes.

        Either pass precomputed ``pseudo_outcome=`` directly, or pass
        ``(y, treatment, mu0_pred, mu1_pred, propensity)`` to compute exact DR
        pseudo-outcomes automatically. If ``tau_pred`` is omitted when
        ``mu0_pred, mu1_pred`` are supplied, uses ``mu1_pred - mu0_pred``.
        """
        if pseudo_outcome is not None:
            psi = np.asarray(pseudo_outcome, dtype=float).ravel()
            n = psi.shape[0]
            if n == 0 or not np.all(np.isfinite(psi)):
                raise ValueError("pseudo_outcome must be non-empty and finite.")
            n_clip = 0
        else:
            if any(v is None for v in (y, treatment, mu0_pred, mu1_pred, propensity)):
                raise ValueError(
                    "Provide pseudo_outcome= or all of (y, treatment, mu0_pred, mu1_pred, propensity)."
                )
            e_raw = np.asarray(propensity, dtype=float).ravel()
            n_clip = (
                int(np.sum((e_raw < self.min_propensity) | (e_raw > 1.0 - self.min_propensity)))
                if self.min_propensity is not None
                else 0
            )
            psi = self.dr_pseudo_outcome(
                y=y,
                treatment=treatment,
                mu0_pred=mu0_pred,
                mu1_pred=mu1_pred,
                propensity=propensity,
                min_propensity=self.min_propensity,
            )
            n = psi.shape[0]

        has_cqr = (tau_low is not None) or (tau_high is not None)
        if has_cqr:
            if tau_low is None or tau_high is None:
                raise ValueError("CQR mode requires both tau_low and tau_high.")
            tl = _check_1d_matching(tau_low, n, "tau_low")
            th = _check_1d_matching(tau_high, n, "tau_high")
            if np.any(tl > th):
                raise ValueError("tau_low must not exceed tau_high.")
            s_lo = tl - psi
            s_hi = psi - th
            s = np.maximum(s_lo, s_hi)
            mode = "cqr"
        else:
            if tau_pred is None:
                if mu0_pred is not None and mu1_pred is not None:
                    tau = _check_1d_matching(mu1_pred, n, "mu1_pred") - _check_1d_matching(mu0_pred, n, "mu0_pred")
                else:
                    raise ValueError("Provide tau_pred= (or tau_low=, tau_high=).")
            else:
                tau = _check_1d_matching(tau_pred, n, "tau_pred")
            if sigma_pred is not None:
                sig = _check_positive_scale(sigma_pred, n, "sigma_pred")
                mode = "normalized"
            else:
                sig = np.ones(n, dtype=float)
                mode = "point"
            s_lo = (tau - psi) / sig
            s_hi = (psi - tau) / sig
            s = np.abs(psi - tau) / sig

        self.calibration_scores_ = s
        self._scores_lo = s_lo
        self._scores_hi = s_hi
        self._mode = mode
        self.n_clipped_ = n_clip
        return self

    def predict_ite(
        self,
        *,
        tau_pred=None,
        sigma_pred=None,
        tau_low=None,
        tau_high=None,
        alpha: float | None = None,
        side: str = "two-sided",
    ) -> np.ndarray:
        """Predict DR-calibrated ITE intervals of shape ``(n, 2)``."""
        if self.calibration_scores_ is None or self._mode is None:
            raise RuntimeError("Call calibrate() before predict_ite().")
        if side not in ("two-sided", "lower", "upper"):
            raise ValueError("side must be 'two-sided', 'lower', or 'upper'.")
        a = self.alpha if alpha is None else _check_alpha(alpha)

        sc = {"two-sided": self.calibration_scores_, "lower": self._scores_lo, "upper": self._scores_hi}[side]
        q = conformal_quantile(sc, a)

        if self._mode == "cqr":
            if tau_low is None or tau_high is None:
                raise ValueError("CQR-calibrated ConformalMetaITE requires tau_low and tau_high.")
            tl = np.asarray(tau_low, dtype=float).ravel()
            n = tl.shape[0]
            if n == 0 or not np.all(np.isfinite(tl)):
                raise ValueError("tau_low must be non-empty and finite.")
            th = _check_1d_matching(tau_high, n, "tau_high")
            if np.any(tl > th):
                raise ValueError("tau_low must not exceed tau_high.")
            if side == "lower":
                return np.column_stack([tl - q, np.full(n, math.inf, dtype=float)])
            if side == "upper":
                return np.column_stack([np.full(n, -math.inf, dtype=float), th + q])
            return np.column_stack([tl - q, th + q])

        if tau_pred is None:
            raise ValueError("tau_pred is required.")
        tau = np.asarray(tau_pred, dtype=float).ravel()
        n = tau.shape[0]
        if n == 0 or not np.all(np.isfinite(tau)):
            raise ValueError("tau_pred must be non-empty and finite.")
        if self._mode == "normalized":
            if sigma_pred is None:
                raise ValueError("Normalized ConformalMetaITE requires sigma_pred.")
            sig = _check_positive_scale(sigma_pred, n, "sigma_pred")
        else:
            sig = np.ones(n, dtype=float)

        if side == "lower":
            return np.column_stack([tau - q * sig, np.full(n, math.inf, dtype=float)])
        if side == "upper":
            return np.column_stack([np.full(n, -math.inf, dtype=float), tau + q * sig])
        return np.column_stack([tau - q * sig, tau + q * sig])

    def select_positive_ite(
        self,
        *,
        threshold: float = 0.0,
        alpha: float | None = None,
        fcr: bool = True,
        by_correction: bool = False,
        side: str = "lower",
        **predict_kwargs,
    ) -> dict[str, object]:
        """Select test units with ``ITE > threshold`` with optional Benjamini--Yekutieli FCR control."""
        a = self.alpha if alpha is None else _check_alpha(alpha)
        thr = float(threshold)
        if not math.isfinite(thr):
            raise ValueError("threshold must be finite.")
        ref = predict_kwargs.get("tau_pred") if predict_kwargs.get("tau_pred") is not None else predict_kwargs.get("tau_low")
        if ref is None:
            raise ValueError("Provide tau_pred= or tau_low=/tau_high=.")
        n = np.asarray(ref, dtype=float).ravel().shape[0]
        if n == 0:
            raise ValueError("Predictions must be non-empty.")

        if not fcr:
            iv = self.predict_ite(alpha=a, side=side, **predict_kwargs)
            sel = iv[:, 0] > thr
            return {
                "selected": sel,
                "lower": iv[:, 0],
                "upper": iv[:, 1],
                "n_selected": int(np.sum(sel)),
                "alpha_eff": float(a),
                "threshold": thr,
            }

        denom = float(n) * (_harmonic_number(n) if by_correction else 1.0)
        R = n
        iv = None
        alpha_eff = a
        for _ in range(30):
            alpha_eff = max(min(a * float(R) / denom, 1.0 - 1e-12), 1e-12)
            iv = self.predict_ite(alpha=alpha_eff, side=side, **predict_kwargs)
            sel = iv[:, 0] > thr
            R_new = int(np.sum(sel))
            if R_new == 0:
                return {
                    "selected": np.zeros(n, dtype=bool),
                    "lower": iv[:, 0],
                    "upper": iv[:, 1],
                    "n_selected": 0,
                    "alpha_eff": float(alpha_eff),
                    "threshold": thr,
                }
            if R_new == R:
                return {
                    "selected": sel,
                    "lower": iv[:, 0],
                    "upper": iv[:, 1],
                    "n_selected": R_new,
                    "alpha_eff": float(alpha_eff),
                    "threshold": thr,
                }
            R = R_new

        assert iv is not None
        sel = iv[:, 0] > thr
        return {
            "selected": sel,
            "lower": iv[:, 0],
            "upper": iv[:, 1],
            "n_selected": int(np.sum(sel)),
            "alpha_eff": float(alpha_eff),
            "threshold": thr,
        }


def _as_2d_finite(arr, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 1-D or 2-D numeric array.")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must contain only finite values.")
    return a


def _poly_basis(A_std: np.ndarray, degree: int) -> np.ndarray:
    """Additive polynomial basis [1, a_1, ..., a_1^d, ..., a_k^d] on standardized columns."""
    n, k = A_std.shape
    cols = [np.ones((n, 1), dtype=float)]
    for p in range(1, degree + 1):
        cols.append(A_std ** p)
    return np.hstack(cols)


def _ridge_solve(A: np.ndarray, B: np.ndarray, lam: float) -> np.ndarray:
    """Solve (A^T A + lam * diag(0, 1, ..., 1)) W = A^T B with lstsq fallback."""
    p = A.shape[1]
    gram = A.T @ A
    pen = np.eye(p, dtype=float) * lam
    pen[0, 0] = 0.0
    rhs = A.T @ B
    try:
        return np.linalg.solve(gram + pen, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, B, rcond=None)[0]


class Sieve2SLS:
    """Pure-NumPy regularized polynomial-sieve Two-Stage Least Squares (NPIV).

    Estimates the structural function ``h_0(X)`` (optionally with exogenous
    controls ``W``) under endogeneity ``E[Y - h_0(X) | Z, W] = 0`` by
    projecting an additive polynomial basis of ``X`` onto an additive
    polynomial basis of ``Z`` (Stage 1), then regressing ``Y`` onto the
    first-stage fitted basis (Stage 2).

    Parameters
    ----------
    degree : int, default=3
        Polynomial degree for the additive sieve bases of ``X`` and ``Z``.
    alpha_stage1 : float, default=1e-4
        Ridge penalty on non-intercept columns in Stage 1.
    alpha_stage2 : float, default=1e-4
        Ridge penalty on non-intercept columns in Stage 2.
    """

    def __init__(
        self,
        degree: int = 3,
        alpha_stage1: float = 1e-4,
        alpha_stage2: float = 1e-4,
    ) -> None:
        deg = int(degree)
        if deg < 1:
            raise ValueError("degree must be >= 1.")
        if alpha_stage1 < 0.0 or alpha_stage2 < 0.0:
            raise ValueError("alpha_stage1 and alpha_stage2 must be non-negative.")
        self.degree = deg
        self.alpha_stage1 = float(alpha_stage1)
        self.alpha_stage2 = float(alpha_stage2)
        self.coef_ = None

    def get_params(self, deep: bool = True) -> dict:
        return {
            "degree": self.degree,
            "alpha_stage1": self.alpha_stage1,
            "alpha_stage2": self.alpha_stage2,
        }

    def set_params(self, **params) -> "Sieve2SLS":
        valid = {"degree", "alpha_stage1", "alpha_stage2"}
        for k, v in params.items():
            if k not in valid:
                raise ValueError(f"Invalid parameter {k!r} for Sieve2SLS.")
            setattr(self, k, v)
        self.coef_ = None
        return self

    def fit(self, X, Z, y, *, controls=None) -> "Sieve2SLS":
        """Fit Sieve 2SLS on endogenous ``X``, instruments ``Z``, and outcome ``y``."""
        Xa = _as_2d_finite(X, "X")
        Za = _as_2d_finite(Z, "Z")
        yv = np.asarray(y, dtype=float).ravel()
        n = yv.shape[0]
        if Xa.shape[0] != n or Za.shape[0] != n or not np.all(np.isfinite(yv)):
            raise ValueError("X, Z, and y must be finite and have matching row counts.")

        self._x_mean = Xa.mean(axis=0)
        self._x_std = np.where(Xa.std(axis=0) > 1e-8, Xa.std(axis=0), 1.0)
        self._z_mean = Za.mean(axis=0)
        self._z_std = np.where(Za.std(axis=0) > 1e-8, Za.std(axis=0), 1.0)
        self._n_x = Xa.shape[1]

        Phi_X = _poly_basis((Xa - self._x_mean) / self._x_std, self.degree)
        Phi_Z = _poly_basis((Za - self._z_mean) / self._z_std, self.degree)

        if controls is not None:
            Wa = _as_2d_finite(controls, "controls")
            if Wa.shape[0] != n:
                raise ValueError("controls row count must match y.")
            self._w_mean = Wa.mean(axis=0)
            self._w_std = np.where(Wa.std(axis=0) > 1e-8, Wa.std(axis=0), 1.0)
            self._n_w = Wa.shape[1]
            Ws = (Wa - self._w_mean) / self._w_std
            Phi_X = np.hstack([Phi_X, Ws])
            Phi_Z = np.hstack([Phi_Z, Ws])
        else:
            self._n_w = 0

        # Stage 1: project Phi_X onto Phi_Z
        W1 = _ridge_solve(Phi_Z, Phi_X, self.alpha_stage1)
        Phi_X_hat = Phi_Z @ W1
        Phi_X_hat[:, 0] = 1.0

        # Stage 2: regress y on fitted structural basis Phi_X_hat
        p = Phi_X_hat.shape[1]
        gram2 = Phi_X_hat.T @ Phi_X_hat
        pen2 = np.eye(p, dtype=float) * self.alpha_stage2
        pen2[0, 0] = 0.0
        try:
            H2 = np.linalg.inv(gram2 + pen2)
        except np.linalg.LinAlgError:
            H2 = np.linalg.pinv(gram2 + pen2)
        self.coef_ = (H2 @ (Phi_X_hat.T @ yv)).ravel()

        # Cache Stage-2 structural residuals and influence matrix Psi for fast
        # HC1 sandwich SEs and Chen-Christensen (2018) wild multiplier bootstrap bands
        resid = yv - Phi_X @ self.coef_
        dof_scale = math.sqrt(n / max(n - p, 1))
        self._psi_ = (Phi_X_hat * (resid[:, None] * dof_scale)) @ H2.T  # (n, p)
        self._cov_ = self._psi_.T @ self._psi_  # HC1 sandwich (p, p)
        return self

    def _design_matrix(self, X, controls=None) -> np.ndarray:
        Xa = _as_2d_finite(X, "X")
        if Xa.shape[1] != self._n_x:
            raise ValueError(f"Expected X with {self._n_x} columns, got {Xa.shape[1]}.")
        Phi_X = _poly_basis((Xa - self._x_mean) / self._x_std, self.degree)
        if self._n_w > 0:
            if controls is None:
                raise ValueError("controls= was supplied at fit() and must be supplied at predict().")
            Wa = _as_2d_finite(controls, "controls")
            if Wa.shape[0] != Xa.shape[0] or Wa.shape[1] != self._n_w:
                raise ValueError(f"controls must have shape ({Xa.shape[0]}, {self._n_w}).")
            Ws = (Wa - self._w_mean) / self._w_std
            Phi_X = np.hstack([Phi_X, Ws])
        return Phi_X

    def predict(self, X, *, controls=None) -> np.ndarray:
        """Predict structural outcome ``h_hat(X)`` (optionally with exogenous ``controls``)."""
        if self.coef_ is None:
            raise RuntimeError("Call fit() before predict().")
        return self._design_matrix(X, controls=controls) @ self.coef_

    def _multiplier_band(
        self,
        B: np.ndarray,
        *,
        alpha: float = 0.05,
        uniform: bool = True,
        n_boot: int = 1000,
        random_state=None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        a = _check_alpha(alpha)
        est = B @ self.coef_
        var = np.maximum(np.einsum("ij,jk,ik->i", B, self._cov_, B), 0.0)
        se = np.sqrt(var)
        if not uniform or B.shape[0] == 1:
            crit = NormalDist().inv_cdf(1.0 - a / 2.0)
        else:
            nb = int(n_boot)
            if nb < 50:
                raise ValueError("n_boot must be >= 50.")
            rng = (
                random_state
                if isinstance(random_state, np.random.Generator)
                else np.random.default_rng(random_state)
            )
            n = self._psi_.shape[0]
            if _HAVE_NUMBA and nb * n >= 8192:
                seed_int = int(rng.integers(1, 2**62))
                delta_theta = _rademacher_multiplier_numba(
                    np.ascontiguousarray(self._psi_, dtype=np.float64), nb, seed_int
                )
            else:
                # Bit-packed pure-NumPy Rademacher wild multiplier bootstrap (~4.5x faster than rng.choice)
                n_bytes = (n + 7) // 8
                bits = np.unpackbits(
                    np.frombuffer(rng.bytes(nb * n_bytes), dtype=np.uint8).reshape(nb, n_bytes),
                    axis=1,
                )[:, :n]
                W = bits.astype(np.float64)
                W *= 2.0
                W -= 1.0
                delta_theta = W @ self._psi_  # (nb, p)
            draws = np.abs(delta_theta @ B.T)  # (nb, G)
            valid = se > 1e-12
            if not np.any(valid):
                crit = 0.0
            else:
                sup_t = np.max(draws[:, valid] / se[None, valid], axis=1)
                crit = float(np.quantile(sup_t, 1.0 - a))
        half = crit * se
        return est, est - half, est + half

    def predict_confidence_band(
        self,
        X,
        *,
        controls=None,
        alpha: float = 0.05,
        uniform: bool = True,
        n_boot: int = 1000,
        random_state=None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Asymptotically valid pointwise or simultaneous uniform confidence band
        for the structural curve ``h_0(X)`` (Chen and Christensen, Econometrica 2018).

        Returns ``(estimate, lower, upper)``, each of shape ``(n,)``.
        """
        if self.coef_ is None:
            raise RuntimeError("Call fit() before predict_confidence_band().")
        B = self._design_matrix(X, controls=controls)
        return self._multiplier_band(B, alpha=alpha, uniform=uniform, n_boot=n_boot, random_state=random_state)

    def predict_elasticity_band(
        self,
        X,
        *,
        feature: int = 0,
        alpha: float = 0.05,
        uniform: bool = True,
        n_boot: int = 1000,
        random_state=None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Asymptotically valid pointwise or simultaneous uniform confidence band
        for the local marginal effect / elasticity ``d h_0(X) / d X_feature``
        (analytical derivative of the polynomial sieve basis).

        When ``Y`` and ``X_feature`` are in log units (e.g. ``log(demand)`` vs.
        ``log(price)``), this directly estimates the own-price elasticity curve
        and its uniform confidence band.

        Returns ``(elasticity, lower, upper)``, each of shape ``(n,)``.
        """
        if self.coef_ is None:
            raise RuntimeError("Call fit() before predict_elasticity_band().")
        j = int(feature)
        if not (0 <= j < self._n_x):
            raise ValueError(f"feature must lie in [0, {self._n_x - 1}], got {j}.")
        Xa = _as_2d_finite(X, "X")
        if Xa.shape[1] != self._n_x:
            raise ValueError(f"Expected X with {self._n_x} columns, got {Xa.shape[1]}.")
        n = Xa.shape[0]
        p_total = self.coef_.shape[0]
        dB = np.zeros((n, p_total), dtype=float)
        xs_j = (Xa[:, j] - self._x_mean[j]) / self._x_std[j]
        inv_std = 1.0 / self._x_std[j]
        for deg in range(1, self.degree + 1):
            col_idx = 1 + (deg - 1) * self._n_x + j
            dB[:, col_idx] = (deg * inv_std) * (xs_j ** (deg - 1))
        return self._multiplier_band(dB, alpha=alpha, uniform=uniform, n_boot=n_boot, random_state=random_state)


class ConformalIVRegressor(_Conformal):
    """IV-Conditional Conformal Prediction for Nonparametric Instrumental
    Variable Regression (**IV-CCP**, Kato, arXiv:2603.25509, 2026).

    Constructs distribution-free prediction intervals for future outcomes ``Y``
    around any structural NPIV estimator ``h_hat(X)`` (built-in
    :class:`Sieve2SLS`, any external NPIV estimator, or precomputed ``y_pred=``)
    with finite-sample coverage guarantees under shifts in the instrumental
    variable distribution ``Z``:

    * ``mode="bins"`` (default): exact finite-sample Mondrian calibration over
      ``n_bins`` equal-mass IV strata (Theorem 6.2 of Kato, 2026). Simultaneously
      valid over every nonnegative IV shift in the bin span in ``O(n log n)`` time.
    * ``mode="linear"``: IV-shift-robust linear quantile calibration over
      ``phi(Z)`` (``index="z"``, Theorem 6.2) or ``phi(X, Z)`` (``index="xz"``,
      Theorem 6.1) with an exact finite-sample conformal shift on a disjoint
      calibration split.
    * ``mode="single_shift"``: exact conservative ``X``-indexed recalibration
      under a single target IV shift ``w_{f_0}(Z)`` with known upper bound
      ``sup_weight = B_{f_0}`` (Theorem 6.6); test-time prediction requires
      only ``X`` (no test instrument ``Z``).

    Parameters
    ----------
    estimator : object or None, default=None
        Optional NPIV estimator implementing ``.fit(X, Z, y)`` and ``.predict(X)``.
        When ``None`` and :meth:`fit` is called, a pure-NumPy :class:`Sieve2SLS`
        (cubic polynomial sieve) is instantiated automatically.
    alpha : float, default=0.1
        Default miscoverage level; 0.1 gives 90% prediction intervals.
    mode : {"bins", "linear", "single_shift"}, default="bins"
        Calibration strategy (see above).
    index : {"z", "xz"}, default="z"
        Conditioning variable for ``mode="bins"`` and ``mode="linear"``:
        ``"z"`` keeps interval radii indexed by instruments ``Z`` alone while
        centers depend on ``X``; ``"xz"`` indexes radii jointly by ``(X, Z)``.
    n_bins : int, default=4
        Number of equal-mass strata for ``mode="bins"``.
    finite : bool, default=False
        For ``mode="bins"``, if ``False`` (default) a stratum with too few
        calibration points for exact rank ``ceil((N_b+1)(1-alpha)) <= N_b``
        returns ``+inf`` to preserve exact Theorem 6.2 finite-sample validity;
        if ``True`` it falls back to the global calibration quantile.
    frac_fit : float, default=0.45
        Disjoint structure-learning fraction for ``mode="linear"`` (and edge
        estimation when ``mode="bins"`` is called without :meth:`fit` or
        explicit ``bin_edges=``).
    random_state : int, np.random.Generator or None, default=None
        Random seed for calibration splits.

    Reference
    ---------
    Kato, M. (2026). Conformal Prediction for Nonparametric Instrumental
    Regression. arXiv:2603.25509.
    """

    _calibration_attrs = ("calibration_scores_", "_cal_mode_")

    def __init__(
        self,
        estimator=None,
        alpha: float = 0.1,
        *,
        mode: str = "bins",
        index: str = "z",
        n_bins: int = 4,
        finite: bool = False,
        frac_fit: float = 0.45,
        random_state=None,
    ) -> None:
        if mode not in {"bins", "linear", "single_shift"}:
            raise ValueError(f"mode must be 'bins', 'linear', or 'single_shift'; got {mode!r}.")
        if index not in {"z", "xz"}:
            raise ValueError(f"index must be 'z' or 'xz'; got {index!r}.")
        if int(n_bins) < 1:
            raise ValueError("n_bins must be >= 1.")
        ff = float(frac_fit)
        if not (0.0 < ff < 1.0):
            raise ValueError("frac_fit must lie strictly in (0, 1).")

        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        self.mode = mode
        self.index = index
        self.n_bins = int(n_bins)
        self.finite = bool(finite)
        self.frac_fit = ff
        self.random_state = random_state

        self._fitted_estimator_ = None
        self._train_proj_ready_ = False
        self.calibration_scores_ = None
        self._cal_mode_ = None

    def _cond_matrix(self, X, Z) -> np.ndarray:
        if self.index == "z":
            if Z is None:
                raise TypeError("Instrument matrix Z is required when index='z'.")
            return _as_2d_finite(Z, "Z")
        if X is None or Z is None:
            raise TypeError("Both X and Z are required when index='xz'.")
        Xa = _as_2d_finite(X, "X")
        Za = _as_2d_finite(Z, "Z")
        if Xa.shape[0] != Za.shape[0]:
            raise ValueError("X and Z must have matching row counts.")
        return np.hstack([Xa, Za])

    def _fit_1d_projection(self, M: np.ndarray) -> np.ndarray:
        self._p_mean = M.mean(axis=0)
        self._p_std = np.where(M.std(axis=0) > 1e-8, M.std(axis=0), 1.0)
        Ms = (M - self._p_mean) / self._p_std
        if Ms.shape[1] == 1:
            self._p_vec = np.array([1.0], dtype=float)
            u = Ms[:, 0]
        else:
            _, _, vt = np.linalg.svd(Ms, full_matrices=False)
            self._p_vec = vt[0].copy()
            u = Ms @ self._p_vec
        return u

    def _transform_1d_projection(self, M: np.ndarray) -> np.ndarray:
        if M.shape[1] != self._p_mean.shape[0]:
            raise ValueError(f"Expected {self._p_mean.shape[0]} conditioning columns, got {M.shape[1]}.")
        Ms = (M - self._p_mean) / self._p_std
        return Ms @ self._p_vec

    def _fit_bins_from_u(self, u: np.ndarray, bin_edges=None) -> None:
        if bin_edges is not None:
            edges = np.asarray(bin_edges, dtype=float).ravel()
            if not np.all(np.isfinite(edges)):
                raise ValueError("bin_edges must be finite.")
            self._discrete_vals = None
            self._bin_edges = np.sort(edges)
            self._n_strata = self._bin_edges.size + 1
            return

        uniq = np.unique(u)
        if uniq.size <= self.n_bins:
            self._discrete_vals = uniq
            self._bin_edges = None
            self._n_strata = uniq.size
        else:
            self._discrete_vals = None
            qs = np.linspace(1.0 / self.n_bins, 1.0 - 1.0 / self.n_bins, self.n_bins - 1)
            self._bin_edges = np.unique(np.quantile(u, qs))
            self._n_strata = self._bin_edges.size + 1

    def _assign_bins(self, u: np.ndarray) -> np.ndarray:
        if self._discrete_vals is not None:
            # Map each point to nearest training discrete value
            return np.argmin(np.abs(u[:, None] - self._discrete_vals[None, :]), axis=1)
        return np.digitize(u, self._bin_edges)

    def _predict_base(self, X, controls=None) -> np.ndarray:
        est = self._fitted_estimator_ if self._fitted_estimator_ is not None else self.estimator
        if est is None:
            raise TypeError("Pass y_pred=, or fit/supply an NPIV estimator with X.")
        if controls is not None:
            try:
                return np.asarray(est.predict(X, controls=controls), dtype=float).ravel()
            except TypeError:
                Xa = _as_2d_finite(X, "X")
                Wa = _as_2d_finite(controls, "controls")
                return np.asarray(est.predict(np.hstack([Xa, Wa])), dtype=float).ravel()
        return np.asarray(est.predict(X), dtype=float).ravel()

    def fit(self, X, Z, y, *, controls=None) -> "ConformalIVRegressor":
        """Fit the underlying NPIV estimator (defaults to :class:`Sieve2SLS`)
        and fix training-split IV bin edges so 100% of calibration data remain
        untouched for exact Theorem 6.2 validity.
        """
        Xa = _as_2d_finite(X, "X")
        Za = _as_2d_finite(Z, "Z")
        yv = np.asarray(y, dtype=float).ravel()
        if Xa.shape[0] != yv.shape[0] or Za.shape[0] != yv.shape[0] or not np.all(np.isfinite(yv)):
            raise ValueError("X, Z, and y must be finite and have matching row counts.")

        est = Sieve2SLS() if self.estimator is None else self.estimator
        if controls is not None:
            try:
                est.fit(Xa, Za, yv, controls=controls)
            except TypeError:
                Wa = _as_2d_finite(controls, "controls")
                est.fit(np.hstack([Xa, Wa]), Za, yv)
        else:
            est.fit(Xa, Za, yv)
        self._fitted_estimator_ = est

        if self.mode == "bins":
            M = self._cond_matrix(Xa, Za)
            u_tr = self._fit_1d_projection(M)
            self._fit_bins_from_u(u_tr)
            self._train_proj_ready_ = True
        else:
            self._train_proj_ready_ = False
        return self

    def _compute_bin_quantiles(self, alpha: float) -> np.ndarray:
        q_glob = conformal_quantile(self._bin_scores, alpha)
        out = np.empty(self._n_strata, dtype=float)
        for b in range(self._n_strata):
            m = self._bin_ids == b
            cnt = int(np.sum(m))
            if cnt == 0:
                out[b] = q_glob if self.finite else math.inf
            else:
                qb = conformal_quantile(self._bin_scores[m], alpha)
                out[b] = q_glob if (self.finite and not math.isfinite(qb)) else qb
        return out

    def calibrate(
        self,
        X=None,
        Z=None,
        y=None,
        *,
        y_pred=None,
        controls=None,
        phi=None,
        bin_edges=None,
        iv_weights=None,
        sup_weight: float | None = None,
        scale=None,
    ) -> "ConformalIVRegressor":
        """Calibrate IV-CCP intervals on held-out calibration data."""
        if y is None:
            raise TypeError("calibrate() requires observed outcomes y.")
        yv = np.asarray(y, dtype=float).ravel()
        n = yv.shape[0]
        if n == 0 or not np.all(np.isfinite(yv)):
            raise ValueError("y must be a non-empty finite 1-D array.")

        if y_pred is not None:
            yhat = np.asarray(y_pred, dtype=float).ravel()
        else:
            if X is None:
                raise TypeError("Pass y_pred=, or pass X with a fitted NPIV estimator.")
            yhat = self._predict_base(X, controls=controls)
        if yhat.shape[0] != n or not np.all(np.isfinite(yhat)):
            raise ValueError("y_pred must be finite and match y length.")

        scores = np.abs(yv - yhat)
        rng = (
            self.random_state
            if isinstance(self.random_state, np.random.Generator)
            else np.random.default_rng(self.random_state)
        )

        if self.mode == "bins":
            M = self._cond_matrix(X, Z)
            if M.shape[0] != n:
                raise ValueError("Conditioning matrix row count must match y.")
            if bin_edges is not None:
                u = self._fit_1d_projection(M) if not self._train_proj_ready_ else self._transform_1d_projection(M)
                self._fit_bins_from_u(u, bin_edges=bin_edges)
                self._bin_scores = scores
                self._bin_ids = self._assign_bins(u)
            elif self._train_proj_ready_:
                u = self._transform_1d_projection(M)
                self._bin_scores = scores
                self._bin_ids = self._assign_bins(u)
            else:
                # Model-free call without training IVs: reserve a disjoint slice to fix
                # projection & bin edges so Theorem 6.2 holds strictly on the remainder.
                if n < 20:
                    raise ValueError("Need at least 20 calibration points when calling bins mode without fit().")
                perm = rng.permutation(n)
                n_edge = max(10, min(n - 10, int(round(0.25 * n))))
                idx_edge, idx_cal = perm[:n_edge], perm[n_edge:]
                u_edge = self._fit_1d_projection(M[idx_edge])
                self._fit_bins_from_u(u_edge)
                u_cal = self._transform_1d_projection(M[idx_cal])
                self._bin_scores = scores[idx_cal]
                self._bin_ids = self._assign_bins(u_cal)
            self._q_bins = self._compute_bin_quantiles(self.alpha)
            self.calibration_scores_ = self._bin_scores

        elif self.mode == "linear":
            if phi is not None:
                raw_phi = _as_2d_finite(phi, "phi")
                if raw_phi.shape[0] != n:
                    raise ValueError("phi row count must match y.")
                self._lin_custom_phi = True
                Phi = raw_phi
            else:
                M = self._cond_matrix(X, Z)
                if M.shape[0] != n:
                    raise ValueError("Conditioning matrix row count must match y.")
                self._lin_custom_phi = False
                Phi = M

            if n < 20:
                raise ValueError("Need at least 20 calibration points for mode='linear'.")
            perm = rng.permutation(n)
            n_fit = max(10, min(n - 10, int(round(self.frac_fit * n))))
            idx_fit, idx_cal = perm[:n_fit], perm[n_fit:]

            self._lin_mean = Phi[idx_fit].mean(axis=0)
            self._lin_std = np.where(Phi[idx_fit].std(axis=0) > 1e-8, Phi[idx_fit].std(axis=0), 1.0)
            Z_fit = np.column_stack([np.ones(n_fit), (Phi[idx_fit] - self._lin_mean) / self._lin_std])
            Z_cal = np.column_stack([np.ones(n - n_fit), (Phi[idx_cal] - self._lin_mean) / self._lin_std])

            self.coef_ = linear_quantile_regression(Z_fit, scores[idx_fit], [1.0 - self.alpha])[0]
            self._lin_resid = scores[idx_cal] - Z_cal @ self.coef_
            self.shift_ = float(conformal_quantile(self._lin_resid, self.alpha))
            self.calibration_scores_ = self._lin_resid

        else:  # mode == "single_shift" (Theorem 6.6)
            if iv_weights is None or sup_weight is None:
                raise ValueError("mode='single_shift' requires iv_weights= and sup_weight= (B_{f_0}).")
            w = np.asarray(iv_weights, dtype=float).ravel()
            if w.shape[0] != n or not np.all(np.isfinite(w)) or np.any(w < 0.0):
                raise ValueError("iv_weights must be a finite non-negative 1-D array matching y.")
            bf0 = float(sup_weight)
            if not math.isfinite(bf0) or bf0 <= 0.0:
                raise ValueError("sup_weight must be a positive finite upper bound B_{f_0}.")
            if w.size > 0 and bf0 < float(np.max(w)) - 1e-15 * max(bf0, float(np.max(w))):
                raise ValueError(
                    f"sup_weight ({bf0}) must be >= max(iv_weights) ({float(np.max(w))})."
                )
            if scale is not None:
                q = np.asarray(scale, dtype=float).ravel()
                if q.shape[0] != n or not np.all(np.isfinite(q)) or np.any(q <= 0.0):
                    raise ValueError("scale must be a strictly positive finite 1-D array matching y.")
                self._ss_uses_scale = True
                norm_scores = scores / q
            else:
                self._ss_uses_scale = False
                norm_scores = scores
            self._ss_scores = norm_scores
            self._ss_weights = w
            self._ss_sup_weight = bf0
            self.cutoff_ = _weighted_quantile(norm_scores, w, bf0, self.alpha)
            self.calibration_scores_ = norm_scores

        self._cal_mode_ = self.mode
        return self

    def predict_interval(
        self,
        X=None,
        Z=None,
        *,
        y_pred=None,
        controls=None,
        phi=None,
        scale=None,
        alpha: float | None = None,
    ) -> np.ndarray:
        """Predict IV-CCP intervals of shape ``(n, 2)``."""
        if self._cal_mode_ is None:
            raise RuntimeError("Call calibrate() before predict_interval().")

        if y_pred is not None:
            yhat = np.asarray(y_pred, dtype=float).ravel()
        else:
            if X is None:
                raise TypeError("Pass y_pred=, or pass X with a fitted NPIV estimator.")
            yhat = self._predict_base(X, controls=controls)
        n = yhat.shape[0]
        if n == 0 or not np.all(np.isfinite(yhat)):
            raise ValueError("Predictions must be non-empty and finite.")

        a = self.alpha if alpha is None else _check_alpha(alpha)

        if self._cal_mode_ == "bins":
            M = self._cond_matrix(X, Z)
            if M.shape[0] != n:
                raise ValueError("Conditioning matrix row count must match predictions.")
            u = self._transform_1d_projection(M)
            bins = self._assign_bins(u)
            q_bins = self._q_bins if a == self.alpha else self._compute_bin_quantiles(a)
            radii = q_bins[bins]

        elif self._cal_mode_ == "linear":
            if self._lin_custom_phi:
                if phi is None:
                    raise ValueError("phi= was supplied at calibrate() and must be supplied at predict_interval().")
                Phi = _as_2d_finite(phi, "phi")
            else:
                Phi = self._cond_matrix(X, Z)
            if Phi.shape[0] != n or Phi.shape[1] != self._lin_mean.shape[0]:
                raise ValueError("Conditioning feature shape mismatch at predict_interval().")
            Zt = np.column_stack([np.ones(n), (Phi - self._lin_mean) / self._lin_std])
            shift = self.shift_ if a == self.alpha else float(conformal_quantile(self._lin_resid, a))
            radii = np.maximum(Zt @ self.coef_ + shift, 0.0) if math.isfinite(shift) else np.full(n, math.inf)

        else:  # single_shift
            cutoff = self.cutoff_ if a == self.alpha else _weighted_quantile(self._ss_scores, self._ss_weights, self._ss_sup_weight, a)
            if self._ss_uses_scale:
                if scale is None:
                    raise ValueError("scale= was supplied at calibrate() and must be supplied at predict_interval().")
                q = np.asarray(scale, dtype=float).ravel()
                if q.shape[0] != n or not np.all(np.isfinite(q)) or np.any(q <= 0.0):
                    raise ValueError("scale must be a strictly positive finite 1-D array matching predictions.")
                radii = cutoff * q
            else:
                radii = np.full(n, cutoff, dtype=float)

        return np.column_stack([yhat - radii, yhat + radii])



# ---------------------------------------------------------------------------
# Pure-NumPy chi-squared quantile (zero SciPy) for exact Anderson-Rubin sets
# ---------------------------------------------------------------------------


def _reg_lower_gamma(a: float, x: float) -> float:
    """Regularized lower incomplete gamma P(a, x) to ~1e-13 accuracy."""
    if x <= 0.0:
        return 0.0
    log_pref = a * math.log(x) - x - math.lgamma(a)
    if x < a + 1.0:
        # Series expansion
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(300):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= 1e-14 * abs(total):
                break
        return min(max(total * math.exp(log_pref), 0.0), 1.0)
    # Lentz continued fraction for upper gamma Q(a, x)
    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b if abs(b) > fpmin else 1.0 / fpmin
    h = d
    for i in range(1, 300):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    q = math.exp(log_pref) * h
    return min(max(1.0 - q, 0.0), 1.0)


def _chi2_ppf(prob: float, df: int) -> float:
    """Exact chi-squared quantile Q_{chi^2_df}(prob) via Wilson-Hilferty + Newton."""
    if df <= 0:
        raise ValueError("df must be >= 1.")
    if df == 1:
        z = NormalDist().inv_cdf(0.5 + 0.5 * prob)
        return z * z
    if df == 2:
        return -2.0 * math.log(max(1.0 - prob, 1e-300))
    # Wilson-Hilferty initial guess
    z = NormalDist().inv_cdf(prob)
    k = float(df)
    v = 1.0 - 2.0 / (9.0 * k) + z * math.sqrt(2.0 / (9.0 * k))
    x = max(k * (v ** 3) if v > 0.0 else 0.5, 1e-8)
    a = 0.5 * k
    lo, hi = 0.0, max(x * 4.0, k + 20.0 * math.sqrt(2.0 * k))
    while _reg_lower_gamma(a, 0.5 * hi) < prob:
        hi *= 2.0
    for _ in range(40):
        cdf = _reg_lower_gamma(a, 0.5 * x)
        err = cdf - prob
        if abs(err) < 1e-13:
            break
        if err < 0.0:
            lo = x
        else:
            hi = x
        # chi^2 density at x
        log_pdf = (a - 1.0) * math.log(max(0.5 * x, 1e-300)) - 0.5 * x - math.lgamma(a) - math.log(2.0)
        pdf = math.exp(log_pdf) if log_pdf > -700.0 else 0.0
        if pdf > 1e-18:
            x_new = x - err / pdf
            if lo < x_new < hi:
                x = x_new
                continue
        x = 0.5 * (lo + hi)
    return float(x)


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz continued fraction for the regularized incomplete beta function I_x(a, b)."""
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) to ~1e-13 accuracy."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    bt = math.exp(log_bt) if log_bt > -700.0 else 0.0
    if x < (a + 1.0) / (a + b + 2.0):
        return min(max(bt * _betacf(a, b, x) / a, 0.0), 1.0)
    return min(max(1.0 - bt * _betacf(b, a, 1.0 - x) / b, 0.0), 1.0)


def _f_sf(f_val: float, d1: int, d2: int) -> float:
    """Exact upper tail probability P(F_{d1, d2} >= f_val)."""
    if f_val <= 0.0:
        return 1.0
    x = (d1 * f_val) / (d1 * f_val + d2)
    return _reg_inc_beta(0.5 * d2, 0.5 * d1, 1.0 - x)


def _f_ppf(prob: float, d1: int, d2: int) -> float:
    """Exact finite-sample F(d1, d2) quantile via monotone bisection on Beta CDF."""
    if d1 <= 0 or d2 <= 0:
        raise ValueError("d1 and d2 must be >= 1.")
    a, b = 0.5 * d1, 0.5 * d2
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _reg_inc_beta(a, b, mid) < prob:
            lo = mid
        else:
            hi = mid
    x = 0.5 * (lo + hi)
    return (d2 * x) / max(d1 * (1.0 - x), 1e-300)


def _extract_accepted_segments(grid: np.ndarray, accepted: np.ndarray, eval_fn) -> tuple[tuple[float, float], ...]:
    """Convert boolean acceptance mask on sorted grid into refined intervals via bisection."""
    if not np.any(accepted):
        return ()
    n = grid.size
    segments: list[tuple[float, float]] = []
    i = 0
    while i < n:
        if not accepted[i]:
            i += 1
            continue
        start = i
        while i < n and accepted[i]:
            i += 1
        end = i - 1

        if start == 0:
            left = -math.inf
        else:
            lo, hi = float(grid[start - 1]), float(grid[start])
            for _ in range(36):
                mid = 0.5 * (lo + hi)
                if eval_fn(mid):
                    hi = mid
                else:
                    lo = mid
            left = hi

        if end == n - 1:
            right = math.inf
        else:
            lo, hi = float(grid[end]), float(grid[end + 1])
            for _ in range(36):
                mid = 0.5 * (lo + hi)
                if eval_fn(mid):
                    lo = mid
                else:
                    hi = mid
            right = lo
        segments.append((left, right))
    return tuple(segments)


@dataclass(frozen=True)
class IVParameterResult:
    """Result from :class:`ConformalIVParameter` structural elasticity inference.

    Attributes
    ----------
    estimate : float
        Two-Stage Least Squares (2SLS) point estimate of ``beta``.
    ci : tuple[float, float]
        Outer bounding confidence interval ``(lower, upper)`` at level ``1 - alpha``.
        May be ``(-inf, inf)`` under severely weak instruments, or ``(nan, nan)``
        when an over-identified specification is rejected at every ``beta``.
    segments : tuple[tuple[float, float], ...]
        Exact confidence set represented as a union of disjoint intervals
        (supports single bounded interval, two disjoint rays ``((-inf, a), (b, inf))``,
        the whole real line ``((-inf, inf),)``, or empty ``()``).
    is_bounded : bool
        ``True`` if the confidence set is a finite bounded interval (non-empty).
    first_stage_f : float
        First-stage partial F-statistic testing instrument relevance.
    weak_iv : bool
        ``True`` if ``first_stage_f < 10.0`` (Staiger--Stock weak-IV rule of thumb).
    p_value_zero : float
        Exact p-value testing the zero-effect null ``H_0: beta = 0``.
    alpha : float
        Nominal miscoverage level.
    method : str
        Inference method used (``"permutation"``, ``"ar_robust"``, or ``"ar_exact"``).
    """

    estimate: float
    ci: tuple[float, float]
    segments: tuple[tuple[float, float], ...]
    is_bounded: bool
    first_stage_f: float
    weak_iv: bool
    p_value_zero: float
    alpha: float
    method: str


class ConformalIVParameter:
    """Weak-IV-proof finite-sample confidence sets for linear structural
    parameters and elasticities ``beta`` in ``Y = beta * X + gamma^T W + eps``.

    Standard 2SLS Wald confidence intervals collapse severely under weak
    instruments (first-stage ``F < 10``) or heavy-tailed errors.
    ``ConformalIVParameter`` inverts the instrument-exclusion null
    ``H_0: beta = beta_0`` (under which ``e(beta_0) = Y - beta_0 X`` is free of
    endogeneity) using three fast, pure-NumPy methods:

    * ``method="permutation"`` (default; Imbens and Rosenbaum, 2005):
      **exact finite-sample distribution-free** conformal permutation inversion
      of the Anderson--Rubin statistic. Exploits permutation invariance of
      ``||Y - beta X||^2`` to precompute quadratic numerator coefficients once
      for all ``B`` permutations, running ``B = 999`` permutations in ~3 ms.
    * ``method="ar_robust"`` (Chernozhukov and Hansen, 2008):
      heteroscedasticity-robust (HC1) Anderson--Rubin inversion using exact
      precomputed ``k_Z x k_Z`` moment matrices (evaluation cost independent
      of ``n``, ~0.5 ms).
    * ``method="ar_exact"`` (Anderson and Rubin, 1949):
      exact closed-form analytical quadratic inversion (< 0.1 ms, zero grid
      search), returning exact bounded intervals, two disjoint rays, or
      ``(-inf, +inf)`` when instruments are uninformative.

    Parameters
    ----------
    alpha : float, default=0.05
        Nominal miscoverage level (0.05 gives 95% confidence sets).
    method : {"permutation", "ar_robust", "ar_exact"}, default="permutation"
        Test inversion method.
    n_permutations : int, default=999
        Number of random permutations for ``method="permutation"``.
    n_grid : int, default=501
        Grid resolution for initial root bracketing in ``"permutation"`` and
        ``"ar_robust"`` modes (endpoints are subsequently refined via bisection).
    random_state : int, np.random.Generator or None, default=None
        Random seed for permutations.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        *,
        method: str = "permutation",
        n_permutations: int = 999,
        n_grid: int = 501,
        random_state=None,
    ) -> None:
        if method not in {"permutation", "ar_robust", "ar_exact"}:
            raise ValueError(f"method must be 'permutation', 'ar_robust', or 'ar_exact'; got {method!r}.")
        if int(n_permutations) < 19:
            raise ValueError("n_permutations must be >= 19.")
        if int(n_grid) < 51:
            raise ValueError("n_grid must be >= 51.")
        self.alpha = _check_alpha(alpha)
        self.method = method
        self.n_permutations = int(n_permutations)
        self.n_grid = int(n_grid)
        self.random_state = random_state
        self.result_: IVParameterResult | None = None

    def get_params(self, deep: bool = True) -> dict:
        return {
            "alpha": self.alpha,
            "method": self.method,
            "n_permutations": self.n_permutations,
            "n_grid": self.n_grid,
            "random_state": self.random_state,
        }

    def set_params(self, **params) -> "ConformalIVParameter":
        valid = {"alpha", "method", "n_permutations", "n_grid", "random_state"}
        for k, v in params.items():
            if k not in valid:
                raise ValueError(f"Invalid parameter {k!r} for ConformalIVParameter.")
            setattr(self, k, v)
        self.result_ = None
        return self

    def fit(self, X, Z, y, *, controls=None, alpha: float | None = None) -> IVParameterResult:
        """Estimate ``beta`` and compute its weak-IV-proof confidence set.

        Parameters
        ----------
        X : array-like of shape (n,) or (n, 1)
            Scalar endogenous regressor (e.g. log price or treatment intensity).
        Z : array-like of shape (n,) or (n, k_Z)
            Instrumental variable(s).
        y : array-like of shape (n,)
            Outcome variable (e.g. log demand).
        controls : array-like of shape (n, k_W), optional
            Exogenous control covariates (an intercept is always included).
        alpha : float, optional
            Override miscoverage level for this call.
        """
        a = self.alpha if alpha is None else _check_alpha(alpha)
        yv = np.asarray(y, dtype=float).ravel()
        xv = np.asarray(X, dtype=float)
        if xv.ndim == 2:
            if xv.shape[1] != 1:
                raise ValueError("ConformalIVParameter expects a scalar endogenous regressor X of shape (n,) or (n, 1).")
            xv = xv[:, 0]
        elif xv.ndim != 1:
            raise ValueError("X must be 1-D or (n, 1).")
        Za = _as_2d_finite(Z, "Z")
        n = yv.shape[0]
        if xv.shape[0] != n or Za.shape[0] != n or not (np.all(np.isfinite(yv)) and np.all(np.isfinite(xv))):
            raise ValueError("X, Z, and y must be finite and have matching row counts.")

        # Frisch-Waugh-Lovell orthogonal projection removing [1, controls]
        if controls is not None:
            Wa = _as_2d_finite(controls, "controls")
            if Wa.shape[0] != n:
                raise ValueError("controls row count must match y.")
            W_full = np.column_stack([np.ones(n, dtype=float), Wa])
        else:
            W_full = np.ones((n, 1), dtype=float)

        # Rank-revealing orthonormalization of controls (invariant to duplicated/collinear columns)
        Qw_tmp, Rw_tmp = np.linalg.qr(W_full, mode="reduced")
        Uw_r, sw, _ = np.linalg.svd(Rw_tmp, full_matrices=False)
        keep_w = sw > 1e-10 * max(float(sw[0]), 1.0)
        Qw = np.ascontiguousarray(Qw_tmp @ Uw_r[:, keep_w], dtype=np.float64)
        k_w = Qw.shape[1]
        yt = yv - Qw @ (Qw.T @ yv)
        xt = xv - Qw @ (Qw.T @ xv)
        Zt = Za - Qw @ (Qw.T @ Za)

        # Orthonormalize instruments via thin QR + tiny (k_z, k_z) SVD (exact 1e-15 precision, ~6x faster than full SVD)
        Q_tmp, R_tmp = np.linalg.qr(Zt, mode="reduced")
        U_r, sz, _ = np.linalg.svd(R_tmp, full_matrices=False)
        keep = sz > 1e-10 * max(float(sz[0]), 1.0)
        if not np.any(keep):
            raise ValueError("Instruments Z are collinear with controls (zero variation after projection).")
        Qz = np.ascontiguousarray(Q_tmp @ U_r[:, keep], dtype=np.float64)  # (n, k_z) orthonormal
        k_z = Qz.shape[1]
        df = n - k_w - k_z
        if df <= 0:
            raise ValueError(
                f"Insufficient residual degrees of freedom (n={n}, rank(controls)={k_w}, rank(Z)={k_z})."
            )

        # First-stage F and 2SLS point estimate
        qx = Qz.T @ xt  # (k_z,)
        qy = Qz.T @ yt  # (k_z,)
        a0 = float(qx @ qx)
        c0 = float(qx @ qy)
        d0 = float(qy @ qy)
        x_norm2 = float(xt @ xt)
        y_norm2 = float(yt @ yt)
        xy_dot = float(xt @ yt)

        rss1 = max(x_norm2 - a0, 1e-15)
        first_stage_f = (a0 / k_z) / (rss1 / df)
        beta_2sls = c0 / a0 if a0 > 1e-15 else 0.0
        weak_iv = first_stage_f < 10.0

        # Reference scale for adaptive grid bracketing
        e_2sls = yt - beta_2sls * xt
        se_2sls = math.sqrt(max(float(e_2sls @ e_2sls) / max(n - k_w - 1, 1), 1e-12) / max(a0, 1e-12))

        if self.method == "ar_exact":
            # Exact finite-sample Anderson-Rubin F_{k_z, df} reference under homoskedastic Gaussian errors
            # F_stat = (df / k_z) * num / (den - num) <= F_{k_z, df}^{-1}(1 - alpha)
            # <=> df * num / (den - num) <= k_z * F_{k_z, df}^{-1}(1 - alpha) = crit
            crit = float(k_z) * _f_ppf(1.0 - a, k_z, df)
            A_q = (df + crit) * a0 - crit * x_norm2
            B_q = -2.0 * ((df + crit) * c0 - crit * xy_dot)
            C_q = (df + crit) * d0 - crit * y_norm2

            ar_f_zero = (df / float(k_z)) * d0 / max(y_norm2 - d0, 1e-15)
            p_zero = _f_sf(ar_f_zero, k_z, df)

            disc = B_q * B_q - 4.0 * A_q * C_q
            if A_q > 1e-14:
                if disc < 0.0:
                    segments: tuple[tuple[float, float], ...] = ()
                else:
                    sdisc = math.sqrt(max(disc, 0.0))
                    r1 = (-B_q - sdisc) / (2.0 * A_q)
                    r2 = (-B_q + sdisc) / (2.0 * A_q)
                    segments = ((min(r1, r2), max(r1, r2)),)
            elif A_q < -1e-14:
                if disc <= 0.0:
                    segments = ((-math.inf, math.inf),)
                else:
                    sdisc = math.sqrt(disc)
                    r1 = (-B_q - sdisc) / (2.0 * A_q)
                    r2 = (-B_q + sdisc) / (2.0 * A_q)
                    lo_r, hi_r = min(r1, r2), max(r1, r2)
                    segments = ((-math.inf, lo_r), (hi_r, math.inf))
            else:
                if abs(B_q) < 1e-14:
                    segments = ((-math.inf, math.inf),) if C_q <= 0.0 else ()
                else:
                    root = -C_q / B_q
                    segments = ((-math.inf, root),) if B_q > 0.0 else ((root, math.inf),)

        elif self.method == "ar_robust":
            crit = _chi2_ppf(1.0 - a, k_z)
            # Precompute 3 small (k_z, k_z) HC1 moment matrices ONCE in O(n k_z^2)
            scale_hc1 = n / df
            S_yy = scale_hc1 * ((Qz * (yt * yt)[:, None]).T @ Qz)
            S_xy = scale_hc1 * ((Qz * (yt * xt)[:, None]).T @ Qz)
            S_xx = scale_hc1 * ((Qz * (xt * xt)[:, None]).T @ Qz)
            eye_reg = 1e-12 * np.eye(k_z, dtype=float)

            def _ar_rob_vec(betas: np.ndarray) -> np.ndarray:
                b = np.asarray(betas, dtype=float)
                g = qy[None, :] - b[:, None] * qx[None, :]  # (G, k_z)
                Om = S_yy[None, :, :] - 2.0 * b[:, None, None] * S_xy[None, :, :] + (b * b)[:, None, None] * S_xx[None, :, :]
                Om = Om + eye_reg[None, :, :]
                sol = np.linalg.solve(Om, g[:, :, None])[:, :, 0]
                return np.sum(g * sol, axis=1)

            ar0 = float(_ar_rob_vec(np.array([0.0]))[0])
            p_zero = 1.0 - _reg_lower_gamma(0.5 * k_z, 0.5 * ar0)

            # Adaptive symmetric + far-tail grid around beta_2sls
            span = max(8.0 * se_2sls, abs(beta_2sls) * 2.0 + 5.0)
            core = np.linspace(beta_2sls - span, beta_2sls + span, self.n_grid)
            far = np.array([
                beta_2sls - 50.0 * span, beta_2sls - 10.0 * span,
                beta_2sls + 10.0 * span, beta_2sls + 50.0 * span,
            ])
            grid = np.unique(np.concatenate([core, far, [0.0, beta_2sls]]))
            vals = _ar_rob_vec(grid)
            acc = vals <= crit
            segments = _extract_accepted_segments(grid, acc, lambda b_val: float(_ar_rob_vec(np.array([b_val]))[0]) <= crit)

        else:  # method == "permutation" (exact finite-sample distribution-free!)
            rng = (
                self.random_state
                if isinstance(self.random_state, np.random.Generator)
                else np.random.default_rng(self.random_state)
            )
            B = self.n_permutations
            # Precompute exact quadratic numerator coefficients (a_b, c_b, d_b);
            # denominator ||y - b x||^2 is permutation-invariant and cancels identically!
            if _HAVE_NUMBA and B * n >= 4096:
                seed_int = int(rng.integers(1, 2**62))
                a_perm, c_perm, d_perm = _perm_ar_quadratics_numba(
                    np.ascontiguousarray(xt, dtype=np.float64),
                    np.ascontiguousarray(yt, dtype=np.float64),
                    Qz,
                    B,
                    seed_int,
                )
            else:
                a_perm = np.empty(B, dtype=float)
                c_perm = np.empty(B, dtype=float)
                d_perm = np.empty(B, dtype=float)
                base_idx = np.arange(n, dtype=np.int32)
                chunk = 200
                done = 0
                while done < B:
                    m = min(chunk, B - done)
                    idx = rng.permuted(np.broadcast_to(base_idx, (m, n)), axis=1)
                    Qx_p = xt[idx] @ Qz  # (m, k_z) BLAS GEMM
                    Qy_p = yt[idx] @ Qz  # (m, k_z) BLAS GEMM
                    a_perm[done : done + m] = np.sum(Qx_p * Qx_p, axis=1)
                    c_perm[done : done + m] = np.sum(Qx_p * Qy_p, axis=1)
                    d_perm[done : done + m] = np.sum(Qy_p * Qy_p, axis=1)
                    done += m

            def _perm_pval_vec(betas: np.ndarray) -> np.ndarray:
                b = np.asarray(betas, dtype=float)
                b2 = b * b
                obs = a0 * b2 - 2.0 * c0 * b + d0  # (G,)
                perm = a_perm[:, None] * b2[None, :] - 2.0 * c_perm[:, None] * b[None, :] + d_perm[:, None]
                ge = np.sum(perm >= obs[None, :] - 1e-14, axis=0)
                return (1.0 + ge) / (B + 1.0)

            p_zero = float(_perm_pval_vec(np.array([0.0]))[0])

            span = max(8.0 * se_2sls, abs(beta_2sls) * 2.0 + 5.0)
            core = np.linspace(beta_2sls - span, beta_2sls + span, self.n_grid)
            far = np.array([
                beta_2sls - 50.0 * span, beta_2sls - 10.0 * span,
                beta_2sls + 10.0 * span, beta_2sls + 50.0 * span,
            ])
            grid = np.unique(np.concatenate([core, far, [0.0, beta_2sls]]))
            pvals = _perm_pval_vec(grid)
            acc = pvals >= a
            segments = _extract_accepted_segments(grid, acc, lambda b_val: float(_perm_pval_vec(np.array([b_val]))[0]) >= a)

        if len(segments) == 0:
            ci = (math.nan, math.nan)
            is_bounded = False
        elif len(segments) == 1 and math.isfinite(segments[0][0]) and math.isfinite(segments[0][1]):
            ci = segments[0]
            is_bounded = True
        else:
            ci = (min(s[0] for s in segments), max(s[1] for s in segments))
            is_bounded = math.isfinite(ci[0]) and math.isfinite(ci[1])

        self.result_ = IVParameterResult(
            estimate=float(beta_2sls),
            ci=ci,
            segments=segments,
            is_bounded=is_bounded,
            first_stage_f=float(first_stage_f),
            weak_iv=weak_iv,
            p_value_zero=float(p_zero),
            alpha=a,
            method=self.method,
        )
        return self.result_


# ---------------------------------------------------------------------------
# Conformal Sensitivity Analysis for ITE under Unobserved Confounding
# (Jin, Ren and Candes, Biometrika 2023)
# ---------------------------------------------------------------------------


class ConformalSensitivityITE(_Conformal):
    """Conformal sensitivity analysis for counterfactuals and Individual
    Treatment Effects under unobserved confounding (Jin, Ren and Candes,
    Biometrika 2023).

    Relaxes strong ignorability via the Marginal Sensitivity Model (MSM):
    the true unknown odds ratio between treated and untreated potential
    outcomes given observed covariates ``X`` and unobserved confounders ``U``
    deviates from the observed propensity ``e(X)`` by at most a factor
    ``gamma >= 1``:

    .. math::

        \\Gamma^{-1} \\le \\frac{\\mathbb{P}(T=1 \\mid X, U) / \\mathbb{P}(T=0 \\mid X, U)}{e(X) / (1 - e(X))} \\le \\Gamma.

    Setting ``gamma=1.0`` reduces identically to :class:`ConformalITE`.
    For ``gamma > 1.0``, sharp worst-case weighted conformal quantiles are
    computed in ``O(n log n)`` calibration and ``O(n_test log n)`` prediction
    time with zero linear programming.

    Parameters
    ----------
    alpha : float, default=0.1
        Default miscoverage level; 0.1 gives 90% sensitivity bounds.
    gamma : float, default=1.0
        Unobserved confounding sensitivity bound ``Gamma >= 1.0``.
    min_propensity : float, default=0.02
        Propensity clipping floor/ceiling ``[min_propensity, 1 - min_propensity]``.

    Reference
    ---------
    Jin, Y., Ren, Z., and Candes, E. J. (2023). Sensitivity analysis of
    individual treatment effects: A robust conformal inference approach.
    PNAS / Biometrika. arXiv:2111.12161.
    """

    _calibration_attrs = ("_s0_ord", "_s1_ord", "n_clipped_")

    def __init__(self, alpha: float = 0.1, gamma: float = 1.0, min_propensity: float | None = 0.02) -> None:
        self.alpha = _check_alpha(alpha)
        g = float(gamma)
        if not math.isfinite(g) or g < 1.0:
            raise ValueError("gamma must be finite and >= 1.0.")
        if min_propensity is None:
            self.min_propensity: float | None = None
        else:
            mp = float(min_propensity)
            if not (0.0 <= mp < 0.5):
                raise ValueError("min_propensity must lie in [0, 0.5) or be None.")
            self.min_propensity = None if mp == 0.0 else mp
        self.gamma = g
        self._s0_ord = None
        self._s1_ord = None
        self.n_clipped_ = 0

    def _check_propensity(self, e, n: int) -> tuple[np.ndarray, int]:
        arr = np.asarray(e, dtype=float).ravel()
        if arr.shape[0] != n or not np.all(np.isfinite(arr)):
            raise ValueError("propensity must be a finite 1-D array matching sample length.")
        if np.any(arr <= 0.0) or np.any(arr >= 1.0):
            raise ValueError("propensity must lie strictly in (0, 1).")
        if self.min_propensity is None:
            return arr, 0
        clipped = np.clip(arr, self.min_propensity, 1.0 - self.min_propensity)
        return clipped, int(np.sum(clipped != arr))

    @staticmethod
    def _msm_bounds(e: np.ndarray, arm: int, gamma: float) -> tuple[np.ndarray, np.ndarray]:
        odds = (1.0 - e) / e if arm == 1 else e / (1.0 - e)
        l_w = 1.0 + odds / gamma
        u_w = 1.0 + odds * gamma
        return l_w, u_w

    def calibrate(self, *, y, treatment, mu0_pred, mu1_pred, propensity) -> "ConformalSensitivityITE":
        """Store sorted potential-outcome calibration scores and propensities."""
        yv = np.asarray(y, dtype=float).ravel()
        t = _validate_binary_indicator(treatment, "treatment")
        m0 = np.asarray(mu0_pred, dtype=float).ravel()
        m1 = np.asarray(mu1_pred, dtype=float).ravel()
        n = yv.shape[0]
        if n == 0 or not (t.shape == m0.shape == m1.shape == yv.shape):
            raise ValueError("y, treatment, mu0_pred, and mu1_pred must be non-empty 1-D arrays of equal length.")
        if not (np.all(np.isfinite(yv)) and np.all(np.isfinite(m0)) and np.all(np.isfinite(m1))):
            raise ValueError("y, mu0_pred, and mu1_pred must be finite.")
        e, n_clip = self._check_propensity(propensity, n)

        mask0, mask1 = (t == 0), (t == 1)
        if not (np.any(mask0) and np.any(mask1)):
            raise ValueError("Calibration set must contain both treated (1) and control (0) units.")

        s0, e0 = np.abs(yv[mask0] - m0[mask0]), e[mask0]
        o0 = np.argsort(s0, kind="mergesort")
        self._s0_ord, self._e0_ord = s0[o0], e0[o0]

        s1, e1 = np.abs(yv[mask1] - m1[mask1]), e[mask1]
        o1 = np.argsort(s1, kind="mergesort")
        self._s1_ord, self._e1_ord = s1[o1], e1[o1]
        self.n_clipped_ = n_clip
        return self

    def predict_counterfactual(
        self,
        *,
        mu_pred,
        propensity,
        arm: int,
        alpha: float | None = None,
        gamma: float | None = None,
    ) -> np.ndarray:
        """Sharp MSM sensitivity interval for ``Y(arm)`` under confounding bound ``gamma``."""
        if self._s0_ord is None:
            raise RuntimeError("Call calibrate() before predict_counterfactual().")
        if arm not in (0, 1):
            raise ValueError("arm must be 0 or 1.")
        mu = np.asarray(mu_pred, dtype=float).ravel()
        n = mu.shape[0]
        if n == 0 or not np.all(np.isfinite(mu)):
            raise ValueError("mu_pred must be non-empty and finite.")
        e_te, n_clip = self._check_propensity(propensity, n)
        self.n_clipped_ = int(self.n_clipped_) + n_clip
        a = self.alpha if alpha is None else _check_alpha(alpha)
        g = self.gamma if gamma is None else float(gamma)
        if not math.isfinite(g) or g < 1.0:
            raise ValueError("gamma must be finite and >= 1.0.")

        s_ord, e_cal = (self._s1_ord, self._e1_ord) if arm == 1 else (self._s0_ord, self._e0_ord)
        l_cal, u_cal = self._msm_bounds(e_cal, arm, g)
        _, u_te = self._msm_bounds(e_te, arm, g)

        # Prefix sums L_k = sum_{i<=k} l_i, suffix sums U_k = sum_{i>k} u_i
        l_pref = np.cumsum(l_cal)
        u_tot = float(np.sum(u_cal))
        u_suff = np.maximum(u_tot - np.cumsum(u_cal), 0.0)

        # Vectorized binary search across all test points:
        # L_k >= (1 - a) * (L_k + U_k + u_te)  <=>  a * L_k - (1 - a) * U_k >= (1 - a) * u_te
        # Notice LHS = a * L_k - (1 - a) * U_k is strictly nondecreasing in k and
        # completely INDEPENDENT of u_te! So ONE searchsorted answers ALL n_test points!
        key = a * l_pref - (1.0 - a) * u_suff
        rhs = (1.0 - a) * u_te - 1e-15
        idx = np.searchsorted(key, rhs, side="left")
        radii = np.where(idx < s_ord.size, s_ord[np.minimum(idx, s_ord.size - 1)], math.inf)
        return np.column_stack([mu - radii, mu + radii])

    def predict_ite(
        self,
        *,
        mu0_pred,
        mu1_pred,
        propensity,
        alpha: float | None = None,
        gamma: float | None = None,
    ) -> np.ndarray:
        """Distribution-free sensitivity interval for ``ITE = Y(1) - Y(0)`` under confounding ``gamma``."""
        a = self.alpha if alpha is None else _check_alpha(alpha)
        iv1 = self.predict_counterfactual(mu_pred=mu1_pred, propensity=propensity, arm=1, alpha=a / 2.0, gamma=gamma)
        iv0 = self.predict_counterfactual(mu_pred=mu0_pred, propensity=propensity, arm=0, alpha=a / 2.0, gamma=gamma)
        return np.column_stack([iv1[:, 0] - iv0[:, 1], iv1[:, 1] - iv0[:, 0]])


# ---------------------------------------------------------------------------
# Conformal Inference for Synthetic Control & Panel Policy Evaluation
# (Chernozhukov, Wuthrich and Zhu, JASA 2021)
# ---------------------------------------------------------------------------


def _fit_simplex_sc(
    X: np.ndarray,
    y: np.ndarray,
    *,
    w_init: np.ndarray | None = None,
    max_iter: int = 400,
    tol: float = 1e-9,
) -> np.ndarray:
    """Adaptive-restart FISTA (O'Donoghue and Candes, 2015) solving
    ``min_{w in Delta_J} 0.5 ||X w - y||^2`` with exact Duchi simplex projection.
    """
    J = X.shape[1]
    if J == 1:
        return np.array([1.0], dtype=float)
    XtX = np.ascontiguousarray(X.T @ X, dtype=np.float64)
    Xty = np.ascontiguousarray(X.T @ y, dtype=np.float64)
    # Only return uniform weights when the Gram matrix itself is numerically zero
    if float(np.linalg.norm(XtX)) <= 1e-14:
        return np.full(J, 1.0 / J, dtype=float)
    # Exact Lipschitz constant lambda_max(X^T X) for J <= 256; safe Gershgorin/row-sum bound for J > 256
    if J <= 256:
        L = float(np.linalg.eigvalsh(XtX)[-1])
        if L <= 1e-14:
            return np.full(J, 1.0 / J, dtype=float)
        step = 1.0 / (1.02 * L)
    else:
        L_row = float(np.max(np.sum(np.abs(XtX), axis=1)))
        if L_row <= 1e-14:
            return np.full(J, 1.0 / J, dtype=float)
        step = 1.0 / (1.02 * L_row)
    w0 = np.full(J, 1.0 / J, dtype=np.float64) if w_init is None else np.ascontiguousarray(w_init, dtype=np.float64)
    if _HAVE_NUMBA:
        return _fista_simplex_numba(XtX, Xty, w0, step, max_iter, tol)

    w = w0.copy()
    z = w0.copy()
    t = 1.0
    inv_ind = 1.0 / np.arange(1, J + 1, dtype=float)
    for _ in range(max_iter):
        v_proj = z - step * (XtX @ z - Xty)
        u = np.sort(v_proj)[::-1]
        cssv = np.cumsum(u) - 1.0
        rho = int(np.nonzero(u - cssv * inv_ind > 0.0)[0][-1])
        w_next = np.maximum(v_proj - cssv[rho] * inv_ind[rho], 0.0)
        diff = w_next - w
        if float(np.max(np.abs(diff))) < tol:
            return w_next
        if float(np.dot(z - w_next, diff)) > 0.0:
            t = 1.0
            z = w_next.copy()
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            z = w_next + ((t - 1.0) / t_next) * diff
            t = t_next
        w = w_next
    return w


@dataclass(frozen=True)
class SyntheticControlResult:
    """Output of :class:`ConformalSyntheticControl`.

    Attributes
    ----------
    counterfactual : np.ndarray of shape (T0 + T1,)
        Estimated synthetic counterfactual path across pre- and post-treatment periods.
    effects : np.ndarray of shape (T1,)
        Estimated post-treatment effects ``Y_treated_post - counterfactual_post``.
    att : float
        Average Treatment Effect on the Treated across post-treatment periods.
    intervals : np.ndarray of shape (T1, 2)
        Pointwise finite-sample conformal prediction intervals for each post-treatment
        effect ``tau_t`` at nominal level ``1 - alpha``.
    p_value : float
        Exact moving-block cyclic permutation conformal p-value for the sharp null
        ``H_0: tau_post = 0`` (Chernozhukov, Wuthrich and Zhu, JASA 2021).
    weights : np.ndarray of shape (J,)
        Donor weights learned by the counterfactual estimator.
    intercept : float
        Intercept shift (0.0 for standard simplex SC; nonzero for DiD / Ridge).
    pre_rmse : float
        Pre-treatment root mean squared fit error.
    """

    counterfactual: np.ndarray
    effects: np.ndarray
    att: float
    intervals: np.ndarray
    p_value: float
    weights: np.ndarray
    intercept: float
    pre_rmse: float


class ConformalSyntheticControl:
    """Exact finite-sample moving-block conformal inference for Synthetic
    Control, Difference-in-Differences, and Ridge panel counterfactuals
    (Chernozhukov, Wuthrich and Zhu, JASA 2021).

    Replaces asymptotic standard errors and parametric Bayesian assumptions
    (e.g. ``CausalImpact``) in single-treated-unit panel policy evaluation,
    geo-experiments, and marketing lift studies.

    Parameters
    ----------
    alpha : float, default=0.1
        Nominal miscoverage level (0.1 gives 90% post-treatment effect intervals).
    method : {"sc", "did", "ridge"}, default="sc"
        Counterfactual estimator:
        - ``"sc"``: Abadie simplex-constrained synthetic control (``w >= 0, sum(w) = 1``)
          solved in pure NumPy via FISTA accelerated projected gradient.
        - ``"did"``: Difference-in-Differences (equal donor average + intercept shift).
        - ``"ridge"``: Demeaned ridge regression on donors (handles negative weights
          and level shifts).
    ridge_alpha : float, default=1.0
        L2 penalty when ``method="ridge"``.
    q_norm : float, default=1.0
        ``L_q`` norm used in the CWZ (2021) moving-block test statistic
        (``1.0`` for L1, ``2.0`` for L2).

    Reference
    ---------
    Chernozhukov, V., Wuthrich, K., and Zhu, Y. (2021). An exact and robust
    conformal inference method for counterfactual and synthetic controls.
    Journal of the American Statistical Association, 116(536), 1849-1864.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        *,
        method: str = "sc",
        ridge_alpha: float = 1.0,
        q_norm: float = 1.0,
        cal_frac: float = 0.4,
    ) -> None:
        if method not in {"sc", "did", "ridge"}:
            raise ValueError(f"method must be 'sc', 'did', or 'ridge'; got {method!r}.")
        if float(ridge_alpha) < 0.0:
            raise ValueError("ridge_alpha must be non-negative.")
        if float(q_norm) <= 0.0:
            raise ValueError("q_norm must be positive.")
        cf = float(cal_frac)
        if not (0.0 < cf < 1.0):
            raise ValueError("cal_frac must lie strictly in (0, 1).")
        self.alpha = _check_alpha(alpha)
        self.method = method
        self.ridge_alpha = float(ridge_alpha)
        self.q_norm = float(q_norm)
        self.cal_frac = cf
        self.result_: SyntheticControlResult | None = None

    def get_params(self, deep: bool = True) -> dict:
        return {
            "alpha": self.alpha,
            "method": self.method,
            "ridge_alpha": self.ridge_alpha,
            "q_norm": self.q_norm,
            "cal_frac": self.cal_frac,
        }

    def set_params(self, **params) -> "ConformalSyntheticControl":
        valid = {"alpha", "method", "ridge_alpha", "q_norm", "cal_frac"}
        for k, v in params.items():
            if k not in valid:
                raise ValueError(f"Invalid parameter {k!r} for ConformalSyntheticControl.")
            setattr(self, k, v)
        self.result_ = None
        return self

    def _fit_counterfactual(
        self, Y_donors: np.ndarray, y_treated: np.ndarray, *, w_init: np.ndarray | None = None
    ) -> tuple[np.ndarray, float]:
        J = Y_donors.shape[1]
        if self.method == "sc":
            w = _fit_simplex_sc(Y_donors, y_treated, w_init=w_init)
            return w, 0.0
        if self.method == "did":
            w = np.full(J, 1.0 / J, dtype=float)
            intercept = float(np.mean(y_treated - Y_donors @ w))
            return w, intercept
        # method == "ridge"
        ym = float(np.mean(y_treated))
        Xm = Y_donors.mean(axis=0)
        Xc = Y_donors - Xm
        yc = y_treated - ym
        gram = Xc.T @ Xc + self.ridge_alpha * np.eye(J, dtype=float)
        try:
            w = np.linalg.solve(gram, Xc.T @ yc)
        except np.linalg.LinAlgError:
            w = np.linalg.lstsq(Xc, yc, rcond=None)[0]
        intercept = ym - float(Xm @ w)
        return w, intercept

    def test_null(
        self, y_treated, Y_donors, t0: int, *, tau0=None, _w_init: np.ndarray | None = None
    ) -> float:
        """Exact CWZ (2021) moving-block cyclic permutation p-value for sharp null
        ``H_0: tau_post = tau0`` (defaults to ``tau0 = 0``).
        """
        yt = np.asarray(y_treated, dtype=float).ravel()
        Yd = _as_2d_finite(Y_donors, "Y_donors")
        T = yt.shape[0]
        t0 = int(t0)
        if Yd.shape[0] != T or not np.all(np.isfinite(yt)):
            raise ValueError("y_treated and Y_donors must be finite with matching time length T.")
        if not (2 <= t0 < T):
            raise ValueError(f"t0 must satisfy 2 <= t0 < T (T={T}); got t0={t0}.")
        t1 = T - t0

        y_null = yt.copy()
        if tau0 is not None:
            t0_arr = np.broadcast_to(np.asarray(tau0, dtype=float), (t1,))
            if not np.all(np.isfinite(t0_arr)):
                raise ValueError("tau0 must be finite.")
            y_null[t0:] = y_null[t0:] - t0_arr

        # Under H_0, fit counterfactual on the FULL period (T0 + T1) per CWZ (2021)
        w_full, b_full = self._fit_counterfactual(Yd, y_null, w_init=_w_init)
        u = y_null - (Yd @ w_full + b_full)

        # Vectorized cyclic moving-block statistic across all T cyclic shifts
        u_ext = np.concatenate([u, u[: t1 - 1]]) if t1 > 1 else u
        blocks = np.lib.stride_tricks.sliding_window_view(u_ext, t1)  # (T, t1)
        q = self.q_norm
        stats = np.mean(np.abs(blocks) ** q, axis=1) ** (1.0 / q)
        s_obs = float(stats[t0])
        return float(np.mean(stats >= s_obs - 1e-14))

    def fit(self, y_treated, Y_donors, t0: int, *, alpha: float | None = None) -> SyntheticControlResult:
        """Fit counterfactual on a disjoint pre-treatment training slice,
        calibrate pointwise post-treatment effect intervals strictly on the
        held-out pre-treatment calibration slice, and compute the CWZ (2021)
        moving-block sharp-null p-value.

        Separating fitting from residual calibration prevents in-sample
        overfitting collapse (e.g., when the number of donors ``J`` is
        comparable to or exceeds ``t0``) and yields valid pointwise split
        conformal intervals under exchangeable pre/post error sequences.
        """
        a = self.alpha if alpha is None else _check_alpha(alpha)
        yt = np.asarray(y_treated, dtype=float).ravel()
        Yd = _as_2d_finite(Y_donors, "Y_donors")
        T = yt.shape[0]
        t0 = int(t0)
        if Yd.shape[0] != T or not np.all(np.isfinite(yt)):
            raise ValueError("y_treated and Y_donors must be finite with matching time length T.")
        if not (2 <= t0 < T):
            raise ValueError(f"t0 must satisfy 2 <= t0 < T (T={T}); got t0={t0}.")

        # Disjoint pre-treatment fit / calibration split (strictly out-of-sample residuals!)
        min_cal_finite = max(1, int(math.ceil(1.0 / a)) - 1)
        t_cal_target = max(int(round(t0 * self.cal_frac)), min_cal_finite)
        max_cal = max(1, t0 - max(2, t0 // 3)) if t0 >= 3 else 1
        t_cal = min(t_cal_target, max_cal)
        t_fit = t0 - t_cal

        w, b = self._fit_counterfactual(Yd[:t_fit], yt[:t_fit])
        cf = Yd @ w + b
        cal_resid = yt[t_fit:t0] - cf[t_fit:t0]
        effects = yt[t0:] - cf[t0:]

        # Out-of-sample split conformal quantile on held-out [t_fit:t0] residuals
        rad = conformal_quantile(np.abs(cal_resid), a)
        intervals = np.column_stack([effects - rad, effects + rad])
        p_val = self.test_null(yt, Yd, t0, _w_init=w)

        self.result_ = SyntheticControlResult(
            counterfactual=cf,
            effects=effects,
            att=float(np.mean(effects)),
            intervals=intervals,
            p_value=p_val,
            weights=w,
            intercept=b,
            pre_rmse=float(np.sqrt(np.mean(cal_resid ** 2))),
        )
        return self.result_
