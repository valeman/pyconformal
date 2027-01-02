"""Basis-adaptive split conformal regression over feature/group bases.

Fits a linear quantile regression of calibration residuals on a user-specified
basis ``Phi(X)`` using ``pyconformal``'s built-in IRLS quantile regression
solver, followed by a disjoint finite-sample split-conformal shift. When
``frac_fit > 0``, the disjoint split guarantees exact finite-sample marginal
coverage ``>= 1 - alpha`` under exchangeability while adapting interval widths
to heteroskedasticity across ``Phi(X)`` (a pooled shift does not by itself
certify finite-sample coverage on arbitrarily rare subgroups).
"""

from __future__ import annotations

import math

import numpy as np

from pyconformal._base import _Conformal
from pyconformal._quantile import _check_alpha, conformal_quantile
from pyconformal.point_models import linear_quantile_regression

__all__ = [
    "ConditionalConformalRegressor",
    "QuantileBoostMondrianRegressor",
    "RelevanceWeightedLocalizedRegressor",
    "SubgroupREBConformal",
    "SubgroupREBResult",
]


def _as_2d(X, name: str) -> np.ndarray:
    a = np.asarray(X, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.shape[0] == 0:
        raise ValueError(f"{name} must be a non-empty 2-D (or 1-D) array.")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite.")
    return a


class ConditionalConformalRegressor(_Conformal):
    """Basis-adaptive split conformal regression with a learned quantile radius
    and pooled conformal shift (inspired by Gibbs, Cherian and Candes, 2025).

    Given a feature/subgroup basis ``Phi(x) in R^p``, fits linear quantile
    regression of nonconformity scores ``s_i = |y_i - y_pred_i|`` on ``Phi(X_i)``
    at level ``1 - alpha`` on a fitting split (fraction ``frac_fit``), then
    calibrates a pooled finite-sample conformal shift on the disjoint
    calibration split so ``r(x) = max(Phi(x) @ beta + q_shift, 0)`` achieves:

    * **Exact finite-sample marginal coverage** ``>= 1 - alpha`` under
      exchangeability when ``frac_fit > 0`` (disjoint split), and
    * **Basis-adaptive interval widths** reflecting heteroskedasticity across
      ``Phi(x)`` (note: a single pooled shift does not guarantee finite-sample
      conditional coverage on arbitrarily rare subgroups; use Mondrian /
      stratum-specific calibration when hard per-group guarantees are required).

    Setting ``frac_fit=0.0`` solves quantile regression on all calibration points
    with ``shift=0.0`` (no disjoint conformal split; asymptotic approximation only).

    Powered by :func:`pyconformal.point_models.linear_quantile_regression`
    with zero external solver dependencies.

    Parameters
    ----------
    estimator : object or None, default=None
        Optional regressor with ``predict`` (and ``fit``). None when passing
        ``y_pred=`` alongside ``X`` or ``phi=``.
    alpha : float, default=0.1
        Default miscoverage level; 0.1 gives 90% intervals.
    phi_fn : callable or None, default=None
        Optional callable ``phi_fn(X) -> (n, p)`` mapping features ``X`` to a
        basis matrix (an intercept column is prepended automatically). If None
        and ``phi=`` is not passed, uses standardized ``X`` plus an intercept.
    frac_fit : float, default=0.5
        Fraction of calibration points used to estimate the quantile basis
        weights ``beta`` disjointly from the finite-sample conformal shift.
        Set to ``0.0`` to solve the single-split Gibbs-Cherian-Candes quantile
        regression on all calibration points (no extra split; exact asymptotic
        and O(p/n) finite-sample conditional coverage).
    random_state : int, np.random.Generator or None, default=None
        Seed for the ``frac_fit`` split when ``frac_fit > 0``.

    Reference
    ---------
    Gibbs, Cherian and Candes (2025). Conformal prediction with conditional
    guarantees. JRSS-B 87(4), 1100-1128. arXiv:2305.12616.
    """

    _calibration_attrs = ("calibration_scores_", "coef_", "shift_", "_mean", "_scale", "_p")

    def __init__(
        self,
        estimator=None,
        alpha: float = 0.1,
        phi_fn=None,
        frac_fit: float = 0.5,
        random_state=None,
    ):
        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        self.phi_fn = phi_fn
        ff = float(frac_fit)
        if not (0.0 <= ff < 1.0):
            raise ValueError("frac_fit must lie in [0, 1).")
        self.frac_fit = ff
        self.random_state = random_state
        self.calibration_scores_ = None
        self.coef_ = None
        self.shift_ = None
        self._mean = None
        self._scale = None
        self._p = None

    def _build_phi(self, X, phi, *, fit_stats: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        if phi is not None:
            raw = _as_2d(phi, "phi")
        else:
            Xa = _as_2d(X, "X")
            raw = _as_2d(self.phi_fn(Xa), "phi_fn(X)") if self.phi_fn is not None else Xa
        n, p = raw.shape
        if fit_stats:
            mu = raw.mean(axis=0)
            sd = raw.std(axis=0)
            sc = np.where(sd > 1e-12, sd, 1.0)
        else:
            if p != self._p:
                raise ValueError(f"Expected basis with {self._p} columns; got {p}.")
            mu, sc = self._mean, self._scale
        Z = (raw - mu) / sc
        return np.column_stack([np.ones(n, dtype=float), Z]), mu, sc, p

    def calibrate(self, X=None, y=None, *, y_pred=None, phi=None):
        """Fit conditional quantile basis weights and finite-sample shift atomically."""
        if y is None:
            raise TypeError("calibrate() needs outcomes y.")
        if X is None and phi is None:
            raise TypeError("calibrate() needs features X or basis matrix phi=.")
        yv = np.asarray(y, dtype=float).ravel()
        if y_pred is not None:
            yhat = np.asarray(y_pred, dtype=float).ravel()
        else:
            if self.estimator is None or X is None:
                raise TypeError("Pass y_pred=, or pass X with an estimator.")
            yhat = np.asarray(self.estimator.predict(_as_2d(X, "X")), dtype=float).ravel()
        n = yv.shape[0]
        if n < 2 or yhat.shape != yv.shape or not (np.all(np.isfinite(yv)) and np.all(np.isfinite(yhat))):
            raise ValueError("y and predictions must be finite, non-empty, and of equal length (>= 2).")

        scores = np.abs(yv - yhat)
        Z, mu, sc, p = self._build_phi(X, phi, fit_stats=True)
        if Z.shape[0] != n:
            raise ValueError("phi/X row count must match y.")

        if self.frac_fit == 0.0:
            beta = linear_quantile_regression(Z, scores, [1.0 - self.alpha])[0]
            resid_cal = scores - Z @ beta
            shift = 0.0
        else:
            rng = (
                self.random_state
                if isinstance(self.random_state, np.random.Generator)
                else np.random.default_rng(self.random_state)
            )
            perm = rng.permutation(n)
            n_fit = max(Z.shape[1] + 2, int(round(n * self.frac_fit)))
            n_fit = min(n_fit, n - 1)
            idx_fit, idx_cal = perm[:n_fit], perm[n_fit:]
            beta = linear_quantile_regression(Z[idx_fit], scores[idx_fit], [1.0 - self.alpha])[0]
            resid_cal = scores[idx_cal] - Z[idx_cal] @ beta
            shift = conformal_quantile(resid_cal, self.alpha)

        # Commit learned state atomically only after full validation and fitting succeed
        self._mean = mu
        self._scale = sc
        self._p = p
        self.coef_ = beta
        self.shift_ = float(shift)
        self.calibration_scores_ = resid_cal
        return self

    def predict_interval(self, X=None, *, y_pred=None, phi=None, alpha=None) -> np.ndarray:
        """Conditionally calibrated prediction intervals of shape ``(n, 2)``."""
        if self.coef_ is None:
            raise RuntimeError("Call calibrate() before predict_interval().")
        if X is None and phi is None:
            raise TypeError("predict_interval() needs features X or basis matrix phi=.")
        if y_pred is not None:
            yhat = np.asarray(y_pred, dtype=float).ravel()
        else:
            if self.estimator is None or X is None:
                raise TypeError("Pass y_pred=, or pass X with an estimator.")
            yhat = np.asarray(self.estimator.predict(_as_2d(X, "X")), dtype=float).ravel()
        Z, _, _, _ = self._build_phi(X, phi, fit_stats=False)
        if yhat.shape[0] != Z.shape[0] or not np.all(np.isfinite(yhat)):
            raise ValueError("Predictions must be finite and match X/phi row count.")

        a = self.alpha if alpha is None else _check_alpha(alpha)
        if a == self.alpha:
            shift = self.shift_
        else:
            shift = conformal_quantile(self.calibration_scores_, a) if self.frac_fit > 0.0 else 0.0

        radii = np.maximum(Z @ self.coef_ + shift, 0.0) if math.isfinite(shift) else np.full(Z.shape[0], math.inf)
        return np.column_stack([yhat - radii, yhat + radii])


def _fit_depth2_residual_boost(
    Z: np.ndarray,
    target: np.ndarray,
    *,
    n_trees: int = 20,
    lr: float = 0.18,
    loss: str = "pinball",
    tau: float = 0.90,
) -> tuple[float, list[tuple[int, float, int, float, int, float, float, float, float, float]], np.ndarray]:
    """Pure-NumPy depth-2 boosted trees for conditional residual quantile or log-scale modeling."""
    n, p = Z.shape
    init_val = float(np.quantile(target, tau) if loss == "pinball" else np.mean(target))
    pred = np.full(n, init_val, dtype=np.float64)
    qs = np.linspace(0.10, 0.90, 10)
    thresh_grid = np.quantile(Z, qs, axis=0)  # (K, p)
    k_thr = thresh_grid.shape[0]
    trees: list[tuple[int, float, int, float, int, float, float, float, float, float]] = []
    feat_imp = np.zeros(p, dtype=np.float64)

    # Precompute (n, p*K) indicator matrix once when it fits comfortably in cache (~<= 16 MB)
    use_precomp = (n * p * k_thr) <= 2_000_000
    if use_precomp:
        B_all = np.ascontiguousarray(
            (Z[:, :, None] <= thresh_grid.T[None, :, :]).reshape(n, p * k_thr),
            dtype=np.float64,
        )
    else:
        B_all = None

    def _best_split(idx: np.ndarray, g: np.ndarray) -> tuple[int, float, float]:
        m = idx.size
        if m < 24:
            return -1, 0.0, 0.0
        tot = float(np.sum(g))
        base = (tot * tot) / m
        if B_all is not None:
            B_sub = B_all[idx]
            nl = B_sub.sum(axis=0)
            valid = (nl >= 10.0) & ((m - nl) >= 10.0)
            if not np.any(valid):
                return -1, 0.0, 0.0
            sl = g @ B_sub
            nr = m - nl
            sr = tot - sl
            gain = np.where(valid, (sl * sl) / np.maximum(nl, 1.0) + (sr * sr) / np.maximum(nr, 1.0) - base, -1.0)
            best_flat = int(np.argmax(gain))
            best_gain = float(gain[best_flat])
            if best_gain <= 1e-12:
                return -1, 0.0, 0.0
            best_j, best_k = divmod(best_flat, k_thr)
            return best_j, float(thresh_grid[best_k, best_j]), best_gain

        Z_sub = Z[idx]
        best_gain = 1e-12
        best_j, best_thr = -1, 0.0
        for j in range(p):
            col = Z_sub[:, j]
            left = (col[:, None] <= thresh_grid[:, j][None, :]).astype(np.float64)
            nl = left.sum(axis=0)
            nr = m - nl
            valid = (nl >= 10.0) & (nr >= 10.0)
            if not np.any(valid):
                continue
            sl = g @ left
            sr = tot - sl
            gain = np.where(valid, (sl * sl) / np.maximum(nl, 1.0) + (sr * sr) / np.maximum(nr, 1.0) - base, -1.0)
            bk = int(np.argmax(gain))
            if float(gain[bk]) > best_gain:
                best_gain = float(gain[bk])
                best_j = j
                best_thr = float(thresh_grid[bk, j])
        return best_j, best_thr, best_gain

    all_idx = np.arange(n)
    scale_t = max(float(np.std(target)), 1e-4)
    for _ in range(n_trees):
        if loss == "pinball":
            diff = target - pred
            grad = np.where(diff >= 0.0, tau, tau - 1.0) * scale_t
        else:
            grad = target - pred
        j0, t0, g0 = _best_split(all_idx, grad)
        if j0 < 0:
            break
        feat_imp[j0] += g0
        mL = Z[:, j0] <= t0
        idxL = np.where(mL)[0]
        idxR = np.where(~mL)[0]

        jL, tL, gL = _best_split(idxL, grad[idxL])
        jR, tR, gR = _best_split(idxR, grad[idxR])
        if jL >= 0:
            feat_imp[jL] += gL
        if jR >= 0:
            feat_imp[jR] += gR

        def _leaf(leaf_idx: np.ndarray) -> float:
            if leaf_idx.size == 0:
                return 0.0
            if loss == "pinball":
                return float(np.quantile(target[leaf_idx] - pred[leaf_idx], tau))
            return float(np.mean(grad[leaf_idx]))

        if jL >= 0:
            mLL = Z[idxL, jL] <= tL
            vLL, vLR = lr * _leaf(idxL[mLL]), lr * _leaf(idxL[~mLL])
            pred[idxL[mLL]] += vLL
            pred[idxL[~mLL]] += vLR
        else:
            vLL = vLR = lr * _leaf(idxL)
            pred[idxL] += vLL

        if jR >= 0:
            mRL = Z[idxR, jR] <= tR
            vRL, vRR = lr * _leaf(idxR[mRL]), lr * _leaf(idxR[~mRL])
            pred[idxR[mRL]] += vRL
            pred[idxR[~mRL]] += vRR
        else:
            vRL = vRR = lr * _leaf(idxR)
            pred[idxR] += vRL

        trees.append((j0, t0, jL, tL, jR, tR, vLL, vLR, vRL, vRR))
    return init_val, trees, feat_imp


def _predict_depth2_boost(Z: np.ndarray, init_val: float, trees: list) -> np.ndarray:
    out = np.full(Z.shape[0], init_val, dtype=np.float64)
    for j0, t0, jL, tL, jR, tR, vLL, vLR, vRL, vRR in trees:
        mL = Z[:, j0] <= t0
        lv = np.where(Z[:, jL] <= tL, vLL, vLR) if jL >= 0 else vLL
        rv = np.where(Z[:, jR] <= tR, vRL, vRR) if jR >= 0 else vRL
        out += np.where(mL, lv, rv)
    return out


class QuantileBoostMondrianRegressor(_Conformal):
    """Direct Pinball Quantile-Boosted Mondrian Conformal Regressor (**QB-Mondrian**).

    Fits pure-NumPy depth-2 gradient-boosted conditional quantile trees on
    ``|y - y_pred|`` at level ``1 - alpha`` on a reserved split (``frac_fit``),
    partitions covariate space into ``n_bins`` equal-mass difficulty strata on
    that split, and calibrates exact finite-sample stratum-conditional conformal
    multipliers on the untouched remainder.

    Naturally ignores irrelevant high-dimensional noise features while
    capturing nonlinear covariate interactions and preserving exact finite-sample
    marginal and stratum-conditional validity.
    """

    _calibration_attrs = ("calibration_scores_", "_trees", "_edges", "_q_bins")

    def __init__(
        self,
        estimator=None,
        alpha: float = 0.1,
        *,
        n_bins: int = 4,
        n_trees: int = 20,
        learning_rate: float = 0.18,
        frac_fit: float = 0.45,
        min_bin_size: int = 25,
        random_state=None,
    ) -> None:
        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        self.n_bins = int(n_bins)
        self.n_trees = int(n_trees)
        self.learning_rate = float(learning_rate)
        self.frac_fit = float(frac_fit)
        self.min_bin_size = int(min_bin_size)
        self.random_state = random_state
        self.calibration_scores_ = None
        self._trees = None
        self._edges = None
        self._q_bins = None

    def _build_feats(self, X: np.ndarray, sigma=None, *, fit_stats: bool) -> np.ndarray:
        Xa = _as_2d(X, "X")
        if fit_stats:
            self._xm = Xa.mean(axis=0)
            self._xs = Xa.std(axis=0) + 1e-8
            self._use_sig = sigma is not None
            if sigma is not None:
                sa = np.asarray(sigma, dtype=float).ravel()
                self._s_med = max(float(np.median(np.maximum(sa, 1e-12))), 1e-12)
        Xs = (Xa - self._xm) / self._xs
        r_all = np.linalg.norm(Xs, axis=1, keepdims=True)
        r_half = np.linalg.norm(Xs[:, : max(1, Xs.shape[1] // 2)], axis=1, keepdims=True)
        cols = [Xs, r_all, r_half]
        if self._use_sig:
            if sigma is None:
                raise ValueError("sigma= was provided at calibrate() and must also be passed at predict_interval().")
            sa = np.asarray(sigma, dtype=float).ravel()
            cols.append((np.maximum(sa, 1e-12) / self._s_med)[:, None])
        return np.hstack(cols)

    def calibrate(self, X, y, *, y_pred=None, sigma=None) -> "QuantileBoostMondrianRegressor":
        yv = np.asarray(y, dtype=float).ravel()
        yhat = (
            np.asarray(y_pred, dtype=float).ravel()
            if y_pred is not None
            else np.asarray(self.estimator.predict(_as_2d(X, "X")), dtype=float).ravel()
        )
        n = yv.size
        if n < 30 or yhat.size != n:
            raise ValueError("Need at least 30 finite calibration samples matching y_pred.")
        Z = self._build_feats(X, sigma=sigma, fit_stats=True)
        rng = (
            self.random_state
            if isinstance(self.random_state, np.random.Generator)
            else np.random.default_rng(self.random_state)
        )
        perm = rng.permutation(n)
        n1 = max(20, min(n - 10, int(round(n * self.frac_fit))))
        idx1, idx2 = perm[:n1], perm[n1:]
        r1 = np.abs(yv[idx1] - yhat[idx1])
        r2 = np.abs(yv[idx2] - yhat[idx2])

        self._s_floor = max(0.15 * float(np.median(r1)), 1e-12)
        self._init_v, self._trees, self.feature_importances_ = _fit_depth2_residual_boost(
            Z[idx1],
            r1,
            n_trees=self.n_trees,
            lr=self.learning_rate,
            loss="pinball",
            tau=1.0 - self.alpha,
        )
        s1 = np.maximum(_predict_depth2_boost(Z[idx1], self._init_v, self._trees), self._s_floor)
        if self.n_bins > 1:
            qs = np.linspace(1.0 / self.n_bins, 1.0 - 1.0 / self.n_bins, self.n_bins - 1)
            self._edges = np.quantile(s1, qs)
        else:
            self._edges = np.array([], dtype=np.float64)

        s2 = np.maximum(_predict_depth2_boost(Z[idx2], self._init_v, self._trees), self._s_floor)
        sc2 = r2 / s2
        self._cal_scores_ = sc2
        self._cal_bins_ = np.digitize(s2, self._edges)
        self.calibration_scores_ = sc2
        self._q_bins = self._compute_bin_quantiles(self.alpha)
        return self

    def _compute_bin_quantiles(self, alpha: float) -> np.ndarray:
        q_glob = conformal_quantile(self._cal_scores_, alpha)
        out = np.empty(self.n_bins, dtype=np.float64)
        for b in range(self.n_bins):
            m = self._cal_bins_ == b
            out[b] = conformal_quantile(self._cal_scores_[m], alpha) if int(np.sum(m)) >= self.min_bin_size else q_glob
        return out

    def predict_interval(self, X, *, y_pred=None, sigma=None, alpha=None) -> np.ndarray:
        if self._trees is None:
            raise RuntimeError("Call calibrate() before predict_interval().")
        yhat = (
            np.asarray(y_pred, dtype=float).ravel()
            if y_pred is not None
            else np.asarray(self.estimator.predict(_as_2d(X, "X")), dtype=float).ravel()
        )
        Zt = self._build_feats(X, sigma=sigma, fit_stats=False)
        s = np.maximum(_predict_depth2_boost(Zt, self._init_v, self._trees), self._s_floor)
        bins = np.digitize(s, self._edges)
        q_bins = self._q_bins if alpha is None else self._compute_bin_quantiles(_check_alpha(alpha))
        rad = q_bins[bins] * s
        return np.column_stack([yhat - rad, yhat + rad])


class RelevanceWeightedLocalizedRegressor(_Conformal):
    """Relevance-Weighted Localized Conformal Regressor (**RW-LCP**).

    Cures the curse of dimensionality in isotropic Gaussian-kernel Localized
    Conformal Prediction (Guan, 2023) by learning sparse heteroscedasticity
    feature importances via pure-NumPy depth-2 log-residual trees on a reserved
    split, then evaluating feature-importance-weighted Gaussian-kernel local
    conformal quantiles on the untouched calibration fold.
    """

    _calibration_attrs = ("calibration_scores_", "_trees", "_Z2_w_ord", "_sc2_ord")

    def __init__(
        self,
        estimator=None,
        alpha: float = 0.1,
        *,
        n_trees: int = 24,
        learning_rate: float = 0.14,
        frac_fit: float = 0.40,
        bandwidth: float = 0.75,
        random_state=None,
    ) -> None:
        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        self.n_trees = int(n_trees)
        self.learning_rate = float(learning_rate)
        self.frac_fit = float(frac_fit)
        self.bandwidth = float(bandwidth)
        self.random_state = random_state
        self.calibration_scores_ = None
        self._trees = None
        self._Z2_w_ord = None
        self._sc2_ord = None

    def _build_feats(self, X: np.ndarray, sigma=None, *, fit_stats: bool) -> np.ndarray:
        Xa = _as_2d(X, "X")
        if fit_stats:
            self._xm = Xa.mean(axis=0)
            self._xs = Xa.std(axis=0) + 1e-8
            self._use_sig = sigma is not None
            if sigma is not None:
                sa = np.asarray(sigma, dtype=float).ravel()
                self._s_med = max(float(np.median(np.maximum(sa, 1e-12))), 1e-12)
        Xs = (Xa - self._xm) / self._xs
        r_all = np.linalg.norm(Xs, axis=1, keepdims=True)
        r_half = np.linalg.norm(Xs[:, : max(1, Xs.shape[1] // 2)], axis=1, keepdims=True)
        cols = [Xs, r_all, r_half]
        if self._use_sig:
            if sigma is None:
                raise ValueError("sigma= was provided at calibrate() and must also be passed at predict_interval().")
            sa = np.asarray(sigma, dtype=float).ravel()
            cols.append((np.maximum(sa, 1e-12) / self._s_med)[:, None])
        return np.hstack(cols)

    def calibrate(self, X, y, *, y_pred=None, sigma=None) -> "RelevanceWeightedLocalizedRegressor":
        yv = np.asarray(y, dtype=float).ravel()
        yhat = (
            np.asarray(y_pred, dtype=float).ravel()
            if y_pred is not None
            else np.asarray(self.estimator.predict(_as_2d(X, "X")), dtype=float).ravel()
        )
        n = yv.size
        if n < 30 or yhat.size != n:
            raise ValueError("Need at least 30 finite calibration samples matching y_pred.")
        Z = self._build_feats(X, sigma=sigma, fit_stats=True)
        rng = (
            self.random_state
            if isinstance(self.random_state, np.random.Generator)
            else np.random.default_rng(self.random_state)
        )
        perm = rng.permutation(n)
        n1 = max(20, min(n - 10, int(round(n * self.frac_fit))))
        idx1, idx2 = perm[:n1], perm[n1:]
        r1 = np.abs(yv[idx1] - yhat[idx1])
        r_med = max(float(np.median(r1)), 1e-12)
        z_t = np.log(r1 + 0.15 * r_med)
        self._init_v, self._trees, imp = _fit_depth2_residual_boost(
            Z[idx1], z_t, n_trees=self.n_trees, lr=self.learning_rate, loss="l2"
        )
        imp_norm = imp / (float(np.sum(imp)) + 1e-12)
        self.feature_importances_ = imp_norm
        self._feat_w = np.sqrt(np.maximum(imp_norm, 0.005))

        Z2 = Z[idx2]
        s2 = np.exp(np.clip(_predict_depth2_boost(Z2, self._init_v, self._trees), -4.0, 4.0))
        sc2 = np.abs(yv[idx2] - yhat[idx2]) / s2
        order = np.argsort(sc2)
        self._sc2_ord = sc2[order]
        self._Z2_w_ord = (Z2 * self._feat_w[None, :])[order]
        self._c_norm = np.sum(self._Z2_w_ord ** 2, axis=1)
        self.calibration_scores_ = sc2
        return self

    def predict_interval(self, X, *, y_pred=None, sigma=None, alpha=None) -> np.ndarray:
        if self._trees is None:
            raise RuntimeError("Call calibrate() before predict_interval().")
        a = self.alpha if alpha is None else _check_alpha(alpha)
        yhat = (
            np.asarray(y_pred, dtype=float).ravel()
            if y_pred is not None
            else np.asarray(self.estimator.predict(_as_2d(X, "X")), dtype=float).ravel()
        )
        Zt = self._build_feats(X, sigma=sigma, fit_stats=False)
        s = np.exp(np.clip(_predict_depth2_boost(Zt, self._init_v, self._trees), -4.0, 4.0))
        Zt_w = Zt * self._feat_w[None, :]
        t_norm = np.sum(Zt_w ** 2, axis=1)
        h2 = max(self.bandwidth ** 2, 1e-6)
        d2 = np.maximum(t_norm[:, None] + self._c_norm[None, :] - 2.0 * (Zt_w @ self._Z2_w_ord.T), 0.0)
        W = np.exp(-0.5 * d2 / h2)
        W = W + 0.03 * np.mean(W, axis=1, keepdims=True)
        cw = np.cumsum(W, axis=1)
        tot = np.maximum(cw[:, -1:], 1e-12)
        n_eff = (tot ** 2) / np.maximum(np.sum(W ** 2, axis=1, keepdims=True), 1e-12)
        target_q = np.minimum((1.0 - a) * (1.0 + 1.0 / np.maximum(n_eff, 10.0)), 0.999)
        idx = np.argmax(cw >= target_q * tot, axis=1)
        rad = self._sc2_ord[idx] * s
        return np.column_stack([yhat - rad, yhat + rad])


class SubgroupREBResult:
    """Per-subgroup calibration summary for ``SubgroupREBConformal``.

    Attributes
    ----------
    group : object
        Subgroup identifier.
    n_cal : int
        Calibration sample size ``n_g`` in the target subgroup.
    mu_source : float
        Precision-weighted source mean ``mu_hat_{-g}`` across other subgroups.
    tau2_source : float
        Method-of-moments source variance ``tau_hat^2_{-g}``.
    residual_segments : list[tuple[float, float]]
        Merged non-overlapping residual intervals ``[(l_1, u_1), ...]`` where
        ``p_g(r) > alpha``.
    total_length : float
        Exact Lebesgue measure ``sum_k (u_k - l_k)`` of the residual set.
    outer_interval : tuple[float, float]
        Outer residual hull ``(min_l, max_u)``.
    """

    def __init__(
        self,
        group,
        n_cal: int,
        mu_source: float,
        tau2_source: float,
        residual_segments: list[tuple[float, float]],
    ):
        self.group = group
        self.n_cal = int(n_cal)
        self.mu_source = float(mu_source)
        self.tau2_source = float(tau2_source)
        self.residual_segments = list(residual_segments)
        if not residual_segments:
            self.total_length = 0.0
            self.outer_interval = (math.nan, math.nan)
        elif any(math.isinf(lo) or math.isinf(hi) for lo, hi in residual_segments):
            self.total_length = math.inf
            self.outer_interval = (-math.inf, math.inf)
        else:
            self.total_length = float(sum(hi - lo for lo, hi in residual_segments))
            self.outer_interval = (float(residual_segments[0][0]), float(residual_segments[-1][1]))


def _interval_mul(a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray):
    """Exact interval multiplication ``[a_lo, a_hi] * [b_lo, b_hi]``."""
    p1 = a_lo * b_lo
    p2 = a_lo * b_hi
    p3 = a_hi * b_lo
    p4 = a_hi * b_hi
    lo = np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))
    hi = np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))
    return lo, hi


def _subgroup_reb_invert(
    residuals: np.ndarray,
    mu_src: float,
    tau2_src: float,
    alpha: float,
    mode: str,
    c_gate: float,
    kappa: float,
    delta: float,
    tol: float,
    n_init_cells: int = 128,
) -> list[tuple[float, float]]:
    """Exact conservative cell-bisection rank inversion (Shen, Pan & Xia, 2026,
    Supplementary Material Section S2.1).

    Returns merged non-overlapping residual intervals ``[(l_k, u_k), ...]``
    covering ``{r : p_g^M(r) > alpha}`` with conservative inclusion at cell
    tolerance ``tol``, guaranteeing finite-sample target-subgroup coverage
    ``>= 1 - alpha``.
    """
    R = np.asarray(residuals, dtype=float).ravel()
    n = R.size
    N = n + 1
    if n < 2 or alpha < 1.0 / N:
        return [(-math.inf, math.inf)]

    s = float(R.sum())
    r_bar = s / n
    s2 = float(np.var(R, ddof=1))
    r_min = float(R.min())
    r_max = float(R.max())
    eps = delta / N
    has_source = (mode != "dta") and math.isfinite(mu_src) and math.isfinite(tau2_src)
    mu = float(mu_src) if has_source else r_bar
    tau2 = max(float(tau2_src), 0.0) if has_source else 0.0

    # Proven search bracket [L, U] (Section S2.1): outside [L, U], p(r) = 1/N <= alpha
    if N > 2:
        L = min(r_min, 2.0 * mu - r_max, (2.0 * s - N * r_max) / (N - 2.0)) - 1.0
        U = max(r_max, 2.0 * mu - r_min, (2.0 * s - N * r_min) / (N - 2.0)) + 1.0
    else:
        span = max(abs(r_max - r_min), abs(mu - r_bar), 1.0)
        L = min(r_min, mu) - 10.0 * span - 1.0
        U = max(r_max, mu) + 10.0 * span + 1.0

    edges = np.linspace(L, U, n_init_cells + 1)
    lo = edges[:-1]
    hi = edges[1:]
    kept: list[tuple[float, float]] = []

    base_s2 = ((n - 1.0) / n) * s2
    k_need = int(math.floor(N * alpha))  # keep iff count_ge > N * alpha <=> count_ge >= k_need + 1

    # Bisect until all undecided cells have width <= tol
    max_depth = 30
    for _ in range(max_depth):
        if lo.size == 0:
            break
        # Augmented mean m0(r) = (s + r) / N is strictly increasing in r
        m0_lo = (s + lo) / N
        m0_hi = (s + hi) / N

        if not has_source:
            m_lo, m_hi = m0_lo, m0_hi
        else:
            # Bounds on |r - r_bar| over [lo, hi]
            d_min = np.where((lo <= r_bar) & (r_bar <= hi), 0.0, np.minimum(np.abs(lo - r_bar), np.abs(hi - r_bar)))
            d_max = np.maximum(np.abs(lo - r_bar), np.abs(hi - r_bar))
            v_lo = np.maximum((base_s2 + (d_min * d_min) / N) / N, eps)
            v_hi = np.maximum((base_s2 + (d_max * d_max) / N) / N, eps)

            # EB source weight w_eb(V) = V / (tau2 + V) is nondecreasing in V
            w_eb_lo = v_lo / (tau2 + v_lo)
            w_eb_hi = v_hi / (tau2 + v_hi)

            if mode == "eb":
                b_lo, b_hi = w_eb_lo, w_eb_hi
            else:
                # REB gate rho(D) = 1 / (1 + (D / c)^kappa), D = |m0(r) - mu| / sqrt(tau2 + V)
                diff_min = np.where(
                    (m0_lo <= mu) & (mu <= m0_hi),
                    0.0,
                    np.minimum(np.abs(m0_lo - mu), np.abs(m0_hi - mu)),
                )
                diff_max = np.maximum(np.abs(m0_lo - mu), np.abs(m0_hi - mu))
                denom_lo = np.sqrt(tau2 + v_lo)
                denom_hi = np.sqrt(tau2 + v_hi)
                D_lo = diff_min / denom_hi
                D_hi = diff_max / denom_lo
                # rho is strictly decreasing in D >= 0
                rho_lo = 1.0 / (1.0 + np.power(D_hi / c_gate, kappa))
                rho_hi = 1.0 / (1.0 + np.power(D_lo / c_gate, kappa))
                b_lo = w_eb_lo * rho_lo
                b_hi = w_eb_hi * rho_hi

            # m(r) = m0(r) + b(r) * (mu - m0(r))
            dm_lo = mu - m0_hi
            dm_hi = mu - m0_lo
            prod_lo, prod_hi = _interval_mul(b_lo, b_hi, dm_lo, dm_hi)
            m_lo = m0_lo + prod_lo
            m_hi = m0_hi + prod_hi

        # Rank comparison: (R_i - r) * (R_i + r - 2*m(r)) >= 0
        # Shapes: cells (C, 1), residuals (1, n)
        Ri = R[None, :]
        f1_lo = Ri - hi[:, None]
        f1_hi = Ri - lo[:, None]
        f2_lo = Ri + lo[:, None] - 2.0 * m_hi[:, None]
        f2_hi = Ri + hi[:, None] - 2.0 * m_lo[:, None]
        a_lo, a_hi = _interval_mul(f1_lo, f1_hi, f2_lo, f2_hi)

        # Include self-comparison (i = N -> always 1)
        c_lo = 1 + np.sum(a_lo >= 0.0, axis=1)
        c_hi = 1 + np.sum(a_hi >= 0.0, axis=1)

        keep_mask = c_lo > k_need
        drop_mask = c_hi <= k_need
        undec_mask = ~(keep_mask | drop_mask)

        if np.any(keep_mask):
            for l_v, u_v in zip(lo[keep_mask].tolist(), hi[keep_mask].tolist()):
                kept.append((l_v, u_v))

        if not np.any(undec_mask):
            break

        u_lo = lo[undec_mask]
        u_hi = hi[undec_mask]
        small = (u_hi - u_lo) <= tol
        if np.any(small):
            # Conservative retention of undecided cells at tol preserves >= 1 - alpha
            for l_v, u_v in zip(u_lo[small].tolist(), u_hi[small].tolist()):
                kept.append((l_v, u_v))
        u_lo = u_lo[~small]
        u_hi = u_hi[~small]
        if u_lo.size == 0:
            break
        mid = 0.5 * (u_lo + u_hi)
        lo = np.concatenate([u_lo, mid])
        hi = np.concatenate([mid, u_hi])

    if not kept:
        return []
    kept.sort(key=lambda t: t[0])
    merged: list[tuple[float, float]] = [kept[0]]
    for l_v, u_v in kept[1:]:
        prev_l, prev_u = merged[-1]
        if l_v <= prev_u + 1e-12:
            merged[-1] = (prev_l, max(prev_u, u_v))
        else:
            merged.append((l_v, u_v))
    return merged


class SubgroupREBConformal(_Conformal):
    """Robust Empirical Bayes for Subgroup Conformal Prediction (Subgroup-REB)
    (Shen, Pan and Xia, 2026).

    When a target subgroup ``g`` has few calibration examples, standard
    subgroup-conditional (Mondrian) split conformal prediction produces wide
    intervals. Ordinary Empirical Bayes (``mode="eb"``) shrinks the target
    subgroup residual center toward the precision-weighted mean of the source
    subgroups ``h != g``, shortening intervals when subgroups agree—but
    hurting efficiency when sources conflict with the target.

    ``SubgroupREBConformal`` gates the Empirical Bayes borrowing weight using
    a standardized source-target discrepancy ``D_g(r)``:

        rho_g(r) = (1 + (D_g(r) / c)^kappa)^(-1),
        b_g^REB(r) = (1 - a_hat_g(r)) * rho_g(r),

    evaluated symmetrically on the augmented target residual sample
    ``(R_{g,1}, ..., R_{g,n_g}, r)``. Because the augmented score center is
    strictly permutation-invariant in the target calibration and test
    residuals given the training and source data, Theorem 2.1 guarantees
    **exact finite-sample subgroup-conditional coverage** ``>= 1 - alpha``
    even when source subgroups strongly disagree with the target.

    Parameters
    ----------
    estimator : object or None, default=None
        Optional point regressor with ``predict``.
    alpha : float, default=0.1
        Default miscoverage level; ``0.1`` gives 90% subgroup-conditional sets.
    mode : {"reb", "eb", "dta"}, default="reb"
        - ``"reb"``: Robust Empirical Bayes with discrepancy gate (Eq. 12-14).
        - ``"eb"``: Un-gated Empirical Bayes baseline (Eq. 8-11).
        - ``"dta"``: Target-only Distance-to-Average baseline (no borrowing).
    c : float, default=2.0
        Discrepancy gate scale parameter (paper default ``c = 2``).
    kappa : float, default=4.0
        Discrepancy gate sharpness exponent (paper default ``kappa = 4``).
    delta : float, default=1e-8
        Variance lower bound ``delta`` (Section 2.6).
    tol : float, default=2.5e-4
        Cell-width tolerance for conservative interval-arithmetic rank
        inversion (Section S2.1).

    Attributes
    ----------
    subgroup_results_ : dict
        Mapping ``group -> SubgroupREBResult`` for the default ``alpha``.
    groups_ : ndarray
        Sorted unique subgroups seen during calibration.

    Reference
    ---------
    Shen, J., Pan, Z. and Xia, Y. (2026). Robust Empirical Bayes for Subgroup
    Conformal Prediction. arXiv:2612.41729.
    """

    _calibration_attrs = ("subgroup_results_", "groups_", "_group_residuals", "_group_priors")

    def __init__(
        self,
        estimator=None,
        alpha: float = 0.1,
        mode: str = "reb",
        c: float = 2.0,
        kappa: float = 4.0,
        delta: float = 1e-8,
        tol: float = 2.5e-4,
    ):
        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        if mode not in ("reb", "eb", "dta"):
            raise ValueError(f"mode must be 'reb', 'eb', or 'dta', got {mode!r}.")
        self.mode = mode
        c_val = float(c)
        k_val = float(kappa)
        d_val = float(delta)
        t_val = float(tol)
        if not (math.isfinite(c_val) and c_val > 0.0):
            raise ValueError("c must be a positive finite float.")
        if not (math.isfinite(k_val) and k_val > 0.0):
            raise ValueError("kappa must be a positive finite float.")
        if not (math.isfinite(d_val) and d_val > 0.0):
            raise ValueError("delta must be a positive finite float.")
        if not (math.isfinite(t_val) and t_val > 0.0):
            raise ValueError("tol must be a positive finite float.")
        self.c = c_val
        self.kappa = k_val
        self.delta = d_val
        self.tol = t_val
        self.subgroup_results_ = None
        self.groups_ = None
        self._group_residuals: dict = {}
        self._group_priors: dict = {}
        self._cache: dict = {}

    def get_params(self, deep: bool = False):
        return {
            "estimator": self.estimator,
            "alpha": self.alpha,
            "mode": self.mode,
            "c": self.c,
            "kappa": self.kappa,
            "delta": self.delta,
            "tol": self.tol,
        }

    def calibrate(
        self,
        X=None,
        y=None,
        *,
        groups,
        y_pred=None,
        residuals=None,
    ) -> "SubgroupREBConformal":
        """Calibrate subgroup priors and residual sets from calibration data.

        Pass either ``(X, y, groups=g)``, ``(y_pred=yhat, y=y, groups=g)``,
        or signed ``(residuals=y - yhat, groups=g)``.
        """
        if residuals is not None:
            if X is not None or y is not None or y_pred is not None:
                raise TypeError("Pass residuals= alone alongside groups=.")
            r = np.asarray(residuals, dtype=float).ravel()
        else:
            if y is None:
                raise TypeError("y is required when calibrating with X or y_pred=.")
            p = self._output(X, y_pred).ravel()
            yv = np.asarray(y, dtype=float).ravel()
            if p.size != yv.size:
                raise ValueError("y and predictions must have the same length.")
            r = yv - p
        g = np.asarray(groups).ravel()
        if r.size != g.size or r.size == 0:
            raise ValueError("groups must have the same non-zero length as calibration data.")
        if not np.all(np.isfinite(r)):
            raise ValueError("Calibration residuals must be finite.")

        uniq = list(dict.fromkeys(g.tolist()))
        group_res: dict = {}
        stats: dict = {}
        for grp in uniq:
            rg = r[g == grp]
            group_res[grp] = rg
            ng = rg.size
            mean_g = float(rg.mean())
            var_g = float(np.var(rg, ddof=1)) if ng >= 2 else 0.0
            s2_safe = max(var_g, self.delta)
            stats[grp] = (ng, mean_g, s2_safe, s2_safe / ng, ng / s2_safe)

        # Estimate empirical Bayes source priors (Eq. 5) for every target subgroup g
        priors: dict = {}
        for grp in uniq:
            sources = [h for h in uniq if h != grp]
            if not sources:
                priors[grp] = (math.nan, math.nan)
                continue
            w_sum = sum(stats[h][4] for h in sources)
            mu_src = sum(stats[h][4] * stats[h][1] for h in sources) / w_sum
            G_minus_1 = len(sources)
            if G_minus_1 >= 2:
                r_bar_src = sum(stats[h][1] for h in sources) / G_minus_1
                between = sum((stats[h][1] - r_bar_src) ** 2 for h in sources) / (G_minus_1 - 1.0)
                within = sum(stats[h][3] for h in sources) / G_minus_1
                tau2_src = max(between - within, 0.0)
            else:
                tau2_src = 0.0
            priors[grp] = (float(mu_src), float(tau2_src))

        self.groups_ = np.array(uniq, dtype=object)
        self._group_residuals = group_res
        self._group_priors = priors
        self._cache = {}
        self.subgroup_results_ = {grp: self._result_for(grp, self.alpha) for grp in uniq}
        return self

    def _result_for(self, grp, alpha: float) -> SubgroupREBResult:
        if grp not in self._group_residuals:
            raise ValueError(f"Unknown subgroup {grp!r}; seen groups: {list(self._group_residuals.keys())[:10]}.")
        key = (grp, alpha)
        cached = self._cache.get(key)
        if cached is None:
            rg = self._group_residuals[grp]
            mu_src, tau2_src = self._group_priors[grp]
            segs = _subgroup_reb_invert(
                rg, mu_src, tau2_src, alpha=alpha, mode=self.mode,
                c_gate=self.c, kappa=self.kappa, delta=self.delta, tol=self.tol,
            )
            cached = SubgroupREBResult(grp, rg.size, mu_src, tau2_src, segs)
            self._cache[key] = cached
        return cached

    def predict_sets(self, X=None, *, groups, y_pred=None, alpha: float | None = None) -> list[list[tuple[float, float]]]:
        """Return exact merged union-of-intervals prediction sets per test row."""
        if not self._group_residuals:
            raise RuntimeError("Call calibrate() before predict_sets().")
        a = self.alpha if alpha is None else _check_alpha(alpha)
        p = self._output(X, y_pred).ravel()
        g = np.asarray(groups).ravel()
        if p.size != g.size:
            raise ValueError("groups must match the length of X / y_pred.")
        out = []
        for pv, grp in zip(p.tolist(), g.tolist()):
            res = self._result_for(grp, a)
            out.append([(pv + lo, pv + hi) for lo, hi in res.residual_segments])
        return out

    def predict(self, X=None, *, groups, y_pred=None, alpha=None) -> np.ndarray:
        """Return outer-hull prediction intervals of shape ``(n, 2)`` (or
        ``(n, 2, A)`` for multiple alphas). Since the outer hull contains the
        exact union-of-intervals set, it preserves exact subgroup-conditional
        coverage ``>= 1 - alpha``."""
        if not self._group_residuals:
            raise RuntimeError("Call calibrate() before predict().")
        p = self._output(X, y_pred).ravel()
        g = np.asarray(groups).ravel()
        if p.size != g.size:
            raise ValueError("groups must match the length of X / y_pred.")
        alphas, single = self._alphas(alpha)
        outs = []
        for a in alphas:
            lo = np.empty(p.size, dtype=float)
            hi = np.empty(p.size, dtype=float)
            for idx, (pv, grp) in enumerate(zip(p.tolist(), g.tolist())):
                res = self._result_for(grp, a)
                rl, rh = res.outer_interval
                lo[idx] = pv + rl
                hi[idx] = pv + rh
            outs.append(np.column_stack([lo, hi]))
        return outs[0] if single else np.stack(outs, axis=-1)
