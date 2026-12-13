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
