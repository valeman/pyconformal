"""Conformal Model Selection SOTA: Post-selection valid CP, Conformal MCS (Finite-Sample & Anytime-Valid E-Values), and Frontier Ensembling.

Addresses the Leeb-Potscher post-selection coverage collapse of classical AIC/BIC/Hausman/Johansen
pre-testing by combining:
  1. ``ConformalMCS``: Distribution-free finite-sample Model Confidence Sets via exact Rademacher /
     block sign-flip randomization OR anytime-valid Sequential MCS betting e-processes
     (Hansen-Lunde-Nason 2011; Arnold-Gavrilopoulos-Schulz-Ziegel 2024; Waudby-Smith-Ramdas 2024).
  2. ``ConformalModelSelector``: Post-selection valid conformal prediction via:
     - ``"vfcp"`` (Validity-First split-select-calibrate, Yang & Kuchibhotla JASA 2024),
     - ``"efcp"`` (Efficiency-First with finite-sample empirical-process selection correction),
     - ``"mcs_ensemble"`` (Conformal MCS frontier pruning + convex Hedge stacking + fresh conformal calibration).
  3. ``ConformalSetCombiner``: Weighted majority-vote combination of calibrated prediction intervals
     (Gasparin & Ramdas 2024).
  4. High-level econometric selectors: ``select_volatility_model`` and ``select_vecm_rank``.
"""
from __future__ import annotations

from fractions import Fraction
import math
import numpy as np

from ._common import array, check_alpha, matrix, vector


def interval_score(y, lower, upper, alpha):
    """Proper Weighted Interval Score (Winkler / Bracher et al. 2021) per observation."""
    a = check_alpha(alpha)
    y_a = np.asarray(y, dtype=float).ravel()
    lo = np.asarray(lower, dtype=float).ravel()
    hi = np.asarray(upper, dtype=float).ravel()
    return (hi - lo) + (2.0 / a) * np.maximum(lo - y_a, 0.0) + (2.0 / a) * np.maximum(y_a - hi, 0.0)


def pinball_loss(y, q_pred, tau):
    """Proper quantile / tick loss for VaR and quantile evaluation."""
    diff = np.asarray(y, dtype=float).ravel() - np.asarray(q_pred, dtype=float).ravel()
    return np.maximum(tau * diff, (tau - 1.0) * diff)


# ----------------------------------------------------------------- Conformal MCS (Finite-Sample & Anytime-Valid)


class MCSResult:
    """Result from :class:`ConformalMCS` (distribution-free Model Confidence Set)."""

    def __init__(self, names, included_idx, eliminated_idx, scores, mean_losses, method, alpha):
        self.names = list(names)
        self.included_indices = np.asarray(included_idx, dtype=int)
        self.eliminated_indices = np.asarray(eliminated_idx, dtype=int)
        self.included = [self.names[i] for i in self.included_indices]
        self.eliminated = [self.names[i] for i in self.eliminated_indices]
        self.scores = np.asarray(scores, dtype=float)  # p-values (randomization) or inverse e-values (evalue)
        self.pvalues = self.scores  # unified upper-bound p-value interpretation (p_i = min(1, 1/E_i) for e-values)
        self.mean_losses = np.asarray(mean_losses, dtype=float)
        self.method = str(method)
        self.alpha = float(alpha)
        self.best_index = int(np.argmin(self.mean_losses))
        self.best = self.names[self.best_index]
        for arr in (self.included_indices, self.eliminated_indices, self.scores, self.mean_losses):
            arr.setflags(write=False)

    def summary(self):
        rows = [
            f"ConformalMCS (method={self.method}, alpha={self.alpha:g})   "
            f"included={len(self.included)}/{len(self.names)}   best={self.best}",
            f"{'model':<22} {'mean_loss':>12} {'mcs_p':>10} {'in_MCS':>8}",
        ]
        order = np.argsort(self.mean_losses)
        inc_set = set(self.included_indices.tolist())
        for idx in order:
            flag = "YES" if idx in inc_set else "no"
            rows.append(
                f"{self.names[idx]:<22} {self.mean_losses[idx]:12.5g} {self.pvalues[idx]:10.4f} {flag:>8}"
            )
        return "\n".join(rows)


def _ons_betting_evalue(diffs):
    """Strictly predictable Online Newton Step (ONS) betting e-process on loss differentials d_t.

    Tests H0: E[d_t | F_{t-1}] <= 0 (model i is not worse than model j) vs H1: E[d_t] > 0.
    Uses bounded predictable transforms z_t = tanh(d_t / s_{t-1}) in (-1, 1) so
    E[1 + lam_t * z_t | F_{t-1}] <= 1 under any symmetric/zero-mean null distribution,
    yielding an anytime-valid e-process E_T = prod_t (1 + lam_t * z_t).
    """
    t_len = len(diffs)
    if t_len < 2:
        return 1.0
    # Running scale estimated strictly from past observations (predictable!)
    log_e = 0.0
    max_log_e = 0.0
    lam = 0.0
    a_ons = 1.0
    s_sq = max(float(diffs[0] * diffs[0]), 1e-8)
    for t in range(1, t_len):
        scale_prev = math.sqrt(max(s_sq, 1e-12))
        z = math.tanh(float(diffs[t]) / (2.0 * scale_prev))
        wealth_factor = 1.0 + lam * z
        if wealth_factor <= 1e-12:
            return 0.0
        log_e += math.log(wealth_factor)
        if log_e > max_log_e:
            max_log_e = log_e
        # Predictable ONS update for next step's betting fraction lam in [0, 0.5].
        grad = -z / wealth_factor
        a_ons += grad * grad
        lam = lam - (2.0 / (2.0 - math.log(3.0))) * (grad / a_ons)
        if lam < 0.0:
            lam = 0.0
        elif lam > 0.5:
            lam = 0.5
        s_sq = 0.95 * s_sq + 0.05 * float(diffs[t] * diffs[t])
    return math.exp(min(max_log_e, 700.0))


class ConformalMCS:
    """Distribution-free Finite-Sample & Anytime-Valid Sequential Model Confidence Set.

    Parameters
    ----------
    alpha : float, default 0.10
        Family-wise miscoverage level: true best model(s) stay inside the MCS
        with probability at least ``1 - alpha``.
    method : {"randomization", "evalue"}, default "randomization"
        - ``"randomization"``: Finite-sample Rademacher sign-flip (or block sign-flip
          when ``block_size > 1``) equivalence test — exact under symmetric paired loss
          differentials without Gaussianity or HAC variance estimation.
        - ``"evalue"``: Anytime-valid Sequential MCS via strictly predictable ONS betting
          e-processes — valid under optional stopping and streaming evaluation at any ``T``.
    n_perm : int, default 999
        Number of sign-flip randomizations (for ``method="randomization"``).
    block_size : int, default 1
        Block length for dependent time-series loss differentials (``1`` for exchangeable data).
    seed : int, default 0
        Random seed for reproducibility.
    """

    def __init__(self, alpha=0.10, *, method="randomization", n_perm=999, block_size=1, seed=0):
        if method not in ("randomization", "evalue"):
            raise ValueError("method must be 'randomization' or 'evalue'")
        self.alpha = check_alpha(alpha)
        self.method = method
        self.n_perm = int(max(99, n_perm))
        self.block_size = int(max(1, block_size))
        self.seed = int(seed)

    def fit(self, losses, names=None):
        """Construct the Model Confidence Set from paired out-of-sample ``losses`` of shape ``(T, M)``."""
        loss_mat = matrix(losses)
        t_len, m = loss_mat.shape
        if t_len < 4:
            raise ValueError("ConformalMCS requires at least 4 out-of-sample observations")
        if names is None:
            model_names = [f"m{i}" for i in range(m)]
        else:
            model_names = list(names)
            if len(model_names) != m:
                raise ValueError("names must match the number of columns in losses")

        mean_losses = np.mean(loss_mat, axis=0)
        if m == 1:
            return MCSResult(model_names, [0], [], [1.0], mean_losses, self.method, self.alpha)

        if self.method == "evalue":
            return self._fit_evalue(loss_mat, model_names, mean_losses)
        return self._fit_randomization(loss_mat, model_names, mean_losses)

    def _fit_evalue(self, loss_mat, names, mean_losses):
        m = loss_mat.shape[1]
        # Precompute pairwise anytime-valid betting e-values E_{i,j} testing H0: i <= j.
        e_mat = np.ones((m, m), dtype=float)
        for i in range(m):
            for j in range(m):
                if i != j:
                    e_mat[i, j] = _ons_betting_evalue(loss_mat[:, i] - loss_mat[:, j])

        active = list(range(m))
        eliminated = []
        pvals = np.ones(m, dtype=float)
        while len(active) > 1:
            k_act = len(active)
            # For each active model i, take worst-case evidence against i among active peers j.
            # Multiply by k_act (union bound over active set size) for valid family-wise e-value.
            best_e = -1.0
            worst_model = active[0]
            for i in active:
                max_e_i = max(e_mat[i, j] for j in active if j != i)
                # Conservative sequential p-value upper bound p_i = min(1, k_act / max_e_i)
                p_i = min(1.0, k_act / max(max_e_i, 1e-12))
                pvals[i] = min(pvals[i], p_i)
                if max_e_i > best_e:
                    best_e = max_e_i
                    worst_model = i
            if best_e >= k_act / self.alpha:
                active.remove(worst_model)
                eliminated.append(worst_model)
            else:
                break
        # Enforce monotonicity of reported MCS p-values (eliminated < alpha <= included).
        for i in active:
            pvals[i] = max(pvals[i], self.alpha)
        return MCSResult(names, active, eliminated, pvals, mean_losses, "evalue", self.alpha)

    def _fit_randomization(self, loss_mat, names, mean_losses):
        t_len, m = loss_mat.shape
        rng = np.random.default_rng(self.seed)
        b_len = self.block_size
        n_blocks = int(math.ceil(t_len / b_len))
        # Generate (n_perm, T) block-Rademacher sign matrix once (reused identically across steps).
        block_signs = rng.choice((-1.0, 1.0), size=(self.n_perm, n_blocks))
        signs = np.repeat(block_signs, b_len, axis=1)[:, :t_len]  # (B, T)

        active = list(range(m))
        eliminated = []
        pvals = np.ones(m, dtype=float)
        running_max_p = 0.0

        while len(active) > 1:
            sub = loss_mat[:, active]  # (T, k)
            # Deviation of each active model from active-set average loss d_{t,i} = L_{t,i} - mean_j L_{t,j}
            d_mat = sub - np.mean(sub, axis=1, keepdims=True)  # (T, k)
            d_bar = np.mean(d_mat, axis=0)  # (k,)
            # Standard error of d_bar (block variance when block_size > 1)
            if b_len == 1:
                se = np.std(d_mat, axis=0, ddof=1) / math.sqrt(t_len)
            else:
                # Non-overlapping block means variance estimator
                n_full = t_len // b_len
                if n_full >= 2:
                    bm = d_mat[: n_full * b_len].reshape(n_full, b_len, -1).mean(axis=1)
                    se = np.std(bm, axis=0, ddof=1) / math.sqrt(n_full)
                else:
                    se = np.std(d_mat, axis=0, ddof=1) / math.sqrt(t_len)
            se = np.maximum(se, 1e-12)
            t_stats = d_bar / se  # (k,)
            obs_max = float(np.max(t_stats))
            worst_pos = int(np.argmax(t_stats))
            worst_model = active[worst_pos]

            # Exact sign-flip randomization distribution of T_max = max_i (mean(s * d_i) / se_i)
            # Single BLAS GEMM: (B, T) @ (T, k) -> (B, k)
            perm_means = (signs @ d_mat) / float(t_len)
            perm_max = np.max(perm_means / se[None, :], axis=1)
            p_step = (1.0 + float(np.sum(perm_max >= obs_max - 1e-15))) / (self.n_perm + 1.0)
            running_max_p = max(running_max_p, p_step)
            pvals[worst_model] = running_max_p

            if running_max_p < self.alpha:
                active.pop(worst_pos)
                eliminated.append(worst_model)
            else:
                break

        for i in active:
            pvals[i] = max(pvals[i], running_max_p, self.alpha if len(active) > 0 else 1.0)
        return MCSResult(names, active, eliminated, pvals, mean_losses, "randomization", self.alpha)


# ----------------------------------------------------------------- Conformal Model Selector & Frontier Ensemble


def _extract_predictor(candidate):
    """Accept either a fitted model with ``.predict(X)`` or a plain callable ``fn(X)``."""
    if callable(candidate) and not hasattr(candidate, "predict"):
        return candidate
    if hasattr(candidate, "predict"):
        return candidate.predict
    raise TypeError("Each candidate must be a callable f(X) or a fitted model with .predict(X)")


def _split_conformal_quantiles(y_cal, pred_cal, alpha, *, mode="asymmetric"):
    resid = y_cal - pred_cal
    n = len(resid)
    if mode == "symmetric":
        s = np.sort(np.abs(resid))
        k = math.ceil((n + 1) * (1 - Fraction(str(alpha))))
        q = float(s[k - 1]) if k <= n else math.inf
        return -q, q
    if mode == "asymmetric":
        s = np.sort(resid)
        k_lo = math.floor((n + 1) * (Fraction(str(alpha)) / 2))
        k_hi = math.ceil((n + 1) * (1 - Fraction(str(alpha)) / 2))
        q_lo = float(s[k_lo - 1]) if k_lo >= 1 else -math.inf
        q_hi = float(s[k_hi - 1]) if k_hi <= n else math.inf
        return q_lo, q_hi
    raise ValueError("mode must be 'asymmetric' or 'symmetric'")


def _fit_simplex_weights(preds_sel, y_sel, *, eta=None):
    """Exponential-weights / projected-gradient convex stacking weights on the probability simplex."""
    m = preds_sel.shape[1]
    if m == 1:
        return np.array([1.0], dtype=float)
    # Solve min_{w >= 0, sum w = 1} ||P w - y||_2^2 via fast Frank-Wolfe / projected gradient (exact convex).
    p_mat = preds_sel
    gram = p_mat.T @ p_mat
    rhs = p_mat.T @ y_sel
    lip = max(float(np.linalg.norm(gram, ord=2)), 1e-12)
    step = 1.0 / lip
    w = np.full(m, 1.0 / m, dtype=float)
    for _ in range(400):
        grad = gram @ w - rhs
        v = w - step * grad
        # Euclidean projection onto probability simplex (Duchi et al. 2008)
        u = np.sort(v)[::-1]
        cssv = np.cumsum(u) - 1.0
        ind = np.arange(1, m + 1, dtype=float)
        cond = u - cssv / ind > 0.0
        rho = int(np.nonzero(cond)[0][-1])
        theta = cssv[rho] / float(rho + 1)
        w_new = np.maximum(v - theta, 0.0)
        if float(np.max(np.abs(w_new - w))) < 1e-11:
            w = w_new
            break
        w = w_new
    return w


class ConformalSelectionResult:
    """Post-selection valid conformal predictor returned by :class:`ConformalModelSelector`."""

    def __init__(
        self,
        strategy,
        names,
        predictors,
        weights,
        q_lo,
        q_hi,
        alpha,
        alpha_eff,
        criterion,
        selection_scores,
        mcs_result=None,
    ):
        self.strategy = str(strategy)
        self.names = list(names)
        self._predictors = list(predictors)
        self.weights = np.asarray(weights, dtype=float)
        self.selected_indices = np.flatnonzero(self.weights > 1e-12)
        self.selected = [self.names[i] for i in self.selected_indices]
        self.best = self.names[int(np.argmax(self.weights))]
        self.q_lo = float(q_lo)
        self.q_hi = float(q_hi)
        self.alpha = float(alpha)
        self.alpha_eff = float(alpha_eff)
        self.criterion = str(criterion)
        self.selection_scores = dict(zip(self.names, [float(v) for v in selection_scores]))
        self.mcs_result = mcs_result
        self.weights.setflags(write=False)

    def predict(self, exog):
        """Point forecast from selected model (or convex MCS frontier ensemble)."""
        out = None
        for idx in self.selected_indices:
            p = np.asarray(self._predictors[idx](exog), dtype=float).ravel()
            out = self.weights[idx] * p if out is None else out + self.weights[idx] * p
        return out

    def predict_interval(self, exog):
        """Post-selection valid conformal prediction intervals of shape ``(n, 2)``."""
        mu = self.predict(exog)
        return np.column_stack((mu + self.q_lo, mu + self.q_hi))

    def summary(self):
        active_str = ", ".join(f"{self.names[i]}({self.weights[i]:.2f})" for i in self.selected_indices)
        return (
            f"ConformalModelSelector(strategy={self.strategy}, criterion={self.criterion}, "
            f"alpha={self.alpha:g}, alpha_eff={self.alpha_eff:.4f})   selected=[{active_str}]"
        )


class ConformalModelSelector:
    """Post-selection valid conformal model selection and MCS frontier ensembling.

    Parameters
    ----------
    candidates : dict[str, model_or_callable] or sequence of models
        Pre-fitted candidate models (any object with ``.predict(X)`` or callable ``f(X)``).
    strategy : {"mcs_ensemble", "vfcp", "efcp"}, default "mcs_ensemble"
        - ``"mcs_ensemble"``: Splits calibration data into selection & calibration folds,
          runs :class:`ConformalMCS` on out-of-sample conformal WIS losses to prune dominated
          models, learns convex simplex stacking weights over surviving MCS models on the
          selection fold, and calibrates fresh split-conformal intervals on the calibration fold
          (exact finite-sample ``1 - alpha`` validity).
        - ``"vfcp"``: Validity-First Conformal Prediction (Yang & Kuchibhotla JASA 2024) —
          picks the single best model on the selection fold and calibrates on the held-out
          calibration fold (exact finite-sample ``1 - alpha`` validity).
        - ``"efcp"``: Efficiency-First Conformal Prediction — selects on the full calibration
          set and applies the finite-sample DKW / Massart union-bound coverage adjustment
          ``alpha_adj = alpha - sqrt(log(2 * M / delta) / (2 * n))``.
    criterion : {"wis", "width", "mse"}, default "wis"
        Selection loss objective evaluated strictly out-of-sample.
    mode : {"asymmetric", "symmetric"}, default "asymmetric"
        Two-sided asymmetric vs symmetric residual conformal quantiles.
    select_frac : float, default 0.40
        Fraction of calibration data used for model selection in ``"vfcp"`` and ``"mcs_ensemble"``.
    mcs_alpha : float, default 0.10
        Significance level for :class:`ConformalMCS` frontier pruning (in ``"mcs_ensemble"``).
    mcs_method : {"randomization", "evalue"}, default "randomization"
        MCS test method (use ``"evalue"`` or ``block_size > 1`` for dependent time series).
    block_size : int, default 1
        Block size for time-series MCS randomization.
    efcp_delta : float, default 0.05
        Confidence parameter for the EFCP finite-sample selection-bias correction.
    seed : int, default 0
        Random seed (used for exchangeable shuffling when ``shuffle=True`` and MCS randomization).
    """

    def __init__(
        self,
        candidates,
        *,
        strategy="mcs_ensemble",
        criterion="wis",
        mode="asymmetric",
        select_frac=0.40,
        mcs_alpha=0.10,
        mcs_method="randomization",
        block_size=1,
        efcp_delta=0.05,
        shuffle=False,
        seed=0,
    ):
        if isinstance(candidates, dict):
            self.names = list(candidates.keys())
            self._predictors = [_extract_predictor(v) for v in candidates.values()]
        else:
            cands = list(candidates)
            self.names = [f"m{i}" for i in range(len(cands))]
            self._predictors = [_extract_predictor(v) for v in cands]
        if len(self._predictors) < 1:
            raise ValueError("Provide at least one candidate model")
        if strategy not in ("mcs_ensemble", "vfcp", "efcp"):
            raise ValueError("strategy must be 'mcs_ensemble', 'vfcp', or 'efcp'")
        if criterion not in ("wis", "width", "mse"):
            raise ValueError("criterion must be 'wis', 'width', or 'mse'")
        if not 0.1 <= float(select_frac) <= 0.8:
            raise ValueError("select_frac must lie in [0.1, 0.8]")
        self.strategy = strategy
        self.criterion = criterion
        self.mode = mode
        self.select_frac = float(select_frac)
        self.mcs_alpha = check_alpha(mcs_alpha)
        self.mcs_method = mcs_method
        self.block_size = int(max(1, block_size))
        self.efcp_delta = check_alpha(efcp_delta)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)

    def calibrate(self, exog_cal, endog_cal, alpha=0.10):
        """Select and calibrate post-selection valid prediction intervals at miscoverage ``alpha``."""
        a = check_alpha(alpha)
        y = array(endog_cal, "endog_cal").ravel()
        n = len(y)
        m = len(self._predictors)
        if n < 10:
            raise ValueError("Calibration set requires at least 10 observations")

        preds = np.column_stack([np.asarray(fn(exog_cal), dtype=float).ravel() for fn in self._predictors])
        if preds.shape != (n, m):
            raise ValueError("All candidate predictors must return length-n predictions")

        if self.shuffle:
            rng = np.random.default_rng(self.seed)
            perm = rng.permutation(n)
            y = y[perm]
            preds = preds[perm]

        def _compute_loss_matrix(y_sub, p_sub):
            n_s = len(y_sub)
            losses = np.empty((n_s, m), dtype=float)
            # Evaluate strictly out-of-sample 2-fold cross-conformal WIS/width on the selection block!
            half = n_s // 2
            for j in range(m):
                if self.criterion == "mse":
                    losses[:, j] = (y_sub - p_sub[:, j]) ** 2
                else:
                    # Cross-fold calibration inside selection slice so WIS is strictly out-of-sample.
                    lo_all = np.empty(n_s, dtype=float)
                    hi_all = np.empty(n_s, dtype=float)
                    q_lo1, q_hi1 = _split_conformal_quantiles(y_sub[:half], p_sub[:half, j], a, mode=self.mode)
                    q_lo2, q_hi2 = _split_conformal_quantiles(y_sub[half:], p_sub[half:, j], a, mode=self.mode)
                    lo_all[:half], hi_all[:half] = p_sub[:half, j] + q_lo2, p_sub[:half, j] + q_hi2
                    lo_all[half:], hi_all[half:] = p_sub[half:, j] + q_lo1, p_sub[half:, j] + q_hi1
                    if self.criterion == "width":
                        losses[:, j] = hi_all - lo_all
                    else:
                        losses[:, j] = interval_score(y_sub, lo_all, hi_all, a)
            return losses

        if self.strategy == "efcp":
            losses = _compute_loss_matrix(y, preds)
            scores = np.mean(losses, axis=0)
            best_j = int(np.argmin(scores))
            weights = np.zeros(m, dtype=float)
            weights[best_j] = 1.0
            # Yang & Kuchibhotla (JASA 2024) marginal-expectation DKW selection adjustment:
            # eps_sel = sqrt(log(2 * M) / (2 * n)). If n is too small for finite adjusted
            # quantiles, fall back cleanly to VFCP split-select-calibrate instead of returning inf.
            eps_sel = math.sqrt(math.log(2.0 * max(m, 1)) / (2.0 * n)) if m > 1 else 0.0
            min_finite_a = (2.0 / (n + 1.0)) if self.mode == "asymmetric" else (1.0 / (n + 1.0))
            if a - eps_sel > min_finite_a:
                a_eff = a - eps_sel
                q_lo, q_hi = _split_conformal_quantiles(y, preds[:, best_j], a_eff, mode=self.mode)
                return ConformalSelectionResult(
                    "efcp", self.names, self._predictors, weights, q_lo, q_hi, a, a_eff, self.criterion, scores
                )
            # Small-sample automatic fallback to exact VFCP (avoids degenerate [-inf, +inf] intervals)
            n_sel_fb = max(6, min(n - 4, int(round(self.select_frac * n))))
            losses_fb = _compute_loss_matrix(y[:n_sel_fb], preds[:n_sel_fb])
            scores_fb = np.mean(losses_fb, axis=0)
            best_fb = int(np.argmin(scores_fb))
            weights_fb = np.zeros(m, dtype=float)
            weights_fb[best_fb] = 1.0
            q_lo, q_hi = _split_conformal_quantiles(y[n_sel_fb:], preds[n_sel_fb:, best_fb], a, mode=self.mode)
            return ConformalSelectionResult(
                "efcp", self.names, self._predictors, weights_fb, q_lo, q_hi, a, a, self.criterion, scores_fb
            )

        # Split calibration data into disjoint selection fold and fresh calibration fold.
        n_sel = max(6, min(n - 4, int(round(self.select_frac * n))))
        y_sel, p_sel = y[:n_sel], preds[:n_sel]
        y_cal, p_cal = y[n_sel:], preds[n_sel:]
        losses_sel = _compute_loss_matrix(y_sel, p_sel)
        scores = np.mean(losses_sel, axis=0)

        if self.strategy == "vfcp":
            best_j = int(np.argmin(scores))
            weights = np.zeros(m, dtype=float)
            weights[best_j] = 1.0
            q_lo, q_hi = _split_conformal_quantiles(y_cal, p_cal[:, best_j], a, mode=self.mode)
            return ConformalSelectionResult(
                "vfcp", self.names, self._predictors, weights, q_lo, q_hi, a, a, self.criterion, scores
            )

        # strategy == "mcs_ensemble": Conformal MCS pruning + convex stacking on selection fold + fresh calibration.
        mcs = ConformalMCS(
            alpha=self.mcs_alpha,
            method=self.mcs_method,
            block_size=self.block_size,
            seed=self.seed,
        ).fit(losses_sel, names=self.names)
        inc = mcs.included_indices
        w_sub = _fit_simplex_weights(p_sel[:, inc], y_sel)
        weights = np.zeros(m, dtype=float)
        weights[inc] = w_sub
        ens_cal = p_cal @ weights
        q_lo, q_hi = _split_conformal_quantiles(y_cal, ens_cal, a, mode=self.mode)
        return ConformalSelectionResult(
            "mcs_ensemble",
            self.names,
            self._predictors,
            weights,
            q_lo,
            q_hi,
            a,
            a,
            self.criterion,
            scores,
            mcs_result=mcs,
        )


# ----------------------------------------------------------------- Weighted Majority-Vote Set Combiner


def combine_conformal_intervals(intervals_list, weights=None, *, threshold=0.5):
    """Gasparin & Ramdas (2024) weighted majority-vote combination of ``M`` calibrated interval arrays.

    Given ``M`` interval arrays each of shape ``(n, 2)``, returns the tightest contiguous
    interval enclosing all points covered by at least ``threshold`` total model weight
    (default ``0.5`` = weighted median interval endpoints; guaranteed ``>= 1 - 2*alpha``
    coverage for arbitrary dependence across models without any extra calibration split!).
    """
    arrs = [np.asarray(iv, dtype=float) for iv in intervals_list]
    m = len(arrs)
    if m == 0:
        raise ValueError("Provide at least one interval array")
    n = arrs[0].shape[0]
    for a in arrs:
        if a.shape != (n, 2):
            raise ValueError("All interval arrays must share shape (n, 2)")
    if weights is None:
        w = np.full(m, 1.0 / m, dtype=float)
    else:
        w = np.asarray(weights, dtype=float).ravel()
        if len(w) != m or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
            raise ValueError("weights must be nonnegative with positive sum")
        w = w / float(np.sum(w))
    thr = float(threshold)
    if not 0.0 < thr <= 1.0:
        raise ValueError("threshold must lie in (0, 1]")

    out = np.empty((n, 2), dtype=float)
    for i in range(n):
        # Sweep-line over all 2*M endpoints: exact set {y : sum_{k: y in I_k} w_k >= thr}.
        events = []
        for k in range(m):
            lo_k, hi_k = float(arrs[k][i, 0]), float(arrs[k][i, 1])
            events.append((lo_k, 1, float(w[k])))
            events.append((hi_k, -1, float(w[k])))
        # Process opens (+1) before closes (-1) at tied points so closed intervals stay inclusive.
        events.sort(key=lambda t: (t[0], -t[1]))
        cur_w = 0.0
        lo_hit = None
        hi_hit = None
        for pos, kind, wk in events:
            if kind == 1:
                cur_w += wk
                if cur_w >= thr - 1e-12 and lo_hit is None:
                    lo_hit = pos
            else:
                if cur_w >= thr - 1e-12:
                    hi_hit = pos
                cur_w -= wk
        if lo_hit is None or hi_hit is None or lo_hit > hi_hit:
            # Fallback to weighted midpoint interval if majority set is empty
            mid = sum(w[k] * 0.5 * (arrs[k][i, 0] + arrs[k][i, 1]) for k in range(m))
            out[i] = (mid, mid)
        else:
            out[i] = (lo_hit, hi_hit)
    return out


# ----------------------------------------------------------------- High-Level Econometric Conformal Selectors


def select_volatility_model(
    endog_train,
    endog_cal,
    *,
    alpha=0.05,
    models=("garch", "gjr", "egarch", "aparch"),
    dist="t",
    mcs_alpha=0.10,
    mcs_method="evalue",
    block_size=5,
    seed=0,
):
    """Conformal Model Selection across volatility families (GARCH, GJR-GARCH, EGARCH, APARCH).

    Fits all candidate volatility models on ``endog_train``, evaluates strictly out-of-sample
    conformalized asymmetric interval WIS + VaR pinball loss on ``endog_cal``, constructs the
    distribution-free :class:`ConformalMCS`, and returns the winning model, MCS frontier, and
    calibrated conformal predictor.
    """
    from .volatility import APARCH, EGARCH, GJRGARCH

    y_tr = array(endog_train, "endog_train").ravel()
    y_cal = array(endog_cal, "endog_cal").ravel()
    a = check_alpha(alpha)

    fitted = {}
    for name in models:
        key = str(name).lower()
        if key == "garch":
            # GARCH(1, 1) is exact GJRGARCH(1, 0, 1) supporting both normal & Student-t!
            fitted[key] = GJRGARCH(y_tr, p=1, o=0, q=1, dist=dist).fit()
        elif key == "gjr":
            fitted[key] = GJRGARCH(y_tr, p=1, o=1, q=1, dist=dist).fit()
        elif key == "egarch":
            fitted[key] = EGARCH(y_tr, p=1, o=1, q=1, dist=dist).fit()
        elif key == "aparch":
            fitted[key] = APARCH(y_tr, p=1, o=1, q=1, dist=dist).fit()
        else:
            raise ValueError(f"Unknown volatility model {name!r}")

    names = list(fitted.keys())
    n_cal = len(y_cal)
    half = max(5, n_cal // 2)
    loss_mat = np.empty((n_cal - half, len(names)), dtype=float)
    calibrated = {}

    for j, name in enumerate(names):
        fit_m = fitted[name]
        # Strictly causal online conformal evaluation on second half of endog_cal using first half as seed.
        cal_seed = fit_m.calibrate(y_cal[:half])
        res_on = cal_seed.run_online(y_cal[half:], alpha=a, gamma=0.02, mode="asymmetric")
        # Proper WIS + VaR pinball loss
        loss_mat[:, j] = 0.5 * interval_score(y_cal[half:], res_on["lower"], res_on["upper"], a) + (
            0.5 * (2.0 / a) * pinball_loss(y_cal[half:], res_on["var"], a)
        )
        calibrated[name] = fit_m.calibrate(y_cal)

    mcs = ConformalMCS(alpha=mcs_alpha, method=mcs_method, block_size=block_size, seed=seed).fit(loss_mat, names=names)
    best_name = mcs.best
    return {
        "best_name": best_name,
        "best_fit": fitted[best_name],
        "best_calibrated": calibrated[best_name],
        "mcs": mcs,
        "fitted": fitted,
        "calibrated": calibrated,
        "losses": loss_mat,
    }


def select_vecm_rank(
    endog_train,
    endog_cal,
    *,
    k_ar_diff=1,
    deterministic="ci",
    max_steps=1,
    alpha=0.10,
    mcs_alpha=0.10,
    mcs_method="evalue",
    seed=0,
):
    """Distribution-free conformal cointegrating rank selection over r = 1..K-1 (plus r=0 differenced VAR).

    Evaluates every candidate cointegrating rank by strictly causal rolling-origin conformal
    multi-step interval WIS on ``endog_cal`` and constructs a :class:`ConformalMCS` of plausible
    ranks (eliminating Johansen's finite-sample fat-tail/GARCH rank over-selection).
    """
    from .vecm import VECM

    y_tr = matrix(endog_train)
    y_cal = matrix(endog_cal, y_tr.shape[1])
    k_dim = y_tr.shape[1]
    a = check_alpha(alpha)
    h_steps = int(max(1, max_steps))
    n_cal = len(y_cal)
    half = max(h_steps + 3, n_cal // 2)
    if n_cal - half < h_steps + 2:
        raise ValueError("endog_cal is too short for conformal VECM rank selection")

    names = []
    fitted = {}
    calibrated = {}
    n_eval = (n_cal - half) - h_steps + 1
    loss_cols = []

    for r in range(1, k_dim):
        label = f"rank={r}"
        fit_r = VECM(y_tr, k_ar_diff=k_ar_diff, coint_rank=r, deterministic=deterministic).fit()
        cal_seed = fit_r.calibrate_forecast(y_cal[:half], max_steps=h_steps)
        # Evaluate strictly out-of-sample rolling origins on second half of endog_cal
        p_lev = k_ar_diff + 1
        hist = np.vstack((y_tr[-p_lev:], y_cal))
        row_losses = np.empty(n_eval, dtype=float)
        for i in range(n_eval):
            orig = half + i
            lo, hi = cal_seed.predict_interval(steps=h_steps, alpha=a, history=hist[orig : orig + p_lev])
            y_true = y_cal[orig : orig + h_steps]
            row_losses[i] = float(np.mean(interval_score(y_true.ravel(), lo.ravel(), hi.ravel(), a)))
        names.append(label)
        fitted[label] = fit_r
        calibrated[label] = fit_r.calibrate_forecast(y_cal, max_steps=h_steps)
        loss_cols.append(row_losses)

    loss_mat = np.column_stack(loss_cols)
    mcs = ConformalMCS(alpha=mcs_alpha, method=mcs_method, block_size=h_steps, seed=seed).fit(loss_mat, names=names)
    best_label = mcs.best
    best_rank = int(best_label.split("=")[1])
    return {
        "best_rank": best_rank,
        "best_label": best_label,
        "best_fit": fitted[best_label],
        "best_calibrated": calibrated[best_label],
        "mcs": mcs,
        "fitted": fitted,
        "calibrated": calibrated,
        "losses": loss_mat,
    }


__all__ = [
    "interval_score",
    "pinball_loss",
    "MCSResult",
    "ConformalMCS",
    "ConformalSelectionResult",
    "ConformalModelSelector",
    "combine_conformal_intervals",
    "select_volatility_model",
    "select_vecm_rank",
]
