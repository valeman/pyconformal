"""DynaMQ-CQR: Dynamic Adaptive-Scale Multi-Quantile Conformalized Quantile Regression.

Simultaneous, strictly causal online calibration for multi-quantile forecasting
streams under gradual drift, abrupt regime shifts, volatility clustering,
autocorrelated error bursts, and isolated extreme spikes.

Core mechanisms:
  1. Huberized James-Stein SNR-shrunk AR(1) + drift scorecaster (eliminates
     autocorrelated residual streaks while shrinking cleanly to zero on
     white-noise / already-lagged tree forecasters, and stays immune to
     25-sigma isolated spikes).
  2. Scale-aware soft / online Interval-Score-Hedged scaling (blending
     calibration median width, guarded local raw width, and Huberized MAD
     innovation volatility — immune to tree-leaf IQR collapse and exactly
     affine equivariant).
  3. Strictly F_{t-1}-predictable per-level shock-adaptive memory decay and
     ACI gain (preserves the zero-mean martingale property of ACI updates
     while accelerating regime-shift recovery).
  4. Chernozhukov row-wise monotone rearrangement (0.00% quantile crossing).
"""

from __future__ import annotations

import numpy as np

__all__ = ["OnlineMultiQuantileConformalRegressor", "DynaMQCQR"]


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    q = float(np.clip(q, 0.0, 1.0))
    n = values.size
    if n == 0:
        return 0.0
    if q <= 0.0:
        return float(np.min(values))
    if q >= 1.0:
        return float(np.max(values))
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w)
    total = float(cw[-1])
    if total <= 0.0:
        return float(np.quantile(v, q))
    idx = int(np.searchsorted(cw, q * total, side="left"))
    return float(v[min(max(idx, 0), n - 1)])


def _conformal_q(values: np.ndarray, q: float) -> float:
    n = values.size
    if n == 0:
        return 0.0
    q = float(np.clip(q, 0.0, 1.0))
    if q <= 0.0:
        return float(np.min(values))
    if q >= 1.0:
        return float(np.max(values))
    lvl = min(max(np.ceil((n + 1) * q) / n, 0.0), 1.0)
    return float(np.quantile(values, lvl, method="higher"))


class _RobustShrunkScorecaster:
    """Huberized James-Stein SNR-shrunk online AR(1) + drift scorecaster."""

    def __init__(self, ema_alpha: float = 0.05, rls_decay: float = 0.985) -> None:
        self.ema_alpha = float(ema_alpha)
        self.rls_decay = float(rls_decay)
        self.med_ema = 0.0
        self.s_xy = 0.0
        self.s_xx = 1e-12
        self.s_n = 1.0
        self.phi_raw = 0.0
        self.last_e = 0.0
        self.mad_ema = 1.0

    def predict(self) -> float:
        sig_est = max(1.253 * self.mad_ema, 1e-12)
        n_eff = 1.0 / self.ema_alpha
        mean_snr2 = (self.med_ema ** 2) / ((sig_est ** 2) / n_eff + 1e-12)
        w_mean = max(0.0, 1.0 - 2.5 / (mean_snr2 + 1e-12))
        mu_shrunk = w_mean * self.med_ema

        phi_snr2 = (self.phi_raw ** 2) * self.s_n
        w_phi = max(0.0, 1.0 - 3.5 / (phi_snr2 + 1e-12))
        phi_shrunk = w_phi * self.phi_raw

        cap = 3.5 * sig_est
        dev_rob = float(np.clip(self.last_e - mu_shrunk, -cap, cap))
        return mu_shrunk + phi_shrunk * dev_rob

    def update(self, e_t: float) -> float:
        e_hat = self.predict()
        innov = e_t - e_hat
        sig_est = max(1.253 * self.mad_ema, 1e-12)
        cap = 3.5 * sig_est
        e_rob = self.med_ema + float(np.clip(e_t - self.med_ema, -cap, cap))
        d_prev = float(np.clip(self.last_e - self.med_ema, -cap, cap))
        d_curr = e_rob - self.med_ema

        self.s_xy = self.rls_decay * self.s_xy + d_prev * d_curr
        self.s_xx = self.rls_decay * self.s_xx + d_prev * d_prev
        self.s_n = self.rls_decay * self.s_n + 1.0
        if self.s_xx > 1e-12:
            self.phi_raw = float(np.clip(self.s_xy / self.s_xx, -0.25, 0.90))
        self.med_ema = (1.0 - self.ema_alpha) * self.med_ema + self.ema_alpha * e_rob
        abs_rob = min(abs(innov), cap)
        self.mad_ema = 0.93 * self.mad_ema + 0.07 * max(abs_rob, 1e-12)
        self.last_e = e_t
        return innov


class OnlineMultiQuantileConformalRegressor:
    """Dynamic Adaptive-Scale Multi-Quantile CQR (**DynaMQ-CQR**).

    Calibrates a full predictive quantile grid online in a single strictly
    causal pass with zero quantile crossings, exact affine equivariance,
    and spike-resilient adaptation to drift, regime shifts, GARCH volatility
    clustering, and autocorrelated residual bursts.

    Parameters
    ----------
    quantile_levels : sequence of float, default=(0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
        Ascending quantile levels matching the columns of raw quantile forecasts.
        Symmetric pairs ``(tau, 1 - tau)`` are paired automatically.
    mode : {"adaptive", "is_blend", "bounded_pid"}, default="adaptive"
        - ``"adaptive"``: Huberized SNR-shrunk scorecaster + conservative
          additive/width/MAD-vol soft scale + strictly F_{t-1}-predictable
          shock-adaptive decay & ACI gain.
        - ``"is_blend"``: Online Interval-Score Hedge over three scale experts
          (pure additive, soft raw width, robust MAD-vol blend).
        - ``"bounded_pid"``: Ultra-fast O(1)-per-step continuous PID scaled by
          empirical score IQR (zero buffer sorting).
    window : int, default=160
        Rolling buffer length for ``"adaptive"`` and ``"is_blend"`` modes.
    gamma_base : float, default=0.025
        Base ACI learning rate in calm regimes.
    gamma_boost : float, default=0.030
        Maximum additional strictly F_{t-1}-predictable learning-rate boost
        during detected local coverage drift or innovation shocks.
    decay_calm : float, default=0.985
        Exponential memory decay in stationary regimes.
    decay_drop : float, default=0.045
        Maximum decay reduction during detected shifts (strictly F_{t-1}-predictable).
    refresh_every : int, default=2
        Lazy quantile refresh cadence (also refreshes immediately on any
        outer-interval miss). Set to 1 for exact every-step refresh.
    enforce_monotonicity : bool, default=True
        Apply Chernozhukov row-wise monotone rearrangement on every step.
    use_scorecaster : bool, default=True
        Enable the Huberized James-Stein SNR-shrunk AR(1) + drift scorecaster.
    """

    def __init__(
        self,
        quantile_levels: tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95),
        *,
        mode: str = "adaptive",
        window: int = 160,
        gamma_base: float = 0.025,
        gamma_boost: float = 0.030,
        decay_calm: float = 0.985,
        decay_drop: float = 0.045,
        refresh_every: int = 2,
        enforce_monotonicity: bool = True,
        use_scorecaster: bool = True,
    ) -> None:
        if mode not in {"adaptive", "is_blend", "bounded_pid"}:
            raise ValueError(f"mode must be 'adaptive', 'is_blend', or 'bounded_pid'; got {mode!r}")
        if window < 20:
            raise ValueError(f"window must be >= 20; got {window}")
        if refresh_every < 1:
            raise ValueError(f"refresh_every must be >= 1; got {refresh_every}")

        levels = np.asarray(quantile_levels, dtype=np.float64)
        if levels.ndim != 1 or levels.size < 2 or not np.all(np.diff(levels) > 0):
            raise ValueError("quantile_levels must be a strictly increasing 1-D sequence of length >= 2.")
        if not np.all((levels > 0.0) & (levels < 1.0)):
            raise ValueError("quantile_levels must lie strictly in (0, 1).")

        self.quantile_levels = tuple(float(x) for x in levels)
        self.mode = mode
        self.window = int(window)
        self.gamma_base = float(gamma_base)
        self.gamma_boost = float(gamma_boost)
        self.decay_calm = float(decay_calm)
        self.decay_drop = float(decay_drop)
        self.refresh_every = int(refresh_every)
        self.enforce_monotonicity = bool(enforce_monotonicity)
        self.use_scorecaster = bool(use_scorecaster)

        self._levels = levels
        self._M = int(levels.size)
        self._pairs, self._unpaired, self._med_idx, self._ref_pair = self._discover_pairs(levels)
        self._fitted = False

    @staticmethod
    def _discover_pairs(
        levels: np.ndarray,
    ) -> tuple[list[tuple[int, int, float]], list[int], int, tuple[int, int]]:
        """Pair symmetric levels (tau, 1-tau) and identify median & reference spread pair."""
        used: set[int] = set()
        pairs: list[tuple[int, int, float]] = []
        for i, t_lo in enumerate(levels):
            if i in used or t_lo >= 0.5 - 1e-9:
                continue
            target_hi = 1.0 - t_lo
            j = int(np.argmin(np.abs(levels - target_hi)))
            if j != i and j not in used and abs(levels[j] - target_hi) < 1e-6:
                pairs.append((i, j, float(2.0 * t_lo)))
                used.add(i)
                used.add(j)
        if not pairs:
            raise ValueError("quantile_levels must contain at least one symmetric pair (tau, 1-tau).")
        unpaired = [i for i in range(levels.size) if i not in used]
        med_idx = int(np.argmin(np.abs(levels - 0.5)))
        # Reference spread pair closest to 80% interval (alpha=0.20)
        ref_k = int(np.argmin([abs(a - 0.20) for _, _, a in pairs]))
        ref_pair = (pairs[ref_k][0], pairs[ref_k][1])
        return pairs, unpaired, med_idx, ref_pair

    def _ref_width(self, qs: np.ndarray) -> float:
        lo_r, hi_r = self._ref_pair
        return max(float(qs[hi_r] - qs[lo_r]), 0.0)

    def _predict_sc(self) -> float:
        return self._sc.predict() if self.use_scorecaster else 0.0

    def _update_sc(self, e_t: float) -> float:
        return self._sc.update(e_t)

    def _sigma_adaptive(self, qs: np.ndarray) -> float:
        eps = max(1e-4 * self._w_med, 1e-12)
        w_s = max(self._ref_width(qs), 0.40 * self._w_med)
        vol_w = 3.21 * max(self._sc.mad_ema, eps)
        return max(0.55 * self._w_med + 0.20 * w_s + 0.25 * vol_w, eps)

    def _sigmas_is_blend(self, qs: np.ndarray) -> np.ndarray:
        eps = max(1e-4 * self._w_med, 1e-12)
        w_s = max(self._ref_width(qs), 0.35 * self._w_med)
        vol_w = 3.21 * max(self._sc.mad_ema, eps)
        return np.array(
            [
                max(self._w_med, eps),
                max(0.50 * self._w_med + 0.50 * w_s, eps),
                max(0.30 * self._w_med + 0.25 * w_s + 0.45 * vol_w, eps),
            ],
            dtype=np.float64,
        )

    def fit_init(self, Q_init: np.ndarray, y_init: np.ndarray) -> "OnlineMultiQuantileConformalRegressor":
        """Warm-start the online calibrator on historical multi-quantile forecasts."""
        Q = np.asarray(Q_init, dtype=np.float64)
        y = np.asarray(y_init, dtype=np.float64).ravel()
        if Q.ndim != 2 or Q.shape[1] != self._M:
            raise ValueError(f"Q_init must have shape (n, {self._M}); got {Q.shape}.")
        if y.size != Q.shape[0] or y.size < 10:
            raise ValueError("y_init must match Q_init rows and have at least 10 observations.")

        Qs = np.sort(Q, axis=1)
        n = y.size
        K = len(self._pairs)
        lo_r, hi_r = self._ref_pair

        self._sc = _RobustShrunkScorecaster(ema_alpha=0.05, rls_decay=0.985)
        e_init = y - Qs[:, self._med_idx]
        self._sc.med_ema = float(np.median(e_init[: min(40, n)]))
        self._sc.last_e = float(e_init[0])
        w_raw = np.maximum(Qs[:, hi_r] - Qs[:, lo_r], 0.0)
        w_med_cur = max(float(np.median(w_raw[: min(60, n)])), 1e-12)
        eps0 = max(1e-4 * w_med_cur, 1e-12)
        self._sc.mad_ema = max(float(np.median(np.abs(e_init[: min(50, n)] - self._sc.med_ema))) * 1.18, eps0)

        eh_all = np.zeros(n, dtype=np.float64)
        if self.mode == "is_blend":
            sig_all = np.zeros((3, n), dtype=np.float64)
            for i in range(n):
                eh_all[i] = self._predict_sc()
                eps_i = max(1e-4 * w_med_cur, 1e-12)
                w_s = max(float(w_raw[i]), 0.35 * w_med_cur)
                vol_w = 3.21 * max(self._sc.mad_ema, eps_i)
                sig_all[0, i] = max(w_med_cur, eps_i)
                sig_all[1, i] = max(0.50 * w_med_cur + 0.50 * w_s, eps_i)
                sig_all[2, i] = max(0.30 * w_med_cur + 0.25 * w_s + 0.45 * vol_w, eps_i)
                self._update_sc(float(e_init[i]))
                w_med_cur = 0.985 * w_med_cur + 0.015 * max(float(w_raw[i]), eps_i)
        else:
            sig_all = np.zeros(n, dtype=np.float64)
            for i in range(n):
                eh_all[i] = self._predict_sc()
                eps_i = max(1e-4 * w_med_cur, 1e-12)
                w_s = max(float(w_raw[i]), 0.40 * w_med_cur)
                vol_w = 3.21 * max(self._sc.mad_ema, eps_i)
                sig_all[i] = max(0.55 * w_med_cur + 0.20 * w_s + 0.25 * vol_w, eps_i)
                self._update_sc(float(e_init[i]))
                w_med_cur = 0.985 * w_med_cur + 0.015 * max(float(w_raw[i]), eps_i)

        self._w_med = w_med_cur
        self._alphas = np.array([a for _, _, a in self._pairs], dtype=np.float64)
        self._alpha_t = self._alphas.copy()
        self._miss_ema = self._alphas.copy()
        self._shock_ema = 0.0
        self._lo_idx = np.array([lo for lo, _, _ in self._pairs], dtype=np.intp)
        self._hi_idx = np.array([hi for _, hi, _ in self._pairs], dtype=np.intp)

        self._n_buf = min(n, self.window)
        sl = slice(n - self._n_buf, n)
        Qs_w, y_w, eh_w = Qs[sl], y[sl], eh_all[sl]

        if self.mode == "is_blend":
            # Initialize Hedge weights on warm-start outer pair
            mid = max(n // 2, 1)
            lo0, hi0, a0 = self._pairs[0]
            self._expert_logw = np.zeros(3, dtype=np.float64)
            norm_u = max(self._w_med, 1e-12)
            for j in range(3):
                sc_a = np.maximum((Qs[:mid, lo0] + eh_all[:mid]) - y[:mid], y[:mid] - (Qs[:mid, hi0] + eh_all[:mid])) / sig_all[j, :mid]
                c_a = _conformal_q(sc_a, 1.0 - a0)
                lo_b = (Qs[mid:, lo0] + eh_all[mid:]) - c_a * sig_all[j, mid:]
                hi_b = (Qs[mid:, hi0] + eh_all[mid:]) + c_a * sig_all[j, mid:]
                is0 = np.mean((hi_b - lo_b) + (2.0 / a0) * np.maximum(lo_b - y[mid:], 0.0) + (2.0 / a0) * np.maximum(y[mid:] - hi_b, 0.0))
                self._expert_logw[j] = -1.5 * float(is0 / norm_u)
            self._expert_logw -= np.max(self._expert_logw)

            self._scores = np.zeros((3, K, self.window), dtype=np.float64)
            for j in range(3):
                sj = sig_all[j, sl]
                for k, (lo, hi, _) in enumerate(self._pairs):
                    self._scores[j, k, : self._n_buf] = np.maximum((Qs_w[:, lo] + eh_w) - y_w, y_w - (Qs_w[:, hi] + eh_w)) / sj
            self._unpaired_res = {
                u: np.zeros(self.window, dtype=np.float64) for u in self._unpaired
            }
            for u in self._unpaired:
                self._unpaired_res[u][: self._n_buf] = (y_w - (Qs_w[:, u] + eh_w)) / sig_all[0, sl]
            self._cached_c = np.zeros((3, K), dtype=np.float64)
            self._cached_u = {u: 0.0 for u in self._unpaired}
            self._last_lo0_exp = np.zeros(3, dtype=np.float64)
            self._last_hi0_exp = np.zeros(3, dtype=np.float64)
            self._last_sigs = np.ones(3, dtype=np.float64)
        elif self.mode == "adaptive":
            sig_w = sig_all[sl]
            self._scores = np.zeros((K, self.window), dtype=np.float64)
            for k, (lo, hi, _) in enumerate(self._pairs):
                self._scores[k, : self._n_buf] = np.maximum((Qs_w[:, lo] + eh_w) - y_w, y_w - (Qs_w[:, hi] + eh_w)) / sig_w
            self._unpaired_res = {
                u: np.zeros(self.window, dtype=np.float64) for u in self._unpaired
            }
            for u in self._unpaired:
                self._unpaired_res[u][: self._n_buf] = (y_w - (Qs_w[:, u] + eh_w)) / sig_w
            self._cached_c = np.zeros(K, dtype=np.float64)
            self._cached_u = {u: 0.0 for u in self._unpaired}
            self._last_sig = 1.0
        else:
            # bounded_pid: pure O(1) per step, zero score buffer!
            self._q_hat = np.zeros(K, dtype=np.float64)
            self._score_scale = np.zeros(K, dtype=np.float64)
            self._err_int = np.zeros(K, dtype=np.float64)
            for k, (lo, hi, alpha) in enumerate(self._pairs):
                sc = np.maximum((Qs[:, lo] + eh_all) - y, y - (Qs[:, hi] + eh_all)) / sig_all
                self._q_hat[k] = _conformal_q(sc, 1.0 - alpha)
                iqr = float(np.quantile(sc, 0.75) - np.quantile(sc, 0.25))
                self._score_scale[k] = max(iqr / 1.35, 0.05)
            self._unpaired_q = {
                u: float(np.quantile((y - (Qs[:, u] + eh_all)) / sig_all, self._levels[u]))
                for u in self._unpaired
            }
            self._last_sig = 1.0

        self._times = np.zeros(self.window, dtype=np.float64)
        self._times[: self._n_buf] = np.arange(self._n_buf, dtype=np.float64)
        self._step = self._n_buf
        self._ptr = self._n_buf % self.window
        self._last_pred = np.zeros(self._M, dtype=np.float64)
        self._last_eh = 0.0
        self._fitted = True

        if self.mode in {"adaptive", "is_blend"}:
            self._refresh_quantiles()
        return self

    def calibrate(self, Q_init: np.ndarray, y_init: np.ndarray) -> "OnlineMultiQuantileConformalRegressor":
        """Alias for :meth:`fit_init` matching pyconformal's uniform ``calibrate`` interface."""
        return self.fit_init(Q_init, y_init)

    def _refresh_quantiles(self) -> None:
        m_buf = self._n_buf
        a0 = self._alphas[0]
        stress = min(max(abs(self._miss_ema[0] - a0) * 10.0 + self._shock_ema, 0.0), 1.0)
        decay_t = self.decay_calm - self.decay_drop * stress
        w = decay_t ** ((self._step - 1) - self._times[:m_buf])
        K = len(self._pairs)
        if self.mode == "is_blend":
            for j in range(3):
                for k in range(K):
                    self._cached_c[j, k] = _weighted_quantile(self._scores[j, k, :m_buf], w, 1.0 - self._alpha_t[k])
        else:
            for k in range(K):
                self._cached_c[k] = _weighted_quantile(self._scores[k, :m_buf], w, 1.0 - self._alpha_t[k])
        for u in self._unpaired:
            self._cached_u[u] = _weighted_quantile(self._unpaired_res[u][:m_buf], w, float(self._levels[u]))

    def predict_one(self, q_t: np.ndarray) -> np.ndarray:
        """Predict calibrated non-crossing quantiles for a single incoming step ``q_t``."""
        if not self._fitted:
            raise RuntimeError("Call fit_init() first.")
        qs = np.sort(np.asarray(q_t, dtype=np.float64).ravel())
        if qs.size != self._M:
            raise ValueError(f"Expected {self._M} quantiles; got {qs.size}.")
        eh = self._predict_sc()
        self._last_eh = eh
        out = qs + eh

        if self.mode == "is_blend":
            sigs = self._sigmas_is_blend(qs)
            self._last_sigs = sigs
            lw = self._expert_logw - np.max(self._expert_logw)
            ew = np.exp(lw)
            ew /= np.sum(ew)
            lo0, hi0, _ = self._pairs[0]
            for j in range(3):
                self._last_lo0_exp[j] = (qs[lo0] + eh) - self._cached_c[j, 0] * sigs[j]
                self._last_hi0_exp[j] = (qs[hi0] + eh) + self._cached_c[j, 0] * sigs[j]
            for k, (lo, hi, _) in enumerate(self._pairs):
                rad = float(np.dot(ew, self._cached_c[:, k] * sigs))
                out[lo] = (qs[lo] + eh) - rad
                out[hi] = (qs[hi] + eh) + rad
            for u in self._unpaired:
                out[u] = qs[u] + eh + self._cached_u[u] * sigs[0]
        elif self.mode == "adaptive":
            sig = self._sigma_adaptive(qs)
            self._last_sig = sig
            out[self._lo_idx] -= self._cached_c * sig
            out[self._hi_idx] += self._cached_c * sig
            for u in self._unpaired:
                out[u] = qs[u] + eh + self._cached_u[u] * sig
        else:
            sig = self._sigma_adaptive(qs)
            self._last_sig = sig
            c = self._q_hat + (0.25 * self._score_scale) * np.tanh(self._err_int / 2.2)
            out[self._lo_idx] -= c * sig
            out[self._hi_idx] += c * sig
            for u in self._unpaired:
                out[u] = qs[u] + eh + self._unpaired_q[u] * sig

        if self.enforce_monotonicity:
            out = np.sort(out)
        self._last_pred = out
        return out.copy()

    def update_one(self, q_t: np.ndarray, y_t: float) -> None:
        """Strictly causal online update after observing true outcome ``y_t``."""
        if not self._fitted:
            raise RuntimeError("Call fit_init() first.")
        qs = np.sort(np.asarray(q_t, dtype=np.float64).ravel())
        y_val = float(y_t)
        covered = (self._last_pred[self._lo_idx] <= y_val) & (y_val <= self._last_pred[self._hi_idx])
        err = (~covered).astype(np.float64)

        if self.mode == "bounded_pid":
            boost = 1.0 + np.minimum(np.abs(self._miss_ema - self._alphas) * 8.0, 1.0)
            gap = err - self._alphas
            self._q_hat += (0.12 * self._score_scale * boost) * gap
            self._err_int = 0.88 * self._err_int + gap
            self._miss_ema = 0.92 * self._miss_ema + 0.08 * err
            for k, (lo, hi, _) in enumerate(self._pairs):
                sc_k = max((qs[lo] + self._last_eh) - y_val, y_val - (qs[hi] + self._last_eh)) / self._last_sig
                diff_k = min(abs(sc_k - self._q_hat[k]), 3.5 * self._score_scale[k])
                self._score_scale[k] = 0.96 * self._score_scale[k] + 0.04 * max(diff_k, 0.03)
            ref_scale = float(self._score_scale[-1])
            for u in self._unpaired:
                below = 1.0 if y_val <= self._last_pred[u] else 0.0
                self._unpaired_q[u] += 0.025 * ref_scale * (float(self._levels[u]) - below)
            self._update_sc(y_val - qs[self._med_idx])
            eps = max(1e-4 * self._w_med, 1e-12)
            self._w_med = 0.985 * self._w_med + 0.015 * max(self._ref_width(qs), eps)
            return

        # Strictly F_{t-1}-predictable per-level adaptive gain (martingale-unbiased!)
        stress_k = np.clip(np.abs(self._miss_ema - self._alphas) * 8.0 + 0.5 * self._shock_ema, 0.0, 1.0)
        gamma_k = self.gamma_base + self.gamma_boost * stress_k
        self._alpha_t = np.clip(self._alpha_t + gamma_k * (self._alphas - err), 0.002, 0.998)
        self._miss_ema = 0.92 * self._miss_ema + 0.08 * err

        if self.mode == "is_blend":
            for k, (lo, hi, _) in enumerate(self._pairs):
                raw_s = max((qs[lo] + self._last_eh) - y_val, y_val - (qs[hi] + self._last_eh))
                for j in range(3):
                    self._scores[j, k, self._ptr] = raw_s / self._last_sigs[j]
            norm_u = max(self._w_med, 1e-12)
            a0 = self._alphas[0]
            for j in range(3):
                lo_j, hi_j = self._last_lo0_exp[j], self._last_hi0_exp[j]
                is_j = (hi_j - lo_j) + (2.0 / a0) * max(lo_j - y_val, 0.0) + (2.0 / a0) * max(y_val - hi_j, 0.0)
                self._expert_logw[j] = 0.985 * self._expert_logw[j] - 0.08 * min(is_j / norm_u, 8.0)
            self._expert_logw -= np.max(self._expert_logw)
            for u in self._unpaired:
                self._unpaired_res[u][self._ptr] = (y_val - (qs[u] + self._last_eh)) / self._last_sigs[0]
        else:
            for k, (lo, hi, _) in enumerate(self._pairs):
                self._scores[k, self._ptr] = max((qs[lo] + self._last_eh) - y_val, y_val - (qs[hi] + self._last_eh)) / self._last_sig
            for u in self._unpaired:
                self._unpaired_res[u][self._ptr] = (y_val - (qs[u] + self._last_eh)) / self._last_sig

        innov = self._update_sc(y_val - qs[self._med_idx])
        eps = max(1e-4 * self._w_med, 1e-12)
        z_shock = abs(innov) / max(1.253 * self._sc.mad_ema, eps)
        self._shock_ema = 0.90 * self._shock_ema + 0.10 * (1.0 if z_shock > 2.4 else 0.0)
        self._w_med = 0.985 * self._w_med + 0.015 * max(self._ref_width(qs), eps)

        self._times[self._ptr] = float(self._step)
        self._step += 1
        self._ptr = (self._ptr + 1) % self.window
        self._n_buf = min(self._n_buf + 1, self.window)
        if (self._step % self.refresh_every == 0) or (err[0] > 0.5):
            self._refresh_quantiles()

    def run(self, Q_stream: np.ndarray, y_stream: np.ndarray) -> np.ndarray:
        """Replay a strictly causal stream ``(Q_stream, y_stream)`` and return calibrated ``(T, M)`` quantiles."""
        Q = np.asarray(Q_stream, dtype=np.float64)
        y = np.asarray(y_stream, dtype=np.float64).ravel()
        if Q.ndim != 2 or Q.shape[1] != self._M or y.size != Q.shape[0]:
            raise ValueError(f"Q_stream must have shape (T, {self._M}) matching y_stream length.")
        out = np.empty_like(Q)
        for t in range(y.size):
            out[t] = self.predict_one(Q[t])
            self.update_one(Q[t], float(y[t]))
        return out


# Concise academic alias
DynaMQCQR = OnlineMultiQuantileConformalRegressor
