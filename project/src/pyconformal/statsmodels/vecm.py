"""Johansen cointegration testing, VECM estimation, and ConformalVECM inference.

Pure-NumPy reduced-rank MLE matching statsmodels ``coint_johansen`` and ``VECM``,
extended with finite-sample wild-bootstrap rank p-values, horizon-specific marginal
and joint ellipsoidal conformal forecast bands, online ACI adaptation, and
distribution-free cointegrating equilibrium spread bands.
"""
from __future__ import annotations

from fractions import Fraction
import math
import numpy as np

from ._common import check_alpha, matrix, vector

# Osterwald-Lenum (1992) asymptotic critical values (90%, 95%, 99%) for K - r = 1..12.
# Indexed by det_order in {-1, 0, 1}, row i = (K - r - 1).
_TRACE_CV = {
    -1: np.array([
        [2.9762, 4.1296, 6.9406],
        [10.4741, 12.3212, 16.3640],
        [21.7781, 24.2761, 29.5147],
        [37.0339, 40.1749, 46.5716],
        [56.2839, 60.0627, 67.6367],
        [79.5329, 83.9383, 92.7136],
        [106.7351, 111.7797, 121.7375],
        [137.9954, 143.6691, 154.7977],
        [173.2292, 179.5199, 191.8122],
        [212.4721, 219.4051, 232.8291],
        [255.6732, 263.2603, 277.9962],
        [302.9054, 311.1288, 326.9716],
    ], dtype=float),
    0: np.array([
        [2.7055, 3.8415, 6.6349],
        [13.4294, 15.4943, 19.9349],
        [27.0669, 29.7961, 35.4628],
        [44.4929, 47.8545, 54.6815],
        [65.8202, 69.8189, 77.8202],
        [91.1090, 95.7542, 104.9637],
        [120.3673, 125.6185, 135.9825],
        [153.6341, 159.5290, 171.0905],
        [190.8714, 197.3772, 210.0366],
        [232.1030, 239.2468, 253.2526],
        [277.3740, 285.1402, 300.2821],
        [326.5354, 334.9795, 351.2150],
    ], dtype=float),
    1: np.array([
        [2.7055, 3.8415, 6.6349],
        [16.1619, 18.3985, 23.1485],
        [32.0645, 35.0116, 41.0815],
        [51.6492, 55.2459, 62.5202],
        [75.1027, 79.3422, 87.7748],
        [102.4674, 107.3429, 116.9829],
        [133.7852, 139.2780, 150.0778],
        [169.0618, 175.1584, 187.1891],
        [208.3582, 215.1268, 228.2226],
        [251.6293, 259.0267, 273.3838],
        [298.8836, 306.8988, 322.4264],
        [350.1125, 358.7190, 375.3203],
    ], dtype=float),
}

_MAXEIG_CV = {
    -1: np.array([
        [2.9762, 4.1296, 6.9406],
        [9.4748, 11.2246, 15.0923],
        [15.7175, 17.7961, 22.2519],
        [21.8370, 24.1592, 29.0609],
        [27.9160, 30.4428, 35.7359],
        [33.9271, 36.6301, 42.2333],
        [39.9085, 42.7679, 48.6606],
        [45.8930, 48.8795, 55.0335],
        [51.8528, 54.9629, 61.3449],
        [57.7954, 61.0404, 67.6415],
        [63.7248, 67.0756, 73.8856],
        [69.6513, 73.0946, 80.0937],
    ], dtype=float),
    0: np.array([
        [2.7055, 3.8415, 6.6349],
        [12.2971, 14.2639, 18.5200],
        [18.8928, 21.1314, 25.8650],
        [25.1236, 27.5858, 32.7172],
        [31.2379, 33.8777, 39.3693],
        [37.2786, 40.0763, 45.8662],
        [43.2947, 46.2299, 52.3069],
        [49.2855, 52.3622, 58.6634],
        [55.2412, 58.4332, 64.9960],
        [61.2041, 64.5040, 71.2525],
        [67.1307, 70.5392, 77.4877],
        [73.0563, 76.5734, 83.7105],
    ], dtype=float),
    1: np.array([
        [2.7055, 3.8415, 6.6349],
        [15.0006, 17.1481, 21.7465],
        [21.8731, 24.2522, 29.2631],
        [28.2398, 30.8151, 36.1930],
        [34.4202, 37.1646, 42.8612],
        [40.5244, 43.4183, 49.4095],
        [46.5583, 49.5875, 55.8171],
        [52.5858, 55.7302, 62.1741],
        [58.5316, 61.8051, 68.5030],
        [64.5292, 67.9040, 74.7434],
        [70.4630, 73.9355, 81.0678],
        [76.4081, 79.9878, 87.2395],
    ], dtype=float),
}


def _residualize(mat, z):
    """Project columns of ``mat`` orthogonal to ``z`` via thin QR."""
    if z.shape[1] == 0:
        return mat.copy()
    q, _ = np.linalg.qr(z, mode="reduced")
    return mat - q @ (q.T @ mat)


def _solve_canonical_corr(r0, r1):
    """Solve S10 S00^{-1} S01 v = lam S11 v via symmetric Cholesky reduction."""
    t_eff = len(r0)
    s00 = (r0.T @ r0) / t_eff
    s01 = (r0.T @ r1) / t_eff
    s11 = (r1.T @ r1) / t_eff
    s00 = 0.5 * (s00 + s00.T)
    s11 = 0.5 * (s11 + s11.T)

    # Regularize tiny numerical floor if nearly singular.
    jitter0 = 1e-15 * max(float(np.trace(s00)), 1.0)
    jitter1 = 1e-15 * max(float(np.trace(s11)), 1.0)
    c00 = np.linalg.cholesky(s00 + jitter0 * np.eye(s00.shape[0]))
    c11 = np.linalg.cholesky(s11 + jitter1 * np.eye(s11.shape[0]))

    # M = c11^{-1} S10 S00^{-1} S01 c11^{-T} = A^T A where A = c00^{-1} S01 c11^{-T}
    a_tmp = np.linalg.solve(c00, s01)
    a_mat = np.linalg.solve(c11, a_tmp.T).T  # (K, K_1)
    m_mat = a_mat.T @ a_mat
    m_mat = 0.5 * (m_mat + m_mat.T)
    eigvals, eigvecs = np.linalg.eigh(m_mat)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.clip(eigvals[order], 0.0, 1.0 - 1e-15)
    eigvecs = eigvecs[:, order]
    # Transform back: V = c11^{-T} U so V^T S11 V = I.
    v_mat = np.linalg.solve(c11.T, eigvecs)
    return eigvals, v_mat, s00, s01, s11


def _johansen_detrend(y, det_order):
    """Exact statsmodels detrending prior to Johansen lag construction."""
    t_len = len(y)
    if det_order == -1:
        return y.copy()
    if det_order == 0:
        return y - np.mean(y, axis=0, keepdims=True)
    if det_order == 1:
        t_vec = np.arange(1, t_len + 1, dtype=float)
        x = np.column_stack((np.ones(t_len, dtype=float), t_vec))
        coef, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
        return y - x @ coef
    raise ValueError("det_order must be -1 (none), 0 (constant), or 1 (linear trend)")


class JohansenResult:
    """Results from Johansen (1988, 1991) cointegration rank test with optional wild-bootstrap p-values."""

    def __init__(self, endog, det_order, k_ar_diff, eig, evec, lr1, lr2, cvt, cvm, r0t, rkt, t_eff):
        self.endog = endog
        self.det_order = int(det_order)
        self.k_ar_diff = int(k_ar_diff)
        self.eig = np.asarray(eig, dtype=float)
        self.evec = np.asarray(evec, dtype=float)
        self.lr1 = np.asarray(lr1, dtype=float)  # trace statistics (H0: rank <= r)
        self.lr2 = np.asarray(lr2, dtype=float)  # max-eigenvalue statistics (H0: rank = r)
        self.cvt = np.asarray(cvt, dtype=float)  # (K, 3) critical values at 90%, 95%, 99%
        self.cvm = np.asarray(cvm, dtype=float)
        self.r0t = np.asarray(r0t, dtype=float)
        self.rkt = np.asarray(rkt, dtype=float)
        self.nobs_eff = int(t_eff)
        self.neqs = endog.shape[1]
        for arr in (self.eig, self.evec, self.lr1, self.lr2, self.cvt, self.cvm):
            arr.setflags(write=False)

    def select_rank(self, *, test="trace", signif=0.05):
        """Sequential cointegration rank selection at ``signif`` in {0.10, 0.05, 0.01}."""
        col_map = {0.10: 0, 0.05: 1, 0.01: 2}
        if signif not in col_map:
            raise ValueError("signif must be 0.10, 0.05, or 0.01")
        col = col_map[signif]
        stats = self.lr1 if test == "trace" else self.lr2
        cvs = self.cvt if test == "trace" else self.cvm
        for r in range(self.neqs):
            if np.isnan(cvs[r, col]) or stats[r] <= cvs[r, col]:
                return r
        return self.neqs

    def bootstrap_pvalues(self, *, n_boot=399, seed=0):
        """Distribution-free Cavaliere-Rahbek-Taylor (2010) wild-bootstrap trace & max-eig p-values.

        Immune to conditional heteroskedasticity (GARCH) and fat-tailed innovations
        where asymptotic Johansen critical values suffer severe finite-sample size distortion.
        """
        rng = np.random.default_rng(seed)
        k_dim = self.neqs
        k_diff = self.k_ar_diff
        t_len = len(self.endog)
        # Fit null VECM for each candidate rank r = 0..K-1 and wild-bootstrap residuals.
        trace_p = np.empty(k_dim, dtype=float)
        maxeig_p = np.empty(k_dim, dtype=float)
        y_init = self.endog[: k_diff + 1]
        det_str = "n" if self.det_order == -1 else ("co" if self.det_order == 0 else "lo")

        for r in range(k_dim):
            # Null model under H0: rank = r
            if r == 0:
                dy = np.diff(self.endog, axis=0)
                t_eff = len(dy) - k_diff
                z_cols = [dy[k_diff - lag : len(dy) - lag] for lag in range(1, k_diff + 1)]
                if self.det_order >= 0:
                    z_cols.append(np.ones((t_eff, 1), dtype=float))
                if self.det_order == 1:
                    z_cols.append(np.arange(1, t_eff + 1, dtype=float)[:, None])
                z_mat = np.hstack(z_cols) if z_cols else np.empty((t_eff, 0), dtype=float)
                y0 = dy[k_diff:]
                coef = np.linalg.lstsq(z_mat, y0, rcond=None)[0] if z_mat.shape[1] > 0 else np.zeros((0, k_dim))
                resid = y0 - (z_mat @ coef if z_mat.shape[1] > 0 else 0.0)
                gammas = [coef[(lag - 1) * k_dim : lag * k_dim].T for lag in range(1, k_diff + 1)]
                pi_mat = np.zeros((k_dim, k_dim), dtype=float)
                det_c = coef[k_diff * k_dim :] if z_mat.shape[1] > k_diff * k_dim else np.zeros((0, k_dim))
            else:
                fit_r = VECM(self.endog, k_ar_diff=k_diff, coint_rank=r, deterministic=det_str).fit()
                resid = fit_r.resid
                gammas = fit_r.gamma_list
                pi_mat = fit_r.pi
                det_c = fit_r.det_coef_out
                t_eff = len(resid)

            # Wild bootstrap using Rademacher +/- 1 multipliers (preserves conditional heteroskedasticity!)
            cnt_tr = 0
            cnt_me = 0
            for _ in range(int(n_boot)):
                signs = rng.choice((-1.0, 1.0), size=(t_eff, 1))
                u_star = resid * signs
                y_sim = np.empty((t_len, k_dim), dtype=float)
                y_sim[: k_diff + 1] = y_init
                for t in range(k_diff + 1, t_len):
                    idx_r = t - (k_diff + 1)
                    dy_t = y_sim[t - 1] @ pi_mat.T + u_star[idx_r]
                    for lag, g_mat in enumerate(gammas, start=1):
                        dy_t = dy_t + (y_sim[t - lag] - y_sim[t - lag - 1]) @ g_mat.T
                    if len(det_c) >= 1:
                        dy_t = dy_t + det_c[0]
                    if len(det_c) >= 2:
                        dy_t = dy_t + det_c[1] * float(idx_r + 1)
                    y_sim[t] = y_sim[t - 1] + dy_t
                jb = coint_johansen(y_sim, det_order=self.det_order, k_ar_diff=k_diff)
                if jb.lr1[r] >= self.lr1[r]:
                    cnt_tr += 1
                if jb.lr2[r] >= self.lr2[r]:
                    cnt_me += 1
            trace_p[r] = (cnt_tr + 1.0) / (n_boot + 1.0)
            maxeig_p[r] = (cnt_me + 1.0) / (n_boot + 1.0)
        return {"trace_pvalues": trace_p, "maxeig_pvalues": maxeig_p}

    def summary(self):
        rows = [
            f"Johansen Cointegration Test   K={self.neqs}   T_eff={self.nobs_eff}   "
            f"det_order={self.det_order}   k_ar_diff={self.k_ar_diff}",
            f"{'r0':>3} {'eig':>9} {'trace':>10} {'cv95_tr':>10} {'max_eig':>10} {'cv95_me':>10}",
        ]
        for r in range(self.neqs):
            rows.append(
                f"{r:>3} {self.eig[r]:9.4f} {self.lr1[r]:10.3f} {self.cvt[r, 1]:10.3f} "
                f"{self.lr2[r]:10.3f} {self.cvm[r, 1]:10.3f}"
            )
        return "\n".join(rows)


def coint_johansen(endog, det_order=0, k_ar_diff=1):
    """Johansen (1988, 1991) cointegration rank test (exact parity with statsmodels ``coint_johansen``)."""
    y = matrix(endog)
    t_len, k_dim = y.shape
    k_diff = int(k_ar_diff)
    if k_dim < 2:
        raise ValueError("coint_johansen requires at least 2 series")
    if k_diff < 0 or t_len <= k_diff + k_dim + 3:
        raise ValueError("Insufficient observations for requested k_ar_diff")

    y_det = _johansen_detrend(y, det_order)
    dy = np.diff(y_det, axis=0)
    # Match statsmodels / Johansen (1995): dy_t = y_det[t] - y_det[t-1]; lagged dy; level y_det[t-1].
    t_eff = len(dy) - k_diff
    y0 = dy[k_diff:]
    y1 = y_det[k_diff : t_len - 1]
    if k_diff > 0:
        z = np.hstack([dy[k_diff - lag : len(dy) - lag] for lag in range(1, k_diff + 1)])
    else:
        z = np.empty((t_eff, 0), dtype=float)
    if det_order >= 0:
        y0 = y0 - np.mean(y0, axis=0, keepdims=True)
        y1 = y1 - np.mean(y1, axis=0, keepdims=True)
        if z.shape[1] > 0:
            z = z - np.mean(z, axis=0, keepdims=True)
    r0 = _residualize(y0, z)
    r1 = _residualize(y1, z)
    eig, evec, _, _, _ = _solve_canonical_corr(r0, r1)

    log_terms = -t_eff * np.log(1.0 - eig)
    lr2 = log_terms.copy()
    lr1 = np.cumsum(log_terms[::-1])[::-1]

    cvt = np.full((k_dim, 3), math.nan, dtype=float)
    cvm = np.full((k_dim, 3), math.nan, dtype=float)
    tbl_t = _TRACE_CV[det_order]
    tbl_m = _MAXEIG_CV[det_order]
    for r in range(k_dim):
        kr = k_dim - r
        if 1 <= kr <= 12:
            cvt[r] = tbl_t[kr - 1]
            cvm[r] = tbl_m[kr - 1]

    return JohansenResult(y, det_order, k_diff, eig, evec, lr1, lr2, cvt, cvm, r0, r1, t_eff)


# ----------------------------------------------------------------- VECM + ConformalVECM


class VECMSpreadCalibrated:
    """Distribution-free conformal equilibrium bands for cointegrating spreads z_t = beta^T y_t."""

    def __init__(self, fit, endog_cal):
        y_cal = matrix(endog_cal, fit.neqs)
        if len(y_cal) < 2:
            raise ValueError("endog_cal must have at least 2 observations")
        self._fit = fit
        spreads = fit.coint_spreads(y_cal)  # (n_cal, r)
        # Signed spread deviations from equilibrium mean (0 when constant is inside beta).
        self._center = np.zeros(fit.coint_rank, dtype=float) if fit.has_const_in else np.mean(fit.coint_spreads(), axis=0)
        dev = spreads - self._center[None, :]
        self._sorted_dev = np.sort(dev, axis=0)
        self._sorted_abs = np.sort(np.abs(dev), axis=0)
        self._sorted_dev.setflags(write=False)
        self._sorted_abs.setflags(write=False)

    def equilibrium_bands(self, alpha=0.1, *, mode="asymmetric"):
        """Return ``(r, 2)`` distribution-free conformal equilibrium bands for each cointegrating spread."""
        a = check_alpha(alpha)
        n = len(self._sorted_dev)
        r = self._fit.coint_rank
        if mode == "symmetric":
            k = math.ceil((n + 1) * (1 - Fraction(str(a))))
            rad = self._sorted_abs[k - 1] if k <= n else np.full(r, math.inf)
            return np.column_stack((self._center - rad, self._center + rad))
        if mode == "asymmetric":
            k_hi = math.ceil((n + 1) * (1 - Fraction(str(a)) / 2))
            k_lo = math.floor((n + 1) * (Fraction(str(a)) / 2))
            hi = self._sorted_dev[k_hi - 1] if k_hi <= n else np.full(r, math.inf)
            lo = self._sorted_dev[k_lo - 1] if k_lo >= 1 else np.full(r, -math.inf)
            return np.column_stack((self._center + lo, self._center + hi))
        raise ValueError("mode must be 'asymmetric' or 'symmetric'")


class VECMCalibrated:
    """Horizon-specific marginal, joint ellipsoidal, and online ACI conformal forecast bands for VECM."""

    def __init__(self, fit, endog_cal, max_steps=1):
        self._fit = fit
        self.max_steps = int(max_steps)
        y_cal = matrix(endog_cal, fit.neqs)
        if len(y_cal) < self.max_steps + 1:
            raise ValueError("Calibration block must have at least max_steps + 1 rows")
        p_lev = fit.k_ar_diff + 1
        k_dim = fit.neqs
        history = np.vstack((fit.model.endog[-p_lev:], y_cal))
        n_orig = len(y_cal) - self.max_steps + 1
        errors = np.empty((n_orig, self.max_steps, k_dim), dtype=float)
        t_base = len(fit.model.endog)
        for i in range(n_orig):
            win = history[i : i + p_lev]
            fc = fit.forecast(steps=self.max_steps, history=win, start_t=t_base + i)
            errors[i] = y_cal[i : i + self.max_steps] - fc
        self._errors = errors
        self._abs_scores = np.sort(np.abs(errors), axis=0)  # (n_orig, H, K)
        # Joint whitened Mahalanobis norms for each horizon h using forecast error covariance Omega_h.
        omegas = fit.forecast_cov(self.max_steps)
        maha = np.empty((n_orig, self.max_steps), dtype=float)
        for h in range(self.max_steps):
            om = 0.5 * (omegas[h] + omegas[h].T)
            chol = np.linalg.cholesky(om + 1e-12 * max(float(np.trace(om)), 1.0) * np.eye(k_dim))
            whitened = np.linalg.solve(chol, errors[:, h, :].T).T
            maha[:, h] = np.sqrt(np.sum(whitened * whitened, axis=1))
        self._maha_scores = np.sort(maha, axis=0)
        self._abs_scores.setflags(write=False)
        self._maha_scores.setflags(write=False)

    def predict_interval(self, steps=None, alpha=0.1, *, history=None):
        """Coordinate-wise split-conformal level forecast bands: ``(lower, upper)`` each ``(steps, K)``."""
        a = check_alpha(alpha)
        h_steps = self.max_steps if steps is None else int(steps)
        if h_steps < 1 or h_steps > self.max_steps:
            raise ValueError(f"steps must be between 1 and {self.max_steps}")
        fc = self._fit.forecast(steps=h_steps, history=history)
        n = len(self._abs_scores)
        k_idx = math.ceil((n + 1) * (1 - Fraction(str(a))))
        q = self._abs_scores[k_idx - 1, :h_steps, :] if k_idx <= n else np.full((h_steps, self._fit.neqs), math.inf)
        return fc - q, fc + q

    def ellipsoid_radius(self, steps=None, alpha=0.1):
        """Joint K-dimensional whitened Mahalanobis conformal radii for horizons ``1..steps``."""
        a = check_alpha(alpha)
        h_steps = self.max_steps if steps is None else int(steps)
        if h_steps < 1 or h_steps > self.max_steps:
            raise ValueError(f"steps must be between 1 and {self.max_steps}")
        n = len(self._maha_scores)
        k_idx = math.ceil((n + 1) * (1 - Fraction(str(a))))
        return self._maha_scores[k_idx - 1, :h_steps].copy() if k_idx <= n else np.full(h_steps, math.inf)

    def online_predict_intervals(self, endog_stream, alpha=0.1, *, gamma=0.02, window=150):
        """Strictly causal online ACI 1-step VECM intervals under non-stationary regime shifts."""
        a = check_alpha(alpha)
        y_s = matrix(endog_stream, self._fit.neqs)
        t_s, k_dim = y_s.shape
        p_lev = self._fit.k_ar_diff + 1
        hist = np.vstack((self._fit.model.endog[-p_lev:], y_s))
        # Seed rolling buffer with 1-step calibration residuals.
        buf = list(np.abs(self._errors[:, 0, :]))
        alpha_t = np.full(k_dim, a, dtype=float)
        lower = np.empty((t_s, k_dim), dtype=float)
        upper = np.empty((t_s, k_dim), dtype=float)
        preds = np.empty((t_s, k_dim), dtype=float)
        t_base = len(self._fit.model.endog) + len(self._errors)
        for t in range(t_s):
            fc = self._fit.forecast(steps=1, history=hist[t : t + p_lev], start_t=t_base + t)[0]
            preds[t] = fc
            arr = np.asarray(buf[-window:], dtype=float)
            n_b = len(arr)
            q_t = np.empty(k_dim, dtype=float)
            for j in range(k_dim):
                lvl = float(np.clip(1.0 - alpha_t[j], 0.0, 1.0))
                if lvl >= 1.0:
                    q_t[j] = float(np.max(arr[:, j])) * 1.1
                elif lvl <= 0.0:
                    q_t[j] = 0.0
                else:
                    idx = min(n_b - 1, max(0, int(math.ceil((n_b + 1) * lvl)) - 1))
                    q_t[j] = float(np.partition(arr[:, j], idx)[idx])
            lower[t] = fc - q_t
            upper[t] = fc + q_t
            err = np.abs(y_s[t] - fc)
            miss = ((y_s[t] < lower[t]) | (y_s[t] > upper[t])).astype(float)
            alpha_t = np.clip(alpha_t + gamma * (a - miss), 1e-4, 1.0 - 1e-4)
            buf.append(err)
        return {"predictions": preds, "lower": lower, "upper": upper}


class VECMResults:
    """Fitted Vector Error Correction Model with VAR-level representation, forecasting, and conformal calibration."""

    def __init__(
        self,
        model,
        alpha,
        beta,
        gamma_list,
        det_coef_in,
        det_coef_out,
        resid,
        sigma_u,
        llf,
        eig,
    ):
        self.model = model
        self.alpha = np.asarray(alpha, dtype=float)         # (K, r)
        self.beta = np.asarray(beta, dtype=float)           # (K, r)
        self.det_coef_coint = np.asarray(det_coef_in, dtype=float)  # (k_det_in, r)
        self.det_coef_out = np.asarray(det_coef_out, dtype=float)   # (k_det_out, K)
        self.pi = self.alpha @ self.beta.T                  # (K, K)
        self.gamma_list = [np.asarray(g, dtype=float) for g in gamma_list]
        self.gamma = np.hstack(self.gamma_list) if self.gamma_list else np.empty((model.neqs, 0), dtype=float)
        self.resid = np.asarray(resid, dtype=float)
        self.sigma_u = np.asarray(sigma_u, dtype=float)
        self.llf = float(llf)
        self.eig = np.asarray(eig, dtype=float)
        self.neqs = model.neqs
        self.coint_rank = model.coint_rank
        self.k_ar_diff = model.k_ar_diff
        self.nobs = len(self.resid)
        self.has_const_in = "ci" in model.deterministic
        self.has_trend_in = "li" in model.deterministic
        self.has_const_out = "co" in model.deterministic
        self.has_trend_out = "lo" in model.deterministic
        self.var_rep = self._build_var_rep()
        self.converged = True
        for arr in (self.alpha, self.beta, self.pi, self.resid, self.sigma_u, self.var_rep):
            arr.setflags(write=False)

    def _build_var_rep(self):
        """Convert VECM(k_ar_diff) to equivalent levels VAR(k_ar_diff + 1) coefficient matrices (p, K, K)."""
        k_diff = self.k_ar_diff
        k_dim = self.neqs
        eye_k = np.eye(k_dim, dtype=float)
        p_lev = k_diff + 1
        a_mats = np.zeros((p_lev, k_dim, k_dim), dtype=float)
        if k_diff == 0:
            a_mats[0] = eye_k + self.pi
        else:
            a_mats[0] = eye_k + self.pi + self.gamma_list[0]
            for j in range(1, k_diff):
                a_mats[j] = self.gamma_list[j] - self.gamma_list[j - 1]
            a_mats[k_diff] = -self.gamma_list[k_diff - 1]
        return a_mats

    def ma_rep(self, maxn=10):
        """Moving-average representation Phi_0..Phi_maxn in levels."""
        k_dim = self.neqs
        p_lev = self.k_ar_diff + 1
        phi = np.zeros((maxn + 1, k_dim, k_dim), dtype=float)
        phi[0] = np.eye(k_dim, dtype=float)
        for s in range(1, maxn + 1):
            acc = np.zeros((k_dim, k_dim), dtype=float)
            for j in range(1, min(s, p_lev) + 1):
                acc += phi[s - j] @ self.var_rep[j - 1]
            phi[s] = acc
        return phi

    def forecast_cov(self, steps):
        """Theoretical h-step forecast error covariance matrices Omega_1..Omega_steps."""
        phi = self.ma_rep(steps - 1)
        out = np.empty((steps, self.neqs, self.neqs), dtype=float)
        acc = np.zeros((self.neqs, self.neqs), dtype=float)
        for h in range(steps):
            acc = acc + phi[h] @ self.sigma_u @ phi[h].T
            out[h] = acc.copy()
        return out

    def coint_spreads(self, endog=None):
        """Evaluate the r stationary cointegrating equilibrium relations z_t = beta^T y_t (+ det_in)."""
        y = self.model.endog if endog is None else matrix(endog, self.neqs)
        z = y @ self.beta
        if self.det_coef_coint.shape[0] > 0:
            row = 0
            if self.has_const_in:
                z = z + self.det_coef_coint[row : row + 1]
                row += 1
            if self.has_trend_in:
                t_vec = np.arange(1, len(y) + 1, dtype=float)[:, None]
                z = z + t_vec @ self.det_coef_coint[row : row + 1]
        return z

    def forecast(self, steps=1, *, history=None, start_t=None):
        """Multi-step level forecasts of shape ``(steps, K)``."""
        h_steps = int(steps)
        if h_steps < 1:
            raise ValueError("steps must be >= 1")
        p_lev = self.k_ar_diff + 1
        hist = self.model.endog[-p_lev:] if history is None else matrix(history, self.neqs)[-p_lev:]
        if len(hist) < p_lev:
            raise ValueError(f"history must have at least {p_lev} rows")
        t0 = len(self.model.endog) if start_t is None else int(start_t)
        buf = np.vstack((hist, np.empty((h_steps, self.neqs), dtype=float)))
        # Constant & linear trend contributions in levels:
        c_total = np.zeros(self.neqs, dtype=float)
        d_in = np.zeros(self.neqs, dtype=float)
        d_out = np.zeros(self.neqs, dtype=float)
        row_in = 0
        if self.has_const_in:
            c_total += self.alpha @ self.det_coef_coint[row_in]
            row_in += 1
        if self.has_trend_in:
            d_in += self.alpha @ self.det_coef_coint[row_in]
        row_out = 0
        if self.has_const_out:
            c_total += self.det_coef_out[row_out]
            row_out += 1
        if self.has_trend_out:
            d_out += self.det_coef_out[row_out]

        for s in range(h_steps):
            y_next = c_total.copy()
            if self.has_trend_in:
                # Matches Lutkepohl / statsmodels _linear_trend(T, p, coint=True): t0 + s
                y_next = y_next + d_in * float(t0 + s)
            if self.has_trend_out:
                # Matches Lutkepohl / statsmodels _linear_trend(T, p, coint=False): t0 + 1 + s
                y_next = y_next + d_out * float(t0 + 1 + s)
            for lag in range(p_lev):
                y_next = y_next + buf[p_lev + s - 1 - lag] @ self.var_rep[lag].T
            buf[p_lev + s] = y_next
        return buf[p_lev:]

    def calibrate_forecast(self, endog_cal, max_steps=1):
        """Calibrate horizon-specific marginal, ellipsoidal, and online ACI VECM forecast bands."""
        return VECMCalibrated(self, endog_cal, max_steps=max_steps)

    def calibrate_spreads(self, endog_cal):
        """Calibrate distribution-free conformal equilibrium bands for cointegrating spreads."""
        return VECMSpreadCalibrated(self, endog_cal)

    def summary(self):
        return (
            f"VECM(k_ar_diff={self.k_ar_diff}, rank={self.coint_rank}, det={self.model.deterministic!r})   "
            f"K={self.neqs}   nobs={self.nobs}   llf={self.llf:.4f}"
        )


class VECM:
    """Vector Error Correction Model solved via Johansen reduced-rank MLE.

    Parameters
    ----------
    endog : array_like, shape (T, K)
        Multivariate time series in levels.
    k_ar_diff : int, default 1
        Number of lagged first-differences in the VECM (equals ``p - 1`` in levels VAR).
    coint_rank : int, default 1
        Cointegrating rank ``r`` with ``1 <= r < K``.
    deterministic : {"n", "co", "ci", "lo", "li", "cili"}, default "ci"
        Deterministic terms specification matching ``statsmodels.tsa.vector_ar.vecm.VECM``.
    """

    _VALID_DET = {"n", "co", "ci", "lo", "li", "colo", "coli", "cili"}

    def __init__(self, endog, k_ar_diff=1, coint_rank=1, deterministic="ci"):
        y = matrix(endog).copy()
        t_len, k_dim = y.shape
        k_diff = int(k_ar_diff)
        rank = int(coint_rank)
        if k_dim < 2:
            raise ValueError("VECM requires at least 2 series")
        if not 1 <= rank < k_dim:
            raise ValueError(f"coint_rank must satisfy 1 <= coint_rank < K={k_dim}; got {rank}")
        if k_diff < 0 or t_len <= k_diff + k_dim + 3:
            raise ValueError("Insufficient observations for VECM")
        if deterministic not in self._VALID_DET:
            raise ValueError(f"deterministic must be one of {sorted(self._VALID_DET)}")
        self.endog = y
        self.endog.setflags(write=False)
        self.neqs = k_dim
        self.k_ar_diff = k_diff
        self.coint_rank = rank
        self.deterministic = deterministic

    def fit(self):
        y = self.endog
        t_len, k_dim = y.shape
        k_diff = self.k_ar_diff
        r = self.coint_rank
        dy = np.diff(y, axis=0)
        t_eff = len(dy) - k_diff

        y0 = dy[k_diff:]                          # (t_eff, K) = Delta Y_t
        y1_base = y[k_diff : t_len - 1]           # (t_eff, K) = Y_{t-1}

        # Deterministic terms inside cointegrating relation vs outside (Lutkepohl / statsmodels).
        p_lev = k_diff + 1
        in_cols = [y1_base]
        if "ci" in self.deterministic:
            in_cols.append(np.ones((t_eff, 1), dtype=float))
        if "li" in self.deterministic:
            in_cols.append((np.arange(t_eff, dtype=float) + p_lev)[:, None])
        y1 = np.hstack(in_cols)
        k_det_in = y1.shape[1] - k_dim

        z_cols = [dy[k_diff - lag : len(dy) - lag] for lag in range(1, k_diff + 1)]
        det_out_cols = []
        if "co" in self.deterministic:
            det_out_cols.append(np.ones((t_eff, 1), dtype=float))
        if "lo" in self.deterministic:
            det_out_cols.append((np.arange(t_eff, dtype=float) + p_lev + 1.0)[:, None])
        k_det_out = len(det_out_cols)
        all_z = z_cols + det_out_cols
        z = np.hstack(all_z) if all_z else np.empty((t_eff, 0), dtype=float)

        r0 = _residualize(y0, z)
        r1 = _residualize(y1, z)
        eig, v_mat, _, _, _ = _solve_canonical_corr(r0, r1)

        # Normalize top r x r block of beta_star to I_r (Phillips triangular normalization).
        v_r = v_mat[:, :r]
        top = v_r[:r, :]
        try:
            beta_star = np.linalg.solve(top.T, v_r.T).T
        except np.linalg.LinAlgError:
            beta_star = v_r
        beta = beta_star[:k_dim, :]
        det_coef_in = beta_star[k_dim:, :]  # (k_det_in, r)

        # Conditional on beta_star, exact MLE for (alpha, Gamma, det_out) is OLS of y0 on [y1 @ beta_star, z].
        ec_term = y1 @ beta_star  # (t_eff, r)
        reg = np.hstack((ec_term, z)) if z.shape[1] > 0 else ec_term
        coef, _, _, _ = np.linalg.lstsq(reg, y0, rcond=None)
        alpha = coef[:r, :].T  # (K, r)
        rest = coef[r:, :]
        gamma_list = [rest[(lag - 1) * k_dim : lag * k_dim, :].T for lag in range(1, k_diff + 1)]
        det_coef_out = rest[k_diff * k_dim :, :] if k_det_out > 0 else np.empty((0, k_dim), dtype=float)
        resid = y0 - reg @ coef
        sigma_u = (resid.T @ resid) / t_eff
        sigma_u = 0.5 * (sigma_u + sigma_u.T)
        sign, logdet = np.linalg.slogdet(sigma_u)
        llf = -0.5 * t_eff * (k_dim * (math.log(2.0 * math.pi) + 1.0) + (logdet if sign > 0 else 0.0))

        # Keep det_out flags consistent with actual columns included (e.g. "li" implies unrestricted constant).
        return VECMResults(
            self,
            alpha,
            beta,
            gamma_list,
            det_coef_in,
            det_coef_out,
            resid,
            sigma_u,
            llf,
            eig[:k_dim],
        )


__all__ = [
    "coint_johansen",
    "JohansenResult",
    "VECM",
    "VECMResults",
    "VECMCalibrated",
    "VECMSpreadCalibrated",
]
