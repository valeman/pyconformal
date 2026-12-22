"""Multivariate time-series econometrics: VAR, GARCH, ADF, and KPSS."""
from fractions import Fraction
import math
import numpy as np

from ._common import array, check_alpha, critical, f_sf, matrix, p_two_sided, vector
from ._results import WaldTestResult
from .mixed import _nelder_mead

try:
    from numba import njit
except ImportError:
    def _garch_var_loop(eps2, omega, alpha, beta, init_var):
        n = len(eps2)
        p = len(alpha)
        q = len(beta)
        h = np.empty(n, dtype=float)
        for t in range(n):
            val = omega
            for i in range(p):
                val += alpha[i] * (eps2[t - 1 - i] if t - 1 - i >= 0 else init_var)
            for j in range(q):
                val += beta[j] * (h[t - 1 - j] if t - 1 - j >= 0 else init_var)
            h[t] = val if val > 1e-18 else 1e-18
        return h

    def _garch_neg_ll_scaled(ys, theta, has_const, p, q):
        mu_s = float(theta[0]) if has_const else 0.0
        off = 1 if has_const else 0
        omega_s = math.exp(max(min(float(theta[off]), 6.0), -18.0))
        logits = np.append(np.clip(theta[off + 1:], -20.0, 20.0), 0.0)
        logits -= np.max(logits)
        ex = np.exp(logits)
        probs = 0.9995 * ex / np.sum(ex)
        eps = ys - mu_s
        eps2 = eps * eps
        init_v = float(np.mean(eps2))
        h = _garch_var_loop(eps2, omega_s, probs[:p], probs[p:p + q], init_v)
        return 0.5 * float(np.sum(np.log(h) + eps2 / h))
else:
    @njit(cache=True)
    def _garch_var_loop(eps2, omega, alpha, beta, init_var):
        n = len(eps2)
        p = len(alpha)
        q = len(beta)
        h = np.empty(n, dtype=float)
        for t in range(n):
            val = omega
            for i in range(p):
                val += alpha[i] * (eps2[t - 1 - i] if t - 1 - i >= 0 else init_var)
            for j in range(q):
                val += beta[j] * (h[t - 1 - j] if t - 1 - j >= 0 else init_var)
            h[t] = val if val > 1e-18 else 1e-18
        return h

    @njit(cache=True)
    def _garch_neg_ll_scaled(ys, theta, has_const, p, q):
        n = len(ys)
        mu_s = theta[0] if has_const else 0.0
        off = 1 if has_const else 0
        om_raw = theta[off]
        if om_raw > 6.0:
            om_raw = 6.0
        elif om_raw < -18.0:
            om_raw = -18.0
        omega_s = math.exp(om_raw)

        m = p + q
        logits = np.empty(m + 1, dtype=np.float64)
        mx = 0.0
        for i in range(m):
            v = theta[off + 1 + i]
            if v > 20.0:
                v = 20.0
            elif v < -20.0:
                v = -20.0
            logits[i] = v
            if v > mx:
                mx = v
        logits[m] = 0.0
        s_ex = 0.0
        for i in range(m + 1):
            ev = math.exp(logits[i] - mx)
            logits[i] = ev
            s_ex += ev
        scale_p = 0.9995 / s_ex

        init_v = 0.0
        for t in range(n):
            e = ys[t] - mu_s
            init_v += e * e
        init_v /= n

        if p == 1 and q == 1:
            a0 = logits[0] * scale_p
            b0 = logits[1] * scale_p
            prev_e2 = init_v
            prev_h = init_v
            acc = 0.0
            for t in range(n):
                ht = omega_s + a0 * prev_e2 + b0 * prev_h
                if ht < 1e-18:
                    ht = 1e-18
                e = ys[t] - mu_s
                e2 = e * e
                acc += math.log(ht) + e2 / ht
                prev_e2 = e2
                prev_h = ht
            return 0.5 * acc

        a_vec = np.empty(p, dtype=np.float64)
        for i in range(p):
            a_vec[i] = logits[i] * scale_p
        b_vec = np.empty(q, dtype=np.float64)
        for j in range(q):
            b_vec[j] = logits[p + j] * scale_p
        eps2 = np.empty(n, dtype=np.float64)
        for t in range(n):
            e = ys[t] - mu_s
            eps2[t] = e * e
        h = np.empty(n, dtype=np.float64)
        acc = 0.0
        for t in range(n):
            val = omega_s
            for i in range(p):
                val += a_vec[i] * (eps2[t - 1 - i] if t - 1 - i >= 0 else init_v)
            for j in range(q):
                val += b_vec[j] * (h[t - 1 - j] if t - 1 - j >= 0 else init_v)
            if val < 1e-18:
                val = 1e-18
            h[t] = val
            acc += math.log(val) + eps2[t] / val
        return 0.5 * acc


def _var_design(y, lags, trend):
    t_len, k = y.shape
    t_eff = t_len - lags
    cols = []
    if trend in ("c", "ct"):
        cols.append(np.ones((t_eff, 1), dtype=float))
    if trend == "ct":
        cols.append(np.arange(1, t_eff + 1, dtype=float)[:, None])
    for lag in range(1, lags + 1):
        cols.append(y[lags - lag:t_len - lag])
    z = np.hstack(cols) if cols else np.empty((t_eff, 0), dtype=float)
    return z, y[lags:]


class VARCalibrated:
    """Horizon-specific marginal and joint ellipsoidal conformal forecast bands for VAR."""
    def __init__(self, fit, endog_cal, max_steps):
        self._fit = fit
        y_cal = matrix(endog_cal, fit.neqs)
        if len(y_cal) < max_steps + 1:
            raise ValueError("Calibration block must have at least steps + 1 rows")
        p = fit.k_ar
        k = fit.neqs
        history = np.vstack((fit.model.endog[-p:], y_cal)) if p > 0 else y_cal
        n_origins = len(y_cal) - max_steps + 1
        errors = np.empty((n_origins, max_steps, k), dtype=float)
        for i in range(n_origins):
            window = history[i:i + p] if p > 0 else history[:0]
            fc = fit.forecast(window, steps=max_steps)
            errors[i] = y_cal[i:i + max_steps] - fc
        self._abs_scores = np.sort(np.abs(errors), axis=0)  # (n_origins, max_steps, k)
        # Joint whitened Mahalanobis norms for each horizon h using forecast covariance Omega_h.
        omegas = fit._forecast_covs(max_steps)
        maha = np.empty((n_origins, max_steps), dtype=float)
        for h in range(max_steps):
            chol = np.linalg.cholesky(omegas[h])
            whitened = np.linalg.solve(chol, errors[:, h, :].T).T
            maha[:, h] = np.sqrt(np.sum(whitened * whitened, axis=1))
        self._maha_scores = np.sort(maha, axis=0)
        self._max_steps = max_steps
        self._n_origins = n_origins

    def _split_rank(self, alpha):
        check_alpha(alpha)
        return math.ceil((self._n_origins + 1) * (1 - Fraction(str(alpha))))

    def predict_interval(self, y, steps=None, alpha=.1):
        """Per-series horizon-specific conformal intervals, shape (steps, K, 2)."""
        h = self._max_steps if steps is None else int(steps)
        if h < 1 or h > self._max_steps:
            raise ValueError(f"steps must be between 1 and {self._max_steps}")
        fc = self._fit.forecast(y, steps=h)
        rank = self._split_rank(alpha)
        if rank > self._n_origins:
            rad = np.full((h, self._fit.neqs), math.inf)
        else:
            rad = self._abs_scores[rank - 1, :h, :]
        return np.stack((fc - rad, fc + rad), axis=-1)

    def ellipsoid_radius(self, step=1, alpha=.1):
        """Conformal Mahalanobis radius for joint K-dimensional forecast ellipsoid at horizon `step`."""
        h = int(step)
        if h < 1 or h > self._max_steps:
            raise ValueError(f"step must be between 1 and {self._max_steps}")
        rank = self._split_rank(alpha)
        if rank > self._n_origins:
            return math.inf
        return float(self._maha_scores[rank - 1, h - 1])


class VARResults:
    """Fitted Vector Autoregression with IRF, FEVD, Granger causality, and conformal bands."""
    def __init__(self, model, coefs, intercept, trend_coef, z, resid, sigma_u, trend):
        self.model = model
        self.coefs = coefs  # shape (p, K, K)
        self.intercept = intercept  # shape (K,)
        self.trend_coef = trend_coef  # shape (K,) or None
        self._z = z
        self.resid = resid
        self.sigma_u = sigma_u
        self.trend = trend
        self.k_ar, self.neqs, _ = coefs.shape
        self.nobs = len(resid)
        self.k_trend = (2 if trend == "ct" else (1 if trend == "c" else 0))
        self.df_model = self.k_ar * self.neqs + self.k_trend
        self.df_resid = self.nobs - self.df_model
        self._ztz_inv = np.linalg.inv(z.T @ z)
        # Standard errors for each regressor row x equation col
        diag_z = np.diag(self._ztz_inv)
        diag_s = np.diag(sigma_u)
        self.bse = np.sqrt(np.maximum(np.outer(diag_z, diag_s), 0.0))
        # Gaussian log-likelihood & information criteria (Lütkepohl convention)
        sigma_ml = (resid.T @ resid) / self.nobs
        sign, logdet = np.linalg.slogdet(sigma_ml)
        if sign <= 0:
            raise ValueError("Singular residual covariance in VAR")
        self.llf = float(-0.5 * self.nobs * (self.neqs * (math.log(2.0 * math.pi) + 1.0) + logdet))
        k_free = self.k_ar * self.neqs * self.neqs + self.k_trend * self.neqs
        self.aic = float(logdet + 2.0 * k_free / self.nobs)
        self.bic = float(logdet + math.log(self.nobs) * k_free / self.nobs)
        self.hqic = float(logdet + 2.0 * math.log(math.log(max(self.nobs, 3))) * k_free / self.nobs)
        fpe_factor = ((self.nobs + self.df_model) / max(self.df_resid, 1)) ** self.neqs
        self.fpe = float(fpe_factor * math.exp(logdet))
        for arr in (self.coefs, self.intercept, self.resid, self.sigma_u, self.bse):
            arr.setflags(write=False)

    def is_stable(self):
        """Return True iff all companion-matrix eigenvalues have modulus strictly < 1."""
        p, k = self.k_ar, self.neqs
        if p == 0:
            return True
        comp = np.zeros((k * p, k * p), dtype=float)
        for lag in range(p):
            comp[:k, lag * k:(lag + 1) * k] = self.coefs[lag]
        if p > 1:
            comp[k:, :-k] = np.eye(k * (p - 1), dtype=float)
        return bool(np.max(np.abs(np.linalg.eigvals(comp))) < 1.0)

    def ma_rep(self, maxn=10):
        """Moving-average representation matrices Phi_0, ..., Phi_maxn, shape (maxn+1, K, K)."""
        k, p = self.neqs, self.k_ar
        phis = np.zeros((maxn + 1, k, k), dtype=float)
        phis[0] = np.eye(k, dtype=float)
        for h in range(1, maxn + 1):
            acc = np.zeros((k, k), dtype=float)
            for j in range(1, min(h, p) + 1):
                acc += phis[h - j] @ self.coefs[j - 1]
            phis[h] = acc
        return phis

    def _forecast_covs(self, steps):
        phis = self.ma_rep(steps - 1)
        covs = np.empty((steps, self.neqs, self.neqs), dtype=float)
        acc = np.zeros((self.neqs, self.neqs), dtype=float)
        for h in range(steps):
            acc = acc + phis[h] @ self.sigma_u @ phis[h].T
            covs[h] = acc
        return covs

    def forecast(self, y, steps):
        """Multi-step point forecast from trailing `p` observations, shape (steps, K)."""
        steps = int(steps)
        if steps < 1:
            raise ValueError("steps must be >= 1")
        y_hist = matrix(y, self.neqs)
        if len(y_hist) < self.k_ar:
            raise ValueError(f"y must contain at least {self.k_ar} trailing rows")
        buf = list(y_hist[-self.k_ar:]) if self.k_ar > 0 else []
        out = np.empty((steps, self.neqs), dtype=float)
        for h in range(steps):
            val = self.intercept.copy()
            if self.trend_coef is not None:
                val += self.trend_coef * (self.nobs + h + 1)
            for lag in range(self.k_ar):
                val += self.coefs[lag] @ buf[-1 - lag]
            out[h] = val
            if self.k_ar > 0:
                buf.append(val)
        return out

    def forecast_interval(self, y, steps, alpha=.05):
        """Classical Gaussian forecast intervals: returns (point, lower, upper)."""
        fc = self.forecast(y, steps)
        covs = self._forecast_covs(int(steps))
        q = critical(check_alpha(alpha), None)
        se = np.sqrt(np.maximum(np.diagonal(covs, axis1=1, axis2=2), 0.0))
        return fc, fc - q * se, fc + q * se

    def irf(self, periods=10, orth=True):
        """Impulse response functions, shape (periods + 1, K, K)."""
        phis = self.ma_rep(int(periods))
        if not orth:
            return phis
        chol = np.linalg.cholesky(self.sigma_u)
        return np.einsum("hij,jk->hik", phis, chol)

    def fevd(self, periods=10):
        """Forecast error variance decomposition, shape (K, periods, K)."""
        h = int(periods)
        orth = self.irf(h - 1, orth=True)  # (h, K, K)
        sq = orth * orth
        cum = np.cumsum(sq, axis=0)  # (h, K, K): cum[s, i, j] = contrib of shock j to var(i) at h=s+1
        tot = np.maximum(np.sum(cum, axis=2, keepdims=True), 1e-300)
        decomp = cum / tot
        return np.transpose(decomp, (1, 0, 2))

    def test_causality(self, caused, causing):
        """Granger causality F-test that all lags of `causing` are zero in `caused`."""
        caused_ix = [int(caused)] if np.isscalar(caused) else [int(c) for c in caused]
        causing_ix = [int(causing)] if np.isscalar(causing) else [int(c) for c in causing]
        if self.k_ar == 0:
            raise ValueError("Granger causality requires lags >= 1")
        m = self._z.shape[1]
        b_full = np.linalg.lstsq(self._z, self.model.endog[self.k_ar:], rcond=None)[0]
        # Vectorize column-major: vec(B) has covariance kron(sigma_u, ztz_inv).
        cov_full = np.kron(self.sigma_u, self._ztz_inv)
        vec_b = b_full.T.ravel()  # eq-major: eq i occupies [i*m : (i+1)*m]
        sel = []
        for eq in caused_ix:
            for lag in range(self.k_ar):
                for j in causing_ix:
                    col = self.k_trend + lag * self.neqs + j
                    sel.append(eq * m + col)
        sel = np.asarray(sel, dtype=int)
        sub_b = vec_b[sel]
        sub_v = cov_full[np.ix_(sel, sel)]
        chi2 = max(0.0, float(sub_b @ np.linalg.solve(sub_v, sub_b)))
        df_num = len(sel)
        df_denom = self.neqs * self.df_resid
        fval = chi2 / df_num
        return WaldTestResult(fval, f_sf(fval, df_num, df_denom), df_num, df_denom, use_f=True)

    def calibrate_forecast(self, endog_cal, steps=1):
        """Compute rolling-origin conformal forecast bands on a held-out block."""
        return VARCalibrated(self, endog_cal, int(steps))

    def summary(self):
        return (f"VAR({self.k_ar})   K={self.neqs}   nobs={self.nobs}   "
                f"stable={self.is_stable()}   aic={self.aic:.4f}   bic={self.bic:.4f}")


class VAR:
    """Vector Autoregression VAR(p) with lag selection, IRF/FEVD, and conformal bands."""
    def __init__(self, endog):
        self.endog = matrix(endog).copy()
        if self.endog.shape[0] < 5:
            raise ValueError("VAR requires at least 5 time observations")
        self.endog.setflags(write=False)

    def fit(self, maxlags=None, *, ic=None, trend="c"):
        if trend not in ("c", "ct", "n"):
            raise ValueError("trend must be 'c', 'ct', or 'n'")
        t_len, k = self.endog.shape
        k_trend = 2 if trend == "ct" else (1 if trend == "c" else 0)
        if maxlags is None:
            maxlags = min(int(round(12.0 * (t_len / 100.0) ** 0.25)), max(1, (t_len - k_trend - 2) // (k + 1)))
        maxlags = int(maxlags)
        if maxlags < 0 or t_len - maxlags <= k * maxlags + k_trend:
            raise ValueError("Insufficient observations for requested maxlags")

        def _fit_order(p_ord, trim_start=None):
            start = p_ord if trim_start is None else trim_start
            y_sub = self.endog[start - p_ord:] if start > p_ord else self.endog
            z, y_eff = _var_design(y_sub, p_ord, trend)
            b, _, rank, _ = np.linalg.lstsq(z, y_eff, rcond=None)
            if rank < z.shape[1] or len(y_eff) <= z.shape[1]:
                raise ValueError("Rank-deficient VAR design matrix")
            resid = y_eff - z @ b
            sigma_u = (resid.T @ resid) / (len(y_eff) - z.shape[1])
            intercept = b[0].copy() if trend in ("c", "ct") else np.zeros(k, dtype=float)
            t_coef = b[1].copy() if trend == "ct" else None
            coefs = np.empty((p_ord, k, k), dtype=float)
            for lag in range(p_ord):
                block = b[k_trend + lag * k:k_trend + (lag + 1) * k]
                coefs[lag] = block.T
            return VARResults(self, coefs, intercept, t_coef, z, resid, sigma_u, trend)

        if ic is None:
            return _fit_order(maxlags)
        ic_key = ic.lower()
        if ic_key not in ("aic", "bic", "hqic", "fpe"):
            raise ValueError("ic must be 'aic', 'bic', 'hqic', or 'fpe'")
        best_p = 1
        best_score = math.inf
        for p_try in range(1, maxlags + 1):
            res_try = _fit_order(p_try, trim_start=maxlags)
            score = getattr(res_try, ic_key)
            if score < best_score:
                best_score = score
                best_p = p_try
        return _fit_order(best_p)


class GARCHCalibrated:
    """Volatility-normalized split-conformal prediction intervals for GARCH returns."""
    def __init__(self, fit, endog_cal):
        self._fit = fit
        y_cal = array(endog_cal, "endog_cal")
        if y_cal.ndim != 1 or len(y_cal) < 2:
            raise ValueError("endog_cal must be a 1D array with at least 2 observations")
        # Roll conditional variance forward through calibration sample using frozen fit.
        eps_cal = y_cal - fit.mu
        eps_all = np.concatenate((fit.resid, eps_cal))
        h_all = _garch_var_loop(eps_all * eps_all, fit.omega, fit.alpha, fit.beta, fit._init_var)
        h_cal = h_all[len(fit.resid):]
        z_scores = np.abs(eps_cal) / np.sqrt(h_cal)
        self._scores = np.sort(z_scores)
        self._scores.setflags(write=False)
        self._last_eps2 = float(eps_cal[-1] ** 2)
        self._last_h = float(h_cal[-1])

    def quantile(self, alpha=.1):
        check_alpha(alpha)
        k = math.ceil((len(self._scores) + 1) * (1 - Fraction(str(alpha))))
        return float(self._scores[k - 1]) if k <= len(self._scores) else math.inf

    def predict_interval(self, horizon=1, alpha=.1):
        """Return volatility-scaled conformal return intervals for steps 1..horizon, shape (horizon, 2)."""
        h_steps = int(horizon)
        if h_steps < 1:
            raise ValueError("horizon must be >= 1")
        f = self._fit
        pers = float(np.sum(f.alpha) + np.sum(f.beta))
        var_1 = f.omega + float(f.alpha[0]) * self._last_eps2 + float(f.beta[0]) * self._last_h
        vars_h = np.empty(h_steps, dtype=float)
        vars_h[0] = max(var_1, 1e-18)
        for s in range(1, h_steps):
            vars_h[s] = f.omega + pers * vars_h[s - 1]
        q = self.quantile(alpha)
        rad = q * np.sqrt(vars_h)
        return np.column_stack((f.mu - rad, f.mu + rad))


class GARCHResults:
    """Fitted GARCH(p, q) volatility model with QML inference and conformal calibration."""
    def __init__(self, model, mu, omega, alpha, beta, cond_var, llf, cov_qml, init_var):
        self.model = model
        self.mu = float(mu)
        self.omega = float(omega)
        self.alpha = np.asarray(alpha, dtype=float)
        self.beta = np.asarray(beta, dtype=float)
        self.params = np.concatenate(([self.mu, self.omega], self.alpha, self.beta))
        self.conditional_volatility = np.sqrt(cond_var)
        self.conditional_variance = cond_var
        self.resid = model.endog - self.mu
        self.std_resid = self.resid / self.conditional_volatility
        self.llf = float(llf)
        self._cov = cov_qml
        self._init_var = float(init_var)
        self.bse = np.sqrt(np.maximum(np.diag(cov_qml), 0.0))
        self.nobs = len(model.endog)
        self.persistence = float(np.sum(self.alpha) + np.sum(self.beta))
        k_p = len(self.params)
        self.aic = 2.0 * (k_p - self.llf)
        self.bic = math.log(self.nobs) * k_p - 2.0 * self.llf
        self.converged = True
        for arr in (self.alpha, self.beta, self.params, self.conditional_volatility,
                    self.conditional_variance, self.resid, self.std_resid, self.bse):
            arr.setflags(write=False)

    def forecast_variance(self, horizon=1):
        """Multi-step conditional variance forecast from end of training sample."""
        h_steps = int(horizon)
        if h_steps < 1:
            raise ValueError("horizon must be >= 1")
        out = np.empty(h_steps, dtype=float)
        p, q = len(self.alpha), len(self.beta)
        eps2_hist = list(self.resid[-p:] ** 2)
        var_hist = list(self.conditional_variance[-q:])
        for s in range(h_steps):
            val = self.omega
            for i in range(p):
                val += self.alpha[i] * eps2_hist[-1 - i]
            for j in range(q):
                val += self.beta[j] * var_hist[-1 - j]
            out[s] = max(val, 1e-18)
            eps2_hist.append(out[s])
            var_hist.append(out[s])
        return out

    def calibrate(self, endog_cal):
        """Calibrate volatility-normalized split-conformal return intervals on held-out returns."""
        return GARCHCalibrated(self, endog_cal)

    def summary(self):
        return (f"GARCH({len(self.alpha)},{len(self.beta)})   n={self.nobs}   "
                f"omega={self.omega:.4g}   persistence={self.persistence:.4f}   llf={self.llf:.4f}")


class GARCH:
    """Pure-NumPy GARCH(p, q) conditional volatility model (Gaussian QML)."""
    def __init__(self, endog, p=1, q=1, *, mean="constant"):
        if mean not in ("constant", "zero"):
            raise ValueError("mean must be 'constant' or 'zero'")
        if not isinstance(p, (int, np.integer)) or p < 1 or not isinstance(q, (int, np.integer)) or q < 1:
            raise ValueError("p and q must be integers >= 1")
        y = array(endog, "endog")
        if y.ndim != 1 or len(y) < max(20, p + q + 5):
            raise ValueError("GARCH requires a 1D return series with at least 20 observations")
        self.endog = y.copy()
        self.endog.setflags(write=False)
        self.p = int(p)
        self.q = int(q)
        self.mean = mean

    def fit(self, *, tol=1e-8):
        y = self.endog
        n = len(y)
        p, q = self.p, self.q
        var_y = float(np.var(y))
        if var_y <= 0:
            raise ValueError("Series has zero variance")
        mu0 = float(np.mean(y)) if self.mean == "constant" else 0.0
        scale = math.sqrt(var_y)
        ys = (y - mu0) / scale  # rescale to unit variance for rock-solid optimization

        def unpack(theta):
            mu_s = theta[0] if self.mean == "constant" else 0.0
            off = 1 if self.mean == "constant" else 0
            omega_s = math.exp(max(min(float(theta[off]), 6.0), -18.0))
            logits = np.append(np.clip(theta[off + 1:], -20.0, 20.0), 0.0)
            logits -= np.max(logits)
            ex = np.exp(logits)
            probs = 0.9995 * ex / np.sum(ex)
            return mu_s, omega_s, probs[:p], probs[p:p + q]

        has_const = self.mean == "constant"

        def neg_ll_scaled(theta):
            return float(_garch_neg_ll_scaled(ys, theta, has_const, p, q))

        # Two clean starting points: moderate persistence and high persistence.
        starts = []
        for a0, b0 in ((0.08, 0.85), (0.15, 0.70)):
            w0 = max(1.0 - a0 - b0, 0.02)
            rem = max(0.9995 - a0 - b0, 0.02)
            la = [math.log((a0 / p) / rem)] * p
            lb = [math.log((b0 / q) / rem)] * q
            t0 = ([0.0] if self.mean == "constant" else []) + [math.log(w0)] + la + lb
            starts.append(np.array(t0, dtype=float))

        best_theta, best_val = None, math.inf
        for st in starts:
            th, val = _nelder_mead(neg_ll_scaled, st, tol=tol, maxiter=1200)
            if val < best_val:
                best_theta, best_val = th, val

        mu_s, omega_s, a_vec, b_vec = unpack(best_theta)
        mu = mu0 + mu_s * scale
        omega = omega_s * (scale ** 2)
        eps = y - mu
        eps2 = eps * eps
        init_var = float(np.mean(eps2))
        h = _garch_var_loop(eps2, omega, a_vec, b_vec, init_var)
        llf = float(-0.5 * (n * math.log(2.0 * math.pi) + np.sum(np.log(h) + eps2 / h)))

        # Bollerslev-Wooldridge QML sandwich covariance via central finite differences.
        params_nat = np.concatenate(([mu, omega], a_vec, b_vec))
        k_p = len(params_nat)

        def obs_ll(par):
            e_t = y - par[0]
            e2_t = e_t * e_t
            om_t = max(par[1], 1e-18)
            a_t = np.maximum(par[2:2 + p], 0.0)
            b_t = np.maximum(par[2 + p:], 0.0)
            h_t = _garch_var_loop(e2_t, om_t, a_t, b_t, init_var)
            return -0.5 * (math.log(2.0 * math.pi) + np.log(h_t) + e2_t / h_t)

        scores = np.empty((n, k_p), dtype=float)
        step_vec = np.maximum(1e-5 * np.abs(params_nat), 1e-6)
        for j in range(k_p):
            dp = np.zeros(k_p, dtype=float)
            dp[j] = step_vec[j]
            scores[:, j] = (obs_ll(params_nat + dp) - obs_ll(params_nat - dp)) / (2.0 * step_vec[j])
        meat = scores.T @ scores
        hess = np.zeros((k_p, k_p), dtype=float)
        base_ll = float(np.sum(obs_ll(params_nat)))
        for i in range(k_p):
            di = np.zeros(k_p, dtype=float)
            di[i] = step_vec[i]
            f_plus = float(np.sum(obs_ll(params_nat + di)))
            f_minus = float(np.sum(obs_ll(params_nat - di)))
            hess[i, i] = (f_plus - 2.0 * base_ll + f_minus) / (step_vec[i] ** 2)
            for j in range(i + 1, k_p):
                dj = np.zeros(k_p, dtype=float)
                dj[j] = step_vec[j]
                f_pp = float(np.sum(obs_ll(params_nat + di + dj)))
                f_pm = float(np.sum(obs_ll(params_nat + di - dj)))
                f_mp = float(np.sum(obs_ll(params_nat - di + dj)))
                f_mm = float(np.sum(obs_ll(params_nat - di - dj)))
                val = (f_pp - f_pm - f_mp + f_mm) / (4.0 * step_vec[i] * step_vec[j])
                hess[i, j] = hess[j, i] = val
        try:
            bread_inv = np.linalg.inv(-hess)
            cov_qml = bread_inv @ meat @ bread_inv
            if not np.all(np.isfinite(cov_qml)) or np.any(np.diag(cov_qml) < 0):
                raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:
            cov_qml = np.linalg.pinv(meat)
        return GARCHResults(self, mu, omega, a_vec, b_vec, h, llf, cov_qml, init_var)


# MacKinnon (2010) critical value response-surface coefficients (tau_inf, tau_1, tau_2)
_ADF_CRIT = {
    "n": {"1%": (-2.56574, -2.2358, -3.627), "5%": (-1.94100, -0.2686, -3.365), "10%": (-1.61682, 0.2656, -2.714)},
    "c": {"1%": (-3.43035, -6.5393, -16.786), "5%": (-2.86154, -2.8903, -4.234), "10%": (-2.56677, -1.5384, -2.809)},
    "ct": {"1%": (-3.95877, -9.0531, -28.428), "5%": (-3.41049, -4.3904, -9.036), "10%": (-3.12705, -2.5856, -3.925)},
}


def adfuller(x, maxlag=None, regression="c", autolag="AIC"):
    """Augmented Dickey-Fuller unit-root test (exact stat + MacKinnon critical values)."""
    if regression not in ("c", "ct", "n"):
        raise ValueError("regression must be 'c', 'ct', or 'n'")
    y = array(x, "x")
    if y.ndim != 1 or len(y) < 10:
        raise ValueError("adfuller requires a 1D series with at least 10 observations")
    n = len(y)
    if maxlag is None:
        maxlag = min(int(math.ceil(12.0 * (n / 100.0) ** 0.25)), (n - 5) // 2)
    maxlag = int(maxlag)
    dy = np.diff(y)

    def _run_lag(k_lag, trim=None):
        start = k_lag if trim is None else trim
        y_dep = dy[start:]
        t_eff = len(y_dep)
        cols = [y[start:n - 1]]
        for j in range(1, k_lag + 1):
            cols.append(dy[start - j:len(dy) - j])
        if regression in ("c", "ct"):
            cols.append(np.ones(t_eff, dtype=float))
        if regression == "ct":
            cols.append(np.arange(1, t_eff + 1, dtype=float))
        x_mat = np.column_stack(cols)
        b, _, _, _ = np.linalg.lstsq(x_mat, y_dep, rcond=None)
        resid = y_dep - x_mat @ b
        df_r = t_eff - x_mat.shape[1]
        s2 = float(resid @ resid) / df_r
        se0 = math.sqrt(max(s2 * float(np.linalg.inv(x_mat.T @ x_mat)[0, 0]), 1e-300))
        tstat = float(b[0] / se0)
        llf = -0.5 * t_eff * (math.log(2.0 * math.pi * max(float(resid @ resid) / t_eff, 1e-300)) + 1.0)
        k_par = x_mat.shape[1]
        aic = 2.0 * k_par - 2.0 * llf
        bic = math.log(t_eff) * k_par - 2.0 * llf
        return tstat, t_eff, aic, bic

    if autolag is None:
        usedlag = maxlag
    else:
        al = autolag.upper()
        if al not in ("AIC", "BIC"):
            raise ValueError("autolag must be 'AIC', 'BIC', or None")
        best_ic = math.inf
        usedlag = 0
        for k_try in range(maxlag + 1):
            _, _, aic, bic = _run_lag(k_try, trim=maxlag)
            val = aic if al == "AIC" else bic
            if val < best_ic:
                best_ic = val
                usedlag = k_try

    tstat, nobs, _, _ = _run_lag(usedlag)
    crit = {}
    for lvl, (c0, c1, c2) in _ADF_CRIT[regression].items():
        crit[lvl] = float(c0 + c1 / nobs + c2 / (nobs * nobs))
    # Piecewise log-linear / normal tail interpolation of p-value from critical table
    cv1, cv5, cv10 = crit["1%"], crit["5%"], crit["10%"]
    if tstat <= cv1:
        pval = max(1e-12, 0.01 * math.exp(2.0 * (tstat - cv1)))
    elif tstat <= cv5:
        frac = (tstat - cv1) / (cv5 - cv1)
        pval = 0.01 + 0.04 * frac
    elif tstat <= cv10:
        frac = (tstat - cv5) / (cv10 - cv5)
        pval = 0.05 + 0.05 * frac
    else:
        pval = min(0.999, 0.10 + 0.899 * (1.0 - math.exp(-max(tstat - cv10, 0.0) * 0.6)))
    return {
        "statistic": tstat,
        "pvalue": float(pval),
        "usedlag": int(usedlag),
        "nobs": int(nobs),
        "critical_values": crit,
    }


_KPSS_TABLE = {
    "c": (np.array([0.347, 0.463, 0.574, 0.739]), np.array([0.10, 0.05, 0.025, 0.01])),
    "ct": (np.array([0.119, 0.146, 0.176, 0.216]), np.array([0.10, 0.05, 0.025, 0.01])),
}


def kpss(x, regression="c", nlags="auto"):
    """Kwiatkowski-Phillips-Schmidt-Shin (KPSS) stationarity test (exact Bartlett LRV)."""
    if regression not in ("c", "ct"):
        raise ValueError("regression must be 'c' or 'ct'")
    y = array(x, "x")
    if y.ndim != 1 or len(y) < 10:
        raise ValueError("kpss requires a 1D series with at least 10 observations")
    n = len(y)
    if regression == "c":
        resid = y - np.mean(y)
    else:
        t_idx = np.arange(1, n + 1, dtype=float)
        x_mat = np.column_stack((np.ones(n, dtype=float), t_idx))
        b = np.linalg.lstsq(x_mat, y, rcond=None)[0]
        resid = y - x_mat @ b

    if nlags == "auto":
        lags = int(math.ceil(12.0 * (n / 100.0) ** 0.25))
    elif nlags == "legacy":
        lags = int(math.ceil(4.0 * (n / 100.0) ** 0.25))
    else:
        lags = int(nlags)
        if lags < 0:
            raise ValueError("nlags must be >= 0")
    lags = min(lags, n - 1)

    s_partial = np.cumsum(resid)
    eta_num = float(np.sum(s_partial * s_partial)) / (n * n)
    s2 = float(resid @ resid) / n
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        cov_l = float(resid[lag:] @ resid[:-lag]) / n
        s2 += 2.0 * w * cov_l
    if s2 <= 0:
        raise ValueError("Non-positive long-run variance estimate in KPSS")
    stat = eta_num / s2

    cvs, ps = _KPSS_TABLE[regression]
    if stat <= cvs[0]:
        pval = 0.10
    elif stat >= cvs[-1]:
        pval = 0.01
    else:
        pval = float(np.interp(stat, cvs, ps))
    crit = {"10%": float(cvs[0]), "5%": float(cvs[1]), "2.5%": float(cvs[2]), "1%": float(cvs[3])}
    return {
        "statistic": float(stat),
        "pvalue": pval,
        "lags": int(lags),
        "critical_values": crit,
    }
