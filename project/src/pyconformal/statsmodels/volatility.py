"""Conformal Volatility Suite: GJR-GARCH, EGARCH, APARCH, Student-t GARCH, Conformal VaR/ES & Online ACI.

Pure-NumPy with optional Numba JIT acceleration (zero ``arch`` or ``scipy`` dependencies).
Supports Gaussian QML and exact Student-t MLE innovations, asymmetric two-sided
volatility-normalized conformal return intervals, direct multi-step cumulative VaR/ES,
and strictly causal online ACI calibration under volatility regime shifts.
"""
from __future__ import annotations

from fractions import Fraction
import math
import numpy as np

from ._common import array, check_alpha
from .mixed import _nelder_mead

try:
    from numba import njit as _nb_njit

    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False


# ----------------------------------------------------------------- Fast Variance Recursions


def _gjr_var_py(eps2, neg_eps2, omega, alpha, gamma, beta, init_var):
    n = len(eps2)
    p, o, q = len(alpha), len(gamma), len(beta)
    h = np.empty(n, dtype=float)
    half_init = 0.5 * init_var
    for t in range(n):
        val = omega
        for i in range(p):
            val += alpha[i] * (eps2[t - 1 - i] if t - 1 - i >= 0 else init_var)
        for j in range(o):
            val += gamma[j] * (neg_eps2[t - 1 - j] if t - 1 - j >= 0 else half_init)
        for k in range(q):
            val += beta[k] * (h[t - 1 - k] if t - 1 - k >= 0 else init_var)
        h[t] = val if val > 1e-18 else 1e-18
    return h


def _egarch_var_py(eps, omega, alpha, gamma, beta, init_var, ez_abs):
    n = len(eps)
    p, o, q = len(alpha), len(gamma), len(beta)
    log_h = np.empty(n, dtype=float)
    log_init = math.log(max(init_var, 1e-18))
    for t in range(n):
        val = omega
        for i in range(p):
            if t - 1 - i >= 0:
                z = eps[t - 1 - i] / math.exp(0.5 * log_h[t - 1 - i])
                val += alpha[i] * (abs(z) - ez_abs)
        for j in range(o):
            if t - 1 - j >= 0:
                z = eps[t - 1 - j] / math.exp(0.5 * log_h[t - 1 - j])
                val += gamma[j] * z
        for k in range(q):
            val += beta[k] * (log_h[t - 1 - k] if t - 1 - k >= 0 else log_init)
        if val > 30.0:
            val = 30.0
        elif val < -30.0:
            val = -30.0
        log_h[t] = val
    return np.exp(log_h)


def _aparch_var_py(eps, omega, alpha, gamma, beta, delta, init_var):
    n = len(eps)
    p, o, q = len(alpha), len(gamma), len(beta)
    sig_d = np.empty(n, dtype=float)
    init_sd = max(init_var, 1e-18) ** (0.5 * delta)
    for t in range(n):
        val = omega
        for i in range(p):
            if t - 1 - i >= 0:
                e = eps[t - 1 - i]
                g_i = gamma[i] if i < o else 0.0
                term = abs(e) - g_i * e
                val += alpha[i] * (max(term, 1e-18) ** delta)
            else:
                val += alpha[i] * init_sd
        for k in range(q):
            val += beta[k] * (sig_d[t - 1 - k] if t - 1 - k >= 0 else init_sd)
        sig_d[t] = val if val > 1e-18 else 1e-18
    return sig_d ** (2.0 / delta)


if _HAS_NUMBA:

    @_nb_njit(cache=True)
    def _gjr_var_loop(eps2, neg_eps2, omega, alpha, gamma, beta, init_var):
        n = len(eps2)
        p, o, q = len(alpha), len(gamma), len(beta)
        h = np.empty(n, dtype=np.float64)
        half_init = 0.5 * init_var
        for t in range(n):
            val = omega
            for i in range(p):
                val += alpha[i] * (eps2[t - 1 - i] if t - 1 - i >= 0 else init_var)
            for j in range(o):
                val += gamma[j] * (neg_eps2[t - 1 - j] if t - 1 - j >= 0 else half_init)
            for k in range(q):
                val += beta[k] * (h[t - 1 - k] if t - 1 - k >= 0 else init_var)
            h[t] = val if val > 1e-18 else 1e-18
        return h

    @_nb_njit(cache=True)
    def _egarch_var_loop(eps, omega, alpha, gamma, beta, init_var, ez_abs):
        n = len(eps)
        p, o, q = len(alpha), len(gamma), len(beta)
        log_h = np.empty(n, dtype=np.float64)
        h = np.empty(n, dtype=np.float64)
        log_init = math.log(init_var if init_var > 1e-18 else 1e-18)
        for t in range(n):
            val = omega
            for i in range(p):
                if t - 1 - i >= 0:
                    z = eps[t - 1 - i] / math.sqrt(h[t - 1 - i])
                    val += alpha[i] * (abs(z) - ez_abs)
            for j in range(o):
                if t - 1 - j >= 0:
                    z = eps[t - 1 - j] / math.sqrt(h[t - 1 - j])
                    val += gamma[j] * z
            for k in range(q):
                val += beta[k] * (log_h[t - 1 - k] if t - 1 - k >= 0 else log_init)
            if val > 30.0:
                val = 30.0
            elif val < -30.0:
                val = -30.0
            log_h[t] = val
            h[t] = math.exp(val)
        return h

    @_nb_njit(cache=True)
    def _aparch_var_loop(eps, omega, alpha, gamma, beta, delta, init_var):
        n = len(eps)
        p, o, q = len(alpha), len(gamma), len(beta)
        sig_d = np.empty(n, dtype=np.float64)
        h = np.empty(n, dtype=np.float64)
        init_sd = (init_var if init_var > 1e-18 else 1e-18) ** (0.5 * delta)
        inv_exp = 2.0 / delta
        for t in range(n):
            val = omega
            for i in range(p):
                if t - 1 - i >= 0:
                    e = eps[t - 1 - i]
                    g_i = gamma[i] if i < o else 0.0
                    term = abs(e) - g_i * e
                    if term < 1e-18:
                        term = 1e-18
                    val += alpha[i] * (term ** delta)
                else:
                    val += alpha[i] * init_sd
            for k in range(q):
                val += beta[k] * (sig_d[t - 1 - k] if t - 1 - k >= 0 else init_sd)
            if val < 1e-18:
                val = 1e-18
            sig_d[t] = val
            h[t] = val ** inv_exp
        return h

    @_nb_njit(cache=True)
    def _student_t_neg_ll_nb(eps2, h, nu):
        n = len(eps2)
        c = (
            math.lgamma(0.5 * (nu + 1.0))
            - math.lgamma(0.5 * nu)
            - 0.5 * math.log(math.pi * (nu - 2.0))
        )
        half_np1 = 0.5 * (nu + 1.0)
        nm2 = nu - 2.0
        acc = 0.0
        for t in range(n):
            ht = h[t]
            acc += -c + 0.5 * math.log(ht) + half_np1 * math.log1p(eps2[t] / (nm2 * ht))
        return acc

    @_nb_njit(cache=True)
    def _normal_neg_ll_nb(eps2, h):
        n = len(eps2)
        acc = 0.0
        for t in range(n):
            ht = h[t]
            acc += math.log(ht) + eps2[t] / ht
        return 0.5 * (n * math.log(2.0 * math.pi) + acc)

else:
    _gjr_var_loop = _gjr_var_py
    _egarch_var_loop = _egarch_var_py
    _aparch_var_loop = _aparch_var_py

    def _student_t_neg_ll_nb(eps2, h, nu):
        c = (
            math.lgamma(0.5 * (nu + 1.0))
            - math.lgamma(0.5 * nu)
            - 0.5 * math.log(math.pi * (nu - 2.0))
        )
        return float(
            -len(eps2) * c
            + 0.5 * np.sum(np.log(h))
            + 0.5 * (nu + 1.0) * np.sum(np.log1p(eps2 / ((nu - 2.0) * h)))
        )

    def _normal_neg_ll_nb(eps2, h):
        return float(0.5 * (len(eps2) * math.log(2.0 * math.pi) + np.sum(np.log(h) + eps2 / h)))


def _ez_abs_t(nu):
    """Exact E[|Z|] for standardized Student-t(nu) with unit variance (nu > 2)."""
    if nu is None or nu > 1e6:
        return math.sqrt(2.0 / math.pi)
    return 2.0 * math.sqrt((nu - 2.0) / math.pi) * math.exp(math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu)) / (nu - 1.0)


# ----------------------------------------------------------------- Conformal Volatility Calibration


class VolatilityCalibrated:
    """Distribution-free asymmetric/symmetric volatility-normalized conformal intervals, VaR, ES & online ACI.

    Works uniformly across ``GARCH``, ``GJRGARCH``, ``EGARCH``, and ``APARCH``.
    """

    def __init__(self, fit, endog_cal, *, max_horizon=1):
        self._fit = fit
        self.max_horizon = int(max(1, max_horizon))
        y_cal = array(endog_cal, "endog_cal").ravel()
        if len(y_cal) < max(2, self.max_horizon + 1):
            raise ValueError("endog_cal is too short for requested max_horizon")
        eps_cal = y_cal - fit.mu
        eps_all = np.concatenate((fit.resid, eps_cal))
        h_all = fit._eval_variance(eps_all)
        h_cal = h_all[len(fit.resid) :]
        z_signed = eps_cal / np.sqrt(h_cal)
        self._z_signed = np.sort(z_signed)
        self._z_abs = np.sort(np.abs(z_signed))
        self._z_signed.setflags(write=False)
        self._z_abs.setflags(write=False)
        self._cal_endog = y_cal.copy()
        self._cal_h = h_cal.copy()
        self._full_eps = eps_all.copy()
        self._full_h = h_all.copy()

        # Direct h-step standardized cumulative return scores for multi-day VaR/ES (h = 1..max_horizon).
        self._multi_z = {}
        self._multi_z[1] = self._z_signed
        if self.max_horizon > 1:
            n_cal = len(y_cal)
            for h_step in range(2, self.max_horizon + 1):
                n_o = n_cal - h_step + 1
                if n_o < 2:
                    continue
                zs = np.empty(n_o, dtype=float)
                for i in range(n_o):
                    cum_r = float(np.sum(eps_cal[i : i + h_step]))
                    v_path = fit._forecast_from_state(
                        eps_all[: len(fit.resid) + i], h_all[: len(fit.resid) + i], h_step
                    )
                    zs[i] = cum_r / math.sqrt(max(float(np.sum(v_path)), 1e-18))
                zs.sort()
                self._multi_z[h_step] = zs

    def quantile(self, alpha=0.1, *, mode="asymmetric"):
        """Return conformal standardized innovation quantile(s) at miscoverage ``alpha``."""
        a = check_alpha(alpha)
        n = len(self._z_signed)
        if mode == "symmetric":
            k = math.ceil((n + 1) * (1 - Fraction(str(a))))
            return float(self._z_abs[k - 1]) if k <= n else math.inf
        if mode == "asymmetric":
            k_lo = math.floor((n + 1) * (Fraction(str(a)) / 2))
            k_hi = math.ceil((n + 1) * (1 - Fraction(str(a)) / 2))
            q_lo = float(self._z_signed[k_lo - 1]) if k_lo >= 1 else -math.inf
            q_hi = float(self._z_signed[k_hi - 1]) if k_hi <= n else math.inf
            return q_lo, q_hi
        raise ValueError("mode must be 'asymmetric' or 'symmetric'")

    def predict_interval(self, horizon=1, alpha=0.1, *, mode="asymmetric"):
        """Volatility-scaled conformal return intervals for steps ``1..horizon``, shape ``(horizon, 2)``."""
        h_steps = int(horizon)
        if h_steps < 1:
            raise ValueError("horizon must be >= 1")
        vars_h = self._fit._forecast_from_state(self._full_eps, self._full_h, h_steps)
        sig_h = np.sqrt(np.maximum(vars_h, 1e-18))
        mu = self._fit.mu
        if mode == "symmetric":
            q = self.quantile(alpha, mode="symmetric")
            return np.column_stack((mu - q * sig_h, mu + q * sig_h))
        q_lo, q_hi = self.quantile(alpha, mode="asymmetric")
        return np.column_stack((mu + q_lo * sig_h, mu + q_hi * sig_h))

    def predict_var(self, horizon=1, alpha=0.05):
        """Distribution-free Conformal Value-at-Risk (left-tail return threshold) over ``horizon`` steps."""
        a = check_alpha(alpha)
        h_steps = int(horizon)
        if h_steps < 1:
            raise ValueError("horizon must be >= 1")
        vars_h = self._fit._forecast_from_state(self._full_eps, self._full_h, h_steps)
        cum_sig = math.sqrt(max(float(np.sum(vars_h)), 1e-18))
        zs = self._multi_z.get(h_steps, self._z_signed)
        n = len(zs)
        k_lo = math.floor((n + 1) * Fraction(str(a)))
        q_lo = float(zs[k_lo - 1]) if k_lo >= 1 else -math.inf
        return float(h_steps * self._fit.mu + q_lo * cum_sig)

    def predict_es(self, horizon=1, alpha=0.05):
        """Distribution-free Conformal Expected Shortfall (CVaR) over ``horizon`` steps."""
        a = check_alpha(alpha)
        h_steps = int(horizon)
        if h_steps < 1:
            raise ValueError("horizon must be >= 1")
        vars_h = self._fit._forecast_from_state(self._full_eps, self._full_h, h_steps)
        cum_sig = math.sqrt(max(float(np.sum(vars_h)), 1e-18))
        zs = self._multi_z.get(h_steps, self._z_signed)
        n = len(zs)
        k_lo = max(1, math.floor((n + 1) * Fraction(str(a))))
        tail_mean = float(np.mean(zs[:k_lo]))
        return float(h_steps * self._fit.mu + tail_mean * cum_sig)

    def run_online(self, endog_stream, alpha=0.05, *, gamma=0.02, window=250, mode="asymmetric"):
        """Strictly causal online ACI volatility-normalized intervals & VaR through volatility regime shocks."""
        a = check_alpha(alpha)
        y_s = array(endog_stream, "endog_stream").ravel()
        t_s = len(y_s)
        eps_s = y_s - self._fit.mu
        eps_all = np.concatenate((self._full_eps, eps_s))
        h_all = self._fit._eval_variance(eps_all)
        h_s = h_all[len(self._full_eps) :]
        sig_s = np.sqrt(np.maximum(h_s, 1e-18))

        z_buf = list((self._cal_endog - self._fit.mu) / np.sqrt(np.maximum(self._cal_h, 1e-18)))
        alpha_lo = 0.5 * a if mode == "asymmetric" else a
        alpha_hi = 0.5 * a if mode == "asymmetric" else a
        alpha_var = a
        lower = np.empty(t_s, dtype=float)
        upper = np.empty(t_s, dtype=float)
        var_arr = np.empty(t_s, dtype=float)
        mu = self._fit.mu

        for t in range(t_s):
            arr = np.asarray(z_buf[-window:], dtype=float)
            n_b = len(arr)
            s_arr = np.sort(arr)
            if mode == "symmetric":
                abs_s = np.sort(np.abs(arr))
                lvl = float(np.clip(1.0 - alpha_lo, 0.0, 1.0))
                idx = min(n_b - 1, max(0, int(math.ceil((n_b + 1) * lvl)) - 1))
                q_sym = float(abs_s[idx]) if lvl < 1.0 else float(abs_s[-1]) * 1.1
                lower[t] = mu - q_sym * sig_s[t]
                upper[t] = mu + q_sym * sig_s[t]
                miss = 1.0 if (y_s[t] < lower[t] or y_s[t] > upper[t]) else 0.0
                alpha_lo = float(np.clip(alpha_lo + gamma * (a - miss), 1e-4, 1.0 - 1e-4))
            else:
                ilo = min(n_b - 1, max(0, int(math.floor((n_b + 1) * float(np.clip(alpha_lo, 0.0, 1.0)))) - 1))
                ihi = min(n_b - 1, max(0, int(math.ceil((n_b + 1) * float(np.clip(1.0 - alpha_hi, 0.0, 1.0)))) - 1))
                lower[t] = mu + float(s_arr[ilo]) * sig_s[t]
                upper[t] = mu + float(s_arr[ihi]) * sig_s[t]
                miss_lo = 1.0 if y_s[t] < lower[t] else 0.0
                miss_hi = 1.0 if y_s[t] > upper[t] else 0.0
                alpha_lo = float(np.clip(alpha_lo + gamma * (0.5 * a - miss_lo), 1e-4, 0.5))
                alpha_hi = float(np.clip(alpha_hi + gamma * (0.5 * a - miss_hi), 1e-4, 0.5))

            ivar = min(n_b - 1, max(0, int(math.floor((n_b + 1) * float(np.clip(alpha_var, 0.0, 1.0)))) - 1))
            var_arr[t] = mu + float(s_arr[ivar]) * sig_s[t]
            miss_v = 1.0 if y_s[t] < var_arr[t] else 0.0
            alpha_var = float(np.clip(alpha_var + gamma * (a - miss_v), 1e-4, 0.5))
            z_buf.append(float(eps_s[t] / sig_s[t]))

        return {"lower": lower, "upper": upper, "var": var_arr, "volatility": sig_s}


class VolatilityResults:
    """Unified fitted volatility model results for GJR-GARCH, EGARCH, APARCH, and Student-t GARCH."""

    def __init__(
        self,
        model,
        name,
        mu,
        omega,
        alpha,
        gamma,
        beta,
        cond_var,
        llf,
        init_var,
        *,
        delta=2.0,
        nu=None,
        eval_fn=None,
        forecast_fn=None,
    ):
        self.model = model
        self.name = str(name)
        self.mu = float(mu)
        self.omega = float(omega)
        self.alpha = np.asarray(alpha, dtype=float)
        self.gamma = np.asarray(gamma, dtype=float)
        self.beta = np.asarray(beta, dtype=float)
        self.delta = float(delta)
        self.nu = None if nu is None else float(nu)
        self.dist = model.dist
        extra_p = [self.nu] if self.nu is not None else []
        self.params = np.concatenate(([self.mu, self.omega], self.alpha, self.gamma, self.beta, extra_p))
        self.conditional_variance = np.asarray(cond_var, dtype=float)
        self.conditional_volatility = np.sqrt(np.maximum(self.conditional_variance, 1e-18))
        self.resid = model.endog - self.mu
        self.std_resid = self.resid / self.conditional_volatility
        self.llf = float(llf)
        self._init_var = float(init_var)
        self._eval_fn = eval_fn
        self._forecast_fn = forecast_fn
        self.nobs = len(model.endog)
        k_p = len(self.params)
        self.aic = 2.0 * (k_p - self.llf)
        self.bic = math.log(self.nobs) * k_p - 2.0 * self.llf
        self.converged = True
        for arr in (
            self.alpha,
            self.gamma,
            self.beta,
            self.params,
            self.conditional_variance,
            self.conditional_volatility,
            self.resid,
            self.std_resid,
        ):
            arr.setflags(write=False)

    def _eval_variance(self, eps):
        return self._eval_fn(eps)

    def _forecast_from_state(self, eps_hist, h_hist, horizon):
        return self._forecast_fn(eps_hist, h_hist, horizon)

    def forecast_variance(self, horizon=1):
        h_steps = int(horizon)
        if h_steps < 1:
            raise ValueError("horizon must be >= 1")
        return self._forecast_from_state(self.resid, self.conditional_variance, h_steps)

    def calibrate(self, endog_cal, *, max_horizon=1):
        """Calibrate asymmetric/symmetric volatility-conformal intervals, VaR, ES & online ACI."""
        return VolatilityCalibrated(self, endog_cal, max_horizon=max_horizon)

    def summary(self):
        nu_str = f"   nu={self.nu:.2f}" if self.nu is not None else ""
        return (
            f"{self.name}({self.dist})   n={self.nobs}   omega={self.omega:.4g}   "
            f"alpha={np.round(self.alpha, 4).tolist()}   gamma={np.round(self.gamma, 4).tolist()}   "
            f"beta={np.round(self.beta, 4).tolist()}{nu_str}   llf={self.llf:.3f}   AIC={self.aic:.2f}"
        )


# ----------------------------------------------------------------- Model Classes


class _BaseVolModel:
    def __init__(self, endog, p=1, o=1, q=1, *, mean="constant", dist="normal"):
        if mean not in ("constant", "zero"):
            raise ValueError("mean must be 'constant' or 'zero'")
        if dist not in ("normal", "t"):
            raise ValueError("dist must be 'normal' or 't'")
        if p < 1 or o < 0 or q < 1:
            raise ValueError("p >= 1, o >= 0, q >= 1 required")
        y = array(endog, "endog").ravel()
        if len(y) < max(25, p + o + q + 6):
            raise ValueError("Return series too short for volatility model")
        self.endog = y.copy()
        self.endog.setflags(write=False)
        self.p, self.o, self.q = int(p), int(o), int(q)
        self.mean = mean
        self.dist = dist


class GJRGARCH(_BaseVolModel):
    """Glosten-Jagannathan-Runkle (1993) asymmetric GJR-GARCH(p, o, q) with Gaussian or Student-t MLE."""

    def fit(self, *, tol=1e-7):
        y = self.endog
        p, o, q = self.p, self.o, self.q
        var_y = float(np.var(y))
        if var_y <= 0.0:
            raise ValueError("Series has zero variance")
        mu0 = float(np.mean(y)) if self.mean == "constant" else 0.0
        scale = math.sqrt(var_y)
        ys = (y - mu0) / scale
        has_c = self.mean == "constant"
        is_t = self.dist == "t"

        def unpack(th):
            idx = 0
            mu_s = float(th[idx]) if has_c else 0.0
            if has_c:
                idx += 1
            omega_s = math.exp(max(min(float(th[idx]), 6.0), -18.0))
            idx += 1
            # Stationarity constraint: sum(alpha) + 0.5*sum(gamma) + sum(beta) < 0.999
            m_par = p + o + q
            logits = np.append(np.clip(th[idx : idx + m_par], -18.0, 18.0), 0.0)
            logits -= np.max(logits)
            ex = np.exp(logits)
            probs = 0.999 * ex / np.sum(ex)
            a_v = probs[:p]
            g_v = 2.0 * probs[p : p + o]  # scaled so 0.5 * sum(g_v) = sum(probs[p:p+o])
            b_v = probs[p + o : p + o + q]
            idx += m_par
            nu = (2.15 + math.exp(max(min(float(th[idx]), 5.0), -6.0))) if is_t else None
            return mu_s, omega_s, a_v, g_v, b_v, nu

        def neg_ll(th):
            mu_s, omega_s, a_v, g_v, b_v, nu = unpack(th)
            eps = ys - mu_s
            eps2 = eps * eps
            neg_e2 = np.where(eps < 0.0, eps2, 0.0)
            init_v = float(np.mean(eps2))
            h = _gjr_var_loop(eps2, neg_e2, omega_s, a_v, g_v, b_v, init_v)
            if is_t:
                return float(_student_t_neg_ll_nb(eps2, h, nu))
            return float(_normal_neg_ll_nb(eps2, h))

        starts = []
        for a0, g0, b0 in ((0.04, 0.08, 0.85), (0.08, 0.14, 0.72)):
            rem = max(0.999 - a0 - 0.5 * g0 - b0, 0.02)
            w0 = max(1.0 - a0 - 0.5 * g0 - b0, 0.02)
            t0 = ([0.0] if has_c else []) + [math.log(w0)]
            t0 += [math.log((a0 / p) / rem)] * p
            if o > 0:
                t0 += [math.log((0.5 * g0 / o) / rem)] * o
            t0 += [math.log((b0 / q) / rem)] * q
            if is_t:
                t0 += [math.log(6.0)]
            starts.append(np.array(t0, dtype=float))

        best_th, best_val = None, math.inf
        for st in starts:
            th, val = _nelder_mead(neg_ll, st, tol=tol, maxiter=1400)
            if val < best_val:
                best_th, best_val = th, val

        mu_s, omega_s, a_v, g_v, b_v, nu = unpack(best_th)
        mu = mu0 + mu_s * scale
        omega = omega_s * (scale * scale)
        eps = y - mu
        eps2 = eps * eps
        neg_e2 = np.where(eps < 0.0, eps2, 0.0)
        init_var = float(np.mean(eps2))
        h = _gjr_var_loop(eps2, neg_e2, omega, a_v, g_v, b_v, init_var)
        llf = -float(_student_t_neg_ll_nb(eps2, h, nu) if is_t else _normal_neg_ll_nb(eps2, h))

        def eval_fn(e_arr):
            e2 = e_arr * e_arr
            ne2 = np.where(e_arr < 0.0, e2, 0.0)
            return _gjr_var_loop(e2, ne2, omega, a_v, g_v, b_v, init_var)

        def forecast_fn(e_hist, h_hist, horizon):
            out = np.empty(horizon, dtype=float)
            e2_l = list(e_hist[-p:] ** 2)
            ne2_l = list(np.where(e_hist[-max(o, 1):] < 0.0, e_hist[-max(o, 1):] ** 2, 0.0)) if o > 0 else []
            h_l = list(h_hist[-q:])
            for s in range(horizon):
                val = omega
                for i in range(p):
                    val += a_v[i] * e2_l[-1 - i]
                for j in range(o):
                    val += g_v[j] * ne2_l[-1 - j]
                for k in range(q):
                    val += b_v[k] * h_l[-1 - k]
                val = max(val, 1e-18)
                out[s] = val
                e2_l.append(val)
                if o > 0:
                    ne2_l.append(0.5 * val)
                h_l.append(val)
            return out

        return VolatilityResults(
            self, f"GJRGARCH({p},{o},{q})", mu, omega, a_v, g_v, b_v, h, llf, init_var,
            nu=nu, eval_fn=eval_fn, forecast_fn=forecast_fn,
        )


class EGARCH(_BaseVolModel):
    """Nelson (1991) Exponential GARCH(p, o, q) with Gaussian or Student-t MLE."""

    def fit(self, *, tol=1e-7):
        y = self.endog
        p, o, q = self.p, self.o, self.q
        var_y = float(np.var(y))
        if var_y <= 0.0:
            raise ValueError("Series has zero variance")
        mu0 = float(np.mean(y)) if self.mean == "constant" else 0.0
        scale = math.sqrt(var_y)
        ys = (y - mu0) / scale
        has_c = self.mean == "constant"
        is_t = self.dist == "t"

        def unpack(th):
            idx = 0
            mu_s = float(th[idx]) if has_c else 0.0
            if has_c:
                idx += 1
            omega_s = max(min(float(th[idx]), 10.0), -10.0)
            idx += 1
            a_v = np.clip(th[idx : idx + p], -3.0, 3.0)
            idx += p
            g_v = np.clip(th[idx : idx + o], -3.0, 3.0)
            idx += o
            # Constrain sum(|beta|) < 0.998 for log-variance stationarity.
            b_raw = th[idx : idx + q]
            idx += q
            b_v = 0.995 * np.tanh(b_raw) / max(q, 1)
            nu = (2.15 + math.exp(max(min(float(th[idx]), 5.0), -6.0))) if is_t else None
            return mu_s, omega_s, a_v, g_v, b_v, nu

        def neg_ll(th):
            mu_s, omega_s, a_v, g_v, b_v, nu = unpack(th)
            eps = ys - mu_s
            eps2 = eps * eps
            init_v = float(np.mean(eps2))
            ez = _ez_abs_t(nu)
            h = _egarch_var_loop(eps, omega_s, a_v, g_v, b_v, init_v, ez)
            if is_t:
                return float(_student_t_neg_ll_nb(eps2, h, nu))
            return float(_normal_neg_ll_nb(eps2, h))

        starts = []
        for a0, g0, b0 in ((0.15, -0.08, 0.92), (0.25, -0.15, 0.80)):
            t0 = ([0.0] if has_c else []) + [0.0]
            t0 += [a0 / p] * p
            t0 += [g0 / max(o, 1)] * o
            t0 += [math.atanh(min(0.98, b0))] * q
            if is_t:
                t0 += [math.log(6.0)]
            starts.append(np.array(t0, dtype=float))

        best_th, best_val = None, math.inf
        for st in starts:
            th, val = _nelder_mead(neg_ll, st, tol=tol, maxiter=1400)
            if val < best_val:
                best_th, best_val = th, val

        mu_s, omega_s, a_v, g_v, b_v, nu = unpack(best_th)
        mu = mu0 + mu_s * scale
        # Rescaling ys -> y shifts log(h) by 2*log(scale) -> omega_nat = omega_s + (1 - sum(beta))*2*log(scale)
        omega = omega_s + (1.0 - float(np.sum(b_v))) * 2.0 * math.log(scale)
        eps = y - mu
        eps2 = eps * eps
        init_var = float(np.mean(eps2))
        ez = _ez_abs_t(nu)
        h = _egarch_var_loop(eps, omega, a_v, g_v, b_v, init_var, ez)
        llf = -float(_student_t_neg_ll_nb(eps2, h, nu) if is_t else _normal_neg_ll_nb(eps2, h))

        def eval_fn(e_arr):
            return _egarch_var_loop(e_arr, omega, a_v, g_v, b_v, init_var, ez)

        def forecast_fn(e_hist, h_hist, horizon):
            out = np.empty(horizon, dtype=float)
            lh = list(np.log(np.maximum(h_hist[-q:], 1e-18)))
            z_hist = list(e_hist[-max(p, o, 1):] / np.sqrt(np.maximum(h_hist[-max(p, o, 1):], 1e-18)))
            for s in range(horizon):
                val = omega
                for i in range(p):
                    if s - i == 0:
                        val += a_v[i] * (abs(z_hist[-1 - i]) - ez)
                for j in range(o):
                    if s - j == 0:
                        val += g_v[j] * z_hist[-1 - j]
                for k in range(q):
                    val += b_v[k] * lh[-1 - k]
                val = max(min(val, 30.0), -30.0)
                lh.append(val)
                out[s] = math.exp(val)
            return out

        return VolatilityResults(
            self, f"EGARCH({p},{o},{q})", mu, omega, a_v, g_v, b_v, h, llf, init_var,
            nu=nu, eval_fn=eval_fn, forecast_fn=forecast_fn,
        )


class APARCH(_BaseVolModel):
    """Ding-Granger-Engle (1993) Asymmetric Power ARCH(p, o, q) with fixed or estimated power ``delta``."""

    def __init__(self, endog, p=1, o=1, q=1, *, delta=None, mean="constant", dist="normal"):
        super().__init__(endog, p=p, o=o, q=q, mean=mean, dist=dist)
        if delta is not None and (not np.isscalar(delta) or float(delta) <= 0.1):
            raise ValueError("delta must be None (estimated) or > 0.1")
        self.fixed_delta = None if delta is None else float(delta)

    def fit(self, *, tol=1e-7):
        y = self.endog
        p, o, q = self.p, self.o, self.q
        var_y = float(np.var(y))
        if var_y <= 0.0:
            raise ValueError("Series has zero variance")
        mu0 = float(np.mean(y)) if self.mean == "constant" else 0.0
        scale = math.sqrt(var_y)
        ys = (y - mu0) / scale
        has_c = self.mean == "constant"
        is_t = self.dist == "t"
        est_d = self.fixed_delta is None

        def unpack(th):
            idx = 0
            mu_s = float(th[idx]) if has_c else 0.0
            if has_c:
                idx += 1
            omega_s = math.exp(max(min(float(th[idx]), 6.0), -18.0))
            idx += 1
            logits = np.append(np.clip(th[idx : idx + p + q], -18.0, 18.0), 0.0)
            logits -= np.max(logits)
            ex = np.exp(logits)
            probs = 0.995 * ex / np.sum(ex)
            a_v = probs[:p]
            b_v = probs[p : p + q]
            idx += p + q
            g_v = 0.98 * np.tanh(th[idx : idx + o]) if o > 0 else np.empty(0, dtype=float)
            idx += o
            if est_d:
                delta = 0.25 + 3.75 / (1.0 + math.exp(-max(min(float(th[idx]), 12.0), -12.0)))
                idx += 1
            else:
                delta = self.fixed_delta
            nu = (2.15 + math.exp(max(min(float(th[idx]), 5.0), -6.0))) if is_t else None
            return mu_s, omega_s, a_v, g_v, b_v, delta, nu

        def neg_ll(th):
            mu_s, omega_s, a_v, g_v, b_v, delta, nu = unpack(th)
            eps = ys - mu_s
            eps2 = eps * eps
            init_v = float(np.mean(eps2))
            h = _aparch_var_loop(eps, omega_s, a_v, g_v, b_v, delta, init_v)
            if is_t:
                return float(_student_t_neg_ll_nb(eps2, h, nu))
            return float(_normal_neg_ll_nb(eps2, h))

        starts = []
        for a0, g0, b0 in ((0.08, 0.25, 0.85), (0.14, 0.45, 0.72)):
            rem = max(0.995 - a0 - b0, 0.02)
            w0 = max(1.0 - a0 - b0, 0.02)
            t0 = ([0.0] if has_c else []) + [math.log(w0)]
            t0 += [math.log((a0 / p) / rem)] * p + [math.log((b0 / q) / rem)] * q
            if o > 0:
                t0 += [math.atanh(g0 / 0.98)] * o
            if est_d:
                t0 += [0.0]  # delta ≈ 2.125
            if is_t:
                t0 += [math.log(6.0)]
            starts.append(np.array(t0, dtype=float))

        best_th, best_val = None, math.inf
        for st in starts:
            th, val = _nelder_mead(neg_ll, st, tol=tol, maxiter=1500)
            if val < best_val:
                best_th, best_val = th, val

        mu_s, omega_s, a_v, g_v, b_v, delta, nu = unpack(best_th)
        mu = mu0 + mu_s * scale
        omega = omega_s * (scale ** delta)
        eps = y - mu
        eps2 = eps * eps
        init_var = float(np.mean(eps2))
        h = _aparch_var_loop(eps, omega, a_v, g_v, b_v, delta, init_var)
        llf = -float(_student_t_neg_ll_nb(eps2, h, nu) if is_t else _normal_neg_ll_nb(eps2, h))

        def eval_fn(e_arr):
            return _aparch_var_loop(e_arr, omega, a_v, g_v, b_v, delta, init_var)

        def forecast_fn(e_hist, h_hist, horizon):
            out = np.empty(horizon, dtype=float)
            sd_l = list(np.maximum(h_hist[-q:], 1e-18) ** (0.5 * delta))
            e_l = list(e_hist[-p:])
            inv_exp = 2.0 / delta
            for s in range(horizon):
                val = omega
                for i in range(p):
                    if s == 0 and i < len(e_l):
                        e_i = e_l[-1 - i]
                        g_i = g_v[i] if i < o else 0.0
                        val += a_v[i] * (max(abs(e_i) - g_i * e_i, 1e-18) ** delta)
                    else:
                        val += a_v[i] * sd_l[-1 - min(i, len(sd_l) - 1)]
                for k in range(q):
                    val += b_v[k] * sd_l[-1 - k]
                val = max(val, 1e-18)
                sd_l.append(val)
                out[s] = val ** inv_exp
            return out

        return VolatilityResults(
            self, f"APARCH({p},{o},{q},d={delta:.2f})", mu, omega, a_v, g_v, b_v, h, llf, init_var,
            delta=delta, nu=nu, eval_fn=eval_fn, forecast_fn=forecast_fn,
        )


__all__ = [
    "GJRGARCH",
    "EGARCH",
    "APARCH",
    "VolatilityResults",
    "VolatilityCalibrated",
]
