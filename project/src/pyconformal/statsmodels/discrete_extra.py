"""Ordinal regression (OrderedModel), Cox proportional hazards (CoxPH), and Tobit."""
from fractions import Fraction
import math
import numpy as np

from ._common import array, check_alpha, critical, matrix, p_two_sided, vector
from ._results import _normal_cdf
from .glm import _damped_newton_step

_SQRT_2PI = math.sqrt(2.0 * math.pi)


def _normal_pdf(z):
    return np.exp(-0.5 * z * z) / _SQRT_2PI


def _log_normal_cdf(z):
    """Numerically stable log Phi(z) without underflow in deep left tail."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    deep = z < -10.0
    if np.any(~deep):
        out[~deep] = np.log(np.maximum(_normal_cdf(z[~deep]), 1e-300))
    if np.any(deep):
        zd = z[deep]
        # Asymptotic expansion: Phi(z) ≈ phi(z) / |z| * (1 - 1/z^2 + 3/z^4 - 15/z^6)
        inv2 = 1.0 / (zd * zd)
        corr = 1.0 - inv2 * (1.0 - inv2 * (3.0 - 15.0 * inv2))
        out[deep] = -0.5 * zd * zd - math.log(_SQRT_2PI) - np.log(-zd) + np.log(np.maximum(corr, 1e-12))
    return out


def _inv_mills(z):
    """Inverse Mills ratio phi(z) / Phi(z), exact even for z < -30."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    deep = z < -10.0
    if np.any(~deep):
        out[~deep] = _normal_pdf(z[~deep]) / np.maximum(_normal_cdf(z[~deep]), 1e-300)
    if np.any(deep):
        zd = z[deep]
        inv = 1.0 / zd
        inv2 = inv * inv
        # Exact continued fraction / asymptotic series: -z - 1/z + 2/z^3 - 10/z^5
        out[deep] = -zd - inv + 2.0 * inv * inv2 - 10.0 * inv * inv2 * inv2
    return out


def _cdf_pdf(z, distr):
    z = np.asarray(z, dtype=float)
    if distr == "logit":
        with np.errstate(over="ignore", under="ignore"):
            c = 1.0 / (1.0 + np.exp(-z))
        return c, c * (1.0 - c)
    c = _normal_cdf(np.ascontiguousarray(z).ravel()).reshape(z.shape)
    return c, _normal_pdf(z)


class OrdinalCalibrated:
    """Split-conformal prediction sets for OrderedModel ('lac' or 'contiguous')."""
    def __init__(self, fit, exog, endog, mode="contiguous"):
        if mode not in ("lac", "contiguous"):
            raise ValueError("mode must be 'lac' or 'contiguous'")
        self._fit = fit
        self._mode = mode
        self.classes_ = fit.classes_
        probs = fit.predict(exog)
        y = array(endog, "endog")
        if y.shape == (len(probs), 1):
            y = y[:, 0]
        if y.shape != (len(probs),):
            raise ValueError("endog must contain one ordinal class per row")
        idx = np.searchsorted(self.classes_, y)
        if np.any(idx >= len(self.classes_)) or np.any(self.classes_[idx] != y):
            raise ValueError("Calibration labels contain unseen ordinal classes")
        scores = 1.0 - probs[np.arange(len(y)), idx]
        self._scores = np.sort(scores)
        self._scores.setflags(write=False)

    def quantile(self, alpha=.1):
        check_alpha(alpha)
        k = math.ceil((len(self._scores) + 1) * (1 - Fraction(str(alpha))))
        return float(self._scores[k - 1]) if k <= len(self._scores) else math.inf

    def predict_set(self, exog, alpha=.1):
        """Boolean membership matrix (n, K); 'contiguous' fills any interior gaps."""
        probs = self._fit.predict(exog)
        q = self.quantile(alpha)
        sets = (1.0 - probs) <= q
        if self._mode == "contiguous":
            # Take the smallest contiguous ordinal interval covering the LAC set.
            for i in range(len(sets)):
                active = np.flatnonzero(sets[i])
                if active.size >= 2:
                    sets[i, active[0]:active[-1] + 1] = True
        return sets


class OrderedResults:
    """Cumulative-link ordinal regression results matching statsmodels parameter layout."""
    def __init__(self, model, params, cov, thresholds, llf, iterations):
        self.model = model
        self.classes_ = model.classes_
        self.params = params
        self._cov = cov
        self.thresholds = thresholds
        self.llf = float(llf)
        self.iterations = int(iterations)
        self.converged = True
        self.nobs = len(model.endog)
        self.k_exog = model.exog.shape[1]
        self.df_resid = self.nobs - len(params)
        self.bse = np.sqrt(np.maximum(np.diag(cov), 0.0))
        self.aic = 2.0 * (len(params) - self.llf)
        self.bic = math.log(self.nobs) * len(params) - 2.0 * self.llf
        self.fittedvalues = self.predict(model.exog)
        for arr in (self.params, self._cov, self.thresholds, self.bse, self.fittedvalues):
            arr.setflags(write=False)

    @property
    def tvalues(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.params / self.bse

    @property
    def pvalues(self):
        return np.array([p_two_sided(float(t), None) if not math.isnan(t) else math.nan
                         for t in self.tvalues])

    def cov_params(self):
        return self._cov.copy()

    def conf_int(self, alpha=.05):
        q = critical(check_alpha(alpha), None)
        return np.column_stack((self.params - q * self.bse, self.params + q * self.bse))

    def predict(self, exog=None):
        """Return (n, J) class probability matrix aligned with classes_."""
        x = self.model.exog if exog is None else matrix(exog, self.k_exog)
        eta = x @ self.params[:self.k_exog]
        cuts = self.thresholds[None, :] - eta[:, None]  # (n, J-1)
        cdf_vals, _ = _cdf_pdf(cuts, self.model.distr)
        zeros = np.zeros((len(x), 1), dtype=float)
        ones = np.ones((len(x), 1), dtype=float)
        padded = np.hstack((zeros, cdf_vals, ones))
        return np.maximum(np.diff(padded, axis=1), 0.0)

    def calibrate(self, exog, endog, *, mode="contiguous"):
        """Return split-conformal ordinal prediction set calibrator ('contiguous' or 'lac')."""
        return OrdinalCalibrated(self, exog, endog, mode=mode)

    def summary(self, alpha=.05):
        rows = [
            f"OrderedModel ({self.model.distr})   n={self.nobs}   classes={len(self.classes_)}   llf={self.llf:.5g}",
            "param        coef     std err     p-value       lower       upper",
        ]
        names = [f"x{i}" for i in range(self.k_exog)] + ["cut0"] + [f"log_d{j}" for j in range(1, len(self.thresholds))]
        for nm, b, se, p, (lo, hi) in zip(names, self.params, self.bse, self.pvalues, self.conf_int(alpha)):
            rows.append(f"{nm:>6} {b:11.5g} {se:11.5g} {p:11.5g} {lo:11.5g} {hi:11.5g}")
        return "\n".join(rows)


class OrderedModel:
    """Cumulative-link ordinal logit or probit regression (no intercept in exog)."""
    def __init__(self, endog, exog, distr="logit"):
        if distr not in ("logit", "probit"):
            raise ValueError("distr must be 'logit' or 'probit'")
        self.distr = distr
        self.exog = matrix(exog).copy()
        self.endog = vector(endog, len(self.exog)).copy()
        if np.any(np.all(self.exog == self.exog[:1], axis=0) & (self.exog[0] != 0)):
            raise ValueError("OrderedModel absorbs the intercept into thresholds; omit any constant column")
        self.classes_, self._codes = np.unique(self.endog, return_inverse=True)
        if len(self.classes_) < 3:
            raise ValueError("OrderedModel requires at least three ordered classes")
        self.exog.setflags(write=False)
        self.endog.setflags(write=False)
        self.classes_.setflags(write=False)

    def fit(self, *, maxiter=100, tol=1e-9, disp=False):
        x, codes = self.exog, self._codes
        n, p = x.shape
        n_cls = len(self.classes_)
        n_cut = n_cls - 1
        k_tot = p + n_cut
        if n <= k_tot:
            raise ValueError("OrderedModel requires n > p + K - 1 observations")

        # Initialize thresholds from empirical cumulative proportions, slopes at 0.
        emp = np.cumsum(np.bincount(codes, minlength=n_cls)[:-1]) / n
        emp = np.clip(emp, 1e-4, 1.0 - 1e-4)
        tau0 = np.log(emp / (1.0 - emp)) if self.distr == "logit" else np.array(
            [-critical(2.0 * min(float(v), 1.0 - float(v)), None) * (1.0 if v < 0.5 else -1.0) for v in emp]
        )
        c_init = np.empty(n_cut, dtype=float)
        c_init[0] = tau0[0]
        if n_cut > 1:
            c_init[1:] = np.log(np.maximum(np.diff(tau0), 1e-3))
        theta = np.concatenate((np.zeros(p, dtype=float), c_init))

        def unpack_tau(th):
            c = th[p:]
            deltas = np.exp(np.clip(c[1:], -20.0, 20.0)) if n_cut > 1 else np.empty(0, dtype=float)
            tau = np.empty(n_cut, dtype=float)
            tau[0] = c[0]
            if n_cut > 1:
                tau[1:] = c[0] + np.cumsum(deltas)
            return th[:p], tau, deltas

        def llf_and_grad(th):
            beta, tau, deltas = unpack_tau(th)
            eta = x @ beta
            # Upper and lower linear predictors per observation
            has_hi = codes < n_cut
            has_lo = codes > 0
            f_hi = np.zeros(n, dtype=float)
            p_hi = np.ones(n, dtype=float)
            if np.any(has_hi):
                zh = tau[codes[has_hi]] - eta[has_hi]
                p_hi[has_hi], f_hi[has_hi] = _cdf_pdf(zh, self.distr)
            f_lo = np.zeros(n, dtype=float)
            p_lo = np.zeros(n, dtype=float)
            if np.any(has_lo):
                zl = tau[codes[has_lo] - 1] - eta[has_lo]
                p_lo[has_lo], f_lo[has_lo] = _cdf_pdf(zl, self.distr)
            prob = p_hi - p_lo
            if np.any(prob <= 0.0) or not np.all(np.isfinite(prob)):
                return -math.inf, None
            ll = float(np.sum(np.log(np.maximum(prob, 1e-300))))
            inv_p = 1.0 / np.maximum(prob, 1e-300)
            g_beta = x.T @ (-(f_hi - f_lo) * inv_p)
            g_tau = np.zeros(n_cut, dtype=float)
            if np.any(has_hi):
                np.add.at(g_tau, codes[has_hi], f_hi[has_hi] * inv_p[has_hi])
            if np.any(has_lo):
                np.add.at(g_tau, codes[has_lo] - 1, -f_lo[has_lo] * inv_p[has_lo])
            # Chain rule from tau to c = [tau_0, log(d_1), ..., log(d_{J-2})]
            g_c = np.empty(n_cut, dtype=float)
            rev = np.cumsum(g_tau[::-1])[::-1]
            g_c[0] = rev[0]
            if n_cut > 1:
                g_c[1:] = rev[1:] * deltas
            return ll, np.concatenate((g_beta, g_c))

        def obs_info(th):
            """Central finite-difference observed information of the exact analytical gradient."""
            info = np.empty((k_tot, k_tot), dtype=float)
            eps = 1e-6
            for j in range(k_tot):
                h = eps * max(1.0, abs(float(th[j])))
                tp = th.copy()
                tm = th.copy()
                tp[j] += h
                tm[j] -= h
                _, gp = llf_and_grad(tp)
                _, gm = llf_and_grad(tm)
                if gp is None or gm is None:
                    raise RuntimeError("OrderedModel Hessian evaluation failed")
                info[:, j] = -(gp - gm) / (2.0 * h)
            return 0.5 * (info + info.T)

        ll, grad = llf_and_grad(theta)
        for iteration in range(1, maxiter + 1):
            if np.max(np.abs(grad)) <= tol * max(1.0, abs(ll)):
                break
            info = obs_info(theta)
            delta = _damped_newton_step(info, grad)
            step = 1.0
            for _ in range(40):
                th_try = theta + step * delta
                ll_try, g_try = llf_and_grad(th_try)
                if np.isfinite(ll_try) and ll_try >= ll - 1e-12 * max(1.0, abs(ll)):
                    theta, ll, grad = th_try, ll_try, g_try
                    break
                step *= 0.5
            else:
                raise RuntimeError("OrderedModel line search failed")
            if np.max(np.abs(step * delta)) <= tol * (1.0 + np.max(np.abs(theta))):
                break
        else:
            raise RuntimeError("OrderedModel failed to converge")

        info = obs_info(theta)
        try:
            cov = np.linalg.inv(info)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Singular observed information in OrderedModel") from exc
        _, tau, _ = unpack_tau(theta)
        return OrderedResults(self, theta, cov, tau, ll, iteration)


def _kaplan_meier_survival(times, events):
    """Pure-NumPy Kaplan-Meier survival curve returning (unique_times, surv_probs)."""
    order = np.argsort(times)
    t = times[order]
    e = events[order]
    uniq, first_idx = np.unique(t, return_index=True)
    n = len(t)
    surv = np.empty(len(uniq), dtype=float)
    s_cur = 1.0
    for k, start in enumerate(first_idx):
        end = first_idx[k + 1] if k + 1 < len(first_idx) else n
        at_risk = n - start
        d_k = float(np.sum(e[start:end]))
        if at_risk > 0 and d_k > 0:
            s_cur *= 1.0 - d_k / at_risk
        surv[k] = s_cur
    return uniq, surv


class CoxPHCalibrated:
    """IPCW censoring-aware split-conformal survival lower bounds for CoxPH."""
    def __init__(self, fit, exog_cal, time_cal, event_cal, min_censor_surv=0.05):
        self._fit = fit
        x = matrix(exog_cal, fit.model.exog.shape[1])
        t = vector(time_cal, len(x), "time_cal")
        e = vector(event_cal, len(x), "event_cal")
        if np.any(t < 0) or not np.all((e == 0) | (e == 1)):
            raise ValueError("time_cal must be nonnegative and event_cal must be 0/1")
        # Estimate censoring survival function G(t) = P(C > t) via Kaplan-Meier on (T, 1 - E).
        c_times, c_surv = _kaplan_meier_survival(t, 1.0 - e)
        pred_med = fit.predict_median(x)
        uncens = e == 1
        if not np.any(uncens):
            raise ValueError("Calibration set must contain at least one uncensored event")
        t_u = t[uncens]
        # Left-limit G(t^-) evaluated at each uncensored event time.
        pos = np.searchsorted(c_times, t_u, side="left") - 1
        g_vals = np.where(pos >= 0, c_surv[np.maximum(pos, 0)], 1.0)
        g_vals = np.maximum(g_vals, float(min_censor_surv))
        raw_w = 1.0 / g_vals
        # Normalize weights with an extra test point mass equal to average IPCW weight.
        test_w = float(np.mean(raw_w))
        denom = float(np.sum(raw_w)) + test_w
        self._weights = raw_w / denom
        self._scores = pred_med[uncens] - t_u
        order = np.argsort(self._scores)
        self._scores = self._scores[order]
        self._weights = self._weights[order]
        self._scores.setflags(write=False)
        self._weights.setflags(write=False)

    def quantile(self, alpha=.1):
        check_alpha(alpha)
        cum = np.cumsum(self._weights)
        idx = int(np.searchsorted(cum, 1.0 - alpha, side="left"))
        if idx >= len(self._scores):
            return math.inf
        return float(self._scores[idx])

    def predict_lower_bound(self, exog, alpha=.1):
        """Return censoring-adjusted conformal survival lower bound L_alpha(x) >= 0."""
        med = self._fit.predict_median(exog)
        q = self.quantile(alpha)
        if math.isinf(q):
            return np.zeros(len(med), dtype=float)
        return np.maximum(0.0, med - q)


class CoxPHResults:
    """Cox proportional hazards results with Breslow baseline hazard and IPCW calibration."""
    def __init__(self, model, params, cov, llf, iterations, base_times, base_cumhaz, c_index):
        self.model = model
        self.params = params
        self.hazard_ratios = np.exp(params)
        self._cov = cov
        self.llf = float(llf)
        self.iterations = int(iterations)
        self.converged = True
        self.nobs = len(model.time)
        self.n_events = int(np.sum(model.event))
        self.bse = np.sqrt(np.maximum(np.diag(cov), 0.0))
        self.aic = 2.0 * (len(params) - self.llf)
        self.bic = math.log(max(self.n_events, 1)) * len(params) - 2.0 * self.llf
        self.baseline_times_ = base_times
        self.baseline_cumhaz_ = base_cumhaz
        self.concordance_index = float(c_index)
        for arr in (self.params, self.hazard_ratios, self._cov, self.bse,
                    self.baseline_times_, self.baseline_cumhaz_):
            arr.setflags(write=False)

    @property
    def tvalues(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.params / self.bse

    @property
    def pvalues(self):
        return np.array([p_two_sided(float(t), None) if not math.isnan(t) else math.nan
                         for t in self.tvalues])

    def cov_params(self):
        return self._cov.copy()

    def conf_int(self, alpha=.05):
        q = critical(check_alpha(alpha), None)
        return np.column_stack((self.params - q * self.bse, self.params + q * self.bse))

    def predict_hazard_ratio(self, exog=None):
        x = self.model.exog if exog is None else matrix(exog, len(self.params))
        return np.exp(x @ self.params)

    def predict_survival(self, exog=None, times=None):
        """Return survival probability matrix S(t | x) of shape (n, len(times))."""
        hr = self.predict_hazard_ratio(exog)
        if times is None:
            h0 = self.baseline_cumhaz_
        else:
            t_eval = np.asarray(times, dtype=float)
            idx = np.searchsorted(self.baseline_times_, t_eval, side="right") - 1
            h0 = np.where(idx >= 0, self.baseline_cumhaz_[np.maximum(idx, 0)], 0.0)
        return np.exp(-np.outer(hr, h0))

    def predict_median(self, exog=None):
        """Predicted median survival time S(t | x) <= 0.5 (falls back to max observed time)."""
        hr = self.predict_hazard_ratio(exog)
        target_h0 = math.log(2.0) / np.maximum(hr, 1e-300)
        idx = np.searchsorted(self.baseline_cumhaz_, target_h0, side="left")
        max_t = float(self.baseline_times_[-1]) if len(self.baseline_times_) else 0.0
        return np.where(idx < len(self.baseline_times_), self.baseline_times_[np.minimum(idx, len(self.baseline_times_) - 1)], max_t)

    def calibrate(self, exog_cal, time_cal, event_cal, *, min_censor_surv=0.05):
        """Calibrate IPCW censoring-aware split-conformal survival lower bounds."""
        return CoxPHCalibrated(self, exog_cal, time_cal, event_cal, min_censor_surv=min_censor_surv)

    def summary(self, alpha=.05):
        rows = [
            f"CoxPH ({self.model.ties})   n={self.nobs}   events={self.n_events}   "
            f"C-index={self.concordance_index:.4f}   llf={self.llf:.5g}",
            "column        coef      exp(b)     std err     p-value",
        ]
        for i, (b, hr, se, p) in enumerate(zip(self.params, self.hazard_ratios, self.bse, self.pvalues)):
            rows.append(f"{i:>6d} {b:11.5g} {hr:11.5g} {se:11.5g} {p:11.5g}")
        return "\n".join(rows)


class CoxPH:
    """Cox proportional hazards regression via O(n log n + n p^2) Newton-Raphson."""
    def __init__(self, time, exog, event=None, *, ties="efron"):
        if ties not in ("efron", "breslow"):
            raise ValueError("ties must be 'efron' or 'breslow'")
        self.exog = matrix(exog).copy()
        n = len(self.exog)
        self.time = vector(time, n, "time").copy()
        if np.any(self.time < 0):
            raise ValueError("Survival times must be nonnegative")
        if event is None:
            self.event = np.ones(n, dtype=float)
        else:
            self.event = vector(event, n, "event").copy()
            if not np.all((self.event == 0) | (self.event == 1)):
                raise ValueError("event must be 0 (censored) or 1 (event)")
        if not np.any(self.event == 1):
            raise ValueError("CoxPH requires at least one uncensored event")
        self.ties = ties
        self.exog.setflags(write=False)
        self.time.setflags(write=False)
        self.event.setflags(write=False)

    def fit(self, *, maxiter=100, tol=1e-9):
        n, p = self.exog.shape
        # Sort descending by time (events before censored at ties doesn't affect risk set at t_m).
        order = np.argsort(-self.time, kind="mergesort")
        t_s = self.time[order]
        x_s = self.exog[order]
        e_s = self.event[order]

        # Pre-index distinct time blocks once; split fast vectorized blocks vs tied Efron blocks.
        change = np.flatnonzero(np.diff(t_s) != 0) + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change, [n]))
        event_blocks = []
        fast_end = []
        fast_dm = []
        tied_blocks = []
        all_ev_idx = []
        for s_i, e_i in zip(starts.tolist(), ends.tolist()):
            ev_mask = e_s[s_i:e_i] == 1.0
            d_m = int(np.sum(ev_mask))
            if d_m > 0:
                ev_idx = np.arange(s_i, e_i)[ev_mask]
                event_blocks.append((e_i - 1, d_m, ev_idx))
                all_ev_idx.append(ev_idx)
                if self.ties == "breslow" or d_m == 1:
                    fast_end.append(e_i - 1)
                    fast_dm.append(float(d_m))
                else:
                    tied_blocks.append((e_i - 1, d_m, ev_idx))
        all_ev_idx = np.concatenate(all_ev_idx)
        fast_end = np.asarray(fast_end, dtype=int)
        fast_dm = np.asarray(fast_dm, dtype=float)
        ev_x_sum = np.sum(x_s[all_ev_idx], axis=0)

        # Precompute outer products x_i x_i^T for fast cumsum: shape (n, p*p).
        xx_s = np.einsum("ij,ik->ijk", x_s, x_s).reshape(n, p * p)

        def eval_pl(beta):
            eta = x_s @ beta
            shift = float(np.max(eta))
            w = np.exp(eta - shift)
            wx = x_s * w[:, None]
            wxx = xx_s * w[:, None]
            s0 = np.cumsum(w)
            s1 = np.cumsum(wx, axis=0)
            s2 = np.cumsum(wxx, axis=0)
            ll = float(np.sum(eta[all_ev_idx]))
            grad = ev_x_sum.copy()
            info = np.zeros((p, p), dtype=float)
            if fast_end.size:
                r0 = np.maximum(s0[fast_end], 1e-300)
                r1 = s1[fast_end]
                r2 = s2[fast_end]
                ll -= float(fast_dm @ (np.log(r0) + shift))
                mean_x = r1 / r0[:, None]
                grad -= fast_dm @ mean_x
                inv_r0 = fast_dm / r0
                info += (inv_r0 @ r2).reshape(p, p) - (mean_x.T * fast_dm) @ mean_x
            for end_idx, d_m, ev_idx in tied_blocks:
                r0 = float(s0[end_idx])
                r1 = s1[end_idx]
                r2 = s2[end_idx].reshape(p, p)
                d0 = float(np.sum(w[ev_idx]))
                d1 = np.sum(wx[ev_idx], axis=0)
                d2 = np.sum(wxx[ev_idx], axis=0).reshape(p, p)
                for r in range(d_m):
                    frac = r / d_m
                    a0 = max(r0 - frac * d0, 1e-300)
                    a1 = r1 - frac * d1
                    a2 = r2 - frac * d2
                    ll -= math.log(a0) + shift
                    mean_x = a1 / a0
                    grad -= mean_x
                    info += a2 / a0 - np.outer(mean_x, mean_x)
            return ll, grad, info

        beta = np.zeros(p, dtype=float)
        ll, grad, info = eval_pl(beta)
        for iteration in range(1, maxiter + 1):
            if np.max(np.abs(grad)) <= tol * max(1.0, abs(ll)):
                break
            delta = _damped_newton_step(info, grad)
            step = 1.0
            for _ in range(40):
                b_try = beta + step * delta
                ll_try, g_try, i_try = eval_pl(b_try)
                if np.isfinite(ll_try) and ll_try >= ll - 1e-12 * max(1.0, abs(ll)):
                    beta, ll, grad, info = b_try, ll_try, g_try, i_try
                    break
                step *= 0.5
            else:
                raise RuntimeError("CoxPH line search failed")
            if np.max(np.abs(step * delta)) <= tol * (1.0 + np.max(np.abs(beta))):
                break
        else:
            raise RuntimeError("CoxPH failed to converge")

        try:
            cov = np.linalg.inv(info)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Singular information matrix in CoxPH") from exc

        # Breslow baseline cumulative hazard sorted ascending in time.
        eta = x_s @ beta
        w = np.exp(eta)
        s0 = np.cumsum(w)
        base_t = []
        base_dh = []
        for end_idx, d_m, _ in reversed(event_blocks):
            base_t.append(float(t_s[end_idx]))
            base_dh.append(d_m / float(s0[end_idx]))
        base_times = np.array(base_t, dtype=float)
        base_cumhaz = np.cumsum(base_dh)

        # Harrell's C-index (O(n log n) via risk score comparison over event pairs).
        scores = self.exog @ beta
        concordant = 0.0
        comparable = 0.0
        for i in np.flatnonzero(self.event == 1.0):
            later = self.time > self.time[i]
            n_lat = int(np.sum(later))
            if n_lat:
                comparable += n_lat
                diff = scores[i] - scores[later]
                concordant += float(np.sum(diff > 0)) + 0.5 * float(np.sum(diff == 0))
        c_index = concordant / comparable if comparable > 0 else math.nan

        return CoxPHResults(self, beta, cov, ll, iteration, base_times, base_cumhaz, c_index)


class TobitCalibrated:
    """Split-conformal prediction intervals respecting Tobit censoring boundaries."""
    def __init__(self, fit, exog, endog):
        self._fit = fit
        mu = fit.predict(exog, which="censored")
        y = vector(endog, len(mu))
        self._scores = np.sort(np.abs(y - mu))
        self._scores.setflags(write=False)

    def quantile(self, alpha=.1):
        check_alpha(alpha)
        k = math.ceil((len(self._scores) + 1) * (1 - Fraction(str(alpha))))
        return float(self._scores[k - 1]) if k <= len(self._scores) else math.inf

    def predict_interval(self, exog, alpha=.1):
        mu = self._fit.predict(exog, which="censored")
        q = self.quantile(alpha)
        lo = np.maximum(self._fit.model.lower, mu - q)
        hi = np.minimum(self._fit.model.upper, mu + q)
        return np.column_stack((lo, hi))


class TobitResults:
    """Tobit censored normal regression results (params = [beta..., sigma])."""
    def __init__(self, model, params, cov, llf, iterations):
        self.model = model
        self.params = params
        self.beta = params[:-1]
        self.sigma = float(params[-1])
        self._cov = cov
        self.llf = float(llf)
        self.iterations = int(iterations)
        self.converged = True
        self.nobs = len(model.endog)
        self.df_resid = self.nobs - len(params)
        self.bse = np.sqrt(np.maximum(np.diag(cov), 0.0))
        self.aic = 2.0 * (len(params) - self.llf)
        self.bic = math.log(self.nobs) * len(params) - 2.0 * self.llf
        self.fittedvalues = self.predict(model.exog, which="censored")
        self.resid = model.endog - self.fittedvalues
        for arr in (self.params, self.beta, self._cov, self.bse, self.fittedvalues, self.resid):
            arr.setflags(write=False)

    @property
    def tvalues(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.params / self.bse

    @property
    def pvalues(self):
        return np.array([p_two_sided(float(t), None) if not math.isnan(t) else math.nan
                         for t in self.tvalues])

    def cov_params(self):
        return self._cov.copy()

    def conf_int(self, alpha=.05):
        q = critical(check_alpha(alpha), None)
        return np.column_stack((self.params - q * self.bse, self.params + q * self.bse))

    def predict(self, exog=None, *, which="censored"):
        """Predict latent E[y*|x] ('latent') or censored E[clip(y*, lower, upper)|x] ('censored')."""
        if which not in ("latent", "censored"):
            raise ValueError("which must be 'latent' or 'censored'")
        x = self.model.exog if exog is None else matrix(exog, len(self.beta))
        mu = x @ self.beta
        if which == "latent":
            return mu
        sig = self.sigma
        a, b = self.model.lower, self.model.upper
        if math.isfinite(a) and not math.isfinite(b):
            z = (mu - a) / sig
            return a * _normal_cdf(-z) + mu * _normal_cdf(z) + sig * _normal_pdf(z)
        if math.isfinite(b) and not math.isfinite(a):
            z = (b - mu) / sig
            return b * _normal_cdf(-z) + mu * _normal_cdf(z) - sig * _normal_pdf(z)
        if math.isfinite(a) and math.isfinite(b):
            za = (a - mu) / sig
            zb = (b - mu) / sig
            return (a * _normal_cdf(za) + b * _normal_cdf(-zb)
                    + mu * (_normal_cdf(zb) - _normal_cdf(za))
                    + sig * (_normal_pdf(za) - _normal_pdf(zb)))
        return mu

    def calibrate(self, exog, endog):
        """Return split-conformal calibrator respecting censoring boundaries."""
        return TobitCalibrated(self, exog, endog)

    def summary(self, alpha=.05):
        rows = [
            f"Tobit [{self.model.lower}, {self.model.upper}]   n={self.nobs}   sigma={self.sigma:.5g}   llf={self.llf:.5g}",
            "column        coef     std err     p-value       lower       upper",
        ]
        names = [f"x{i}" for i in range(len(self.beta))] + ["sigma"]
        for nm, b, se, p, (lo, hi) in zip(names, self.params, self.bse, self.pvalues, self.conf_int(alpha)):
            rows.append(f"{nm:>6} {b:11.5g} {se:11.5g} {p:11.5g} {lo:11.5g} {hi:11.5g}")
        return "\n".join(rows)


class Tobit:
    """Censored normal regression (Tobit) via Olsen's globally concave MLE."""
    def __init__(self, endog, exog, *, lower=0.0, upper=math.inf):
        self.lower = float(lower)
        self.upper = float(upper)
        if not (self.lower < self.upper):
            raise ValueError("lower must be strictly less than upper")
        self.exog = matrix(exog).copy()
        self.endog = vector(endog, len(self.exog)).copy()
        if np.any(self.endog < self.lower - 1e-12) or np.any(self.endog > self.upper + 1e-12):
            raise ValueError("endog contains observations outside [lower, upper]")
        self.exog.setflags(write=False)
        self.endog.setflags(write=False)

    def fit(self, *, maxiter=100, tol=1e-9):
        x, y = self.exog, self.endog
        n, p = x.shape
        if n <= p + 1:
            raise ValueError("Tobit requires n > p + 1 observations")
        left = np.isfinite(self.lower) & (y <= self.lower + 1e-12)
        right = np.isfinite(self.upper) & (y >= self.upper - 1e-12)
        unc = ~(left | right)
        if np.sum(unc) <= p:
            raise ValueError("Tobit requires more uncensored observations than predictors")

        # Initialize from OLS on all rows in Olsen (1978) coordinates: theta = [gamma = beta/sigma, h = 1/sigma].
        b0 = np.linalg.lstsq(x, y, rcond=None)[0]
        s0 = max(float(np.std(y - x @ b0)), 1e-2)
        theta = np.append(b0 / s0, 1.0 / s0)

        def eval_olsen(th):
            gamma, h = th[:p], float(th[p])
            if h <= 1e-12 or not np.isfinite(h):
                return -math.inf, None, None
            xg = x @ gamma
            ll = 0.0
            g_gamma = np.zeros(p, dtype=float)
            g_h = 0.0
            i_gg = np.zeros((p, p), dtype=float)
            i_gh = np.zeros(p, dtype=float)
            i_hh = 0.0

            if np.any(unc):
                xu, yu, xgu = x[unc], y[unc], xg[unc]
                nu = len(yu)
                r = h * yu - xgu
                ll += nu * (math.log(h) - 0.5 * math.log(2.0 * math.pi)) - 0.5 * float(r @ r)
                g_gamma += xu.T @ r
                g_h += nu / h - float(yu @ r)
                i_gg += xu.T @ xu
                i_gh -= xu.T @ yu
                i_hh += nu / (h * h) + float(yu @ yu)

            if np.any(left):
                xl, xgl = x[left], xg[left]
                z = h * self.lower - xgl
                ll += float(np.sum(_log_normal_cdf(z)))
                lam = _inv_mills(z)
                # d/dz log Phi(z) = lam; d^2/dz^2 log Phi(z) = -lam * (lam + z) < 0
                w = lam * (lam + z)
                g_gamma -= xl.T @ lam
                g_h += self.lower * float(np.sum(lam))
                i_gg += xl.T @ (xl * w[:, None])
                i_gh -= self.lower * (xl.T @ w)
                i_hh += (self.lower * self.lower) * float(np.sum(w))

            if np.any(right):
                xr, xgr = x[right], xg[right]
                z = xgr - h * self.upper
                ll += float(np.sum(_log_normal_cdf(z)))
                lam = _inv_mills(z)
                w = lam * (lam + z)
                g_gamma += xr.T @ lam
                g_h -= self.upper * float(np.sum(lam))
                i_gg += xr.T @ (xr * w[:, None])
                i_gh -= self.upper * (xr.T @ w)
                i_hh += (self.upper * self.upper) * float(np.sum(w))

            grad = np.append(g_gamma, g_h)
            info = np.empty((p + 1, p + 1), dtype=float)
            info[:p, :p] = i_gg
            info[:p, p] = i_gh
            info[p, :p] = i_gh
            info[p, p] = i_hh
            return ll, grad, info

        ll, grad, info = eval_olsen(theta)
        for iteration in range(1, maxiter + 1):
            if np.max(np.abs(grad)) <= tol * max(1.0, abs(ll)):
                break
            delta = _damped_newton_step(info, grad)
            step = 1.0
            for _ in range(40):
                th_try = theta + step * delta
                if th_try[p] > 1e-12:
                    ll_try, g_try, i_try = eval_olsen(th_try)
                    if np.isfinite(ll_try) and ll_try >= ll - 1e-12 * max(1.0, abs(ll)):
                        theta, ll, grad, info = th_try, ll_try, g_try, i_try
                        break
                step *= 0.5
            else:
                raise RuntimeError("Tobit line search failed")
            if np.max(np.abs(step * delta)) <= tol * (1.0 + np.max(np.abs(theta))):
                break
        else:
            raise RuntimeError("Tobit failed to converge")

        try:
            cov_olsen = np.linalg.inv(info)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Singular observed information in Tobit") from exc
        gamma, h = theta[:p], float(theta[p])
        beta = gamma / h
        sigma = 1.0 / h
        # Delta method Jacobian d(beta, sigma) / d(gamma, h)
        jac = np.zeros((p + 1, p + 1), dtype=float)
        jac[:p, :p] = np.eye(p, dtype=float) / h
        jac[:p, p] = -gamma / (h * h)
        jac[p, p] = -1.0 / (h * h)
        cov = jac @ cov_olsen @ jac.T
        params = np.append(beta, sigma)
        return TobitResults(self, params, cov, ll, iteration)
