"""Generalized linear and discrete choice models with safeguarded optimization."""
from fractions import Fraction
import math
import numpy as np

from . import families as f
from ._common import (
    array,
    check_alpha,
    combine_offset,
    covariance,
    critical,
    decompose,
    digamma,
    matrix,
    p_two_sided,
    trigamma,
    vector,
)
from ._results import Calibrated, RegressionResults, check_response, inverse_link, variance


def _lgamma_vec(a):
    return np.fromiter(map(math.lgamma, a), dtype=float, count=len(a))


def _digamma_vec(a):
    return np.fromiter(map(digamma, a), dtype=float, count=len(a))


def _trigamma_vec(a):
    return np.fromiter(map(trigamma, a), dtype=float, count=len(a))


def _objective(family, y, mu):
    if isinstance(family, f.Gaussian):
        return .5 * np.sum((y-mu)**2)
    if isinstance(family, f.Binomial):
        p = np.where(y == 1, mu, 1-mu)
        return -np.log(np.maximum(p, 1e-300)).sum()
    if isinstance(family, f.Gamma):
        return np.sum(y/mu + np.log(mu))
    if isinstance(family, f.NegativeBinomial):
        r = 1 / family.alpha
        return np.sum((y+r)*np.log(mu+r)-y*np.log(mu))
    return np.sum(mu - y*np.log(mu))


def _terms(family, eta, mu):
    v = np.maximum(variance(family, mu), 1e-15)
    if family.link == "logit":
        deriv = v
    elif family.link == "probit":
        deriv = np.exp(-.5*eta**2) / math.sqrt(2*math.pi)
    elif family.link == "inverse":
        deriv = -mu**2
    elif family.link == "log":
        deriv = mu
    else:
        deriv = np.ones_like(mu)
    root_v = np.sqrt(v)
    return deriv / root_v, root_v


def _step(wx, rhs):
    # Small, well-conditioned weighted problems benefit from a Cholesky Gram solve.
    # Revert to direct least squares before squaring poor conditioning hurts.
    n, p = wx.shape
    if n > 4*p and p <= 64:
        gram = wx.T @ wx
        if np.isfinite(gram).all():
            try:
                chol = np.linalg.cholesky(gram)
                diag = np.diag(chol)
                if diag.min() > 0. and diag.max() / diag.min() <= 1e2:
                    return np.linalg.solve(gram, wx.T @ rhs)
            except np.linalg.LinAlgError:
                pass
    delta, _, rank, _ = np.linalg.lstsq(wx, rhs, rcond=None)
    if rank < p or n <= p:
        raise ValueError("Rank deficient design or insufficient residual degrees of freedom")
    return delta


def _damped_newton_step(info, grad):
    """Solve (info + lam * I) delta = grad with minimal damping for positive definiteness."""
    p = len(grad)
    eye = np.eye(p, dtype=float)
    lam = 0.
    for _ in range(18):
        mat = info if lam == 0. else info + lam * eye
        try:
            chol = np.linalg.cholesky(mat)
            if np.diag(chol).min() > 1e-12:
                delta = np.linalg.solve(mat, grad)
                if np.isfinite(delta).all() and float(delta @ grad) > 0.:
                    return delta
        except np.linalg.LinAlgError:
            pass
        lam = 1e-6 * max(1., float(np.max(np.abs(np.diag(info))))) if lam == 0. else lam * 10.
    # Last resort: steepest ascent direction scaled by diagonal
    scale = np.maximum(np.abs(np.diag(info)), 1.)
    return grad / scale


class GLM:
    """Generalized linear model. Explicit intercept, scalar response per row."""
    def __init__(self, endog, exog, family=None, *, offset=None, exposure=None):
        self.family = f.Gaussian() if family is None else family
        f.validate(self.family)
        self.exog = matrix(exog).copy()
        self.endog = vector(endog, len(self.exog)).copy()
        self.exog.setflags(write=False)
        self.endog.setflags(write=False)
        check_response(self.family, self.endog)
        off = combine_offset(len(self.endog), offset=offset, exposure=exposure)
        if off is not None:
            off.setflags(write=False)
        self._offset = off

    def fit(self, *, maxiter=100, tol=1e-9, cov_type="nonrobust", cov_kwds=None,
            use_t=False, start_params=None, disp=False):
        """Fit by Fisher scoring. A failed solve raises instead of returning partial output."""
        if not isinstance(maxiter, (int, np.integer)) or maxiter < 1 or not np.isfinite(tol) or tol <= 0:
            raise ValueError("Invalid maxiter or tol")
        x, y, fam = self.exog, self.endog, self.family
        off = self._offset
        n, p = x.shape
        if isinstance(fam, f.Gaussian):
            y_adj = y if off is None else y - off
            u, scaled = decompose(x)
            params = scaled @ (u.T @ y_adj)
            fitted = x @ params + (0. if off is None else off)
            residuals = y - fitted
            scale = residuals @ residuals / (n-p)
            cov = covariance(u, scaled, residuals, scale, cov_type, cov_kwds)
            df_cov = int(np.unique(np.asarray(cov_kwds["groups"])).size) - 1 if cov_type == "cluster" else None
            return RegressionResults(self, params, cov, scale, cov_type, use_t, 1, fitted,
                                     cov_kwds=cov_kwds, df_resid_cov=df_cov)
        if isinstance(fam, f.Binomial) and np.unique(y).size < 2:
            raise ValueError("Both binary classes must be present")
        if isinstance(fam, (f.Poisson, f.NegativeBinomial)) and not np.any(y):
            raise ValueError("All counts are zero")
        if start_params is not None:
            b = vector(start_params, p, "start_params").copy()
        else:
            b = np.zeros(p)
            constant = np.flatnonzero((x[0] != 0) & np.all(x == x[:1], axis=0))
            if fam.link == "inverse" and not constant.size:
                raise ValueError("For an inverse link supply an intercept or valid start_params")
            if constant.size and fam.link in ("log", "inverse"):
                j = constant[0]
                if fam.link == "log":
                    rate = np.mean(y) if off is None else np.mean(y) / max(float(np.mean(np.exp(off))), 1e-12)
                    b[j] = math.log(max(rate, 1e-12)) / x[0, j]
                else:
                    b[j] = (1. / np.mean(y)) / x[0, j]
        eta = x @ b if off is None else x @ b + off
        mu = inverse_link(fam, eta)
        loss = _objective(fam, y, mu)
        for iteration in range(1, maxiter+1):
            weights, root_v = _terms(fam, eta, mu)
            wx = x * weights[:, None]
            rhs = (y-mu)/root_v
            delta = _step(wx, rhs)
            change = x @ delta
            factor = 1.
            for _ in range(48):
                trial = eta + factor*change
                try:
                    cand = inverse_link(fam, trial)
                    value = _objective(fam, y, cand)
                except (ValueError, FloatingPointError):
                    value = math.inf
                if np.isfinite(value) and value <= loss + 1e-13 * max(1.,abs(loss)):
                    break
                factor *= .5
            else:
                raise RuntimeError("GLM line search failed")
            b += factor * delta
            eta, mu, loss = trial, cand, value
            if np.max(np.abs(change)) <= tol*(1+np.max(np.abs(eta))):
                break
        else:
            raise RuntimeError("GLM failed to converge. Check separation, scaling and maxiter")
        if isinstance(fam, f.Binomial) and np.all((2*y-1)*eta > 0):
            raise ValueError("Perfect separation. Finite maximum likelihood estimate is unavailable")
        eta = x @ b if off is None else x @ b + off
        mu = inverse_link(fam, eta)
        weights, root_v = _terms(fam, eta, mu)
        u, scaled = decompose(x * weights[:, None])
        residuals = (y-mu)/root_v
        scale = (residuals @ residuals)/(n-p) if isinstance(fam, (f.Gaussian, f.Gamma)) else 1.
        cov = covariance(u, scaled, residuals, scale, cov_type, cov_kwds)
        df_cov = int(np.unique(np.asarray(cov_kwds["groups"])).size) - 1 if cov_type == "cluster" else None
        return RegressionResults(self, b, cov, scale, cov_type, use_t, iteration, mu,
                                 cov_kwds=cov_kwds, df_resid_cov=df_cov)


class Logit(GLM):
    """Binary logit model."""
    def __init__(self, endog, exog, *, offset=None):
        super().__init__(endog, exog, f.Binomial(), offset=offset)


class Probit(GLM):
    """Binary probit model."""
    def __init__(self, endog, exog, *, offset=None):
        super().__init__(endog, exog, f.Binomial(link="probit"), offset=offset)


class Poisson(GLM):
    """Poisson log-mean count model with optional offset and exposure."""
    def __init__(self, endog, exog, *, offset=None, exposure=None):
        super().__init__(endog, exog, f.Poisson(), offset=offset, exposure=exposure)


class NegativeBinomialResults(RegressionResults):
    """NB2 fit with estimated dispersion alpha (params[-1]) and conformal calibration."""
    def __init__(self, model, params, cov, iterations, fitted, llf_val):
        self._llf = float(llf_val)
        self.alpha = float(params[-1])
        self._pred_family = f.NegativeBinomial(alpha=self.alpha)
        super().__init__(model, params, cov, 1.0, "nonrobust", False, iterations, fitted,
                         df_resid=len(model.endog) - len(params))

    def _design(self, exog):
        if exog is None:
            return self.model.exog
        if hasattr(self.model, "formula_design") and hasattr(exog, "keys"):
            exog = self.model.formula_design(exog)
        return matrix(exog, self.model.exog.shape[1])

    def predict(self, exog=None, *, offset=None, exposure=None):
        x = self._design(exog)
        eta = x @ self.params[:-1]
        off = self._resolve_offset(exog, len(x), offset, exposure)
        if off is not None:
            eta = eta + off
        return inverse_link(self._pred_family, eta)

    @property
    def llf(self):
        return self._llf

    @property
    def aic(self):
        return 2. * (len(self.params) - self._llf)

    @property
    def bic(self):
        return math.log(self.nobs) * len(self.params) - 2. * self._llf

    def summary(self, alpha=.05):
        rows = [f"NegativeBinomial   n={self.nobs}   alpha={self.alpha:.5g}",
                "column        coef     std err     p-value       lower       upper"]
        names = (list(self.model.exog_names) if hasattr(self.model, "exog_names")
                 else [str(i) for i in range(self.model.exog.shape[1])]) + ["alpha"]
        for name, b, se, p, (lo, hi) in zip(names, self.params, self.bse, self.pvalues, self.conf_int(alpha)):
            rows.append(f"{name:>6} {b:11.5g} {se:11.5g} {p:11.5g} {lo:11.5g} {hi:11.5g}")
        return "\n".join(rows)

    def calibrate(self, exog, endog, *, score="absolute", offset=None, exposure=None):
        cal = Calibrated(self, exog, endog, score, offset=offset, exposure=exposure)
        cal._family = self._pred_family
        if score == "pearson":
            # Recompute scores with estimated alpha variance function.
            mu = self.predict(exog, offset=offset, exposure=exposure)
            y = vector(endog, len(mu))
            scores = np.abs(y - mu) / np.maximum(1e-12, np.sqrt(variance(self._pred_family, mu)))
            cal._scores = np.sort(scores)
            cal._scores.setflags(write=False)
        return cal


class NegativeBinomial:
    """NB2 count model estimating both regression slopes and dispersion alpha."""
    def __init__(self, endog, exog, *, offset=None, exposure=None):
        self.exog = matrix(exog).copy()
        self.endog = vector(endog, len(self.exog)).copy()
        self.exog.setflags(write=False)
        self.endog.setflags(write=False)
        self.family = f.NegativeBinomial(alpha=1.0)
        check_response(self.family, self.endog)
        if not np.any(self.endog):
            raise ValueError("All counts are zero")
        off = combine_offset(len(self.endog), offset=offset, exposure=exposure)
        if off is not None:
            off.setflags(write=False)
        self._offset = off

    def fit(self, *, maxiter=100, tol=1e-9, start_params=None, disp=False):
        if not isinstance(maxiter, (int, np.integer)) or maxiter < 1 or not np.isfinite(tol) or tol <= 0:
            raise ValueError("Invalid maxiter or tol")
        x, y, off = self.exog, self.endog, self._offset
        n, p = x.shape
        if n <= p + 1:
            raise ValueError("NegativeBinomial requires n > p + 1 observations")
        lgamma_y1 = _lgamma_vec(y + 1.)
        y_max = int(np.max(y))
        use_tail = y_max <= 50000
        if use_tail:
            counts = np.bincount(y.astype(np.int64), minlength=y_max + 1)
            tail = np.cumsum(counts[:0:-1], dtype=float)[::-1] if y_max > 0 else np.empty(0, dtype=float)
            j_idx = np.arange(y_max, dtype=float)

        if start_params is not None:
            sp = vector(start_params, p + 1, "start_params")
            if sp[-1] <= 0:
                raise ValueError("Initial dispersion alpha must be positive")
            beta = sp[:-1].copy()
            tau = math.log(float(sp[-1]))
        else:
            pois = Poisson(y, x, offset=off).fit()
            beta = pois.params.copy()
            mu0 = pois.fittedvalues
            mom = float(np.sum((y - mu0) ** 2 - mu0) / max(float(np.sum(mu0 ** 2)), 1e-12))
            tau = math.log(min(max(mom, 0.05), 10.0))

        def eval_llf(b_vec, log_a):
            alpha = math.exp(max(min(log_a, 20.), -20.))
            r = 1. / alpha
            eta = x @ b_vec if off is None else x @ b_vec + off
            if np.max(eta) > 500.:
                return -math.inf, None, None
            mu = np.exp(eta)
            if not np.all(np.isfinite(mu)):
                return -math.inf, None, None
            if use_tail:
                gamma_sum = float(tail @ np.log(r + j_idx)) if y_max > 0 else 0.
            else:
                gamma_sum = float(np.sum(_lgamma_vec(y + r) - math.lgamma(r)))
            ll = (gamma_sum - float(lgamma_y1.sum())
                  + float(np.sum(r * np.log(r / (r + mu)) + y * np.log(np.maximum(mu, 1e-300) / (r + mu)))))
            return ll, mu, r

        ll, mu, r = eval_llf(beta, tau)
        for iteration in range(1, maxiter + 1):
            denom = r + mu
            g_beta = x.T @ (r * (y - mu) / denom)
            if use_tail:
                inv_rj = 1. / (r + j_idx)
                psi_sum = float(tail @ inv_rj) if y_max > 0 else 0.
                psi1_sum = -float(tail @ (inv_rj * inv_rj)) if y_max > 0 else 0.
            else:
                psi_sum = float(np.sum(_digamma_vec(y + r) - digamma(r)))
                psi1_sum = float(np.sum(_trigamma_vec(y + r) - trigamma(r)))
            g_r = psi_sum + float(np.sum(np.log(r / denom) + (mu - y) / denom))
            g_tau = -r * g_r
            grad = np.append(g_beta, g_tau)

            w_bb = r * (y + r) * mu / (denom * denom)
            h_bb = -(x.T @ (x * w_bb[:, None]))
            h_br = x.T @ (mu * (y - mu) / (denom * denom))
            h_rr = psi1_sum + float(np.sum(1. / r - 2. / denom + (y + r) / (denom * denom)))
            info = np.empty((p + 1, p + 1), dtype=float)
            info[:p, :p] = -h_bb
            info[:p, p] = r * h_br
            info[p, :p] = info[:p, p]
            info[p, p] = -(r * r * h_rr + r * g_r)

            if np.max(np.abs(grad)) <= tol * max(1., abs(ll)):
                break
            delta = _damped_newton_step(info, grad)
            step = 1.
            for _ in range(40):
                b_try = beta + step * delta[:p]
                t_try = max(min(tau + step * delta[p], 15.), -18.)
                ll_try, mu_try, r_try = eval_llf(b_try, t_try)
                if np.isfinite(ll_try) and ll_try >= ll - 1e-12 * max(1., abs(ll)):
                    beta, tau, ll, mu, r = b_try, t_try, ll_try, mu_try, r_try
                    break
                step *= 0.5
            else:
                raise RuntimeError("NegativeBinomial line search failed")
            if np.max(np.abs(step * delta)) <= tol * (1. + np.max(np.abs(np.append(beta, tau)))):
                break
        else:
            raise RuntimeError("NegativeBinomial failed to converge")

        # Observed Fisher information in (beta, alpha) coordinates.
        alpha = math.exp(tau)
        r = 1. / alpha
        denom = r + mu
        w_bb = r * (y + r) * mu / (denom * denom)
        h_bb = -(x.T @ (x * w_bb[:, None]))
        h_br = x.T @ (mu * (y - mu) / (denom * denom))
        if use_tail:
            inv_rj = 1. / (r + j_idx)
            psi1_sum = -float(tail @ (inv_rj * inv_rj)) if y_max > 0 else 0.
        else:
            psi1_sum = float(np.sum(_trigamma_vec(y + r) - trigamma(r)))
        h_rr = psi1_sum + float(np.sum(1. / r - 2. / denom + (y + r) / (denom * denom)))
        info_ba = np.empty((p + 1, p + 1), dtype=float)
        info_ba[:p, :p] = -h_bb
        info_ba[:p, p] = (r * r) * h_br
        info_ba[p, :p] = info_ba[:p, p]
        info_ba[p, p] = -(r ** 4) * h_rr
        try:
            cov = np.linalg.inv(info_ba)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Singular observed information matrix in NegativeBinomial") from exc
        params = np.append(beta, alpha)
        return NegativeBinomialResults(self, params, cov, iteration, mu, ll)


class ZeroInflatedResults(RegressionResults):
    """Zero-inflated Poisson MLE results with conformal integer prediction intervals."""
    def __init__(self, model, gamma, beta, cov, iterations, fitted, llf_val):
        self._llf = float(llf_val)
        self.params_infl = gamma.copy()
        self.params_count = beta.copy()
        self.params_infl.setflags(write=False)
        self.params_count.setflags(write=False)
        params = np.concatenate((gamma, beta))
        super().__init__(model, params, cov, 1.0, "nonrobust", False, iterations, fitted,
                         df_resid=len(model.endog) - len(params))

    def _infl_design(self, exog_infl, n):
        if exog_infl is None:
            if self.model._default_infl:
                return np.ones((n, 1), dtype=float)
            return self.model.exog_infl
        return matrix(exog_infl, self.model.exog_infl.shape[1])

    def predict(self, exog=None, *, exog_infl=None, offset=None, exposure=None, which="mean"):
        if which not in ("mean", "prob-zero", "mean-nonzero"):
            raise ValueError("which must be 'mean', 'prob-zero', or 'mean-nonzero'")
        x = self.model.exog if exog is None else matrix(exog, self.model.exog.shape[1])
        z = self.model.exog_infl if (exog is None and exog_infl is None) else self._infl_design(exog_infl, len(x))
        eta_c = x @ self.params_count
        off = self._resolve_offset(exog, len(x), offset, exposure)
        if off is not None:
            eta_c = eta_c + off
        lam = inverse_link(f.Poisson(), eta_c)
        with np.errstate(over="ignore", under="ignore"):
            pi = 1. / (1. + np.exp(-(z @ self.params_infl)))
        if which == "mean-nonzero":
            return lam
        if which == "prob-zero":
            return pi + (1. - pi) * np.exp(-lam)
        return (1. - pi) * lam

    @property
    def llf(self):
        return self._llf

    @property
    def aic(self):
        return 2. * (len(self.params) - self._llf)

    @property
    def bic(self):
        return math.log(self.nobs) * len(self.params) - 2. * self._llf

    def calibrate(self, exog, endog, *, exog_infl=None, offset=None, exposure=None, score="absolute"):
        if score not in ("absolute", "pearson"):
            raise ValueError("score must be absolute or pearson")
        x = matrix(exog, self.model.exog.shape[1])
        z = self._infl_design(exog_infl, len(x))
        mu = self.predict(x, exog_infl=z, offset=offset, exposure=exposure, which="mean")
        y = vector(endog, len(mu))
        check_response(f.Poisson(), y)
        if score == "absolute":
            width = 1.
        else:
            lam = self.predict(x, exog_infl=z, offset=offset, exposure=exposure, which="mean-nonzero")
            with np.errstate(over="ignore", under="ignore"):
                pi = 1. / (1. + np.exp(-(z @ self.params_infl)))
            var = (1. - pi) * lam * (1. + pi * lam)
            width = np.maximum(1e-12, np.sqrt(var))
        scores = np.abs(y - mu) / width
        cal = _ZIPCalibrated(self, scores, score)
        return cal


class _ZIPCalibrated:
    """Split-conformal nonnegative integer intervals for ZeroInflatedPoisson."""
    def __init__(self, fit, scores, score):
        self._fit = fit
        self._score = score
        self._scores = np.sort(scores)
        self._scores.setflags(write=False)

    def quantile(self, alpha=.1):
        check_alpha(alpha)
        k = math.ceil((len(self._scores) + 1) * (1 - Fraction(str(alpha))))
        return float(self._scores[k - 1]) if k <= len(self._scores) else math.inf

    def predict_interval(self, exog, alpha=.1, *, exog_infl=None, offset=None, exposure=None):
        x = matrix(exog, self._fit.model.exog.shape[1])
        z = self._fit._infl_design(exog_infl, len(x))
        mu = self._fit.predict(x, exog_infl=z, offset=offset, exposure=exposure, which="mean")
        if self._score == "absolute":
            width = 1.
        else:
            lam = self._fit.predict(x, exog_infl=z, offset=offset, exposure=exposure, which="mean-nonzero")
            with np.errstate(over="ignore", under="ignore"):
                pi = 1. / (1. + np.exp(-(z @ self._fit.params_infl)))
            width = np.maximum(1e-12, np.sqrt((1. - pi) * lam * (1. + pi * lam)))
        radius = self.quantile(alpha) * width
        lo = np.maximum(0., np.ceil(np.nextafter(mu - radius, -np.inf)))
        hi = np.floor(np.nextafter(mu + radius, np.inf))
        empty = lo > hi
        lo[empty] = hi[empty] = np.rint(mu[empty])
        return np.column_stack((lo, hi))


class ZeroInflatedPoisson:
    """Zero-inflated Poisson regression via EM warm-start and Newton-Raphson MLE."""
    def __init__(self, endog, exog, exog_infl=None, *, offset=None, exposure=None):
        self.exog = matrix(exog).copy()
        self.endog = vector(endog, len(self.exog)).copy()
        self.family = f.Poisson()
        check_response(self.family, self.endog)
        if not np.any(self.endog):
            raise ValueError("All counts are zero")
        if exog_infl is None:
            self._default_infl = True
            self.exog_infl = np.ones((len(self.endog), 1), dtype=float)
        else:
            self._default_infl = False
            self.exog_infl = matrix(exog_infl).copy()
            if len(self.exog_infl) != len(self.endog):
                raise ValueError("exog_infl must match the number of rows in endog")
        self.exog.setflags(write=False)
        self.endog.setflags(write=False)
        self.exog_infl.setflags(write=False)
        off = combine_offset(len(self.endog), offset=offset, exposure=exposure)
        if off is not None:
            off.setflags(write=False)
        self._offset = off

    def fit(self, *, maxiter=100, tol=1e-9, start_params=None, disp=False):
        if not isinstance(maxiter, (int, np.integer)) or maxiter < 1 or not np.isfinite(tol) or tol <= 0:
            raise ValueError("Invalid maxiter or tol")
        x, z, y, off = self.exog, self.exog_infl, self.endog, self._offset
        n, p = x.shape
        q = z.shape[1]
        if n <= p + q:
            raise ValueError("ZeroInflatedPoisson requires n > p + q observations")
        is_zero = y == 0
        lgamma_y1 = _lgamma_vec(y + 1.)

        if start_params is not None:
            sp = vector(start_params, q + p, "start_params")
            gamma = sp[:q].copy()
            beta = sp[q:].copy()
        else:
            pois = Poisson(y, x, offset=off).fit()
            beta = pois.params.copy()
            gamma = np.zeros(q, dtype=float)
            p_zero = float(np.mean(is_zero))
            excess = max(min(p_zero - float(np.mean(np.exp(-pois.fittedvalues))), 0.9), 0.05)
            gamma[0] = math.log(excess / (1. - excess))

        def eval_llf(g_vec, b_vec):
            eta_g = z @ g_vec
            eta_b = x @ b_vec if off is None else x @ b_vec + off
            if np.max(np.abs(eta_g)) > 500. or np.max(eta_b) > 500.:
                return -math.inf, None, None, None
            with np.errstate(over="ignore", under="ignore"):
                pi = 1. / (1. + np.exp(-eta_g))
            lam = np.exp(eta_b)
            if not (np.all(np.isfinite(pi)) and np.all(np.isfinite(lam))):
                return -math.inf, None, None, None
            p0 = pi + (1. - pi) * np.exp(-lam)
            ll_zero = np.log(np.maximum(p0[is_zero], 1e-300)).sum()
            ll_pos = (np.log(np.maximum(1. - pi[~is_zero], 1e-300))
                      - lam[~is_zero] + y[~is_zero] * eta_b[~is_zero] - lgamma_y1[~is_zero]).sum()
            w = np.zeros(n, dtype=float)
            w[is_zero] = pi[is_zero] / np.maximum(p0[is_zero], 1e-300)
            return float(ll_zero + ll_pos), pi, lam, w

        ll, pi, lam, w = eval_llf(gamma, beta)
        for iteration in range(1, maxiter + 1):
            g_gamma = z.T @ (w - pi)
            g_beta = x.T @ ((1. - w) * (y - lam))
            grad = np.concatenate((g_gamma, g_beta))
            if np.max(np.abs(grad)) <= tol * max(1., abs(ll)):
                break
            w1w = w * (1. - w)
            h_gg = z.T @ (z * (w1w - pi * (1. - pi))[:, None])
            h_gb = z.T @ (x * (w1w * lam)[:, None])
            h_bb = x.T @ (x * (w1w * lam * lam - (1. - w) * lam)[:, None])
            info = np.empty((q + p, q + p), dtype=float)
            info[:q, :q] = -h_gg
            info[:q, q:] = -h_gb
            info[q:, :q] = -h_gb.T
            info[q:, q:] = -h_bb

            delta = _damped_newton_step(info, grad)
            step = 1.
            for _ in range(40):
                g_try = gamma + step * delta[:q]
                b_try = beta + step * delta[q:]
                ll_try, pi_try, lam_try, w_try = eval_llf(g_try, b_try)
                if np.isfinite(ll_try) and ll_try >= ll - 1e-12 * max(1., abs(ll)):
                    gamma, beta, ll, pi, lam, w = g_try, b_try, ll_try, pi_try, lam_try, w_try
                    break
                step *= 0.5
            else:
                raise RuntimeError("ZeroInflatedPoisson line search failed")
            if np.max(np.abs(step * delta)) <= tol * (1. + np.max(np.abs(np.concatenate((gamma, beta))))):
                break
        else:
            raise RuntimeError("ZeroInflatedPoisson failed to converge")

        w1w = w * (1. - w)
        h_gg = z.T @ (z * (w1w - pi * (1. - pi))[:, None])
        h_gb = z.T @ (x * (w1w * lam)[:, None])
        h_bb = x.T @ (x * (w1w * lam * lam - (1. - w) * lam)[:, None])
        info = np.empty((q + p, q + p), dtype=float)
        info[:q, :q] = -h_gg
        info[:q, q:] = -h_gb
        info[q:, :q] = -h_gb.T
        info[q:, q:] = -h_bb
        try:
            cov = np.linalg.inv(info)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Singular observed information matrix in ZeroInflatedPoisson") from exc
        fitted = (1. - pi) * lam
        return ZeroInflatedResults(self, gamma, beta, cov, iteration, fitted, ll)


class MulticlassCalibrated:
    """Split-conformal LAC prediction sets for multinomial classification."""
    def __init__(self, fit, exog, endog):
        self._fit = fit
        self.classes_ = fit.classes_
        probs = fit.predict(exog)
        y = array(endog, "endog")
        if y.shape == (len(probs), 1):
            y = y[:, 0]
        if y.shape != (len(probs),):
            raise ValueError("endog must contain one class label per row")
        idx = np.searchsorted(self.classes_, y)
        if np.any(idx >= len(self.classes_)) or np.any(self.classes_[idx] != y):
            raise ValueError("Calibration labels contain unseen classes")
        scores = 1. - probs[np.arange(len(y)), idx]
        self._scores = np.sort(scores)
        self._scores.setflags(write=False)

    def quantile(self, alpha=.1):
        check_alpha(alpha)
        k = math.ceil((len(self._scores) + 1) * (1 - Fraction(str(alpha))))
        return float(self._scores[k - 1]) if k <= len(self._scores) else math.inf

    def predict_set(self, exog, alpha=.1):
        """Boolean membership matrix of shape (n, K) aligned with classes_."""
        probs = self._fit.predict(exog)
        return (1. - probs) <= self.quantile(alpha)


class MNLogitResults:
    """Multinomial logit results matching statsmodels (p, K-1) parameter layout."""
    def __init__(self, model, params, cov, iterations, llf_val):
        self.model = model
        self.classes_ = model.classes_
        self.params = params
        self._cov = cov
        self.nobs = len(model.endog)
        self.iterations = iterations
        self.converged = True
        self.llf = float(llf_val)
        n_params = params.size
        self.df_resid = self.nobs - n_params
        self.aic = 2. * (n_params - self.llf)
        self.bic = math.log(self.nobs) * n_params - 2. * self.llf
        bse_flat = np.sqrt(np.maximum(np.diag(cov), 0.))
        self.bse = bse_flat.reshape(params.shape[1], params.shape[0]).T
        self.fittedvalues = self.predict(model.exog)
        for arr in (self.params, self._cov, self.bse, self.fittedvalues):
            arr.setflags(write=False)

    @property
    def tvalues(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.params / self.bse

    @property
    def pvalues(self):
        tv = self.tvalues
        out = np.empty_like(tv)
        for idx in np.ndindex(tv.shape):
            v = float(tv[idx])
            out[idx] = math.nan if math.isnan(v) else p_two_sided(v, None)
        return out

    def cov_params(self):
        return self._cov.copy()

    def conf_int(self, alpha=.05):
        q = critical(check_alpha(alpha), None)
        return np.stack((self.params - q * self.bse, self.params + q * self.bse), axis=-1)

    def predict(self, exog=None):
        if exog is None:
            x = self.model.exog
        else:
            if hasattr(self.model, "formula_design") and hasattr(exog, "keys"):
                exog = self.model.formula_design(exog)
            x = matrix(exog, self.model.exog.shape[1])
        logits = np.hstack((np.zeros((len(x), 1), dtype=float), x @ self.params))
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(shifted)
        return exp_l / np.sum(exp_l, axis=1, keepdims=True)

    def calibrate(self, exog, endog):
        """Return a split-conformal LAC calibrator for multi-class prediction sets."""
        return MulticlassCalibrated(self, exog, endog)

    def summary(self):
        return (f"MNLogit   n={self.nobs}   classes={len(self.classes_)}   "
                f"llf={self.llf:.5g}   aic={self.aic:.5g}")


class MNLogit:
    """Multinomial logistic regression with base class classes_[0]."""
    def __init__(self, endog, exog):
        self.exog = matrix(exog).copy()
        self.endog = vector(endog, len(self.exog)).copy()
        self.classes_, self._codes = np.unique(self.endog, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("MNLogit requires at least two distinct classes")
        self.exog.setflags(write=False)
        self.endog.setflags(write=False)
        self.classes_.setflags(write=False)

    def fit(self, *, maxiter=100, tol=1e-9, start_params=None, disp=False):
        if not isinstance(maxiter, (int, np.integer)) or maxiter < 1 or not np.isfinite(tol) or tol <= 0:
            raise ValueError("Invalid maxiter or tol")
        x = self.exog
        n, p = x.shape
        k = len(self.classes_)
        j_dim = k - 1
        if n <= p * j_dim:
            raise ValueError("MNLogit requires n > p * (K - 1) observations")

        y_ind = np.zeros((n, j_dim), dtype=float)
        nonzero = self._codes > 0
        y_ind[nonzero, self._codes[nonzero] - 1] = 1.

        if start_params is not None:
            b = np.asarray(start_params, dtype=float).copy()
            if b.shape != (p, j_dim) or not np.all(np.isfinite(b)):
                raise ValueError("start_params must have shape (p, K - 1) and be finite")
        else:
            b = np.zeros((p, j_dim), dtype=float)

        def eval_llf(b_mat):
            logits = np.hstack((np.zeros((n, 1), dtype=float), x @ b_mat))
            m = np.max(logits, axis=1, keepdims=True)
            shifted = logits - m
            exp_l = np.exp(shifted)
            denom = np.sum(exp_l, axis=1, keepdims=True)
            probs = exp_l / denom
            log_probs = shifted - np.log(denom)
            ll = float(log_probs[np.arange(n), self._codes].sum())
            return ll, probs

        ll, probs = eval_llf(b)
        for iteration in range(1, maxiter + 1):
            p_sub = probs[:, 1:]
            grad_mat = x.T @ (y_ind - p_sub)  # shape (p, J)
            grad = grad_mat.T.ravel()         # equation-major: J blocks of length p
            if np.max(np.abs(grad)) <= tol * max(1., abs(ll)):
                break
            info = np.empty((j_dim * p, j_dim * p), dtype=float)
            for j in range(j_dim):
                pj = p_sub[:, j]
                wj = pj * (1. - pj)
                info[j * p:(j + 1) * p, j * p:(j + 1) * p] = x.T @ (x * wj[:, None])
                for m_idx in range(j + 1, j_dim):
                    wjm = -pj * p_sub[:, m_idx]
                    block = x.T @ (x * wjm[:, None])
                    info[j * p:(j + 1) * p, m_idx * p:(m_idx + 1) * p] = block
                    info[m_idx * p:(m_idx + 1) * p, j * p:(j + 1) * p] = block.T
            delta = _damped_newton_step(info, grad)
            delta_mat = delta.reshape(j_dim, p).T
            step = 1.
            for _ in range(40):
                b_try = b + step * delta_mat
                ll_try, probs_try = eval_llf(b_try)
                if np.isfinite(ll_try) and ll_try >= ll - 1e-12 * max(1., abs(ll)):
                    b, ll, probs = b_try, ll_try, probs_try
                    break
                step *= 0.5
            else:
                raise RuntimeError("MNLogit line search failed")
            if np.max(np.abs(step * delta_mat)) <= tol * (1. + np.max(np.abs(b))):
                break
        else:
            raise RuntimeError("MNLogit failed to converge. Check separation and scaling")

        p_sub = probs[:, 1:]
        info = np.empty((j_dim * p, j_dim * p), dtype=float)
        for j in range(j_dim):
            pj = p_sub[:, j]
            wj = pj * (1. - pj)
            info[j * p:(j + 1) * p, j * p:(j + 1) * p] = x.T @ (x * wj[:, None])
            for m_idx in range(j + 1, j_dim):
                wjm = -pj * p_sub[:, m_idx]
                block = x.T @ (x * wjm[:, None])
                info[j * p:(j + 1) * p, m_idx * p:(m_idx + 1) * p] = block
                info[m_idx * p:(m_idx + 1) * p, j * p:(j + 1) * p] = block.T
        try:
            cov = np.linalg.inv(info)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Singular Fisher information in MNLogit (possible separation)") from exc
        return MNLogitResults(self, b, cov, iteration, ll)
