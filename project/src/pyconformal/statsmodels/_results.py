"""Separate model-based coefficient inference from split-conformal prediction."""
from fractions import Fraction
import math
from functools import cached_property

import numpy as np

from . import families as f
from ._common import (
    check_alpha,
    chi2_sf,
    combine_offset,
    critical,
    f_sf,
    matrix,
    p_two_sided,
    vector,
)


try:
    from numba import njit
except ImportError:
    def _normal_cdf(eta):
        scaled = -eta / math.sqrt(2.)
        return .5 * np.fromiter(map(math.erfc, scaled), dtype=float, count=len(eta))
else:
    @njit(cache=True)
    def _normal_cdf(eta):
        out = np.empty(len(eta))
        for i in range(len(eta)):
            out[i] = .5 * math.erfc(-eta[i]/math.sqrt(2.))
        return out


def check_response(family, y):
    if isinstance(family, f.Binomial) and not np.all((y == 0) | (y == 1)):
        raise ValueError("Binomial outcomes must be 0 or 1")
    if isinstance(family, (f.Poisson, f.NegativeBinomial)):
        if np.any(y < 0) or np.any(y != np.floor(y)):
            raise ValueError("Counts must be nonnegative integers")
    if isinstance(family, f.Gamma) and np.any(y <= 0):
        raise ValueError("Gamma outcomes must be positive")


def inverse_link(family, eta):
    if family.link == "identity":
        mu = eta
    elif family.link == "logit":
        with np.errstate(over="ignore", under="ignore"):
            mu = 1 / (1 + np.exp(-eta))
    elif family.link == "probit":
        mu = _normal_cdf(eta)
    elif family.link == "inverse":
        if np.any(eta <= 0):
            raise ValueError("The inverse link requires a positive linear predictor")
        mu = 1. / eta
    else:
        with np.errstate(over="ignore", under="ignore"):
            mu = np.exp(eta)
        if np.any(mu <= 0):
            raise ValueError("Underflow in log link")
    if not np.all(np.isfinite(mu)):
        raise ValueError("Non-finite fitted mean")
    return mu


def variance(family, mu):
    if isinstance(family, f.Gaussian):
        return np.ones_like(mu)
    if isinstance(family, f.Binomial):
        return mu * (1 - mu)
    if isinstance(family, f.Gamma):
        return mu**2
    if isinstance(family, f.NegativeBinomial):
        return mu + family.alpha * mu**2
    return mu


class WaldTestResult:
    """Result of a linear hypothesis F-test or chi-squared Wald test."""
    def __init__(self, statistic, pvalue, df_num, df_denom=None, use_f=True):
        self.statistic = float(statistic)
        self.fvalue = float(statistic) if use_f else math.nan
        self.pvalue = float(pvalue)
        self.df_num = float(df_num)
        self.df_denom = None if df_denom is None else float(df_denom)
        self.use_f = bool(use_f)

    def summary(self):
        if self.use_f:
            return (f"<F test: F={self.fvalue:.6g}, p={self.pvalue:.6g}, "
                    f"df_denom={self.df_denom:.6g}, df_num={self.df_num:.6g}>")
        return f"<Wald test: chi2={self.statistic:.6g}, p={self.pvalue:.6g}, df={self.df_num:.6g}>"

    __repr__ = summary


class Influence:
    """Case-level leverage, Studentized residuals and Cook's distance."""
    def __init__(self, result):
        x, y = result.model._whiten()
        u, _ = np.linalg.svd(x, full_matrices=False)[0], None
        hat = np.einsum("ij,ij->i", u, u)
        resid = y - x @ result.params
        p = len(result.params)
        df = result.df_resid
        gap = np.maximum(1. - hat, 1e-15)
        sigma = math.sqrt(result.scale) if result.scale > 0 else 0.
        with np.errstate(divide="ignore", invalid="ignore"):
            stud_int = resid / (sigma * np.sqrt(gap))
            denom = np.maximum(df - stud_int**2, 0.)
            stud_ext = stud_int * np.sqrt((df - 1.) / denom)
            cooks_d = (stud_int**2 / p) * (hat / gap)
        cooks_p = np.array([f_sf(float(d), p, df) if np.isfinite(d) else math.nan for d in cooks_d])
        for arr in (hat, stud_int, stud_ext, cooks_d, cooks_p):
            arr.setflags(write=False)
        self.hat_matrix_diag = hat
        self.resid_studentized_internal = stud_int
        self.resid_studentized_external = stud_ext
        self.cooks_distance = (cooks_d, cooks_p)


class LinearPrediction:
    """Model-based mean and observation intervals for ordinary least squares."""
    def __init__(self, result, x):
        self.predicted_mean = result.predict(x)
        self.var_pred_mean = np.maximum(np.sum((x @ result._cov)*x,axis=1),0.)
        self.var_resid = result.scale
        self._df = result.df_resid if result.use_t else None

    @property
    def se_mean(self):
        return np.sqrt(self.var_pred_mean)

    @property
    def se_obs(self):
        return np.sqrt(self.var_pred_mean+self.var_resid)

    def conf_int(self, obs=False, alpha=.05):
        width = critical(check_alpha(alpha), self._df) * (self.se_obs if obs else self.se_mean)
        return np.column_stack((self.predicted_mean-width,self.predicted_mean+width))


class RegressionResults:
    """Parameter estimates, covariance, fitted values and held-out calibration."""
    def __init__(self, model, params, cov, scale, cov_type, use_t, iterations, fitted=None, *,
                 cov_kwds=None, df_resid=None, df_resid_cov=None):
        self.model = model
        self.params = params
        self._cov = cov
        self.scale = float(scale)
        self.cov_type = cov_type
        self.cov_kwds = {} if cov_kwds is None else dict(cov_kwds)
        self.use_t = use_t
        self.nobs = len(model.endog)
        self.df_resid = (self.nobs - len(params)) if df_resid is None else int(df_resid)
        self._df_resid_cov = self.df_resid if df_resid_cov is None else int(df_resid_cov)
        self.iterations = iterations
        self.converged = True
        self.fittedvalues = self.predict(model.exog) if fitted is None else fitted
        self.resid = model.endog - self.fittedvalues
        self.bse = np.sqrt(np.maximum(np.diag(cov), 0.))
        if not np.isfinite(cov).all() or not np.isfinite(params).all():
            raise ArithmeticError("Non-finite fit")
        for a in (params, cov, self.fittedvalues, self.resid, self.bse):
            a.setflags(write=False)

    def _design(self, exog):
        if exog is None:
            return self.model.exog
        if hasattr(self.model, "formula_design") and hasattr(exog, "keys"):
            exog = self.model.formula_design(exog)
        return matrix(exog, len(self.params))

    def _resolve_offset(self, exog, n, offset, exposure):
        if exog is None and offset is None and exposure is None:
            return getattr(self.model, "_offset", None)
        return combine_offset(n, offset=offset, exposure=exposure)

    def predict(self, exog=None, *, offset=None, exposure=None):
        x = self._design(exog)
        eta = x @ self.params
        off = self._resolve_offset(exog, len(x), offset, exposure)
        if off is not None:
            eta = eta + off
        return inverse_link(self.model.family, eta)

    def get_prediction(self, exog=None):
        """Classical OLS uncertainty. Use calibrate for held-out prediction."""
        from .linear import OLS
        if type(self.model) is not OLS:
            raise NotImplementedError("Classical get_prediction is implemented for OLS only")
        x = self._design(exog)
        return LinearPrediction(self, x)

    def get_influence(self):
        """Case-level leverage, Studentized residuals and Cook's distance."""
        from .linear import OLS
        if not isinstance(self.model, OLS):
            raise NotImplementedError("get_influence is implemented for OLS, WLS and GLS")
        return Influence(self)

    @cached_property
    def _linear_stats(self):
        from .linear import OLS, WLS, GLS
        if not isinstance(self.model, OLS):
            raise AttributeError("Linear model statistics require OLS, GLS or WLS")
        model = self.model
        x, y = model._whiten()
        residual = y - x @ self.params
        ssr = float(residual @ residual)
        logdet = 0.
        one = np.ones(self.nobs)
        if isinstance(model, WLS):
            one = np.sqrt(model.weights)
            logdet = -float(np.log(model.weights).sum())
        elif isinstance(model, GLS):
            root = model._root
            one = 1 / root if root.ndim == 1 else np.linalg.solve(root, one)
            diag = root if root.ndim == 1 else np.diag(root)
            logdet = float(2*np.log(diag).sum())
        has_const = bool(np.any(np.all(model.exog == model.exog[:1], axis=0)))
        if not has_const:
            proj = np.linalg.lstsq(x, one, rcond=None)[0]
            has_const = np.linalg.norm(x@proj-one) <= 1e-10 * np.linalg.norm(one)
        z = y - one * ((one@y)/(one@one)) if has_const else y
        total = float(z@z)
        r2 = 1 - ssr/total if total else math.nan
        llf = (-.5 * (self.nobs*(math.log(2*math.pi*ssr/self.nobs)+1) + logdet)
               if ssr else math.inf)
        return ssr, r2, llf, has_const

    @property
    def ssr(self):
        return self._linear_stats[0]

    @property
    def rsquared(self):
        return self._linear_stats[1]

    @property
    def rsquared_adj(self):
        return 1 - (1-self.rsquared)*(self.nobs-int(self._linear_stats[3]))/self.df_resid

    @property
    def llf(self):
        return self._linear_stats[2]

    @property
    def aic(self):
        return 2*(len(self.params)-self.llf)

    @property
    def bic(self):
        return math.log(self.nobs)*len(self.params)-2*self.llf

    @cached_property
    def _overall_f(self):
        from .linear import OLS
        if not isinstance(self.model, OLS):
            raise AttributeError("Overall F statistic requires OLS, WLS or GLS")
        p = len(self.params)
        const_cols = np.flatnonzero(np.all(self.model.exog == self.model.exog[:1], axis=0)
                                    & (self.model.exog[0] != 0))
        keep = [j for j in range(p) if j not in const_cols] if const_cols.size else list(range(p))
        if not keep:
            return math.nan, math.nan
        r = np.zeros((len(keep), p), dtype=float)
        for row, col in enumerate(keep):
            r[row, col] = 1.
        res = self.f_test(r)
        return res.fvalue, res.pvalue

    @property
    def fvalue(self):
        return self._overall_f[0]

    @property
    def f_pvalue(self):
        return self._overall_f[1]

    def _parse_constraint(self, r_matrix):
        if isinstance(r_matrix, tuple) and len(r_matrix) == 2:
            r_raw, q_raw = r_matrix
        else:
            r_raw, q_raw = r_matrix, None
        r = np.asarray(r_raw, dtype=float)
        if r.ndim == 1:
            r = r[None, :]
        if r.ndim != 2 or r.shape[1] != len(self.params) or not np.all(np.isfinite(r)):
            raise ValueError("r_matrix must have one column per parameter and finite entries")
        if q_raw is None:
            q = np.zeros(len(r), dtype=float)
        else:
            q = vector(q_raw, len(r), "q_matrix")
        return r, q

    def f_test(self, r_matrix):
        """Test linear restrictions R @ params = q using an F reference distribution."""
        return self.wald_test(r_matrix, use_f=True)

    def wald_test(self, r_matrix, use_f=None):
        """Test linear restrictions R @ params = q via Wald chi-squared or F test."""
        r, q = self._parse_constraint(r_matrix)
        diff = r @ self.params - q
        rcov = r @ self._cov @ r.T
        q_num = len(diff)
        try:
            chi2 = float(diff @ np.linalg.solve(rcov, diff))
        except np.linalg.LinAlgError as exc:
            raise ValueError("Restriction covariance matrix is singular") from exc
        chi2 = max(0., chi2)
        if use_f is None:
            use_f = bool(self.use_t)
        if use_f:
            fval = chi2 / q_num
            df_denom = self._df_resid_cov
            return WaldTestResult(fval, f_sf(fval, q_num, df_denom), q_num, df_denom, use_f=True)
        return WaldTestResult(chi2, chi2_sf(chi2, q_num), q_num, None, use_f=False)

    def cov_params(self):
        return self._cov.copy()

    @property
    def tvalues(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.params / self.bse

    @cached_property
    def pvalues(self):
        df = self._df_resid_cov if self.use_t else None
        return np.array([p_two_sided(float(t), df) if not np.isnan(t) else np.nan
                         for t in self.tvalues])

    def conf_int(self, alpha=.05):
        """Classical marginal coefficient intervals under the model assumptions."""
        q = critical(check_alpha(alpha), self._df_resid_cov if self.use_t else None)
        return np.column_stack((self.params-q*self.bse, self.params+q*self.bse))

    def summary(self, alpha=.05):
        rows = [f"{type(self.model).__name__}   n={self.nobs}   covariance={self.cov_type}",
                "column        coef     std err     p-value       lower       upper"]
        for i, (b, se, p, (lo, hi)) in enumerate(zip(self.params, self.bse, self.pvalues, self.conf_int(alpha))):
            label = self.model.exog_names[i] if hasattr(self.model, "exog_names") else str(i)
            rows.append(f"{label:>6} {b:11.5g} {se:11.5g} {p:11.5g} {lo:11.5g} {hi:11.5g}")
        return "\n".join(rows)

    def calibrate(self, exog, endog, *, score="absolute", offset=None, exposure=None):
        """Supply a disjoint calibration sample, exchangeable with future cases."""
        return Calibrated(self, exog, endog, score, offset=offset, exposure=exposure)


class Calibrated:
    """Frozen split scores. Reuse for many coverage levels and prediction batches."""
    def __init__(self, fit, exog, endog, score, *, offset=None, exposure=None, predict_kwargs=None):
        self._fit = fit
        self._family = fit.model.family
        if score not in ("absolute", "pearson"):
            raise ValueError("score must be absolute or pearson")
        if score == "pearson" and isinstance(self._family, f.Binomial):
            raise ValueError("Use absolute scores for binary prediction sets")
        self._score = score
        kw = {} if predict_kwargs is None else dict(predict_kwargs)
        if offset is not None:
            kw["offset"] = offset
        if exposure is not None:
            kw["exposure"] = exposure
        mu = fit.predict(exog, **kw) if kw else fit.predict(exog)
        y = vector(endog, len(mu))
        check_response(self._family, y)
        scores = np.abs(y - mu) / self._width(mu)
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite scores")
        self._scores = np.sort(scores)
        self._scores.setflags(write=False)

    def _width(self, mu):
        if self._score == "absolute":
            return 1.
        return np.maximum(1e-12, np.sqrt(variance(self._family, mu)))

    def quantile(self, alpha=.1):
        """Exact decimal split rank with the extra test point at infinity."""
        check_alpha(alpha)
        k = math.ceil((len(self._scores) + 1) * (1 - Fraction(str(alpha))))
        return float(self._scores[k-1]) if k <= len(self._scores) else math.inf

    def predict_interval(self, exog, alpha=.1, *, offset=None, exposure=None, **predict_kwargs):
        """Return lower and upper endpoints, shape (n, 2)."""
        if isinstance(self._family, f.Binomial):
            raise TypeError("Use predict_set for binary data")
        kw = dict(predict_kwargs)
        if offset is not None:
            kw["offset"] = offset
        if exposure is not None:
            kw["exposure"] = exposure
        mu = self._fit.predict(exog, **kw) if kw else self._fit.predict(exog)
        radius = self.quantile(alpha) * self._width(mu)
        lo, hi = mu - radius, mu + radius
        if isinstance(self._family, f.Gamma):
            lo = np.maximum(lo, 0.)
        if isinstance(self._family, (f.Poisson, f.NegativeBinomial)):
            # Round outwards by one representable step at integer boundaries.
            lo = np.maximum(0., np.ceil(np.nextafter(lo, -np.inf)))
            hi = np.floor(np.nextafter(hi, np.inf))
            # In a gap between counts, include the nearest count conservatively.
            empty = lo > hi
            lo[empty] = hi[empty] = np.rint(mu[empty])
        return np.column_stack((lo, hi))

    def predict_set(self, exog, alpha=.1, *, offset=None, exposure=None, **predict_kwargs):
        """Boolean membership of labels 0 and 1. Empty sets are possible."""
        if not isinstance(self._family, f.Binomial):
            raise TypeError("predict_set is for binary data")
        kw = dict(predict_kwargs)
        if offset is not None:
            kw["offset"] = offset
        if exposure is not None:
            kw["exposure"] = exposure
        mu = self._fit.predict(exog, **kw) if kw else self._fit.predict(exog)
        return np.column_stack((mu, 1 - mu)) <= self.quantile(alpha)
