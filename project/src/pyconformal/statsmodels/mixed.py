"""Linear mixed-effects models (MixedLM) and Generalized Estimating Equations (GEE)."""
from fractions import Fraction
import math
import numpy as np

from . import families as f
from ._common import (
    check_alpha,
    combine_offset,
    critical,
    matrix,
    p_two_sided,
    vector,
)
from ._results import Calibrated, check_response, inverse_link, variance
from .glm import GLM, _terms


def _group_slices(groups, n):
    """Validate 1D group IDs and return unique IDs plus row indices per cluster."""
    g = np.asarray(groups)
    if g.ndim != 1 or len(g) != n:
        raise ValueError("groups must be a 1D array with one value per row")
    uniq, inv = np.unique(g, return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    counts = np.bincount(inv, minlength=len(uniq))
    splits = np.cumsum(counts)[:-1]
    idx_list = np.split(order, splits)
    return uniq, inv, idx_list


def _brent_minimize(fn, a, b, tol=1e-11, maxiter=120):
    """Pure-Python Brent's 1D bounded minimization (exact to ~tol)."""
    cg = 0.3819660112501051
    x = w = v = a + cg * (b - a)
    fx = fw = fv = fn(x)
    d = e = 0.0
    for _ in range(maxiter):
        xm = 0.5 * (a + b)
        tol1 = tol * abs(x) + 1e-12
        tol2 = 2.0 * tol1
        if abs(x - xm) <= tol2 - 0.5 * (b - a):
            break
        use_golden = True
        if abs(e) > tol1:
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p_val = (x - v) * q - (x - w) * r
            q = 2.0 * (q - r)
            if q > 0.0:
                p_val = -p_val
            q = abs(q)
            etemp = e
            e = d
            if abs(p_val) < abs(0.5 * q * etemp) and p_val > q * (a - x) and p_val < q * (b - x):
                d = p_val / q
                u = x + d
                if (u - a) < tol2 or (b - u) < tol2:
                    d = tol1 if xm >= x else -tol1
                use_golden = False
        if use_golden:
            e = (a - x) if x >= xm else (b - x)
            d = cg * e
        u = x + d if abs(d) >= tol1 else x + (tol1 if d > 0 else -tol1)
        fu = fn(u)
        if fu <= fx:
            if u >= x:
                a = x
            else:
                b = x
            v, fv = w, fw
            w, fw = x, fx
            x, fx = u, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, fv = w, fw
                w, fw = u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
    return x, fx


def _nelder_mead(fn, x0, tol=1e-9, maxiter=800):
    """Compact Nelder-Mead simplex optimizer for low-dimensional variance parameters."""
    x0 = np.asarray(x0, dtype=float)
    d = len(x0)
    simplex = np.empty((d + 1, d), dtype=float)
    simplex[0] = x0
    for i in range(d):
        pt = x0.copy()
        pt[i] = pt[i] + (0.25 if abs(pt[i]) < 1e-4 else 0.15 * abs(pt[i]))
        simplex[i + 1] = pt
    vals = np.array([fn(pt) for pt in simplex], dtype=float)
    for _ in range(maxiter):
        order = np.argsort(vals)
        simplex = simplex[order]
        vals = vals[order]
        if (vals[-1] - vals[0]) <= tol * max(1.0, abs(vals[0])) and np.max(np.abs(simplex[1:] - simplex[0])) <= tol:
            break
        centroid = simplex[:-1].mean(axis=0)
        xr = centroid + (centroid - simplex[-1])
        fr = fn(xr)
        if vals[0] <= fr < vals[-2]:
            simplex[-1], vals[-1] = xr, fr
        elif fr < vals[0]:
            xe = centroid + 2.0 * (xr - centroid)
            fe = fn(xe)
            if fe < fr:
                simplex[-1], vals[-1] = xe, fe
            else:
                simplex[-1], vals[-1] = xr, fr
        else:
            xc = centroid + 0.5 * ((xr if fr < vals[-1] else simplex[-1]) - centroid)
            fc = fn(xc)
            if fc < min(fr, vals[-1]):
                simplex[-1], vals[-1] = xc, fc
            else:
                for i in range(1, d + 1):
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    vals[i] = fn(simplex[i])
    return simplex[0], vals[0]


def _unpack_cholesky(theta, q):
    """Map unconstrained length q*(q+1)//2 vector to lower-triangular L with positive diagonal."""
    chol = np.zeros((q, q), dtype=float)
    idx = 0
    for i in range(q):
        for j in range(i):
            chol[i, j] = theta[idx]
            idx += 1
        chol[i, i] = math.exp(max(min(float(theta[idx]), 12.0), -18.0))
        idx += 1
    return chol


def _weighted_quantile(scores, weights, alpha):
    """Exact finite-sample weighted split conformal quantile with point mass at +inf."""
    check_alpha(alpha)
    w = np.asarray(weights, dtype=float)
    s = np.asarray(scores, dtype=float)
    order = np.argsort(s)
    s_sorted = s[order]
    w_sorted = w[order]
    # Include the new test cluster / observation mass at infinity.
    cum = np.cumsum(w_sorted)
    target = 1.0 - alpha
    idx = int(np.searchsorted(cum, target, side="left"))
    if idx >= len(s_sorted):
        return math.inf
    return float(s_sorted[idx])


class MixedLMCalibrated:
    """Split-conformal prediction intervals for MixedLM (obs, cluster, or simultaneous)."""
    def __init__(self, fit, exog, endog, groups=None, exog_re=None, level="cluster"):
        if level not in ("obs", "cluster", "cluster_simultaneous"):
            raise ValueError("level must be 'obs', 'cluster', or 'cluster_simultaneous'")
        self._fit = fit
        self._level = level
        mu = fit.predict(exog, groups=groups, exog_re=exog_re)
        y = vector(endog, len(mu))
        resid = np.abs(y - mu)
        if level == "obs" or groups is None:
            self._scores = np.sort(resid)
            self._weights = None
        else:
            _, _, idx_list = _group_slices(groups, len(y))
            n_g = len(idx_list)
            if level == "cluster_simultaneous":
                # Maximum residual per cluster gives simultaneous coverage of an entire new cluster.
                self._scores = np.sort(np.array([float(np.max(resid[ix])) for ix in idx_list]))
                self._weights = None
            else:
                # Dunn-Wasserman-Ramdas (2022) equal-cluster-weight marginal quantile for a new cluster.
                weights = np.empty(len(y), dtype=float)
                for ix in idx_list:
                    weights[ix] = 1.0 / ((n_g + 1.0) * len(ix))
                self._scores = resid.copy()
                self._weights = weights
        self._scores.setflags(write=False)

    def quantile(self, alpha=.1):
        check_alpha(alpha)
        if self._weights is None:
            k = math.ceil((len(self._scores) + 1) * (1 - Fraction(str(alpha))))
            return float(self._scores[k - 1]) if k <= len(self._scores) else math.inf
        return _weighted_quantile(self._scores, self._weights, alpha)

    def predict_interval(self, exog, alpha=.1, *, groups=None, exog_re=None):
        mu = self._fit.predict(exog, groups=groups, exog_re=exog_re)
        q = self.quantile(alpha)
        return np.column_stack((mu - q, mu + q))


class MixedLMResults:
    """Linear mixed-effects fit with BLUP random effects and conformal calibration."""
    def __init__(self, model, fe_params, cov_fe, cov_re, scale, llf, reml, random_effects):
        self.model = model
        self.fe_params = fe_params
        self.params = fe_params
        self._cov_fe = cov_fe
        self.cov_re = cov_re
        self.scale = float(scale)
        self.llf = float(llf)
        self.reml = bool(reml)
        self.random_effects = random_effects
        self.nobs = len(model.endog)
        self.k_fe = len(fe_params)
        self.k_re = cov_re.shape[0]
        self.df_resid = self.nobs - self.k_fe
        self.bse_fe = np.sqrt(np.maximum(np.diag(cov_fe), 0.0))
        self.bse = self.bse_fe
        n_var_params = self.k_re * (self.k_re + 1) // 2 + 1
        k_total = self.k_fe + n_var_params
        self.aic = 2.0 * (k_total - self.llf)
        self.bic = math.log(self.nobs) * k_total - 2.0 * self.llf
        self.fittedvalues = self.predict(model.exog, groups=model.groups, exog_re=model.exog_re)
        self.resid = model.endog - self.fittedvalues
        self.converged = True
        for arr in (self.fe_params, self._cov_fe, self.cov_re, self.bse_fe, self.fittedvalues, self.resid):
            arr.setflags(write=False)

    @property
    def tvalues(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.fe_params / self.bse_fe

    @property
    def pvalues(self):
        return np.array([p_two_sided(float(t), None) if not math.isnan(t) else math.nan
                         for t in self.tvalues])

    def cov_params(self):
        return self._cov_fe.copy()

    def conf_int(self, alpha=.05):
        q = critical(check_alpha(alpha), None)
        return np.column_stack((self.fe_params - q * self.bse_fe, self.fe_params + q * self.bse_fe))

    def predict(self, exog=None, *, groups=None, exog_re=None):
        """Predict fixed-only (groups=None or unseen group) or conditional BLUP means."""
        x = self.model.exog if exog is None else matrix(exog, self.k_fe)
        pred = x @ self.fe_params
        if groups is not None:
            g = np.asarray(groups)
            if g.ndim != 1 or len(g) != len(x):
                raise ValueError("groups must have one value per row")
            if exog_re is None:
                if self.model._default_re:
                    z = np.ones((len(x), 1), dtype=float)
                else:
                    raise ValueError("exog_re must be supplied when predicting with random slopes")
            else:
                z = matrix(exog_re, self.k_re)
            re_add = np.zeros(len(x), dtype=float)
            for i, gid in enumerate(g.tolist()):
                u_g = self.random_effects.get(gid)
                if u_g is not None:
                    re_add[i] = float(z[i] @ u_g)
            pred = pred + re_add
        return pred

    def calibrate(self, exog, endog, *, groups=None, exog_re=None, level="cluster"):
        """Hold out exchangeable clusters (level='cluster'/'cluster_simultaneous') or rows ('obs')."""
        return MixedLMCalibrated(self, exog, endog, groups=groups, exog_re=exog_re, level=level)

    def summary(self, alpha=.05):
        mode = "REML" if self.reml else "ML"
        rows = [
            f"MixedLM ({mode})   n={self.nobs}   groups={len(self.random_effects)}   scale={self.scale:.5g}",
            "column        coef     std err     p-value       lower       upper",
        ]
        for i, (b, se, p, (lo, hi)) in enumerate(zip(self.fe_params, self.bse_fe, self.pvalues, self.conf_int(alpha))):
            rows.append(f"{i:>6d} {b:11.5g} {se:11.5g} {p:11.5g} {lo:11.5g} {hi:11.5g}")
        return "\n".join(rows)


class MixedLM:
    """Linear mixed-effects model solved via Woodbury-profiled REML or ML."""
    def __init__(self, endog, exog, groups, exog_re=None):
        self.exog = matrix(exog).copy()
        self.endog = vector(endog, len(self.exog)).copy()
        n = len(self.endog)
        self.groups = np.asarray(groups).copy()
        if self.groups.ndim != 1 or len(self.groups) != n:
            raise ValueError("groups must be a 1D array with one value per row")
        if exog_re is None:
            self._default_re = True
            self.exog_re = np.ones((n, 1), dtype=float)
        else:
            self._default_re = False
            self.exog_re = matrix(exog_re).copy()
            if len(self.exog_re) != n:
                raise ValueError("exog_re must match the number of rows in endog")
        self.exog.setflags(write=False)
        self.endog.setflags(write=False)
        self.exog_re.setflags(write=False)

    def fit(self, *, reml=True, tol=1e-10):
        x, y, z = self.exog, self.endog, self.exog_re
        n, p = x.shape
        q = z.shape[1]
        if n <= p + 1:
            raise ValueError("MixedLM requires n > p + 1 observations")
        uniq, _, idx_list = _group_slices(self.groups, n)
        if len(uniq) < 2:
            raise ValueError("MixedLM requires at least two groups")

        # Precompute exact per-group sufficient statistics once: O(n * (p^2 + q^2)).
        xtx_tot = x.T @ x
        xty_tot = x.T @ y
        yty_tot = float(y @ y)
        stats = []
        for ix in idx_list:
            xg, yg, zg = x[ix], y[ix], z[ix]
            stats.append((zg.T @ zg, zg.T @ xg, zg.T @ yg))

        eye_q = np.eye(q, dtype=float)
        df_eff = float(n - p) if reml else float(n)

        if q == 1:
            # Fully vectorized BLAS Woodbury profiling for single random effect (zero Python loops!).
            ztz_v = np.array([float(s[0][0, 0]) for s in stats], dtype=float)
            ztx_m = np.vstack([s[1][0] for s in stats])  # (G, p)
            zty_v = np.array([float(s[2][0]) for s in stats], dtype=float)

            def evaluate_1d(d_val):
                if d_val <= 0.0:
                    xvx, xvy, yvy, logdet_v = xtx_tot, xty_tot, yty_tot, 0.0
                else:
                    m_vec = 1.0 + d_val * ztz_v
                    logdet_v = float(np.sum(np.log(m_vec)))
                    w = d_val / m_vec
                    xvx = xtx_tot - (ztx_m.T * w) @ ztx_m
                    xvy = xty_tot - ztx_m.T @ (w * zty_v)
                    yvy = yty_tot - float(np.sum(w * zty_v * zty_v))
                try:
                    cx = np.linalg.cholesky(xvx)
                except np.linalg.LinAlgError:
                    return math.inf, None
                beta = np.linalg.solve(cx.T, np.linalg.solve(cx, xvy))
                quad = max(yvy - float(beta @ xvy), 1e-300)
                sigma2 = quad / df_eff
                neg_ll = 0.5 * (df_eff * (math.log(2.0 * math.pi * sigma2) + 1.0) + logdet_v)
                if reml:
                    neg_ll += float(np.sum(np.log(np.diag(cx))))
                return neg_ll, (beta, sigma2, xvx, -neg_ll)

            def obj_1d(log_d):
                val, _ = evaluate_1d(math.exp(log_d))
                return val

            grid = np.linspace(-16.0, 10.0, 27)
            gvals = [obj_1d(float(t)) for t in grid]
            best_i = int(np.argmin(gvals))
            lo = float(grid[max(0, best_i - 2)])
            hi = float(grid[min(len(grid) - 1, best_i + 2)])
            opt_t, opt_val = _brent_minimize(obj_1d, lo, hi, tol=tol)
            zero_val, zero_res = evaluate_1d(0.0)
            if zero_val <= opt_val:
                chol_opt = np.zeros((1, 1), dtype=float)
                res_pack = zero_res
            else:
                d_opt = math.exp(opt_t)
                chol_opt = np.array([[math.sqrt(d_opt)]], dtype=float)
                _, res_pack = evaluate_1d(d_opt)
        else:
            # Batched 3D Woodbury profiling across all G groups (single C cholesky + solve + DGEMM).
            ztz_all = np.stack([s[0] for s in stats], axis=0)  # (G, q, q)
            ztxy_all = np.stack([np.column_stack((s[1], s[2])) for s in stats], axis=0)  # (G, q, p + 1)

            def evaluate(chol_d):
                """Profile log-likelihood for D = chol_d @ chol_d.T via batched Woodbury identity."""
                if not np.any(chol_d):
                    xvx, xvy, yvy, logdet_v = xtx_tot, xty_tot, yty_tot, 0.0
                else:
                    ct = chol_d.T
                    mg = eye_q + (ct @ ztz_all) @ chol_d  # (G, q, q)
                    try:
                        cg = np.linalg.cholesky(mg)  # (G, q, q)
                    except np.linalg.LinAlgError:
                        return math.inf, None
                    logdet_v = 2.0 * float(np.sum(np.log(np.diagonal(cg, axis1=-2, axis2=-1))))
                    ab = np.linalg.solve(cg, ct @ ztxy_all)  # (G, q, p + 1)
                    ab_2d = ab.reshape(-1, p + 1)
                    gram = ab_2d.T @ ab_2d
                    xvx = xtx_tot - gram[:p, :p]
                    xvy = xty_tot - gram[:p, p]
                    yvy = yty_tot - float(gram[p, p])
                try:
                    cx = np.linalg.cholesky(xvx)
                except np.linalg.LinAlgError:
                    return math.inf, None
                beta = np.linalg.solve(cx.T, np.linalg.solve(cx, xvy))
                quad = max(yvy - float(beta @ xvy), 1e-300)
                sigma2 = quad / df_eff
                neg_ll = 0.5 * (df_eff * (math.log(2.0 * math.pi * sigma2) + 1.0) + logdet_v)
                if reml:
                    neg_ll += float(np.sum(np.log(np.diag(cx))))
                return neg_ll, (beta, sigma2, xvx, -neg_ll)

            init = np.zeros(q * (q + 1) // 2, dtype=float)

            def obj_nd(theta):
                val, _ = evaluate(_unpack_cholesky(theta, q))
                return val

            opt_theta, opt_val = _nelder_mead(obj_nd, init, tol=tol)
            zero_val, zero_res = evaluate(np.zeros((q, q), dtype=float))
            if zero_val <= opt_val:
                chol_opt = np.zeros((q, q), dtype=float)
                res_pack = zero_res
            else:
                chol_opt = _unpack_cholesky(opt_theta, q)
                _, res_pack = evaluate(chol_opt)

        if res_pack is None:
            raise RuntimeError("MixedLM failed to find a positive-definite covariance")
        beta, sigma2, xvx, llf = res_pack
        cov_fe = sigma2 * np.linalg.inv(xvx)
        cov_re = sigma2 * (chol_opt @ chol_opt.T)

        # Recover exact BLUP random effects u_g = L M_g^{-1} L^T Z_g^T (y_g - X_g beta).
        re_dict = {}
        for gid, (ztz, ztx, zty) in zip(uniq.tolist(), stats):
            mg = eye_q + chol_opt.T @ ztz @ chol_opt
            cg = np.linalg.cholesky(mg)
            rhs_g = chol_opt.T @ (zty - ztx @ beta)
            u_g = chol_opt @ np.linalg.solve(cg.T, np.linalg.solve(cg, rhs_g))
            re_dict[gid] = u_g
        return MixedLMResults(self, beta, cov_fe, cov_re, sigma2, llf, reml, re_dict)


class Independence:
    """Independent working correlation structure for GEE."""
    name = "independence"

    def __init__(self):
        self.dep_params = 0.0

    def apply_inv(self, mat):
        return mat

    def update(self, pearson_groups, scale, p):
        self.dep_params = 0.0


class Exchangeable:
    """Equicorrelated (compound symmetry) working correlation for GEE."""
    name = "exchangeable"

    def __init__(self, dep_params=0.0):
        self.dep_params = float(dep_params)

    def apply_inv(self, mat):
        m = len(mat)
        rho = self.dep_params
        if m <= 1 or abs(rho) < 1e-14:
            return mat
        denom = 1.0 + (m - 1.0) * rho
        if abs(1.0 - rho) < 1e-12 or abs(denom) < 1e-12:
            return mat
        s = np.sum(mat, axis=0, keepdims=True)
        return (mat - (rho / denom) * s) / (1.0 - rho)

    def update(self, pearson_groups, scale, p):
        num = 0.0
        pairs = 0.0
        max_m = 1
        for r in pearson_groups:
            m = len(r)
            if m > max_m:
                max_m = m
            if m > 1:
                s = float(np.sum(r))
                num += 0.5 * (s * s - float(r @ r))
                pairs += 0.5 * m * (m - 1)
        denom = pairs - p
        if denom <= 0 or scale <= 0:
            self.dep_params = 0.0
            return
        rho = num / (scale * denom)
        lo = -1.0 / max(max_m - 1, 1) + 1e-4
        self.dep_params = float(min(max(rho, lo), 0.9999))


class Autoregressive:
    """AR(1) working correlation structure R_{ij} = rho^|i-j| for GEE."""
    name = "ar1"

    def __init__(self, dep_params=0.0):
        self.dep_params = float(dep_params)

    def apply_inv(self, mat):
        m = len(mat)
        rho = self.dep_params
        if m <= 1 or abs(rho) < 1e-14:
            return mat
        out = np.empty_like(mat)
        inv_den = 1.0 / (1.0 - rho * rho)
        out[0] = (mat[0] - rho * mat[1]) * inv_den
        if m > 2:
            out[1:-1] = ((1.0 + rho * rho) * mat[1:-1] - rho * mat[:-2] - rho * mat[2:]) * inv_den
        out[-1] = (mat[-1] - rho * mat[-2]) * inv_den
        return out

    def update(self, pearson_groups, scale, p):
        # Standard lag-1 moment correlation on within-cluster Pearson residuals.
        num = 0.0
        den = 0.0
        for r in pearson_groups:
            if len(r) > 1:
                num += float(r[:-1] @ r[1:])
                den += float(r[:-1] @ r[:-1] + r[1:] @ r[1:]) * 0.5
        if den <= 1e-15:
            self.dep_params = 0.0
            return
        rho = num / den
        self.dep_params = float(min(max(rho, -0.999), 0.999))


def _resolve_cov_struct(cov_struct):
    if cov_struct is None:
        return Independence()
    if isinstance(cov_struct, (Independence, Exchangeable, Autoregressive)):
        return type(cov_struct)(cov_struct.dep_params) if not isinstance(cov_struct, Independence) else Independence()
    if isinstance(cov_struct, str):
        key = cov_struct.lower()
        if key in ("independence", "ind"):
            return Independence()
        if key in ("exchangeable", "exch", "cs"):
            return Exchangeable()
        if key in ("ar1", "autoregressive", "ar"):
            return Autoregressive()
    raise ValueError("cov_struct must be Independence, Exchangeable, Autoregressive, or string name")


class GEEResults:
    """GEE parameter estimates with Liang-Zeger robust sandwich SEs and calibration."""
    def __init__(self, model, params, cov_robust, cov_naive, scale, cov_struct, iterations, fitted):
        self.model = model
        self.params = params
        self._cov = cov_robust
        self._cov_naive = cov_naive
        self.scale = float(scale)
        self.cov_struct = cov_struct
        self.iterations = int(iterations)
        self.converged = True
        self.nobs = len(model.endog)
        self.df_resid = self.nobs - len(params)
        self.fittedvalues = fitted
        self.resid = model.endog - fitted
        self.bse = np.sqrt(np.maximum(np.diag(cov_robust), 0.0))
        self.bse_naive = np.sqrt(np.maximum(np.diag(cov_naive), 0.0))
        for arr in (self.params, self._cov, self._cov_naive, self.fittedvalues, self.resid, self.bse):
            arr.setflags(write=False)

    @property
    def tvalues(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.params / self.bse

    @property
    def pvalues(self):
        return np.array([p_two_sided(float(t), None) if not math.isnan(t) else math.nan
                         for t in self.tvalues])

    def cov_params(self, naive=False):
        return (self._cov_naive if naive else self._cov).copy()

    def conf_int(self, alpha=.05):
        q = critical(check_alpha(alpha), None)
        return np.column_stack((self.params - q * self.bse, self.params + q * self.bse))

    def predict(self, exog=None, *, offset=None, exposure=None):
        x = self.model.exog if exog is None else matrix(exog, len(self.params))
        eta = x @ self.params
        if exog is None and offset is None and exposure is None:
            off = self.model._offset
        else:
            off = combine_offset(len(x), offset=offset, exposure=exposure)
        if off is not None:
            eta = eta + off
        return inverse_link(self.model.family, eta)

    def calibrate(self, exog, endog, *, score="absolute", offset=None, exposure=None):
        """Return split-conformal calibrator on held-out observations."""
        return Calibrated(self, exog, endog, score, offset=offset, exposure=exposure)

    def summary(self, alpha=.05):
        rows = [
            f"GEE ({type(self.model.family).__name__}, {self.cov_struct.name})   "
            f"n={self.nobs}   dep={self.cov_struct.dep_params:.4f}   scale={self.scale:.5g}",
            "column        coef     std err     p-value       lower       upper",
        ]
        for i, (b, se, p, (lo, hi)) in enumerate(zip(self.params, self.bse, self.pvalues, self.conf_int(alpha))):
            rows.append(f"{i:>6d} {b:11.5g} {se:11.5g} {p:11.5g} {lo:11.5g} {hi:11.5g}")
        return "\n".join(rows)


class GEE:
    """Generalized Estimating Equations (Liang & Zeger 1986) for clustered data."""
    def __init__(self, endog, exog, groups, family=None, cov_struct="exchangeable", *,
                 offset=None, exposure=None):
        self.family = f.Gaussian() if family is None else family
        f.validate(self.family)
        self.exog = matrix(exog).copy()
        self.endog = vector(endog, len(self.exog)).copy()
        check_response(self.family, self.endog)
        self.groups = np.asarray(groups).copy()
        if self.groups.ndim != 1 or len(self.groups) != len(self.endog):
            raise ValueError("groups must be a 1D array with one value per row")
        self.cov_struct = _resolve_cov_struct(cov_struct)
        off = combine_offset(len(self.endog), offset=offset, exposure=exposure)
        if off is not None:
            off.setflags(write=False)
        self._offset = off
        self.exog.setflags(write=False)
        self.endog.setflags(write=False)

    def fit(self, *, maxiter=60, tol=1e-8):
        if not isinstance(maxiter, (int, np.integer)) or maxiter < 1 or not np.isfinite(tol) or tol <= 0:
            raise ValueError("Invalid maxiter or tol")
        x, y, fam, off = self.exog, self.endog, self.family, self._offset
        n, p = x.shape
        uniq, _, idx_list = _group_slices(self.groups, n)
        if len(uniq) < 2:
            raise ValueError("GEE requires at least two clusters")

        # Initialize beta from independence GLM.
        init = GLM(y, x, family=fam, offset=off).fit()
        b = init.params.copy()
        cs = _resolve_cov_struct(self.cov_struct)
        est_scale = isinstance(fam, (f.Gaussian, f.Gamma))

        def eval_components(b_vec):
            eta = x @ b_vec if off is None else x @ b_vec + off
            mu = inverse_link(fam, eta)
            weights, root_v = _terms(fam, eta, mu)
            # D_g = diag(dmu/deta) X_g, V_g^{1/2} = diag(root_v), so V_g^{-1/2} D_g = diag(weights) X_g.
            dx_s = x * weights[:, None]
            r_s = (y - mu) / root_v
            scale = float(r_s @ r_s) / (n - p) if est_scale else 1.0
            return mu, dx_s, r_s, scale

        mu, dx_s, r_s, scale = eval_components(b)
        for iteration in range(1, maxiter + 1):
            cs.update([r_s[ix] for ix in idx_list], scale, p)
            bread = np.zeros((p, p), dtype=float)
            score = np.zeros(p, dtype=float)
            for ix in idx_list:
                dg = dx_s[ix]
                rg = r_s[ix]
                rinv_dg = cs.apply_inv(dg)
                bread += dg.T @ rinv_dg
                score += rinv_dg.T @ rg
            try:
                delta = np.linalg.solve(bread, score)
            except np.linalg.LinAlgError as exc:
                raise ValueError("Singular GEE Hessian") from exc
            # Safeguarded step damping
            step = 1.0
            for _ in range(20):
                b_try = b + step * delta
                try:
                    mu_try, dx_try, r_try, sc_try = eval_components(b_try)
                    break
                except (ValueError, FloatingPointError):
                    step *= 0.5
            else:
                raise RuntimeError("GEE update left valid link domain")
            b, mu, dx_s, r_s, scale = b_try, mu_try, dx_try, r_try, sc_try
            if np.max(np.abs(step * delta)) <= tol * (1.0 + np.max(np.abs(b))):
                break
        else:
            raise RuntimeError("GEE failed to converge")

        cs.update([r_s[ix] for ix in idx_list], scale, p)
        bread = np.zeros((p, p), dtype=float)
        meat = np.zeros((p, p), dtype=float)
        for ix in idx_list:
            dg = dx_s[ix]
            rg = r_s[ix]
            rinv_dg = cs.apply_inv(dg)
            bread += dg.T @ rinv_dg
            ug = rinv_dg.T @ rg
            meat += np.outer(ug, ug)
        bread_inv = np.linalg.inv(bread)
        cov_naive = scale * bread_inv
        cov_robust = bread_inv @ meat @ bread_inv
        return GEEResults(self, b, cov_robust, cov_naive, scale, cs, iteration, mu)
