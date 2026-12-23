"""Linear Instrumental Variables: 2SLS, LIML/Fuller, weak-IV diagnostics, Anderson-Rubin CIs, and conformal prediction."""
from __future__ import annotations

from fractions import Fraction
import math
import numpy as np

from ._common import (
    check_alpha,
    chi2_sf,
    critical,
    decompose,
    f_sf,
    matrix,
    p_two_sided,
    vector,
)
from ._results import WaldTestResult
from .diagnostics import DiagnosticResult


def _qr_project_basis(z):
    """Orthonormal column basis Q for column space of Z (rank-safe via SVD fallback)."""
    q, r = np.linalg.qr(z, mode="reduced")
    diag = np.abs(np.diag(r))
    if len(diag) == 0 or float(np.min(diag)) <= 1e-12 * max(z.shape) * max(float(np.max(diag)), 1.0):
        u, s, _ = np.linalg.svd(z, full_matrices=False)
        tol = 1e-12 * max(z.shape) * (float(s[0]) if len(s) else 1.0)
        keep = s > tol
        return u[:, keep]
    return q


def _iv_covariance(w_hat, gram, w, resid, cov_type, cov_kwds, df_resid):
    """Exact 2SLS / k-class covariance matrix for nonrobust, HC0-HC3, cluster (CR1), and HAC."""
    n, k = w.shape
    bread = np.linalg.inv(gram)

    if cov_type == "nonrobust":
        s2 = float(resid @ resid) / df_resid
        return s2 * bread

    if cov_type in ("HC0", "HC1", "HC2", "HC3"):
        if cov_type in ("HC2", "HC3"):
            # Projection leverage h_ii = w_hat_i^T (W_hat^T W)^{-1} w_hat_i
            lev = np.einsum("ij,jk,ik->i", w_hat, bread, w_hat)
            one_m_h = np.maximum(1.0 - lev, 1e-12)
            weights = (resid * resid) / (one_m_h if cov_type == "HC2" else one_m_h * one_m_h)
        else:
            factor = (n / df_resid) if cov_type == "HC1" else 1.0
            weights = factor * (resid * resid)
        meat = (w_hat.T * weights) @ w_hat
        return bread @ meat @ bread

    if cov_type == "cluster":
        if not cov_kwds or "groups" not in cov_kwds:
            raise ValueError("cluster covariance requires cov_kwds={'groups': ...}")
        groups = np.asarray(cov_kwds["groups"])
        if groups.ndim != 1 or len(groups) != n:
            raise ValueError("groups must be a 1D array with one value per row")
        uniq, codes = np.unique(groups, return_inverse=True)
        g = len(uniq)
        if g < 2:
            raise ValueError("Cluster covariance requires at least two groups")
        scores = w_hat * resid[:, None]
        g_scores = np.zeros((g, k), dtype=float)
        np.add.at(g_scores, codes, scores)
        meat = g_scores.T @ g_scores
        scale_cr1 = (g / (g - 1.0)) * ((n - 1.0) / df_resid)
        return scale_cr1 * (bread @ meat @ bread)

    if cov_type == "HAC":
        maxlags = None if not cov_kwds else cov_kwds.get("maxlags")
        lag_l = int(math.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0)))) if maxlags is None else int(maxlags)
        if lag_l < 0:
            raise ValueError("HAC maxlags must be >= 0")
        scores = w_hat * resid[:, None]
        meat = scores.T @ scores
        for lag in range(1, min(lag_l, n - 1) + 1):
            wt = 1.0 - lag / (lag_l + 1.0)
            gamma = scores[lag:].T @ scores[:-lag]
            meat = meat + wt * (gamma + gamma.T)
        return bread @ meat @ bread

    raise ValueError(f"Unsupported cov_type {cov_type!r}; expected nonrobust, HC0-HC3, cluster, or HAC")


class IVCalibrated:
    """Distribution-free split-conformal prediction intervals for structural IV models."""

    def __init__(self, fit, exog, endog_x, endog):
        self._fit = fit
        mu = fit.predict(exog, endog_x)
        y = vector(endog, len(mu))
        scores = np.abs(y - mu)
        self._scores = np.sort(scores)
        self._scores.setflags(write=False)

    def quantile(self, alpha=0.1):
        check_alpha(alpha)
        k = math.ceil((len(self._scores) + 1) * (1 - Fraction(str(alpha))))
        return float(self._scores[k - 1]) if k <= len(self._scores) else math.inf

    def predict_interval(self, exog, endog_x, alpha=0.1):
        mu = self._fit.predict(exog, endog_x)
        q = self.quantile(alpha)
        return np.column_stack((mu - q, mu + q))


class IVResults:
    """Fitted 2SLS / LIML / Fuller IV results with weak-IV diagnostics, AR CIs, and calibration."""

    def __init__(
        self,
        model,
        params,
        cov,
        scale,
        cov_type,
        use_t,
        df_resid,
        df_resid_cov,
        kappa,
        method_name,
        q_z,
        q_x,
        first_stage_f,
        cragg_donald_f,
    ):
        self.model = model
        self.params = np.asarray(params, dtype=float)
        self._cov = np.asarray(cov, dtype=float)
        self.scale = float(scale)
        self.cov_type = cov_type
        self.use_t = bool(use_t)
        self.nobs = len(model.endog)
        self.df_resid = int(df_resid)
        self._df_resid_cov = int(df_resid_cov)
        self.kappa = float(kappa)
        self.method = str(method_name)
        self._q_z = q_z
        self._q_x = q_x
        self.first_stage_f = np.asarray(first_stage_f, dtype=float)
        self.cragg_donald_f = float(cragg_donald_f)
        self.bse = np.sqrt(np.maximum(np.diag(self._cov), 0.0))
        self.fittedvalues = model._w @ self.params
        self.resid = model.endog - self.fittedvalues
        self.ssr = float(self.resid @ self.resid)
        yc = model.endog - float(np.mean(model.endog))
        tss = float(yc @ yc)
        self.rsquared = float(1.0 - self.ssr / tss) if tss > 0.0 else 0.0
        self.converged = True
        for arr in (self.params, self._cov, self.bse, self.fittedvalues, self.resid, self.first_stage_f):
            arr.setflags(write=False)

    @property
    def exog_params(self):
        return self.params[: self.model.k_exog]

    @property
    def endog_params(self):
        return self.params[self.model.k_exog :]

    @property
    def tvalues(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.params / self.bse

    @property
    def pvalues(self):
        df = self._df_resid_cov if self.use_t else None
        return np.array(
            [p_two_sided(float(t), df) if not np.isnan(t) else math.nan for t in self.tvalues],
            dtype=float,
        )

    def cov_params(self):
        return self._cov.copy()

    def conf_int(self, alpha=0.05):
        q = critical(check_alpha(alpha), self._df_resid_cov if self.use_t else None)
        return np.column_stack((self.params - q * self.bse, self.params + q * self.bse))

    def f_test(self, r_matrix):
        r = np.asarray(r_matrix, dtype=float)
        if r.ndim == 1:
            r = r[None, :]
        if r.ndim != 2 or r.shape[1] != len(self.params):
            raise ValueError("r_matrix must have one column per parameter")
        diff = r @ self.params
        rcov = r @ self._cov @ r.T
        chi2 = max(0.0, float(diff @ np.linalg.solve(rcov, diff)))
        fval = chi2 / len(diff)
        return WaldTestResult(fval, f_sf(fval, len(diff), self._df_resid_cov), len(diff), self._df_resid_cov, use_f=True)

    def wald_test(self, r_matrix):
        r = np.asarray(r_matrix, dtype=float)
        if r.ndim == 1:
            r = r[None, :]
        if r.ndim != 2 or r.shape[1] != len(self.params):
            raise ValueError("r_matrix must have one column per parameter")
        diff = r @ self.params
        rcov = r @ self._cov @ r.T
        chi2 = max(0.0, float(diff @ np.linalg.solve(rcov, diff)))
        return WaldTestResult(chi2, chi2_sf(chi2, len(diff)), len(diff), None, use_f=False)

    def sargan_test(self):
        """Sargan (1958) overidentifying restrictions test (n * R^2 of structural residuals on Z)."""
        m = self.model
        df_over = m.k_instruments - m.k_endog
        if df_over <= 0:
            return DiagnosticResult(
                "Sargan Overidentification",
                0.0,
                math.nan,
                df=0,
                extra={"note": "Exactly identified model; overidentification test requires L > K_endog"},
            )
        e = self.resid
        ee = float(e @ e)
        if ee <= 0.0:
            return DiagnosticResult("Sargan Overidentification", 0.0, 1.0, df=df_over)
        proj_e = self._q_z.T @ e
        stat = self.nobs * float(proj_e @ proj_e) / ee
        return DiagnosticResult("Sargan Overidentification", stat, chi2_sf(stat, df_over), df=df_over)

    def wu_hausman(self):
        """Wu-Hausman (1973/1978) control-function endogeneity F-test."""
        m = self.model
        d = m.endog_x
        v_hat = d - self._q_z @ (self._q_z.T @ d)
        w = m._w
        y = m.endog
        u_r, sc_r = decompose(w)
        res_r = y - w @ (sc_r @ (u_r.T @ y))
        ssr_r = float(res_r @ res_r)
        w_aug = np.hstack((w, v_hat))
        u_u, sc_u = decompose(w_aug)
        res_u = y - w_aug @ (sc_u @ (u_u.T @ y))
        ssr_u = float(res_u @ res_u)
        df1 = m.k_endog
        df2 = self.nobs - w_aug.shape[1]
        if df2 <= 0:
            raise ValueError("Insufficient degrees of freedom for Wu-Hausman test")
        fval = ((max(0.0, ssr_r - ssr_u) / df1) / (ssr_u / df2)) if ssr_u > 0.0 else math.inf
        fp = f_sf(fval, df1, df2)
        return DiagnosticResult(
            "Wu-Hausman Endogeneity",
            fval,
            fp,
            df=df1,
            fvalue=fval,
            f_pvalue=fp,
            df_num=df1,
            df_denom=df2,
        )

    def anderson_rubin_ci(self, alpha=0.05):
        """Exact weak-IV-robust Anderson-Rubin (1949) confidence set for a single endogenous regressor.

        Solves the exact quadratic inequality ``AR(beta) <= F_{k_excl, n - L, 1-alpha}``
        analytically. Returns a dict with ``type`` (``"bounded"``, ``"disjoint"``, or
        ``"all_real"``) and ``intervals`` (list of ``(lo, hi)`` tuples).
        """
        m = self.model
        if m.k_endog != 1:
            raise ValueError("anderson_rubin_ci is defined for models with a single endogenous regressor (k_endog=1)")
        a = check_alpha(alpha)
        n = self.nobs
        k_z = m.k_instruments
        l_tot = self._q_z.shape[1]
        df2 = n - l_tot
        if df2 <= 0:
            raise ValueError("Insufficient degrees of freedom for Anderson-Rubin test")

        # Partial out exogenous X from y, d, and Z_excl.
        y = m.endog
        d = m.endog_x[:, 0]
        if self._q_x.shape[1] > 0:
            y_p = y - self._q_x @ (self._q_x.T @ y)
            d_p = d - self._q_x @ (self._q_x.T @ d)
            z_p = m.instruments - self._q_x @ (self._q_x.T @ m.instruments)
        else:
            y_p, d_p, z_p = y, d, m.instruments
        q_zp = _qr_project_basis(z_p)
        k_eff = q_zp.shape[1]

        # AR(b) = ((y_p - b d_p)^T P_{z_p} (y_p - b d_p) / k_eff) / ((y_p - b d_p)^T M_{z_p} (y_p - b d_p) / df2)
        # Critical value c_f via bisection on f_sf(f, k_eff, df2) = alpha.
        lo_f, hi_f = 0.0, 1.0
        while f_sf(hi_f, k_eff, df2) > a and hi_f < 1e12:
            hi_f *= 2.0
        for _ in range(80):
            mid = 0.5 * (lo_f + hi_f)
            if f_sf(mid, k_eff, df2) > a:
                lo_f = mid
            else:
                hi_f = mid
        c_val = (k_eff / float(df2)) * 0.5 * (lo_f + hi_f)

        py = q_zp.T @ y_p
        pd = q_zp.T @ d_p
        y_py = float(py @ py)
        y_pd = float(py @ pd)
        d_pd = float(pd @ pd)

        y_my = max(0.0, float(y_p @ y_p) - y_py)
        y_md = float(y_p @ d_p) - y_pd
        d_md = max(0.0, float(d_p @ d_p) - d_pd)

        # Quadratic A b^2 + B b + C <= 0 where:
        # (y - b d)^T P (y - b d) - c_val * (y - b d)^T M (y - b d) <= 0
        qa = d_pd - c_val * d_md
        qb = -2.0 * (y_pd - c_val * y_md)
        qc = y_py - c_val * y_my
        disc = qb * qb - 4.0 * qa * qc

        if abs(qa) <= 1e-14:
            if abs(qb) <= 1e-14:
                return {"type": "all_real" if qc <= 0.0 else "empty", "intervals": [(-math.inf, math.inf)] if qc <= 0.0 else []}
            root = -qc / qb
            iv = [(-math.inf, root)] if qb > 0.0 else [(root, math.inf)]
            return {"type": "half_line", "intervals": iv}

        if qa > 0.0:
            if disc < 0.0:
                return {"type": "empty", "intervals": []}
            s = math.sqrt(max(0.0, disc))
            r1 = (-qb - s) / (2.0 * qa)
            r2 = (-qb + s) / (2.0 * qa)
            return {"type": "bounded", "intervals": [(min(r1, r2), max(r1, r2))]}

        # qa < 0 -> unbounded union of two rays or entire real line
        if disc <= 0.0:
            return {"type": "all_real", "intervals": [(-math.inf, math.inf)]}
        s = math.sqrt(disc)
        r1 = (-qb - s) / (2.0 * qa)
        r2 = (-qb + s) / (2.0 * qa)
        lo_r, hi_r = min(r1, r2), max(r1, r2)
        return {"type": "disjoint", "intervals": [(-math.inf, lo_r), (hi_r, math.inf)]}

    def predict(self, exog=None, endog_x=None):
        if exog is None and endog_x is None:
            return self.fittedvalues.copy()
        m = self.model
        x = matrix(exog, m.k_exog) if m.k_exog > 0 else np.empty((len(np.asarray(endog_x)), 0), dtype=float)
        d = matrix(endog_x, m.k_endog)
        if len(x) != len(d):
            raise ValueError("exog and endog_x must have the same number of rows")
        w = np.hstack((x, d)) if m.k_exog > 0 else d
        return w @ self.params

    def calibrate(self, exog_cal, endog_x_cal, endog_cal):
        """Calibrate distribution-free split-conformal prediction intervals on held-out data."""
        return IVCalibrated(self, exog_cal, endog_x_cal, endog_cal)

    def summary(self):
        tvals, pvals, ci = self.tvalues, self.pvalues, self.conf_int()
        rows = [
            f"{self.method}   n={self.nobs}   k_endog={self.model.k_endog}   "
            f"k_instr={self.model.k_instruments}   cov={self.cov_type}   "
            f"1st-stage F={float(np.min(self.first_stage_f)):.2f}",
            f"{'':>4} {'coef':>11} {'std err':>11} {'stat':>9} {'P>|stat|':>9} {'[0.025':>11} {'0.975]':>11}",
        ]
        for i in range(len(self.params)):
            rows.append(
                f"x{i:<3} {self.params[i]:11.4f} {self.bse[i]:11.4f} {tvals[i]:9.3f} "
                f"{pvals[i]:9.4f} {ci[i, 0]:11.4f} {ci[i, 1]:11.4f}"
            )
        return "\n".join(rows)


class IV2SLS:
    """Two-Stage Least Squares (2SLS) linear instrumental variables estimator.

    Parameters
    ----------
    endog : array_like, shape (n,)
        Dependent variable ``y``.
    exog : array_like or None, shape (n, k_exog)
        Included exogenous regressors ``X`` (include a constant via ``add_constant``).
    endog_x : array_like, shape (n,) or (n, k_endog)
        Endogenous regressor(s) ``D``.
    instruments : array_like, shape (n,) or (n, k_instr)
        Excluded instrumental variable(s) ``Z_excl`` (must satisfy ``k_instr >= k_endog``).
    """

    def __init__(self, endog, exog, endog_x, instruments):
        d = matrix(endog_x).copy()
        n = len(d)
        y = vector(endog, n).copy()
        z_excl = matrix(instruments).copy()
        if len(z_excl) != n:
            raise ValueError("instruments must have the same number of rows as endog")
        if exog is None:
            x = np.empty((n, 0), dtype=float)
        else:
            x = matrix(exog).copy()
            if len(x) != n:
                raise ValueError("exog must have the same number of rows as endog")
        if z_excl.shape[1] < d.shape[1]:
            raise ValueError(
                f"Order condition failed: need at least {d.shape[1]} excluded instruments, got {z_excl.shape[1]}"
            )
        self.endog = y
        self.exog = x
        self.endog_x = d
        self.instruments = z_excl
        self.k_exog = x.shape[1]
        self.k_endog = d.shape[1]
        self.k_instruments = z_excl.shape[1]
        self._w = np.hstack((x, d)) if self.k_exog > 0 else d.copy()
        self._z = np.hstack((x, z_excl)) if self.k_exog > 0 else z_excl.copy()
        if n <= self._z.shape[1]:
            raise ValueError("Need more observations than total instruments + exogenous regressors")
        for arr in (self.endog, self.exog, self.endog_x, self.instruments, self._w, self._z):
            arr.setflags(write=False)

    def _first_stage_stats(self, q_z, q_x, qz_d=None):
        """Partial first-stage F-statistics for each endogenous variable and Cragg-Donald F."""
        n = len(self.endog)
        df2 = n - q_z.shape[1]
        k_excl = q_z.shape[1] - q_x.shape[1]
        d = self.endog_x
        if qz_d is None:
            qz_d = q_z.T @ d
        qx_d = qz_d[: q_x.shape[1]] if q_x is q_z[:, : q_x.shape[1]] else (q_x.T @ d if q_x.shape[1] > 0 else np.empty((0, self.k_endog)))
        # Using orthonormal Q_z and Q_x:
        # V^T V = D^T D - (Q_z^T D)^T (Q_z^T D),  D_net^T D_net = (Q_z^T D)^T (Q_z^T D) - (Q_x^T D)^T (Q_x^T D)
        dtd = d.T @ d
        pzd = qz_d.T @ qz_d
        pxd = qx_d.T @ qx_d if q_x.shape[1] > 0 else np.zeros_like(dtd)
        vtv_raw = np.maximum(dtd - pzd, 0.0) if self.k_endog == 1 else (dtd - pzd)
        dnd_raw = pzd - pxd
        f_vec = np.empty(self.k_endog, dtype=float)
        for j in range(self.k_endog):
            ssr_u = max(0.0, float(vtv_raw[j, j]))
            num = max(0.0, float(dnd_raw[j, j]))
            f_vec[j] = ((num / max(k_excl, 1)) / (ssr_u / df2)) if ssr_u > 0.0 else math.inf
        vtv = vtv_raw / df2
        dnd = dnd_raw / max(k_excl, 1)
        try:
            chol = np.linalg.cholesky(0.5 * (vtv + vtv.T))
            inv_c = np.linalg.solve(chol, np.eye(self.k_endog))
            sym = inv_c @ dnd @ inv_c.T
            cd_f = float(np.min(np.linalg.eigvalsh(0.5 * (sym + sym.T))))
        except np.linalg.LinAlgError:
            cd_f = float(np.min(f_vec))
        return f_vec, max(0.0, cd_f)

    def _fit_kclass(self, kappa, method_name, cov_type, cov_kwds, use_t, q_z=None, q_x=None):
        n = len(self.endog)
        k_tot = self._w.shape[1]
        df_resid = n - k_tot
        if q_z is None:
            q_raw, r_raw = np.linalg.qr(self._z, mode="reduced")
            diag = np.abs(np.diag(r_raw))
            if len(diag) == 0 or float(np.min(diag)) <= 1e-12 * max(self._z.shape) * max(float(np.max(diag)), 1.0):
                q_z = _qr_project_basis(self._z)
                q_x = _qr_project_basis(self.exog) if self.k_exog > 0 else np.empty((n, 0), dtype=float)
            else:
                # Full-rank Z = [X, Z_excl]: first k_exog columns of Q_z span X identically!
                q_z = q_raw
                q_x = q_raw[:, : self.k_exog] if self.k_exog > 0 else np.empty((n, 0), dtype=float)
        elif q_x is None:
            q_x = _qr_project_basis(self.exog) if self.k_exog > 0 else np.empty((n, 0), dtype=float)

        w = self._w
        y = self.endog
        # Project in O(n * L * k) without materializing P_Z W unless needed for robust SEs!
        qz_w = q_z.T @ w
        qz_y = q_z.T @ y
        if kappa == 1.0:
            gram = qz_w.T @ qz_w
            rhs = qz_w.T @ qz_y
        else:
            gram = (1.0 - kappa) * (w.T @ w) + kappa * (qz_w.T @ qz_w)
            rhs = (1.0 - kappa) * (w.T @ y) + kappa * (qz_w.T @ qz_y)
        gram = 0.5 * (gram + gram.T)
        params = np.linalg.solve(gram, rhs)
        resid = y - w @ params
        scale = float(resid @ resid) / df_resid
        if cov_type == "nonrobust":
            w_k = None
        else:
            pw = q_z @ qz_w
            w_k = pw if kappa == 1.0 else (1.0 - kappa) * w + kappa * pw
        cov = _iv_covariance(w_k, gram, w, resid, cov_type, cov_kwds, df_resid)
        df_resid_cov = df_resid
        if cov_type == "cluster":
            df_resid_cov = int(np.unique(np.asarray(cov_kwds["groups"])).size) - 1
        f_vec, cd_f = self._first_stage_stats(q_z, q_x, qz_d=qz_w[:, self.k_exog :])
        return IVResults(
            self,
            params,
            cov,
            scale,
            cov_type,
            cov_type == "nonrobust" if use_t is None else use_t,
            df_resid,
            df_resid_cov,
            kappa,
            method_name,
            q_z,
            q_x,
            f_vec,
            cd_f,
        )

    def fit(self, *, cov_type="nonrobust", cov_kwds=None, use_t=None):
        """Fit 2SLS (kappa = 1)."""
        return self._fit_kclass(1.0, "IV2SLS", cov_type, cov_kwds, use_t)


class LIML(IV2SLS):
    """Limited Information Maximum Likelihood (LIML) and Fuller-modified k-class IV estimator.

    Parameters
    ----------
    endog, exog, endog_x, instruments : array_like
        Same signature as :class:`IV2SLS`.
    fuller : float, default 0.0
        Fuller (1977) finite-sample modification constant (``0.0`` gives exact LIML;
        ``fuller=1.0`` gives minimum-bias Fuller-1; ``fuller=4.0`` gives minimum-MSE Fuller-4).
    """

    def __init__(self, endog, exog, endog_x, instruments, *, fuller=0.0):
        super().__init__(endog, exog, endog_x, instruments)
        if not np.isscalar(fuller) or float(fuller) < 0.0:
            raise ValueError("fuller must be a non-negative scalar")
        self.fuller = float(fuller)

    def fit(self, *, cov_type="nonrobust", cov_kwds=None, use_t=None):
        """Fit exact LIML (or Fuller-modified LIML when ``fuller > 0``)."""
        n = len(self.endog)
        q_raw, r_raw = np.linalg.qr(self._z, mode="reduced")
        diag = np.abs(np.diag(r_raw))
        if len(diag) == 0 or float(np.min(diag)) <= 1e-12 * max(self._z.shape) * max(float(np.max(diag)), 1.0):
            q_z = _qr_project_basis(self._z)
            q_x = _qr_project_basis(self.exog) if self.k_exog > 0 else np.empty((n, 0), dtype=float)
            same_prefix = False
        else:
            q_z = q_raw
            q_x = q_raw[:, : self.k_exog] if self.k_exog > 0 else np.empty((n, 0), dtype=float)
            same_prefix = True
        y1 = np.column_stack((self.endog, self.endog_x))  # (n, 1 + k_endog)
        y1t_y1 = y1.T @ y1
        qz_y1 = q_z.T @ y1
        qx_y1 = qz_y1[: self.k_exog] if same_prefix else (q_x.T @ y1 if self.k_exog > 0 else np.empty((0, y1.shape[1])))
        e_mat = y1t_y1 - qz_y1.T @ qz_y1
        h_mat = y1t_y1 - qx_y1.T @ qx_y1 if self.k_exog > 0 else y1t_y1
        e_mat = 0.5 * (e_mat + e_mat.T)
        h_mat = 0.5 * (h_mat + h_mat.T)
        chol = np.linalg.cholesky(e_mat)
        inv_c = np.linalg.solve(chol, np.eye(y1.shape[1]))
        sym = inv_c @ h_mat @ inv_c.T
        kappa_liml = float(np.min(np.linalg.eigvalsh(0.5 * (sym + sym.T))))
        kappa = kappa_liml - self.fuller / (n - q_z.shape[1]) if self.fuller > 0.0 else kappa_liml
        name = f"LIML(Fuller={self.fuller:g})" if self.fuller > 0.0 else "LIML"
        return self._fit_kclass(kappa, name, cov_type, cov_kwds, use_t, q_z=q_z, q_x=q_x)


__all__ = ["IV2SLS", "LIML", "IVResults", "IVCalibrated"]
