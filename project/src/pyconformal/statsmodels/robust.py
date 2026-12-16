"""Robust regression and quantile prediction on full-rank dense designs."""
import numpy as np
from ._common import check_alpha, decompose, matrix
from ._results import Calibrated
from .linear import OLS


class RobustResults:
    """Point fit and conformal prediction. No parametric coefficient inference."""
    def __init__(self, model, params, iterations):
        self.model, self.params, self.iterations = model, params, iterations
        self.fittedvalues = self.predict()
        self.resid = model.endog - self.fittedvalues
        self.nobs = len(self.resid)
        self.converged = True
        self.params.setflags(write=False)

    def predict(self, exog=None):
        if exog is None:
            exog = self.model.exog
        if hasattr(self.model, "formula_design") and hasattr(exog,"keys"):
            exog = self.model.formula_design(exog)
        return matrix(exog,len(self.params)) @ self.params

    def calibrate(self, exog, endog, *, score="absolute"):
        return Calibrated(self, exog, endog, score)


def _start(model, max_iter, tol):
    if not isinstance(max_iter, (int,np.integer)) or max_iter < 1 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("Invalid iteration limit or tolerance")
    u, scaled = decompose(model.exog)
    return scaled @ (u.T @ model.endog)


def _weighted(x, y, weights):
    n, p = x.shape
    if n > 2 * p and p <= 64:
        wx = x * weights[:, None]
        gram = x.T @ wx
        if np.isfinite(gram).all():
            try:
                chol = np.linalg.cholesky(gram)
                diag = np.diag(chol)
                if diag.min() > 0. and diag.max() / diag.min() <= 1e4:
                    rhs = wx.T @ y
                    b = np.linalg.solve(gram, rhs)
                    if np.isfinite(b).all():
                        return b
            except np.linalg.LinAlgError:
                pass
    root = np.sqrt(weights)
    xw = x * root[:, None]
    yw = y * root
    if n >= p:
        q_mat, r_mat = np.linalg.qr(xw, mode="reduced")
        diag = np.abs(np.diag(r_mat))
        if diag.size == p and diag.max() > 0. and diag.min() > diag.max() * max(n, p) * np.finfo(float).eps:
            try:
                b = np.linalg.solve(r_mat, q_mat.T @ yw)
                if np.isfinite(b).all():
                    return b
            except np.linalg.LinAlgError:
                pass
    b, _, rank, _ = np.linalg.lstsq(xw, yw, rcond=None)
    if rank < p:
        raise ValueError("Weighted design lost rank")
    return b


class RLM(OLS):
    """Huber M-estimator with updated MAD scale around zero."""
    def fit(self, *, maxiter=200, tol=1e-9, tuning=1.345):
        if not np.isfinite(tuning) or tuning <= 0:
            raise ValueError("Huber tuning must be positive")
        x, y = self.exog, self.endog
        b = _start(self, maxiter, tol)
        y_norm = max(float(np.linalg.norm(y)), np.finfo(float).tiny)
        for i in range(1, maxiter + 1):
            abs_e = np.abs(y - x @ b)
            scale = np.median(abs_e) / .6744897501960817
            if scale == 0:
                if not np.any(abs_e):
                    return RobustResults(self, b, i)
                raise ValueError("MAD is zero with nonzero residuals")
            cutoff = scale * tuning
            updated = _weighted(x, y, cutoff / np.maximum(abs_e, cutoff))
            if np.linalg.norm(x @ (updated - b)) <= tol * y_norm:
                return RobustResults(self, updated, i)
            b = updated
        raise RuntimeError("Huber estimator did not converge")


def _vertex(x, y, b, q):
    """Certify a generic pinball optimum by solving for the active dual weights."""
    p = x.shape[1]
    ix = np.argpartition(np.abs(y - x @ b), p - 1)[:p]
    active = x[ix]
    try:
        candidate = np.linalg.solve(active, y[ix])
        residual = y - x @ candidate
        dual = np.where(residual >= 0, q, q - 1)
        dual[ix] = 0.
        dual[ix] = np.linalg.solve(active.T, -(x.T @ dual))
    except np.linalg.LinAlgError:
        return None
    if (np.isfinite(candidate).all() and np.max(dual) <= q + 1e-9 and
            np.min(dual) >= q - 1 - 1e-9 and
            np.linalg.norm(residual[ix]) <= 1e-9 * max(np.linalg.norm(y), np.finfo(float).tiny)):
        return candidate
    return None


def _max_step(val, dval):
    neg = dval < 0.
    if not np.any(neg):
        return 1.
    return min(1., float(np.min(-val[neg] / dval[neg])))


def _frisch_newton(x, y, b0, q, p_tol, max_iter):
    """Portnoy-Koenker (1997) Mehrotra predictor-corrector interior-point solver."""
    n, p = x.shape
    scale = max(float(np.max(np.abs(y))), np.finfo(float).tiny)
    ys = y / scale
    rhs = (1. - q) * x.sum(axis=0)
    a = np.full(n, 1. - q, dtype=float)
    s = np.full(n, q, dtype=float)
    beta = b0 / scale
    r = ys - x @ beta
    u = np.maximum(r, 0.) + 0.1
    v = np.maximum(-r, 0.) + 0.1
    fn_iters = min(max_iter, 60)
    for it in range(1, fn_iters + 1):
        gap = float(s @ u + a @ v)
        if gap <= p_tol * n:
            b_out = beta * scale
            exact = _vertex(x, y, b_out, q)
            if exact is not None:
                return exact, it
            r_cur = ys - x @ beta
            dual = a + (q - 1.)
            dual -= x @ np.linalg.lstsq(x, dual, rcond=None)[0]
            dual /= max(1., float(np.max(dual)) / q, float(np.min(dual)) / (q - 1.))
            primal = float(np.where(r_cur >= 0., q * r_cur, (q - 1.) * r_cur).sum())
            if abs(primal - float(dual @ ys)) <= p_tol * n:
                return b_out, it
        q_inv = u / s + v / a
        w = 1. / np.maximum(q_inv, 1e-30)
        wx = x * w[:, None]
        gram = x.T @ wx
        try:
            chol = np.linalg.cholesky(gram)
        except np.linalg.LinAlgError:
            break
        r_a = rhs - x.T @ a
        r_d = ys - x @ beta - u + v

        # Affine-scaling predictor step.
        t_aff = r_d + u - v
        db_aff = np.linalg.solve(chol.T, np.linalg.solve(chol, wx.T @ t_aff - r_a))
        da_aff = w * (t_aff - x @ db_aff)
        ds_aff = -da_aff
        du_aff = -u + (u / s) * da_aff
        dv_aff = -v - (v / a) * da_aff

        ap_d = min(_max_step(a, da_aff), _max_step(s, ds_aff))
        ap_p = min(_max_step(u, du_aff), _max_step(v, dv_aff))
        gap_aff = float((s + ap_d * ds_aff) @ (u + ap_p * du_aff)
                        + (a + ap_d * da_aff) @ (v + ap_p * dv_aff))
        mu_c = ((gap_aff / gap) ** 3) * (gap / (2. * n)) if gap > 0. else 0.

        # Mehrotra corrector step.
        rhs_su = -s * u - ds_aff * du_aff + mu_c
        rhs_av = -a * v - da_aff * dv_aff + mu_c
        t_cor = r_d - rhs_su / s + rhs_av / a
        db = np.linalg.solve(chol.T, np.linalg.solve(chol, wx.T @ t_cor - r_a))
        da = w * (t_cor - x @ db)
        ds = -da
        du = (rhs_su + u * da) / s
        dv = (rhs_av - v * da) / a

        step_d = min(1., 0.99995 * min(_max_step(a, da), _max_step(s, ds)))
        step_p = min(1., 0.99995 * min(_max_step(u, du), _max_step(v, dv)))
        a += step_d * da
        s += step_d * ds
        beta += step_p * db
        u += step_p * du
        v += step_p * dv
        if not (np.isfinite(beta).all() and np.min(a) > 0. and np.min(s) > 0.
                and np.min(u) > 0. and np.min(v) > 0.):
            break
    b_out = beta * scale
    if np.isfinite(b_out).all():
        exact = _vertex(x, y, b_out, q)
        if exact is not None:
            return exact, it
    return None, 0


class QuantReg(OLS):
    """Linear quantile regression via Frisch-Newton interior-point with IRLS fallback."""
    def fit(self, q=.5, max_iter=2000, p_tol=1e-8):
        q = check_alpha(q)
        x, y = self.exog, self.endog
        b = _start(self, max_iter, p_tol)
        scale = max(float(np.max(abs(y))), np.finfo(float).tiny)
        if np.max(abs(y - x @ b)) / scale <= p_tol:
            return RobustResults(self, b, 1)
        fn_b, fn_it = _frisch_newton(x, y, b, q, p_tol, max_iter)
        if fn_b is not None:
            return RobustResults(self, fn_b, fn_it)
        eps = max(p_tol * .01, 1e-14)
        step_rel = 1.0
        for i in range(1, max_iter + 1):
            e = (y - x @ b) / scale
            if np.max(abs(e)) <= p_tol:
                return RobustResults(self, b, i)
            if (i % 5 == 1) or (i >= 4 and step_rel <= 5e-3 and i % 2 == 0):
                exact = _vertex(x, y, b, q)
                if exact is not None:
                    return RobustResults(self, exact, i)
            w = np.where(e >= 0, q, 1 - q) / np.maximum(abs(e), eps)
            updated = _weighted(x, y, w)
            step_rel = float(np.max(abs(x @ (b - updated))) / scale)
            if step_rel <= p_tol:
                exact = _vertex(x, y, updated, q)
                if exact is not None:
                    return RobustResults(self, exact, i)
                # A tied or non-unique optimum can involve more than p binding rows.
                # Bound the gap using a feasible dual projected onto null(X.T).
                r = (y - x @ updated) / scale
                dual = w * r
                dual -= x @ np.linalg.lstsq(x, dual, rcond=None)[0]
                dual /= max(1., np.max(dual) / q, np.min(dual) / (q - 1))
                primal = np.where(r >= 0, q * r, (q - 1) * r).sum()
                gap = primal - dual @ (y / scale)
                if abs(gap) <= p_tol * len(y):
                    return RobustResults(self, updated, i)
            b = updated
        raise RuntimeError("Quantile fit could not certify convergence")
