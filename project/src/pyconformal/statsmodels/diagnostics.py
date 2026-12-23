"""Econometric diagnostic, specification, structural-break, normality, and panel tests.

Pure-NumPy implementations matching classical Gretl and statsmodels definitions
with exact small-sample and asymptotic p-values.
"""
from __future__ import annotations

import math
import numpy as np

from ._common import array, chi2_sf, decompose, f_sf, matrix, vector


class DiagnosticResult:
    """Immutable container for an econometric diagnostic or specification test."""

    def __init__(
        self,
        name,
        statistic,
        pvalue,
        *,
        df=None,
        fvalue=None,
        f_pvalue=None,
        df_num=None,
        df_denom=None,
        extra=None,
    ):
        self.name = str(name)
        self.statistic = float(statistic)
        self.pvalue = float(pvalue)
        self.df = None if df is None else float(df)
        self.fvalue = None if fvalue is None else float(fvalue)
        self.f_pvalue = None if f_pvalue is None else float(f_pvalue)
        self.df_num = None if df_num is None else float(df_num)
        self.df_denom = None if df_denom is None else float(df_denom)
        self.extra = dict(extra) if extra is not None else {}

    def summary(self):
        parts = [f"{self.name}: stat={self.statistic:.4f}, p={self.pvalue:.4g}"]
        if self.df is not None:
            parts.append(f"df={self.df:g}")
        if self.fvalue is not None:
            parts.append(f"F={self.fvalue:.4f} (p={self.f_pvalue:.4g})")
        return "   ".join(parts)

    def __repr__(self):
        return f"DiagnosticResult({self.summary()})"


def _ols_r2(y, x):
    """Exact OLS R^2 (centered when x contains a constant column) and SSR via SVD."""
    u, scaled = decompose(x)
    beta = scaled @ (u.T @ y)
    resid = y - x @ beta
    ssr = float(resid @ resid)
    has_const = bool(np.any(np.all(x == x[:1], axis=0) & (x[0] != 0.0)))
    if has_const:
        yc = y - float(np.mean(y))
        tss = float(yc @ yc)
    else:
        tss = float(y @ y)
    r2 = 0.0 if tss <= 0.0 else max(0.0, min(1.0, 1.0 - ssr / tss))
    return r2, ssr, beta, resid


def _rank_drop_collinear(x, tol=1e-12):
    """Return full-column-rank subset of columns via pivoted QR / SVD tolerance."""
    _, s, _ = np.linalg.svd(x, full_matrices=False)
    cutoff = tol * max(x.shape) * (float(s[0]) if len(s) else 1.0)
    # Greedy column selection keeping linearly independent columns in order.
    keep = []
    q_cols = []
    for j in range(x.shape[1]):
        v = x[:, j].astype(float, copy=True)
        for q in q_cols:
            v -= float(q @ v) * q
        norm = float(np.linalg.norm(v))
        if norm > cutoff:
            q_cols.append(v / norm)
            keep.append(j)
    return x[:, keep], len(keep)


# ----------------------------------------------------------------- Heteroskedasticity


def het_breuschpagan(resid, exog, *, robust=True):
    """Breusch-Pagan (1979) / Koenker (1981) Lagrange multiplier heteroskedasticity test.

    Parameters
    ----------
    resid : array_like, shape (n,)
        Regression residuals.
    exog : array_like, shape (n, k)
        Explanatory matrix (must include a constant column).
    robust : bool, default True
        If True (default), computes Koenker's studentized ``n * R^2`` statistic
        (robust to non-normality; matches ``statsmodels.stats.diagnostic.het_breuschpagan``).
        If False, computes the classical Gaussian Breusch-Pagan ``0.5 * ESS_g`` statistic.
    """
    x = matrix(exog)
    e = vector(resid, len(x), "resid")
    n, k = x.shape
    if n <= k:
        raise ValueError("Need more observations than regressors for Breusch-Pagan test")
    e2 = e * e
    r2, ssr, _, _ = _ols_r2(e2, x)
    # Count non-constant degrees of freedom (matching statsmodels / Gretl).
    const_cols = np.all(x == x[:1], axis=0) & (x[0] != 0.0)
    df_lm = k - 1 if np.any(const_cols) else k
    if df_lm < 1:
        raise ValueError("exog must include at least one non-constant column")
    if robust:
        lm = n * r2
    else:
        sigma2 = float(np.mean(e2))
        if sigma2 <= 0.0:
            lm = 0.0
        else:
            g = e2 / sigma2 - 1.0
            _, ssr_g, _, _ = _ols_r2(g, x)
            ess_g = max(0.0, float(g @ g) - ssr_g)
            lm = 0.5 * ess_g
    lm_p = chi2_sf(lm, df_lm)
    denom_f = n - k
    fval = (r2 / df_lm) / ((1.0 - r2) / denom_f) if r2 < 1.0 else math.inf
    fp = f_sf(fval, df_lm, denom_f)
    return DiagnosticResult(
        "Breusch-Pagan (Koenker)" if robust else "Breusch-Pagan",
        lm,
        lm_p,
        df=df_lm,
        fvalue=fval,
        f_pvalue=fp,
        df_num=df_lm,
        df_denom=denom_f,
        extra={"r2": r2},
    )


def het_white(resid, exog):
    """White (1980) general heteroskedasticity test using squares and cross-products."""
    x = matrix(exog)
    e = vector(resid, len(x), "resid")
    n, k = x.shape
    # Build auxiliary matrix: original columns plus unique pairwise products x_i * x_j (i <= j).
    # Single thin QR + tiny R-matrix SVD gives exact rank and projection without double n x p SVD.
    n_pairs = k * (k + 1) // 2
    aux_raw = np.empty((n, k + n_pairs), dtype=float)
    aux_raw[:, :k] = x
    pos = k
    for i in range(k):
        xi = x[:, i : i + 1]
        span = k - i
        aux_raw[:, pos : pos + span] = xi * x[:, i:]
        pos += span
    q_mat, r_mat = np.linalg.qr(aux_raw, mode="reduced")
    u_r, s_r, _ = np.linalg.svd(r_mat, full_matrices=False)
    cutoff = 1e-12 * max(aux_raw.shape) * (float(s_r[0]) if len(s_r) else 1.0)
    keep = s_r > cutoff
    rank = int(np.sum(keep))
    if n <= rank:
        raise ValueError("Insufficient observations for White auxiliary regression")
    # Constant column is spanned whenever any column of aux_raw is nonzero constant.
    const_cols = np.all(aux_raw == aux_raw[:1], axis=0) & (aux_raw[0] != 0.0)
    has_const = bool(np.any(const_cols))
    df_lm = rank - 1 if has_const else rank
    if df_lm < 1:
        raise ValueError("White test requires at least one non-constant auxiliary regressor")
    e2 = e * e
    proj = u_r[:, keep].T @ (q_mat.T @ e2)
    ssr = max(0.0, float(e2 @ e2) - float(proj @ proj))
    if has_const:
        e2c = e2 - float(np.mean(e2))
        tss = float(e2c @ e2c)
    else:
        tss = float(e2 @ e2)
    r2 = 0.0 if tss <= 0.0 else max(0.0, min(1.0, 1.0 - ssr / tss))
    lm = n * r2
    lm_p = chi2_sf(lm, df_lm)
    denom_f = n - rank
    fval = (r2 / df_lm) / ((1.0 - r2) / denom_f) if r2 < 1.0 else math.inf
    fp = f_sf(fval, df_lm, denom_f)
    return DiagnosticResult(
        "White Heteroskedasticity",
        lm,
        lm_p,
        df=df_lm,
        fvalue=fval,
        f_pvalue=fp,
        df_num=df_lm,
        df_denom=denom_f,
        extra={"r2": r2, "aux_rank": rank},
    )


def het_arch(resid, nlags=None):
    """Engle (1982) Lagrange multiplier test for ARCH effects in squared residuals."""
    e = array(resid, "resid").ravel()
    n = len(e)
    q = int(min(10, max(1, round(n ** 0.25)))) if nlags is None else int(nlags)
    if q < 1 or n <= 2 * q + 2:
        raise ValueError("nlags must be >= 1 and small relative to sample size")
    e2 = e * e
    n_eff = n - q
    y_aux = e2[q:]
    lag_cols = [e2[q - lag : n - lag] for lag in range(1, q + 1)]
    x_aux = np.column_stack([np.ones(n_eff, dtype=float), *lag_cols])
    r2, _, _, _ = _ols_r2(y_aux, x_aux)
    lm = n_eff * r2
    lm_p = chi2_sf(lm, q)
    denom_f = n_eff - q - 1
    fval = (r2 / q) / ((1.0 - r2) / denom_f) if r2 < 1.0 else math.inf
    fp = f_sf(fval, q, denom_f)
    return DiagnosticResult(
        f"ARCH-LM({q})",
        lm,
        lm_p,
        df=q,
        fvalue=fval,
        f_pvalue=fp,
        df_num=q,
        df_denom=denom_f,
        extra={"nlags": q, "r2": r2},
    )


# ----------------------------------------------------------------- Serial correlation


def durbin_watson(resid):
    """Durbin-Watson (1950) first-order residual autocorrelation statistic."""
    e = array(resid, "resid").ravel()
    if len(e) < 2:
        raise ValueError("durbin_watson requires at least 2 residuals")
    denom = float(e @ e)
    if denom <= 0.0:
        return 0.0
    diff = np.diff(e)
    return float((diff @ diff) / denom)


def acorr_breusch_godfrey(res, nlags=None):
    """Breusch-Godfrey (1978) LM and F test for serial correlation up to order ``nlags``."""
    e = np.asarray(res.resid, dtype=float).ravel()
    x = np.asarray(res.model.exog, dtype=float)
    n, k = x.shape
    p = int(min(10, max(1, round(n ** 0.25)))) if nlags is None else int(nlags)
    if p < 1 or n <= k + p:
        raise ValueError("nlags must be >= 1 and leave positive residual degrees of freedom")
    # Zero-padded lagged residuals (standard Godfrey / statsmodels / Gretl convention).
    e_lags = np.zeros((n, p), dtype=float)
    for lag in range(1, p + 1):
        e_lags[lag:, lag - 1] = e[:-lag]
    x_aux = np.hstack((x, e_lags))
    u, scaled = decompose(x_aux)
    beta = scaled @ (u.T @ e)
    resid_aux = e - x_aux @ beta
    ssr_aux = float(resid_aux @ resid_aux)
    # Uncentered R^2 of e on [X, e_lags] (matches statsmodels acorr_breusch_godfrey & Gretl).
    tss = float(e @ e)
    r2 = 0.0 if tss <= 0.0 else max(0.0, min(1.0, 1.0 - ssr_aux / tss))
    lm = n * r2
    lm_p = chi2_sf(lm, p)
    denom_f = n - k - p
    # F-stat comparing restricted SSR (from original regression on X) to unrestricted SSR.
    _, ssr_r, _, _ = _ols_r2(e, x)
    fval = ((max(0.0, ssr_r - ssr_aux) / p) / (ssr_aux / denom_f)) if ssr_aux > 0.0 else math.inf
    fp = f_sf(fval, p, denom_f)
    return DiagnosticResult(
        f"Breusch-Godfrey({p})",
        lm,
        lm_p,
        df=p,
        fvalue=fval,
        f_pvalue=fp,
        df_num=p,
        df_denom=denom_f,
        extra={"nlags": p, "r2": r2},
    )


def acorr_ljungbox(x, lags=None, *, model_df=0):
    """Ljung-Box (1978) portmanteau Q-test for autocorrelation.

    Returns a single :class:`DiagnosticResult` when ``lags`` is an integer,
    or a dict ``{"lags": ..., "lb_stat": ..., "lb_pvalue": ...}`` when ``lags``
    is a sequence or ``None``.
    """
    z = array(x, "x").ravel()
    n = len(z)
    if n < 3:
        raise ValueError("acorr_ljungbox requires at least 3 observations")
    single = isinstance(lags, (int, np.integer))
    if lags is None:
        max_lag = min(10, n // 5)
        lag_list = list(range(1, max(1, max_lag) + 1))
    elif single:
        lag_list = [int(lags)]
    else:
        lag_list = [int(v) for v in lags]
    if not lag_list or min(lag_list) < 1 or max(lag_list) >= n:
        raise ValueError("lags must lie strictly between 1 and len(x) - 1")
    max_l = max(lag_list)
    zc = z - float(np.mean(z))
    c0 = float(zc @ zc)
    acf = np.zeros(max_l + 1, dtype=float)
    if c0 > 0.0:
        for k in range(1, max_l + 1):
            acf[k] = float(zc[k:] @ zc[:-k]) / c0
    ks = np.arange(1, max_l + 1, dtype=float)
    terms = (acf[1:] ** 2) / (n - ks)
    cum_q = n * (n + 2) * np.cumsum(terms)
    stats = np.array([float(cum_q[l - 1]) for l in lag_list], dtype=float)
    pvals = np.array(
        [chi2_sf(float(stats[i]), l - model_df) if l > model_df else math.nan for i, l in enumerate(lag_list)],
        dtype=float,
    )
    if single:
        df = lag_list[0] - model_df
        return DiagnosticResult(
            f"Ljung-Box({lag_list[0]})",
            stats[0],
            pvals[0],
            df=df if df > 0 else None,
            extra={"lag": lag_list[0]},
        )
    return {"lags": np.array(lag_list, dtype=int), "lb_stat": stats, "lb_pvalue": pvals}


# ----------------------------------------------------------------- Specification & Breaks


def reset_ramsey(res, *, power=3, use_f=True):
    """Ramsey (1969) RESET functional-form misspecification test.

    Augments the regression with powers ``yhat**2, ..., yhat**power`` (scaled by
    ``max(|yhat|)`` for conditioning) and tests their joint significance.
    """
    p_max = int(power)
    if p_max < 2:
        raise ValueError("power must be an integer >= 2")
    y = np.asarray(res.model.endog, dtype=float).ravel()
    x = np.asarray(res.model.exog, dtype=float)
    yhat = np.asarray(res.fittedvalues, dtype=float).ravel()
    n, k = x.shape
    m = p_max - 1
    if n <= k + m:
        raise ValueError("Insufficient degrees of freedom for Ramsey RESET test")
    scale = max(float(np.max(np.abs(yhat))), 1.0)
    ys = yhat / scale
    powers = np.column_stack([ys ** d for d in range(2, p_max + 1)])
    x_aug = np.hstack((x, powers))
    _, ssr_r, _, _ = _ols_r2(y, x)
    _, ssr_u, _, _ = _ols_r2(y, x_aug)
    df_denom = n - k - m
    fval = ((max(0.0, ssr_r - ssr_u) / m) / (ssr_u / df_denom)) if ssr_u > 0.0 else math.inf
    fp = f_sf(fval, m, df_denom)
    if use_f:
        return DiagnosticResult(
            f"Ramsey RESET(power={p_max})",
            fval,
            fp,
            df=m,
            fvalue=fval,
            f_pvalue=fp,
            df_num=m,
            df_denom=df_denom,
        )
    chi2_val = m * fval
    return DiagnosticResult(
        f"Ramsey RESET(power={p_max})",
        chi2_val,
        chi2_sf(chi2_val, m),
        df=m,
        fvalue=fval,
        f_pvalue=fp,
        df_num=m,
        df_denom=df_denom,
    )


def chow_test(endog, exog, split):
    """Chow (1960) structural break F-test at split index ``split`` (rows ``[:split]`` vs ``[split:]``)."""
    x = matrix(exog)
    y = vector(endog, len(x))
    n, k = x.shape
    sp = int(split)
    if sp <= k or (n - sp) <= k:
        raise ValueError(f"split must satisfy k < split < n - k (got split={sp}, n={n}, k={k})")
    _, ssr_p, _, _ = _ols_r2(y, x)
    _, ssr_1, _, _ = _ols_r2(y[:sp], x[:sp])
    _, ssr_2, _, _ = _ols_r2(y[sp:], x[sp:])
    ssr_u = ssr_1 + ssr_2
    df_denom = n - 2 * k
    fval = ((max(0.0, ssr_p - ssr_u) / k) / (ssr_u / df_denom)) if ssr_u > 0.0 else math.inf
    fp = f_sf(fval, k, df_denom)
    return DiagnosticResult(
        f"Chow Structural Break(split={sp})",
        fval,
        fp,
        df=k,
        fvalue=fval,
        f_pvalue=fp,
        df_num=k,
        df_denom=df_denom,
        extra={"ssr_pooled": ssr_p, "ssr_1": ssr_1, "ssr_2": ssr_2},
    )


# ----------------------------------------------------------------- Normality & Collinearity


def jarque_bera(resid):
    """Jarque-Bera (1980) normality test returning stat, p-value, skewness, and kurtosis."""
    e = array(resid, "resid").ravel()
    n = len(e)
    if n < 3:
        raise ValueError("jarque_bera requires at least 3 observations")
    ec = e - float(np.mean(e))
    m2 = float(np.mean(ec ** 2))
    if m2 <= 0.0:
        return DiagnosticResult("Jarque-Bera", 0.0, 1.0, df=2, extra={"skew": 0.0, "kurtosis": 3.0})
    m3 = float(np.mean(ec ** 3))
    m4 = float(np.mean(ec ** 4))
    skew = m3 / (m2 ** 1.5)
    kurt = m4 / (m2 * m2)
    jb = (n / 6.0) * (skew * skew + 0.25 * ((kurt - 3.0) ** 2))
    return DiagnosticResult(
        "Jarque-Bera",
        jb,
        chi2_sf(jb, 2),
        df=2,
        extra={"skew": skew, "kurtosis": kurt},
    )


def doornik_hansen(resid):
    """Doornik & Hansen (2008) omnibus normality test (Gretl's default normality test)."""
    e = array(resid, "resid").ravel()
    n = len(e)
    if n < 8:
        raise ValueError("doornik_hansen requires at least 8 observations")
    ec = e - float(np.mean(e))
    m2 = float(np.mean(ec ** 2))
    if m2 <= 0.0:
        return DiagnosticResult("Doornik-Hansen", 0.0, 1.0, df=2, extra={"skew": 0.0, "kurtosis": 3.0})
    skew = float(np.mean(ec ** 3)) / (m2 ** 1.5)
    kurt = float(np.mean(ec ** 4)) / (m2 * m2)

    # D'Agostino (1970) transformation for skewness z1.
    beta_s = (3.0 * (n * n + 27.0 * n - 70.0) * (n + 1.0) * (n + 3.0)) / (
        (n - 2.0) * (n + 5.0) * (n + 7.0) * (n + 9.0)
    )
    w2 = -1.0 + math.sqrt(2.0 * (beta_s - 1.0))
    delta = 1.0 / math.sqrt(math.log(math.sqrt(w2)))
    y_s = skew * math.sqrt(((w2 - 1.0) / 2.0) * ((n + 1.0) * (n + 3.0)) / (6.0 * (n - 2.0)))
    z1 = delta * math.log(y_s + math.sqrt(y_s * y_s + 1.0))

    # Doornik-Hansen (2008) gamma transformation for kurtosis z2 given skewness.
    delta_k = (n - 3.0) * (n + 1.0) * (n * n + 15.0 * n - 4.0)
    a_k = ((n - 2.0) * (n + 5.0) * (n + 7.0) * (n * n + 27.0 * n - 70.0)) / (6.0 * delta_k)
    c_k = ((n - 7.0) * (n + 5.0) * (n + 7.0) * (n * n + 2.0 * n - 5.0)) / (6.0 * delta_k)
    k_k = ((n + 5.0) * (n + 7.0) * (n ** 3 + 37.0 * n * n + 11.0 * n - 313.0)) / (12.0 * delta_k)
    alpha_k = a_k + skew * skew * c_k
    chi = 2.0 * k_k * (kurt - 1.0 - skew * skew)
    if chi <= 0.0:
        z2 = 0.0
    else:
        z2 = ((chi / (2.0 * alpha_k)) ** (1.0 / 3.0) - 1.0 + 1.0 / (9.0 * alpha_k)) * math.sqrt(9.0 * alpha_k)

    dh = z1 * z1 + z2 * z2
    return DiagnosticResult(
        "Doornik-Hansen",
        dh,
        chi2_sf(dh, 2),
        df=2,
        extra={"skew": skew, "kurtosis": kurt, "z1": z1, "z2": z2},
    )


def variance_inflation_factor(exog, exog_idx=None, *, standardize=True):
    """Variance Inflation Factor (VIF) for column ``exog_idx`` or all columns if ``None``.

    Matches Gretl ``vif`` and ``statsmodels.stats.outliers_influence.variance_inflation_factor``:
    when ``standardize=True`` (default), non-constant columns are standardized to mean 0
    and std 1 first, making VIF equal to the diagonal of the inverse correlation matrix
    (and ``1.0`` for a constant column) in a single O(p^3) matrix inversion.
    """
    x = matrix(exog)
    n, k = x.shape
    if k < 2:
        raise ValueError("variance_inflation_factor requires at least 2 columns in exog")
    if standardize:
        stds = np.std(x, axis=0)
        means = np.mean(x, axis=0)
        safe = stds > 1e-10
        w = x.copy()
        w[:, safe] = (x[:, safe] - means[safe]) / stds[safe]
    else:
        w = x

    if exog_idx is not None:
        j = int(exog_idx)
        if not 0 <= j < k:
            raise IndexError(f"exog_idx {j} out of range for {k} columns")
        w_other = np.delete(w, j, axis=1)
        r2, _, _, _ = _ols_r2(w[:, j], w_other)
        r2 = min(max(r2, 0.0), 1.0 - 1e-15)
        return float(1.0 / (1.0 - r2))

    # Fast exact O(p^3) all-column VIF via single Gram inversion.
    if standardize:
        wtw = w.T @ w
        try:
            inv_diag = np.diag(np.linalg.inv(wtw))
            tss = np.einsum("ij,ij->j", w, w)
            # For constant column (orthogonal to standardized columns), VIF = 1.0.
            const_mask = np.all(w == w[:1], axis=0) & (w[0] != 0.0)
            vifs = np.where(const_mask, 1.0, np.where(inv_diag > 0.0, tss * inv_diag, math.inf))
            return np.asarray(vifs, dtype=float)
        except np.linalg.LinAlgError:
            pass
    return np.array([variance_inflation_factor(w, j, standardize=False) for j in range(k)], dtype=float)


def condition_number(exog):
    """Spectral condition number (largest / smallest singular value) of ``exog``."""
    x = matrix(exog)
    s = np.linalg.svd(x, compute_uv=False)
    if len(s) == 0 or s[-1] <= 0.0:
        return math.inf
    return float(s[0] / s[-1])


# ----------------------------------------------------------------- Panel diagnostics


def hausman_test(fe_results, re_results, *, indices=None):
    """Hausman (1978) specification test comparing Fixed Effects (consistent) vs Random Effects (efficient).

    Parameters
    ----------
    fe_results : PanelResults
        Fitted Fixed Effects (within) panel model.
    re_results : RandomEffectsResults
        Fitted Random Effects panel model.
    indices : sequence of int, optional
        Parameter indices in ``re_results.params`` corresponding to ``fe_results.params``.
        By default, matches all non-constant columns in ``re_results.model.exog`` when
        ``re_results`` has a constant column and ``fe_results`` does not, or aligns 1-to-1.
    """
    b_fe = np.asarray(fe_results.params, dtype=float)
    v_fe = np.asarray(fe_results.cov_params(), dtype=float)
    b_re_all = np.asarray(re_results.params, dtype=float)
    v_re_all = np.asarray(re_results.cov_params(), dtype=float)

    if indices is None:
        if len(b_fe) == len(b_re_all):
            idx = np.arange(len(b_fe), dtype=int)
        else:
            x_re = np.asarray(re_results.model.exog, dtype=float)
            non_const = np.where(~(np.all(x_re == x_re[:1], axis=0) & (x_re[0] != 0.0)))[0]
            if len(non_const) != len(b_fe):
                raise ValueError(
                    "Cannot automatically align FE and RE parameters; pass explicit `indices`."
                )
            idx = non_const
    else:
        idx = np.asarray(indices, dtype=int)
        if len(idx) != len(b_fe):
            raise ValueError("indices must match the length of fe_results.params")

    b_re = b_re_all[idx]
    v_re = v_re_all[np.ix_(idx, idx)]
    # When both models use nonrobust classical SEs, put both on the common
    # consistent within-residual variance scale (Stata `sigmaless` / Gretl
    # convention), which guarantees V_FE - V_RE is positive semi-definite even
    # under strong correlation between entity effects and regressors.
    if (
        getattr(fe_results, "cov_type", None) == "nonrobust"
        and getattr(re_results, "cov_type", None) == "nonrobust"
        and getattr(fe_results, "scale", 0.0) > 0.0
        and getattr(re_results, "scale", 0.0) > 0.0
    ):
        v_re = v_re * (float(fe_results.scale) / float(re_results.scale))
    diff = b_fe - b_re
    v_diff = 0.5 * ((v_fe - v_re) + (v_fe - v_re).T)

    # Eigendecomposition handles near-singular / boundary PSD differences cleanly.
    eigvals, eigvecs = np.linalg.eigh(v_diff)
    tol = 1e-10 * max(float(np.max(np.abs(eigvals))), 1.0)
    pos = eigvals > tol
    if not np.any(pos):
        return DiagnosticResult(
            "Hausman (FE vs RE)",
            0.0,
            1.0,
            df=len(diff),
            extra={"note": "V_FE - V_RE not positive definite; stat truncated to 0"},
        )
    proj = eigvecs[:, pos].T @ diff
    stat = float(np.sum((proj * proj) / eigvals[pos]))
    df = int(np.sum(pos))
    return DiagnosticResult("Hausman (FE vs RE)", stat, chi2_sf(stat, df), df=df)


def bp_lm_panel_test(endog, exog, entity):
    """Breusch & Pagan (1980) LM test for random entity effects vs Pooled OLS (H0: sigma_u^2 = 0)."""
    x = matrix(exog)
    y = vector(endog, len(x))
    n = len(y)
    ent = np.asarray(entity)
    if ent.ndim != 1 or len(ent) != n:
        raise ValueError("entity must be a 1D array with one value per row")
    uniq, codes = np.unique(ent, return_inverse=True)
    g = len(uniq)
    if g < 2:
        raise ValueError("bp_lm_panel_test requires at least two entities")
    _, ssr, _, resid = _ols_r2(y, x)
    if ssr <= 0.0:
        return DiagnosticResult("Breusch-Pagan Panel LM", 0.0, 1.0, df=1)
    counts = np.bincount(codes, minlength=g).astype(float)
    grp_sums = np.bincount(codes, weights=resid, minlength=g)
    sum_sq_grp = float(np.sum(grp_sums * grp_sums))
    # General unbalanced Breusch-Pagan / Baltagi-Li (1990) LM statistic:
    # LM = (N^2 / (2 * sum_i T_i (T_i - 1))) * (sum_i (sum_t e_it)^2 / sum e^2 - 1)^2
    denom = float(np.sum(counts * (counts - 1.0)))
    if denom <= 0.0:
        raise ValueError("bp_lm_panel_test requires entities with more than one observation")
    ratio = sum_sq_grp / ssr - 1.0
    lm = (n * n / (2.0 * denom)) * (ratio * ratio)
    return DiagnosticResult("Breusch-Pagan Panel LM", lm, chi2_sf(lm, 1), df=1)


__all__ = [
    "DiagnosticResult",
    "het_breuschpagan",
    "het_white",
    "het_arch",
    "durbin_watson",
    "acorr_breusch_godfrey",
    "acorr_ljungbox",
    "reset_ramsey",
    "chow_test",
    "jarque_bera",
    "doornik_hansen",
    "variance_inflation_factor",
    "condition_number",
    "hausman_test",
    "bp_lm_panel_test",
]
