"""Numerical helpers for the array API."""
import math
from statistics import NormalDist
from functools import lru_cache

import numpy as np


def array(x, name):
    if np.iscomplexobj(x) or np.ma.isMaskedArray(x):
        raise ValueError(f"{name} must contain real, unmasked data")
    a = np.asarray(x, dtype=float)
    if not a.size or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be nonempty and finite")
    return a


def matrix(x, p=None):
    a = array(x, "exog")
    if a.ndim == 1:
        a = a[:, None] if p is None or p == 1 else a[None, :]
    if a.ndim != 2 or (p is not None and a.shape[1] != p):
        raise ValueError("exog must have the fitted number of columns")
    return a


def vector(y, n, name="endog"):
    a = array(y, name)
    if a.shape == (n, 1):
        a = a[:, 0]
    if a.shape != (n,):
        raise ValueError(f"{name} must contain one value per row")
    return a


def combine_offset(n, offset=None, exposure=None):
    """Combine optional offset and log(exposure) into a length-n float vector."""
    if offset is None and exposure is None:
        return None
    total = np.zeros(n, dtype=float)
    if offset is not None:
        off = array(offset, "offset")
        total += float(off) if off.ndim == 0 else vector(off, n, "offset")
    if exposure is not None:
        exp = array(exposure, "exposure")
        exp = np.full(n, float(exp)) if exp.ndim == 0 else vector(exp, n, "exposure")
        if np.any(exp <= 0):
            raise ValueError("exposure must be strictly positive")
        total += np.log(exp)
    return total


def add_constant(data, prepend=True, has_constant="skip"):
    """Add a unit intercept unless a nonzero constant already exists."""
    if has_constant not in ("skip", "raise", "add"):
        raise ValueError("has_constant must be skip, raise or add")
    x = matrix(data)
    if np.any(np.all(x == x[:1], axis=0) & (x[0] != 0)):
        if has_constant == "raise":
            raise ValueError("Nonzero constant column found")
        if has_constant == "skip":
            return x
    ones = np.ones((len(x), 1))
    return np.hstack((ones, x) if prepend else (x, ones))


def check_alpha(alpha):
    if not np.isscalar(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one")
    return float(alpha)


def _beta_fraction(a, b, x):
    # Continued fraction for the regularized incomplete beta (modified Lentz).
    def safe(v):
        return v if abs(v) > 1e-290 else math.copysign(1e-290, v)
    c = 1.
    d = 1 / safe(1 - (a + b) * x / (a + 1))
    h = d
    for m in range(1, 501):
        j = a + 2 * m
        for w in (m * (b - m) * x / ((j - 1) * j),
                  -(a + m) * (a + b + m) * x / (j * (j + 1))):
            d = 1 / safe(1 + w * d)
            c = safe(1 + w / c)
            delta = d * c
            h *= delta
        if abs(delta - 1) < 3e-14:
            return h
    raise ArithmeticError("Incomplete beta failed to converge")


def reg_inc_beta(a, b, x):
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0:
        return 0.
    if x >= 1:
        return 1.
    factor = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                      + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return factor * _beta_fraction(a, b, x) / a
    return 1. - factor * _beta_fraction(b, a, 1. - x) / b


def f_sf(f_val, df1, df2):
    """Survival function P(F_{df1, df2} >= f_val)."""
    if math.isnan(f_val):
        return math.nan
    if f_val <= 0:
        return 1.
    if math.isinf(f_val):
        return 0.
    x = df2 / (df2 + df1 * f_val)
    return reg_inc_beta(df2 / 2., df1 / 2., x)


def chi2_sf(stat, df):
    """Survival function P(chi2_df >= stat) = Q(df/2, stat/2)."""
    if math.isnan(stat):
        return math.nan
    if stat <= 0:
        return 1.
    if math.isinf(stat):
        return 0.
    a = df / 2.
    x = stat / 2.
    log_pref = a * math.log(x) - x - math.lgamma(a)
    if x < a + 1.:
        # Lower incomplete gamma series P(a, x), then Q = 1 - P.
        term = 1. / a
        total = term
        for n in range(1, 501):
            term *= x / (a + n)
            total += term
            if abs(term) <= abs(total) * 3e-15:
                break
        p = total * math.exp(log_pref) if log_pref > -745 else 0.
        return max(0., min(1., 1. - p))
    # Upper incomplete gamma continued fraction (modified Lentz).
    def safe(v):
        return v if abs(v) > 1e-290 else math.copysign(1e-290, v)
    b = x + 1. - a
    c = 1e290
    d = 1. / safe(b)
    h = d
    for i in range(1, 501):
        an = -i * (i - a)
        b += 2.
        d = 1. / safe(an * d + b)
        c = safe(b + an / c)
        delta = d * c
        h *= delta
        if abs(delta - 1.) < 3e-15:
            break
    if log_pref < -745:
        return 0.
    return max(0., min(1., math.exp(log_pref) * h))


def digamma(z):
    """Scalar digamma function psi(z) for z > 0, accurate to ~1e-15."""
    res = 0.
    while z < 8.:
        res -= 1. / z
        z += 1.
    inv = 1. / z
    inv2 = inv * inv
    return res + math.log(z) - 0.5 * inv - inv2 * (
        1. / 12. - inv2 * (1. / 120. - inv2 * (1. / 252. - inv2 * (1. / 240. - inv2 / 132.)))
    )


def trigamma(z):
    """Scalar trigamma function psi_1(z) for z > 0, accurate to ~1e-15."""
    res = 0.
    while z < 8.:
        res += 1. / (z * z)
        z += 1.
    inv = 1. / z
    inv2 = inv * inv
    return res + inv + 0.5 * inv2 + inv * inv2 * (
        1. / 6. - inv2 * (1. / 30. - inv2 * (1. / 42. - inv2 * (1. / 30. - inv2 * (5. / 66.))))
    )


def p_two_sided(t, df):
    if df is None:
        return math.erfc(abs(t) / math.sqrt(2.))
    # P(|T_df| >= t) = I_x(df/2, 1/2).
    x = df / (df + t * t)
    return reg_inc_beta(df / 2., 0.5, x)


@lru_cache(maxsize=128)
def critical(alpha, df):
    if df is None:
        return -NormalDist().inv_cdf(alpha / 2)
    lo, hi = 0., 1.
    while p_two_sided(hi, df) > alpha:
        hi *= 2
        if not math.isfinite(hi):
            raise ArithmeticError("Unrepresentable confidence level")
    for _ in range(60):
        mid = (lo+hi) / 2
        if p_two_sided(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def decompose(x):
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    if x.shape[0] <= x.shape[1] or s[-1] <= s[0] * max(x.shape) * np.finfo(float).eps:
        raise ValueError("Inference requires a full-rank design with residual degrees of freedom")
    scaled = vt.T / s
    return u, scaled


def covariance(u, scaled, e, scale, kind, cov_kwds=None, *, df_resid=None):
    n, p = u.shape
    df = (n - p) if df_resid is None else df_resid
    if kind == "nonrobust":
        return scale * (scaled @ scaled.T)
    if kind in ("HC0", "HC1", "HC2", "HC3"):
        v = e**2
        if kind == "HC1":
            v = v * (n / df)
        elif kind in ("HC2", "HC3"):
            gap = 1. - np.einsum("ij,ij->i", u, u)
            if np.min(gap) <= 1e-12:
                raise ValueError("Leverage too close to one for HC2 or HC3")
            v = v / (gap if kind == "HC2" else gap**2)
        pinv = scaled @ u.T
        return (pinv * v) @ pinv.T
    if kind == "cluster":
        kw = {} if cov_kwds is None else cov_kwds
        if "groups" not in kw:
            raise ValueError("cov_type='cluster' requires cov_kwds={'groups': ...}")
        groups = np.asarray(kw["groups"])
        if groups.ndim != 1 or len(groups) != n:
            raise ValueError("groups must be a 1D array with one value per row")
        _, codes = np.unique(groups, return_inverse=True)
        n_groups = int(codes.max()) + 1
        if n_groups < 2:
            raise ValueError("At least two clusters are required for cluster covariance")
        pinv = scaled @ u.T
        scores = pinv * e
        clustered = np.zeros((p, n_groups), dtype=float)
        np.add.at(clustered.T, codes, scores.T)
        cov = clustered @ clustered.T
        use_correction = kw.get("use_correction", True)
        df_correction = kw.get("df_correction", True)
        if use_correction:
            scale_c = n_groups / (n_groups - 1.)
            if df_correction:
                scale_c *= (n - 1.) / df
            cov *= scale_c
        return cov
    if kind == "HAC":
        kw = {} if cov_kwds is None else cov_kwds
        maxlags = kw.get("maxlags")
        if maxlags is None:
            maxlags = int(math.floor(4. * (n / 100.) ** (2. / 9.)))
        if not isinstance(maxlags, (int, np.integer)) or maxlags < 0:
            raise ValueError("maxlags must be a nonnegative integer")
        maxlags = min(int(maxlags), n - 1)
        pinv = scaled @ u.T
        scores = pinv * e
        cov = scores @ scores.T
        for lag in range(1, maxlags + 1):
            weight = 1. - lag / (maxlags + 1.)
            gamma = scores[:, lag:] @ scores[:, :-lag].T
            cov += weight * (gamma + gamma.T)
        if kw.get("use_correction", False):
            cov *= n / df
        return cov
    raise ValueError("cov_type must be nonrobust, HC0-HC3, cluster, or HAC")
