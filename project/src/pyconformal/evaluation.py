"""Evaluation of interval forecasts, as in the large-scale study of
conformal prediction for time-series forecasting.

Reference: Manokhin, Nurmatov, Sreenivas and Liang (2026). Conformal Prediction for
Time-Series Forecasting: A Large-Scale Empirical Study. Zenodo,
doi:10.5281/zenodo.24715782.

Contents:

* The protocol: :func:`rolling_origin_design` builds the lag matrix and the
  train/test split of a series; forecasts are one step ahead, issued in
  batches of :data:`BATCH` = 10 steps and revealed afterwards, at the eleven
  levels of :data:`ALPHAS`.
* The reference: :class:`SplitConformalReference`, split conformal
  prediction with the plain empirical quantile, on the same point model.
* Metrics per series: :func:`scales`, :func:`interval_metrics`,
  :func:`point_metrics` and :func:`distribution_metrics` (weighted interval
  score and quantile CRPS).
* The headline comparison: :func:`rcwis` (relative conformal weighted
  interval score) and :func:`pfva` (probabilistic forecast value added,
  ``1 - rcWIS``).

Failure rules (every method alike): a step with an actual and no forecast
is a miss and makes the series score infinite; an infinite bound gives an
infinite interval score; an inverted interval (lower above upper) is empty,
a miss of width zero; a declined level (NaN bound) is a miss for coverage
and, under the study's headline rule, scores like an infinite interval.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "ALPHAS",
    "BATCH",
    "FREQ",
    "frequency_params",
    "n_lags",
    "rolling_origin_design",
    "SplitConformalReference",
    "scales",
    "interval_metrics",
    "point_metrics",
    "distribution_metrics",
    "rcwis",
    "pfva",
    "size_stratified_coverage",
    "rolling_coverage",
    "reliability_curve",
    "pit_calibration",
    "worst_slab_coverage",
    "conditional_coverage_diagnostic",
]

#: Miscoverage levels of the eleven central intervals (98% to 10%).
ALPHAS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
#: Steps forecast before their outcomes are revealed.
BATCH = 10
MAX_HISTORY = 5000
MAX_WINDOWS = 20
MIN_TRAIN = 20

#: pandas frequency -> (prediction length, season length).
FREQ = {"A": (6, 1), "Y": (6, 1), "Q": (8, 4), "M": (12, 12), "MS": (12, 12), "W": (8, 52),
        "D": (30, 7), "B": (30, 5), "H": (48, 24), "h": (48, 24), "30T": (48, 48), "15T": (48, 96),
        "10T": (48, 144), "5T": (48, 288), "T": (48, 1440), "min": (48, 1440), "4S": (60, 1), "S": (60, 1),
        "N": (30, 1)}
_ALIAS = {"QE": "Q", "QS": "Q", "BQ": "Q", "BQE": "Q", "YE": "Y", "YS": "Y", "AS": "A", "BA": "A", "BY": "Y",
          "ME": "M", "BM": "M", "BME": "M", "BMS": "M", "MIN": "T", "H": "H", "D": "D", "W": "W", "B": "B", "S": "S"}


def frequency_params(freq: str) -> tuple[int, int]:
    """(prediction length, season length) for a pandas frequency string,
    old or new spelling (``"Q-DEC"``, ``"QE-DEC"``, ``"30T"``, ``"30min"``)."""
    import re

    f = str(freq)
    if f in FREQ:
        return FREQ[f]
    base = f.split("-")[0]
    if base in FREQ:
        return FREQ[base]
    m = re.fullmatch(r"(\d*)([A-Za-z]+)", base)
    if m:
        n, unit = m.group(1), m.group(2)
        unit = _ALIAS.get(unit.upper(), unit)
        if unit in ("T", "min") or unit.upper() == "MIN":
            unit = "T"
        key = (n if n not in ("", "1") else "") + unit
        if key in FREQ:
            return FREQ[key]
        if unit in FREQ and n in ("", "1"):
            return FREQ[unit]
        if unit == "T" and n:
            return (48, max(1, 1440 // int(n)))
        if unit == "H" and n:
            return (48, max(1, 24 // int(n)))
        if unit == "W" and n:
            return (8, max(1, 52 // int(n)))
        if unit == "S":
            return FREQ["S"]
    return (48, 24)


def n_lags(season: int) -> int:
    """Number of lag features: 24 without a season, else the season held in
    [7, 48]."""
    return 24 if season <= 1 else int(min(max(season, 7), 48))


def rolling_origin_design(y, freq: str | None = None, *, season: int | None = None, horizon: int | None = None):
    """Lag matrix and train/test split of one series, as in the study.

    The test part is the last tenth of the series, at least one prediction
    length and at most twenty; the history is capped at 5,000 rows; the
    features are the previous ``n_lags(season)`` values (fewer for short
    series).

    Returns
    -------
    dict with ``X_train``, ``y_train``, ``X_test``, ``y_test``, ``season``,
    ``horizon`` and ``lags``. ``None`` if the series is too short or
    constant (the study skips it).
    """
    if freq is not None:
        H, m = frequency_params(freq)
    else:
        H, m = 48, 24
    if season is not None:
        m = int(season)
    if horizon is not None:
        H = int(horizon)
    y = np.asarray(y, dtype=float).ravel()
    n = y.shape[0]
    if n == 0 or not np.all(np.isfinite(y)) or np.std(y) == 0:
        return None
    L = int(min(n_lags(m), max(2, n // 5)))
    T = int(min(max(H, round(0.1 * n)), MAX_WINDOWS * H))
    if n - T - L < MIN_TRAIN:
        T = int(max(1, min(T, n - L - MIN_TRAIN)))
        if n - T - L < MIN_TRAIN:
            return None
    h = int(min(MAX_HISTORY, n - T - L))
    yy = y[-(h + T + L):]
    X = np.column_stack([yy[L - k - 1 : len(yy) - k - 1] for k in range(L)])
    t = yy[L:]
    return {"X_train": X[:h], "y_train": t[:h], "X_test": X[h:], "y_test": t[h:],
            "season": m, "horizon": H, "lags": L}


class SplitConformalReference:
    """The reference method of the study: split conformal prediction.

    The point model is fitted on the first ``1 - cal_fraction`` of the
    training rows; the half-width at level ``alpha`` is the plain empirical
    quantile ``np.quantile(|calibration errors|, 1 - alpha)`` (linear
    interpolation). Static: nothing changes after ``fit``. The study used
    ``Ridge(alpha=1.0)`` from scikit-learn on the lag features.

    This is the reference of rcWIS, not the exact conformal method: the plain
    quantile has no finite-sample guarantee. For the guaranteed version use
    :class:`pyconformal.SplitConformalRegressor`.
    """

    def __init__(self, estimator, cal_fraction: float = 0.5):
        if not 0.0 < cal_fraction < 1.0:
            raise ValueError("cal_fraction must be in (0, 1).")
        self.estimator = estimator
        self.cal_fraction = float(cal_fraction)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        split = int(len(y) * (1 - self.cal_fraction))
        self.estimator.fit(X[:split], y[:split])
        self.residuals_ = np.abs(y[split:] - np.asarray(self.estimator.predict(X[split:]), dtype=float).ravel())
        return self

    def predict(self, X):
        return np.asarray(self.estimator.predict(np.asarray(X, dtype=float)), dtype=float).ravel()

    def predict_interval(self, X, alpha=ALPHAS):
        """Bounds of shape (n, 2, len(alphas)), or (n, 2) for one level (the
        layout of every ``predict_interval`` in pyconformal)."""
        p = self.predict(X)
        single = np.isscalar(alpha)
        al = [alpha] if single else list(alpha)
        out = np.empty((p.shape[0], 2, len(al)))
        for j, a in enumerate(al):
            q = float(np.quantile(self.residuals_, 1 - a))
            out[:, 0, j], out[:, 1, j] = p - q, p + q
        return out[:, :, 0] if single else out


# -------------------------------------------------------------- metrics


def scales(y_train, season: int = 1, observed=None) -> dict:
    """In-sample scales of the training part: mean absolute and mean squared
    one-step changes (``naive_*``) and changes over one season
    (``snaive_*``; the one-step ones when there is no season). A change
    counts only when both of its points were observed."""
    y = np.asarray(y_train, dtype=float)
    ob = np.ones(len(y), dtype=bool) if observed is None else np.asarray(observed, dtype=bool)

    def _sc(k):
        d = y[k:] - y[:-k]
        d = d[ob[k:] & ob[:-k]]
        return (float(np.mean(np.abs(d))), float(np.mean(d**2))) if len(d) else (math.nan, math.nan)

    out = {}
    out["naive_mae"], out["naive_mse"] = _sc(1) if len(y) > 1 else (math.nan, math.nan)
    if season > 1 and len(y) > season:
        out["snaive_mae"], out["snaive_mse"] = _sc(season)
        if not np.isfinite(out["snaive_mae"]):
            out["snaive_mae"], out["snaive_mse"] = out["naive_mae"], out["naive_mse"]
    else:
        out["snaive_mae"], out["snaive_mse"] = out["naive_mae"], out["naive_mse"]
    return out


def interval_metrics(y, lower, upper, alpha: float, scale: float | None = None) -> dict:
    """Metrics of one central interval over a series.

    ``coverage``; ``miss_below`` and ``miss_above``; mean ``width`` over
    finite intervals and ``width_median``; ``scaled_width`` and ``msis``
    (divided by ``scale``, the study uses ``snaive_mae``); ``winkler`` (the
    interval score); shares of infinite, inverted and missing intervals.
    Steps without an actual are left out."""
    y = np.asarray(y, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    if y.shape != lo.shape or y.shape != hi.shape:
        raise ValueError(
            f"y, lower, and upper must have identical shapes; got y={y.shape}, "
            f"lower={lo.shape}, upper={hi.shape}."
        )
    a = float(alpha)
    if not (math.isfinite(a) and 0.0 < a < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}.")
    ok = np.isfinite(y)
    yy, l, h = y[ok], lo[ok], hi[ok]
    nb = np.isnan(l) | np.isnan(h)
    below, above = (yy < l) & ~nb, (yy > h) & ~nb
    inv = (l > h) & ~nb
    with np.errstate(invalid="ignore"):
        w = np.where(nb, np.nan, np.where(np.isinf(l) | np.isinf(h), np.inf, np.maximum(h - l, 0.0)))
    fin = np.isfinite(w)
    with np.errstate(invalid="ignore"):
        wink = np.where(fin, w + (2 / a) * (l - yy) * below + (2 / a) * (yy - h) * above, np.inf)
    s = math.nan if scale is None else float(scale)
    return {
        "n": int(ok.sum()),
        "coverage": float(np.mean(~below & ~above & ~nb)) if ok.any() else math.nan,
        "miss_below": float(below.mean()) if ok.any() else math.nan,
        "miss_above": float(above.mean()) if ok.any() else math.nan,
        "width": float(w[fin].mean()) if fin.any() else math.inf,
        "width_median": float(np.median(w[~nb])) if (~nb).any() else math.nan,
        "scaled_width": float(w[fin].mean() / s) if fin.any() and s > 0 else math.nan,
        "share_infinite": float(np.mean(~fin & ~nb)) if ok.any() else math.nan,
        "share_inverted": float(inv.mean()) if ok.any() else math.nan,
        "share_nan": float(nb.mean()) if ok.any() else math.nan,
        "winkler": float(np.mean(wink)) if ok.any() else math.nan,
        "msis": float(np.mean(wink) / s) if (ok.any() and s > 0) else math.nan,
    }


def point_metrics(y, point, snaive_mae: float | None = None, snaive_mse: float | None = None) -> dict:
    """MAE, RMSE, bias, MASE, RMSSE (scaled by the in-sample seasonal-naive
    errors), sMAPE and MAPE. A step with an actual and no point forecast
    makes every error infinite."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(point, dtype=float)
    ok = np.isfinite(y) & np.isfinite(p)
    if (np.isfinite(y) & ~np.isfinite(p)).any():
        return {"mae": math.inf, "rmse": math.inf, "bias": math.nan, "mase": math.inf, "rmsse": math.inf,
                "smape": math.inf, "mape": math.inf}
    if not ok.any():
        return {"mae": math.nan, "rmse": math.nan, "bias": math.nan, "mase": math.nan, "rmsse": math.nan,
                "smape": math.nan, "mape": math.nan}
    e = (y - p)[ok]
    yy, pp = y[ok], p[ok]
    den = np.abs(yy) + np.abs(pp)
    s1 = math.nan if snaive_mae is None else float(snaive_mae)
    s2 = math.nan if snaive_mse is None else float(snaive_mse)
    with np.errstate(divide="ignore", invalid="ignore"):
        smape = float(np.mean(np.where(den > 0, 2 * np.abs(e) / den, 0.0)))
    return {
        "mae": float(np.mean(np.abs(e))),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "bias": float(np.mean(e)),
        "mase": float(np.mean(np.abs(e)) / s1) if s1 > 0 else math.nan,
        "rmsse": float(np.sqrt(np.mean(e**2) / s2)) if s2 > 0 else math.nan,
        "smape": smape,
        "mape": float(np.mean(np.abs(e[yy != 0] / yy[yy != 0]))) if (yy != 0).any() else math.nan,
    }


def distribution_metrics(y, point, lower, upper, alphas=ALPHAS, declined: str = "infinite") -> dict:
    """Weighted interval score and quantile CRPS of a series.

    ``lower`` and ``upper`` have shape (len(alphas), n). WIS (Bracher et al.
    2021) per step is ``(|y - m| / 2 + sum_k alpha_k / 2 * IS_k) / (K + 1/2)``
    with the point forecast as the median ``m``; ``crps_q`` is the mean
    pinball loss over the 2K bounds, times 2.

    Failure rules: a missing point or no interval at any level makes the
    series score infinite; so does an infinite bound. A declined level (NaN
    bound with other levels given) is infinite under ``declined="infinite"``
    (the study's headline rule), or left out of that step's score under
    ``declined="given"`` (its sensitivity rule)."""
    if declined not in ("infinite", "given"):
        raise ValueError("declined must be 'infinite' or 'given'.")
    y = np.asarray(y, dtype=float)
    p = np.asarray(point, dtype=float)
    LO = np.atleast_2d(np.asarray(lower, dtype=float))
    HI = np.atleast_2d(np.asarray(upper, dtype=float))
    fy = np.isfinite(y)
    n = y.shape[0]
    is_sum = np.zeros(n)
    pin = np.zeros(n)
    kq = np.zeros(n)
    lvl_nan = np.zeros(n)
    inf_steps = np.zeros(n, dtype=bool)
    for j, a in enumerate(alphas):
        lo, hi = LO[j], HI[j]
        nanb = np.isnan(lo) | np.isnan(hi)
        inf_steps |= fy & ~nanb & (np.isinf(lo) | np.isinf(hi))
        given = np.isfinite(lo) & np.isfinite(hi)
        lvl_nan += fy & nanb
        l, h = np.where(given, lo, 0.0), np.where(given, hi, 0.0)
        with np.errstate(invalid="ignore"):
            is_sum += given * (a / 2) * (np.maximum(h - l, 0.0) + (2 / a) * (l - y) * (y < l) + (2 / a) * (y - h) * (y > h))
            for q, b in ((a / 2, l), (1 - a / 2, h)):
                pin += given * np.maximum(q * (y - b), (q - 1) * (y - b))
        kq += given
    nanp = fy & np.isnan(p)
    inf_steps |= fy & np.isinf(p)
    nan_steps = nanp | (fy & (kq == 0) & ~inf_steps)
    valid = fy & np.isfinite(p) & (kq > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        wis = (np.abs(y - p) * 0.5 + is_sum) / (kq + 0.5)
        crps = pin / kq
    out = {
        "wis": float(np.mean(wis[valid])) if valid.any() else math.nan,
        "crps_q": float(np.mean(crps[valid])) if valid.any() else math.nan,
        "n_nan": int(nan_steps.sum()),
        "n_declined": int(lvl_nan[fy & ~nan_steps].sum()),
        "n_inf": int(inf_steps.sum()),
    }
    if nan_steps.any() or inf_steps.any() or (declined == "infinite" and out["n_declined"] > 0):
        out["wis"] = math.inf
        out["crps_q"] = math.inf
    return out


def _log_ratio(E, b, lo_c, hi_c):
    """Log of the clipped ratio method / reference, with the study's rules for
    zero and non-finite scores."""
    E = np.asarray(E, dtype=float)
    b = np.asarray(b, dtype=float)
    fm, fb = np.isfinite(E), np.isfinite(b)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = E / b
    r = np.where(fm & fb & (b > 0), r, np.nan)
    r = np.where(fm & fb & (b == 0) & (E == 0), 1.0, r)
    r = np.where(fm & fb & (b == 0) & (E > 0), hi_c, r)
    r = np.where(~fm & fb, hi_c, r)
    r = np.where(fm & ~fb, lo_c, r)
    r = np.where(~fm & ~fb, 1.0, r)
    return np.log(np.clip(r, lo_c, hi_c))


def rcwis(scores, reference, groups=None, clip=(0.01, 100.0), min_units: int = 10, n_boot: int = 1000,
          random_state=20261130) -> dict:
    """Relative conformal weighted interval score (rcWIS).

    ``scores`` and ``reference`` give one mean WIS per unit (a unit is a
    dataset, or a single series), for the method and for split conformal
    prediction on the same series and steps. A non-finite unit score is a
    failure. Per unit the ratio method / reference is clipped to ``clip``: a
    failed method takes the upper clip, a failed reference the lower one,
    both failing (or both zero) gives 1, and a positive score against a zero
    reference gives the upper clip.

    Log ratios are averaged within each group (``groups``: one label per
    unit, e.g. the collection of sources; one group if None) and the group
    means combined with weights proportional to ``min(units in group,
    min_units)``, so groups with at least ``min_units`` units weigh equally.
    The 95% interval is a percentile bootstrap over units within groups.

    Returns ``rcwis``, ``lo95``, ``hi95``, ``pfva`` (``1 - rcwis``),
    ``share_better`` (units with a ratio below one) and the per-unit
    ``ratios``.
    """
    s = np.asarray(scores, dtype=float)
    r = np.asarray(reference, dtype=float)
    if s.shape != r.shape or s.ndim != 1 or s.size == 0:
        raise ValueError("scores and reference must be 1-D arrays of the same length.")
    lo_c, hi_c = float(clip[0]), float(clip[1])
    L = _log_ratio(s, r, lo_c, hi_c)
    labels = np.zeros(s.size, dtype=int) if groups is None else np.asarray(groups)
    cs = sorted(set(labels.tolist()))
    idx = [np.flatnonzero(labels == c) for c in cs]
    w = np.array([min(ix.size, int(min_units)) for ix in idx], dtype=float)
    w /= w.sum()
    point = float(np.exp(np.dot(w, [np.nanmean(L[ix]) for ix in idx])))
    rng = np.random.default_rng(random_state)
    boots = np.empty(int(n_boot))
    for b in range(int(n_boot)):
        boots[b] = np.dot(w, [L[rng.choice(ix, ix.size)].mean() for ix in idx])
    lo, hi = (np.exp(np.percentile(boots, [2.5, 97.5])) if n_boot > 0 else (math.nan, math.nan))
    return {"rcwis": point, "lo95": float(lo), "hi95": float(hi), "pfva": 1.0 - point,
            "share_better": float(np.mean(L < 0)), "ratios": np.exp(L)}


def pfva(rcwis_value: float) -> float:
    """Probabilistic forecast value added: ``1 - rcWIS``."""
    return 1.0 - float(rcwis_value)


# ----------------------------------------------------------- diagnostics


def size_stratified_coverage(covered, sizes, n_bins: int = 5) -> dict:
    """Size-stratified coverage (SSC; Angelopoulos et al. 2021) across
    quantile bins of interval width or prediction-set size.

    Marginal coverage can hide severe under-coverage on narrow or wide sets.
    ``worst`` is the minimum empirical coverage across non-empty size bins
    (closer to ``1 - alpha`` indicates stronger conditional adaptivity).

    Parameters
    ----------
    covered : array-like of bool, shape (n,)
        Whether each sample was covered.
    sizes : array-like of float, shape (n,)
        Interval width or prediction-set size per sample.
    n_bins : int, default=5
        Number of quantile bins.

    Returns
    -------
    dict with ``worst``, ``marginal``, ``bin_coverage``, ``bin_counts`` and
    ``bin_edges``.
    """
    cov = np.asarray(covered, dtype=float).ravel()
    sz = np.asarray(sizes, dtype=float).ravel()
    if cov.shape != sz.shape or cov.size == 0:
        raise ValueError("covered and sizes must be non-empty 1-D arrays of the same length.")
    if int(n_bins) < 1:
        raise ValueError("n_bins must be at least 1.")
    ok = np.isfinite(cov) & np.isfinite(sz)
    if not np.any(ok):
        return {
            "worst": math.nan,
            "marginal": math.nan,
            "bin_coverage": np.empty(0),
            "bin_counts": np.empty(0, dtype=int),
            "bin_edges": np.empty(0),
        }
    cov, sz = cov[ok], sz[ok]
    edges = np.unique(np.quantile(sz, np.linspace(0.0, 1.0, int(n_bins) + 1)))
    if edges.size < 2:
        c = float(np.mean(cov))
        return {
            "worst": c,
            "marginal": c,
            "bin_coverage": np.array([c]),
            "bin_counts": np.array([cov.size], dtype=int),
            "bin_edges": np.array([edges[0], edges[0]]),
        }
    # Assign samples to bins [edges[j], edges[j+1]), closing the last bin on the right.
    idx = np.clip(np.searchsorted(edges[1:-1], sz, side="right"), 0, edges.size - 2)
    k = edges.size - 1
    counts = np.bincount(idx, minlength=k)
    sums = np.bincount(idx, weights=cov, minlength=k)
    with np.errstate(divide="ignore", invalid="ignore"):
        bc = np.where(counts > 0, sums / counts, np.nan)
    non_empty = counts > 0
    return {
        "worst": float(np.min(bc[non_empty])) if non_empty.any() else math.nan,
        "marginal": float(np.mean(cov)),
        "bin_coverage": bc,
        "bin_counts": counts,
        "bin_edges": edges,
    }


def rolling_coverage(covered, window: int = 50, *, min_periods: int | None = None) -> np.ndarray:
    """Rolling empirical coverage over a time-series stream.

    Returns an array of shape ``(T,)`` whose entry ``t`` is the mean of
    ``covered[max(0, t - window + 1) : t + 1]`` (``nan`` while fewer than
    ``min_periods`` observations are available; defaults to ``window``).
    """
    cov = np.asarray(covered, dtype=float).ravel()
    w = int(window)
    if w < 1:
        raise ValueError("window must be a positive integer.")
    mp = w if min_periods is None else int(min_periods)
    if mp < 1 or mp > w:
        raise ValueError("min_periods must be between 1 and window.")
    n = cov.size
    if n == 0:
        return np.empty(0, dtype=float)
    valid = np.isfinite(cov)
    cs_val = np.concatenate([[0.0], np.cumsum(np.where(valid, cov, 0.0))])
    cs_cnt = np.concatenate([[0], np.cumsum(valid.astype(np.int64))])
    ends = np.arange(1, n + 1)
    starts = np.maximum(0, ends - w)
    cnt = cs_cnt[ends] - cs_cnt[starts]
    tot = cs_val[ends] - cs_val[starts]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(cnt >= mp, tot / cnt, np.nan)
    return out


def reliability_curve(y_true, proba, n_bins: int = 10, *, strategy: str = "uniform") -> dict:
    """Calibration reliability curve, ECE and MCE for binary probabilities.

    Parameters
    ----------
    y_true : array-like of {0, 1}, shape (n,)
    proba : array-like of float in [0, 1], shape (n,)
    n_bins : int, default=10
    strategy : {"uniform", "quantile"}, default="uniform"

    Returns
    -------
    dict with ``bin_mean_proba``, ``bin_accuracy``, ``bin_counts``,
    ``bin_edges``, ``ece`` (expected calibration error) and ``mce``
    (maximum calibration error).
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.asarray(proba, dtype=float).ravel()
    if y.shape != p.shape or y.size == 0:
        raise ValueError("y_true and proba must be non-empty 1-D arrays of the same length.")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(p))):
        raise ValueError("y_true and proba must be finite.")
    if np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("proba must lie in [0, 1].")
    nb = int(n_bins)
    if nb < 1:
        raise ValueError("n_bins must be at least 1.")
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, nb + 1)
    elif strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, nb + 1)))
        if edges.size < 2:
            edges = np.array([0.0, 1.0])
    else:
        raise ValueError("strategy must be 'uniform' or 'quantile'.")
    k = edges.size - 1
    idx = np.clip(np.searchsorted(edges[1:-1], p, side="right"), 0, k - 1)
    counts = np.bincount(idx, minlength=k)
    p_sum = np.bincount(idx, weights=p, minlength=k)
    y_sum = np.bincount(idx, weights=y, minlength=k)
    non_empty = counts > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        mp = np.where(non_empty, p_sum / counts, np.nan)
        acc = np.where(non_empty, y_sum / counts, np.nan)
    gaps = np.abs(acc[non_empty] - mp[non_empty])
    ece = float(np.sum(counts[non_empty] * gaps) / y.size) if non_empty.any() else math.nan
    mce = float(np.max(gaps)) if non_empty.any() else math.nan
    return {
        "bin_mean_proba": mp,
        "bin_accuracy": acc,
        "bin_counts": counts,
        "bin_edges": edges,
        "ece": ece,
        "mce": mce,
    }


def pit_calibration(pit_values, n_bins: int = 10) -> dict:
    """Uniformity diagnostic for probability integral transform (PIT) values
    from :meth:`pyconformal.ConformalPredictiveSystem.predict_cdf`.

    Under exchangeability and randomised ``tau ~ Uniform(0, 1)``, PIT values
    are Uniform(0, 1), so ``bin_density`` should be near 1 and ``ks_stat``
    (the exact one-sample Kolmogorov-Smirnov distance to Uniform(0, 1))
    should be small.
    """
    u = np.asarray(pit_values, dtype=float).ravel()
    u = u[np.isfinite(u)]
    if u.size == 0:
        raise ValueError("pit_values contains no finite values.")
    if np.any(u < 0.0) or np.any(u > 1.0):
        raise ValueError("pit_values must lie in [0, 1].")
    nb = int(n_bins)
    if nb < 1:
        raise ValueError("n_bins must be at least 1.")
    counts, edges = np.histogram(u, bins=np.linspace(0.0, 1.0, nb + 1))
    density = counts / (u.size * np.diff(edges))
    s = np.sort(u)
    n = s.size
    ecdf_hi = np.arange(1, n + 1, dtype=float) / n
    ecdf_lo = np.arange(0, n, dtype=float) / n
    ks = float(max(np.max(np.abs(ecdf_hi - s)), np.max(np.abs(s - ecdf_lo))))
    return {
        "bin_density": density,
        "bin_counts": counts,
        "bin_edges": edges,
        "ks_stat": ks,
    }


def worst_slab_coverage(
    X,
    covered,
    delta: float = 0.2,
    n_directions: int = 250,
    random_state=0,
) -> dict:
    """Worst-Slab Coverage (WSC; Cauchois, Gupta and Duchi, JMLR 2021).

    Searches random unit directions ``v`` in feature space for the slab
    ``{x : a <= v^T x <= b}`` containing at least fraction ``delta`` of the
    test points with the lowest empirical coverage. Uses a 25%/75% split
    (finding the worst slab on the first quarter and evaluating unbiased
    coverage on the remaining three quarters) so the reported ``wsc`` is not
    artificially depressed by multiple-testing selection bias.

    Parameters
    ----------
    X : array-like of shape (n, d) or (n,)
    covered : array-like of bool, shape (n,)
    delta : float, default=0.2
        Minimum slab mass fraction in ``(0, 1]``.
    n_directions : int, default=250
        Number of random unit vectors drawn on the sphere.
    random_state : int or np.random.Generator, default=0

    Returns
    -------
    dict with ``wsc`` (unbiased evaluation-split slab coverage),
    ``search_wsc`` (in-sample worst slab coverage on the search split),
    ``marginal`` (overall coverage), ``slab_fraction``, ``direction``,
    and ``bounds`` ``(a, b)``.
    """
    Xa = np.asarray(X, dtype=float)
    if Xa.ndim == 1:
        Xa = Xa[:, None]
    cov_raw = np.asarray(covered)
    if cov_raw.dtype == np.bool_:
        cov = cov_raw.astype(float).ravel()
    else:
        cov = np.asarray(cov_raw, dtype=float).ravel()
        if not np.all(np.isfinite(cov)) or not np.all((cov == 0.0) | (cov == 1.0)):
            raise ValueError("covered must contain only binary 0/1 (or boolean) indicators.")
    if Xa.ndim != 2 or Xa.shape[0] != cov.size or cov.size < 4:
        raise ValueError("X and covered must match with at least 4 samples.")
    if not np.all(np.isfinite(Xa)):
        raise ValueError("X must contain only finite values.")
    if not (0.0 < float(delta) <= 1.0):
        raise ValueError("delta must lie in (0, 1].")
    if int(n_directions) < 1:
        raise ValueError("n_directions must be at least 1.")

    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    n, d = Xa.shape
    # Standardize features so random directions explore all scales evenly
    sd = Xa.std(axis=0)
    Xs = (Xa - Xa.mean(axis=0)) / np.where(sd > 1e-12, sd, 1.0)
    perm = rng.permutation(n)
    n_search = max(2, min(n - 2, n // 4))
    X_s, c_s = Xs[perm[:n_search]], cov[perm[:n_search]]
    X_e, c_e = Xs[perm[n_search:]], cov[perm[n_search:]]

    dirs = rng.standard_normal((int(n_directions), d))
    norms = np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
    dirs = dirs / norms

    min_m = max(1, int(math.ceil(float(delta) * n_search)))
    best_cov = math.inf
    best_v = dirs[0]
    best_ab = (-math.inf, math.inf)

    # Single BLAS GEMM for all projections; group equal projections so ties are never
    # split by inclusive bounds [a, b], and search ALL admissible slabs of size >= min_m.
    projs = dirs @ X_s.T
    for k in range(dirs.shape[0]):
        proj = projs[k]
        order = np.argsort(proj, kind="mergesort")
        sp = proj[order]
        sc = c_s[order]
        # Group identical projection values into indivisible blocks
        edges = np.flatnonzero(np.concatenate(([True], sp[1:] != sp[:-1], [True])))
        vals = sp[edges[:-1]]
        counts = np.diff(edges)
        sums = np.add.reduceat(sc, edges[:-1])
        G = vals.size
        pref_m = np.empty(G + 1, dtype=np.int64)
        pref_s = np.empty(G + 1, dtype=float)
        pref_m[0] = 0
        pref_s[0] = 0.0
        np.cumsum(counts, out=pref_m[1:])
        np.cumsum(sums, out=pref_s[1:])

        if G <= 128:
            # Exact vectorized scan over all admissible (i, j) pairs with pref_m[j] - pref_m[i] >= min_m
            dm = pref_m[None, 1:] - pref_m[:-1, None]
            valid = dm >= min_m
            if not np.any(valid):
                continue
            ds = pref_s[None, 1:] - pref_s[:-1, None]
            rates = np.where(valid, ds / np.maximum(dm, 1), math.inf)
            flat_idx = int(np.argmin(rates))
            gi, gj_off = divmod(flat_idx, G)
            val = float(rates[gi, gj_off])
            if val < best_cov:
                best_cov = val
                best_v = dirs[k]
                best_ab = (float(vals[gi]), float(vals[gj_off]))
        else:
            # Exact O(G log(1/eps)) minimum-average slab search with total count >= min_m
            lo_mu, hi_mu = 0.0, 1.0
            best_pair = (0, G - 1)
            for _ in range(22):
                mid = 0.5 * (lo_mu + hi_mu)
                adj = pref_s - mid * pref_m
                max_pref = -math.inf
                max_i = 0
                p = 0
                found = False
                found_pair = best_pair
                for j in range(1, G + 1):
                    while p < j and (pref_m[j] - pref_m[p]) >= min_m:
                        if adj[p] > max_pref:
                            max_pref = adj[p]
                            max_i = p
                        p += 1
                    if p > 0 and adj[j] - max_pref <= 1e-12:
                        found = True
                        found_pair = (max_i, j - 1)
                        break
                if found:
                    hi_mu = mid
                    best_pair = found_pair
                else:
                    lo_mu = mid
            gi, gj = best_pair
            val = float((pref_s[gj + 1] - pref_s[gi]) / (pref_m[gj + 1] - pref_m[gi]))
            if val < best_cov:
                best_cov = val
                best_v = dirs[k]
                best_ab = (float(vals[gi]), float(vals[gj]))

    proj_e = X_e @ best_v
    in_slab = (proj_e >= best_ab[0]) & (proj_e <= best_ab[1])
    eval_wsc = float(np.mean(c_e[in_slab])) if np.any(in_slab) else math.nan
    return {
        "wsc": eval_wsc,
        "search_wsc": best_cov,
        "marginal": float(np.mean(cov)),
        "slab_fraction": float(np.mean(in_slab)),
        "direction": best_v,
        "bounds": best_ab,
    }


def conditional_coverage_diagnostic(
    X,
    covered,
    alpha: float = 0.1,
    *,
    n_folds: int = 5,
    n_estimators: int = 40,
    max_depth: int = 6,
    random_state=0,
) -> dict:
    """Classifier-based conditional coverage diagnostic (Braun et al., ICML 2026).

    Fits out-of-fold :class:`pyconformal.point_models.ExtraTrees` models to
    predict ``p_hat(x) = P(covered | X = x)`` (zero external dependencies)
    and reports:

    * ``ert``: Excess Risk of Target Coverage (mean squared deviation
      ``mean((p_hat - (1 - alpha))^2)`` minus constant-baseline noise floor,
      clipped at 0; near 0 indicates strong conditional coverage).
    * ``mae_gap``: mean absolute conditional miscoverage
      ``mean(|p_hat - (1 - alpha)|)``.
    * ``worst_decile``: mean empirical coverage on the 10% of samples with
      the lowest predicted coverage probability.
    * ``brier_gain``: Brier score improvement over predicting constant
      ``1 - alpha`` (positive means ``X`` predicts where coverage fails).
    """
    from pyconformal.point_models import ExtraTrees

    Xa = np.asarray(X, dtype=float)
    if Xa.ndim == 1:
        Xa = Xa[:, None]
    cov = np.asarray(covered, dtype=float).ravel()
    if Xa.ndim != 2 or Xa.shape[0] != cov.size or cov.size < 10:
        raise ValueError("X and covered must match with at least 10 samples.")
    target = 1.0 - float(alpha)
    if not (0.0 < target < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1).")
    nf = int(n_folds)
    if nf < 2 or nf > cov.size:
        raise ValueError("n_folds must be between 2 and len(covered).")

    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    n = cov.size
    perm = rng.permutation(n)
    folds = np.array_split(perm, nf)
    oof = np.empty(n, dtype=float)
    for k, val_idx in enumerate(folds):
        tr_idx = np.concatenate([folds[j] for j in range(nf) if j != k])
        m = ExtraTrees(
            n_estimators=int(n_estimators),
            max_depth=int(max_depth),
            random_state=int(rng.integers(0, 2**31 - 1)),
        ).fit(Xa[tr_idx], cov[tr_idx])
        oof[val_idx] = np.clip(m.predict(Xa[val_idx]), 0.0, 1.0)

    brier_const = float(np.mean((cov - target) ** 2))
    brier_model = float(np.mean((cov - oof) ** 2))
    brier_gain = brier_const - brier_model
    k10 = max(1, n // 10)
    worst_idx = np.argsort(oof, kind="mergesort")[:k10]
    return {
        "ert": max(0.0, brier_gain),
        "brier_gain": brier_gain,
        "mae_gap": float(np.mean(np.abs(oof - target))),
        "worst_decile": float(np.mean(cov[worst_idx])),
        "marginal": float(np.mean(cov)),
        "predicted_coverage": oof,
    }
