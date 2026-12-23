"""Fixed-effects panel regression and staggered event-study difference-in-differences."""
from fractions import Fraction
import math
import numpy as np

from ._common import (
    check_alpha,
    chi2_sf,
    covariance,
    critical,
    decompose,
    f_sf,
    matrix,
    p_two_sided,
    vector,
)
from ._results import WaldTestResult


def _encode_ids(values, n, name):
    arr = np.asarray(values)
    if arr.ndim != 1 or len(arr) != n:
        raise ValueError(f"{name} must be a 1D array with one value per row")
    uniq, codes = np.unique(arr, return_inverse=True)
    return uniq, codes


def _count_components(e_codes, n_e, t_codes, n_t):
    """Count connected components in the bipartite entity-time graph via union-find."""
    parent = list(range(n_e + n_t))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for e, t in zip(e_codes.tolist(), t_codes.tolist()):
        ra = find(e)
        rb = find(n_e + t)
        if ra != rb:
            parent[ra] = rb
    return len({find(i) for i in range(n_e + n_t)})


def _demean_one_way(mat, codes, n_groups):
    counts = np.bincount(codes, minlength=n_groups).astype(float)
    sums = np.zeros((n_groups, mat.shape[1]), dtype=float)
    np.add.at(sums, codes, mat)
    means = sums / np.maximum(counts[:, None], 1.)
    return mat - means[codes]


def _demean_two_way(mat, e_codes, n_e, t_codes, n_t, tol=1e-12, maxiter=500):
    """Exact two-way within projection via alternating group demeaning."""
    e_counts = np.maximum(np.bincount(e_codes, minlength=n_e).astype(float), 1.)[:, None]
    t_counts = np.maximum(np.bincount(t_codes, minlength=n_t).astype(float), 1.)[:, None]
    work = mat.copy()
    e_sums = np.empty((n_e, mat.shape[1]), dtype=float)
    t_sums = np.empty((n_t, mat.shape[1]), dtype=float)
    scale = max(float(np.max(np.abs(mat))), 1.)
    for _ in range(maxiter):
        e_sums.fill(0.)
        np.add.at(e_sums, e_codes, work)
        e_means = e_sums / e_counts
        work -= e_means[e_codes]

        t_sums.fill(0.)
        np.add.at(t_sums, t_codes, work)
        t_means = t_sums / t_counts
        work -= t_means[t_codes]
        if max(float(np.max(np.abs(e_means))), float(np.max(np.abs(t_means)))) <= tol * scale:
            break
    return work


def _recover_fixed_effects(resid_raw, e_codes, n_e, t_codes, n_t, entity_effects, time_effects):
    """Recover entity and/or time fixed effects satisfying resid_raw ≈ alpha_i + gamma_t."""
    alpha = np.zeros(n_e, dtype=float)
    gamma = np.zeros(n_t, dtype=float) if t_codes is not None else None
    if entity_effects and not time_effects:
        counts = np.maximum(np.bincount(e_codes, minlength=n_e).astype(float), 1.)
        sums = np.bincount(e_codes, weights=resid_raw, minlength=n_e)
        return sums / counts, None
    if time_effects and not entity_effects:
        counts = np.maximum(np.bincount(t_codes, minlength=n_t).astype(float), 1.)
        sums = np.bincount(t_codes, weights=resid_raw, minlength=n_t)
        return None, sums / counts
    # Two-way Gauss-Seidel (normalize mean(gamma) = 0).
    e_counts = np.maximum(np.bincount(e_codes, minlength=n_e).astype(float), 1.)
    t_counts = np.maximum(np.bincount(t_codes, minlength=n_t).astype(float), 1.)
    scale = max(float(np.max(np.abs(resid_raw))), 1.)
    for _ in range(500):
        prev_a = alpha.copy()
        r_e = resid_raw - gamma[t_codes]
        alpha = np.bincount(e_codes, weights=r_e, minlength=n_e) / e_counts
        r_t = resid_raw - alpha[e_codes]
        gamma = np.bincount(t_codes, weights=r_t, minlength=n_t) / t_counts
        shift = float(np.mean(gamma))
        gamma -= shift
        alpha += shift
        if float(np.max(np.abs(alpha - prev_a))) <= 1e-12 * scale:
            break
    return alpha, gamma


class PanelCalibrated:
    """Split-conformal prediction intervals for PanelOLS."""
    def __init__(self, fit, exog, endog, entity=None, time=None):
        self._fit = fit
        mu = fit.predict(exog, entity=entity, time=time)
        y = vector(endog, len(mu))
        scores = np.abs(y - mu)
        self._scores = np.sort(scores)
        self._scores.setflags(write=False)

    def quantile(self, alpha=.1):
        check_alpha(alpha)
        k = math.ceil((len(self._scores) + 1) * (1 - Fraction(str(alpha))))
        return float(self._scores[k - 1]) if k <= len(self._scores) else math.inf

    def predict_interval(self, exog, alpha=.1, *, entity=None, time=None):
        mu = self._fit.predict(exog, entity=entity, time=time)
        q = self.quantile(alpha)
        return np.column_stack((mu - q, mu + q))


class PanelResults:
    """Fixed-effects panel regression results with cluster SEs and calibration."""
    def __init__(self, model, params, cov, scale, cov_type, use_t, df_resid, df_resid_cov,
                 rsquared_within, entity_fe, time_fe):
        self.model = model
        self.params = params
        self._cov = cov
        self.scale = float(scale)
        self.cov_type = cov_type
        self.use_t = bool(use_t)
        self.nobs = len(model.endog)
        self.df_resid = int(df_resid)
        self._df_resid_cov = int(df_resid_cov)
        self.rsquared_within = float(rsquared_within)
        self.entity_effects_ = entity_fe
        self.time_effects_ = time_fe
        self.bse = np.sqrt(np.maximum(np.diag(cov), 0.))
        self.fittedvalues = self.predict(model.exog, entity=model.entity, time=model.time)
        self.resid = model.endog - self.fittedvalues
        self.converged = True
        for arr in (self.params, self._cov, self.bse, self.fittedvalues, self.resid):
            arr.setflags(write=False)

    @property
    def tvalues(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.params / self.bse

    @property
    def pvalues(self):
        df = self._df_resid_cov if self.use_t else None
        return np.array([p_two_sided(float(t), df) if not np.isnan(t) else math.nan
                         for t in self.tvalues])

    def cov_params(self):
        return self._cov.copy()

    def conf_int(self, alpha=.05):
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
        chi2 = max(0., float(diff @ np.linalg.solve(rcov, diff)))
        fval = chi2 / len(diff)
        return WaldTestResult(fval, f_sf(fval, len(diff), self._df_resid_cov),
                              len(diff), self._df_resid_cov, use_f=True)

    @property
    def fvalue(self):
        return self.f_test(np.eye(len(self.params))).fvalue

    @property
    def f_pvalue(self):
        return self.f_test(np.eye(len(self.params))).pvalue

    def predict(self, exog=None, *, entity=None, time=None):
        x = self.model.exog if exog is None else matrix(exog, len(self.params))
        pred = x @ self.params
        if self.entity_effects_ is not None:
            if entity is None:
                pred = pred + float(np.mean(list(self.entity_effects_.values())))
            else:
                ent = np.asarray(entity)
                if len(ent) != len(x):
                    raise ValueError("entity must have one value per row")
                mean_e = float(np.mean(list(self.entity_effects_.values())))
                pred = pred + np.array([self.entity_effects_.get(k, mean_e) for k in ent], dtype=float)
        if self.time_effects_ is not None:
            if time is None:
                pred = pred + float(np.mean(list(self.time_effects_.values())))
            else:
                tm = np.asarray(time)
                if len(tm) != len(x):
                    raise ValueError("time must have one value per row")
                mean_t = float(np.mean(list(self.time_effects_.values())))
                pred = pred + np.array([self.time_effects_.get(k, mean_t) for k in tm], dtype=float)
        return pred

    def calibrate(self, exog, endog, *, entity=None, time=None):
        """Hold out exchangeable panel rows (or entities) for split-conformal intervals."""
        return PanelCalibrated(self, exog, endog, entity=entity, time=time)

    def summary(self, alpha=.05):
        rows = [f"PanelOLS   n={self.nobs}   df_resid={self.df_resid}   "
                f"R2_within={self.rsquared_within:.4f}   covariance={self.cov_type}",
                "column        coef     std err     p-value       lower       upper"]
        for i, (b, se, p, (lo, hi)) in enumerate(zip(self.params, self.bse, self.pvalues, self.conf_int(alpha))):
            rows.append(f"{i:>6} {b:11.5g} {se:11.5g} {p:11.5g} {lo:11.5g} {hi:11.5g}")
        return "\n".join(rows)


class PanelOLS:
    """One-way or two-way fixed-effects linear panel regression."""
    def __init__(self, endog, exog, entity, time=None, *, entity_effects=True, time_effects=False):
        if not entity_effects and not time_effects:
            raise ValueError("Enable entity_effects and/or time_effects (or use OLS)")
        self.exog = matrix(exog).copy()
        self.endog = vector(endog, len(self.exog)).copy()
        self.entity_effects = bool(entity_effects)
        self.time_effects = bool(time_effects)
        self.entity = np.asarray(entity).copy()
        if self.entity.ndim != 1 or len(self.entity) != len(self.endog):
            raise ValueError("entity must be a 1D array with one value per row")
        if time is None:
            if self.time_effects:
                raise ValueError("time must be provided when time_effects=True")
            self.time = None
        else:
            self.time = np.asarray(time).copy()
            if self.time.ndim != 1 or len(self.time) != len(self.endog):
                raise ValueError("time must be a 1D array with one value per row")
        self.exog.setflags(write=False)
        self.endog.setflags(write=False)

    def fit(self, cov_type="cluster", cov_kwds=None, use_t=None):
        n, p = self.exog.shape
        e_uniq, e_codes = _encode_ids(self.entity, n, "entity")
        n_e = len(e_uniq)
        t_uniq, t_codes, n_t = None, None, 0
        if self.time is not None:
            t_uniq, t_codes = _encode_ids(self.time, n, "time")
            n_t = len(t_uniq)

        yx = np.column_stack((self.endog, self.exog))
        if self.entity_effects and self.time_effects:
            yx_dm = _demean_two_way(yx, e_codes, n_e, t_codes, n_t)
            df_absorbed = n_e + n_t - _count_components(e_codes, n_e, t_codes, n_t)
        elif self.entity_effects:
            yx_dm = _demean_one_way(yx, e_codes, n_e)
            df_absorbed = n_e
        else:
            yx_dm = _demean_one_way(yx, t_codes, n_t)
            df_absorbed = n_t

        y_dm, x_dm = yx_dm[:, 0], yx_dm[:, 1:]
        df_resid = n - p - df_absorbed
        if df_resid <= 0:
            raise ValueError("No residual degrees of freedom after absorbing fixed effects")
        u, scaled = decompose(x_dm)
        params = scaled @ (u.T @ y_dm)
        resid_dm = y_dm - x_dm @ params
        ssr = float(resid_dm @ resid_dm)
        sst = float(y_dm @ y_dm)
        r2_within = 1. - ssr / sst if sst > 0 else math.nan
        scale = ssr / df_resid

        kw = {} if cov_kwds is None else dict(cov_kwds)
        if cov_type == "cluster" and "groups" not in kw:
            kw["groups"] = self.entity
        cov = covariance(u, scaled, resid_dm, scale, cov_type, kw, df_resid=df_resid)
        if cov_type == "cluster":
            df_cov = int(np.unique(np.asarray(kw["groups"])).size) - 1
        else:
            df_cov = df_resid
        eff_use_t = (cov_type in ("nonrobust", "cluster")) if use_t is None else bool(use_t)

        resid_raw = self.endog - self.exog @ params
        alpha, gamma = _recover_fixed_effects(
            resid_raw, e_codes, n_e, t_codes, n_t, self.entity_effects, self.time_effects
        )
        e_map = None if alpha is None else dict(zip(e_uniq.tolist(), alpha.tolist()))
        t_map = None if gamma is None else dict(zip(t_uniq.tolist(), gamma.tolist()))
        return PanelResults(
            self, params, cov, scale, cov_type, eff_use_t, df_resid, df_cov,
            r2_within, e_map, t_map,
        )


class EventStudyResults:
    """Dynamic event-study DiD estimates, cluster-robust SEs and pre-trend F-test."""
    def __init__(self, model, estimator, event_times, event_params, event_cov,
                 att, att_se, df_resid, df_clusters, pre_idx):
        self.model = model
        self.estimator = estimator
        self.event_times = np.asarray(event_times, dtype=int)
        self.event_params = np.asarray(event_params, dtype=float)
        self._event_cov = np.asarray(event_cov, dtype=float)
        self.event_bse = np.sqrt(np.maximum(np.diag(self._event_cov), 0.))
        self.att = float(att)
        self.att_se = float(att_se)
        self.df_resid = int(df_resid)
        self.df_clusters = int(df_clusters)
        self._pre_idx = np.asarray(pre_idx, dtype=int)
        self.att_pvalue = (p_two_sided(self.att / self.att_se, self.df_clusters)
                           if self.att_se > 0 else math.nan)
        for arr in (self.event_times, self.event_params, self._event_cov, self.event_bse):
            arr.setflags(write=False)

    @property
    def event_tvalues(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.event_params / self.event_bse

    @property
    def event_pvalues(self):
        return np.array([p_two_sided(float(t), self.df_clusters) if not np.isnan(t) else math.nan
                         for t in self.event_tvalues])

    def event_conf_int(self, alpha=.05):
        q = critical(check_alpha(alpha), self.df_clusters)
        return np.column_stack((self.event_params - q * self.event_bse,
                                self.event_params + q * self.event_bse))

    def event_cov_params(self):
        return self._event_cov.copy()

    def pretrend_test(self, use_f=True):
        """Joint Wald/F test that all pre-treatment event-study leads equal zero."""
        if len(self._pre_idx) == 0:
            raise ValueError("No pre-treatment lead periods available to test")
        b_pre = self.event_params[self._pre_idx]
        v_pre = self._event_cov[np.ix_(self._pre_idx, self._pre_idx)]
        chi2 = max(0., float(b_pre @ np.linalg.solve(v_pre, b_pre)))
        q_num = len(self._pre_idx)
        if use_f:
            fval = chi2 / q_num
            return WaldTestResult(fval, f_sf(fval, q_num, self.df_clusters),
                                  q_num, self.df_clusters, use_f=True)
        return WaldTestResult(chi2, chi2_sf(chi2, q_num), q_num, None, use_f=False)

    def summary(self, alpha=.05):
        rows = [f"EventStudyDiD ({self.estimator})   ATT={self.att:.5g} (SE={self.att_se:.5g}, p={self.att_pvalue:.4g})",
                " event        coef     std err     p-value       lower       upper"]
        for k, b, se, p, (lo, hi) in zip(
            self.event_times, self.event_params, self.event_bse, self.event_pvalues, self.event_conf_int(alpha)
        ):
            rows.append(f"{k:>6d} {b:11.5g} {se:11.5g} {p:11.5g} {lo:11.5g} {hi:11.5g}")
        return "\n".join(rows)


class EventStudyDiD:
    """Staggered difference-in-differences with TWFE or Sun-Abraham IW estimation."""
    def __init__(self, endog, entity, time, first_treat, *, exog=None,
                 ref_period=-1, estimator="sun_abraham", min_event=None, max_event=None):
        if estimator not in ("sun_abraham", "twfe"):
            raise ValueError("estimator must be 'sun_abraham' or 'twfe'")
        self.endog = vector(endog, len(np.asarray(entity))).copy()
        n = len(self.endog)
        self.entity = np.asarray(entity).copy()
        self.time = np.asarray(time, dtype=float).copy()
        self.first_treat = np.asarray(first_treat, dtype=float).copy()
        if self.entity.ndim != 1 or len(self.entity) != n:
            raise ValueError("entity must have one value per row")
        if self.time.ndim != 1 or len(self.time) != n or not np.all(np.isfinite(self.time)):
            raise ValueError("time must be a finite 1D numeric array")
        if self.first_treat.ndim != 1 or len(self.first_treat) != n:
            raise ValueError("first_treat must be a 1D array with one value per row")
        self.exog = None if exog is None else matrix(exog).copy()
        if self.exog is not None and len(self.exog) != n:
            raise ValueError("exog must match the length of endog")
        self.ref_period = int(ref_period)
        self.estimator = estimator
        self.min_event = None if min_event is None else int(min_event)
        self.max_event = None if max_event is None else int(max_event)

    def fit(self):
        n = len(self.endog)
        max_time = float(np.max(self.time))
        # Never-treated units are encoded as inf, nan, or first_treat > max_time.
        never_treated = (~np.isfinite(self.first_treat)) | (self.first_treat > max_time)
        treated_mask = ~never_treated
        if not np.any(treated_mask):
            raise ValueError("No treated observations found")
        if not np.any(never_treated):
            # Use last-treated cohort as control group, dropping periods at/after its treatment.
            last_cohort = float(np.max(self.first_treat))
            keep = self.time < last_cohort
            if not np.any(keep):
                raise ValueError("No pre-treatment control periods available")
            sub = EventStudyDiD(
                self.endog[keep], self.entity[keep], self.time[keep],
                np.where(self.first_treat[keep] == last_cohort, np.inf, self.first_treat[keep]),
                exog=None if self.exog is None else self.exog[keep],
                ref_period=self.ref_period, estimator=self.estimator,
                min_event=self.min_event, max_event=self.max_event,
            )
            return sub.fit()

        rel_time = np.full(n, np.nan, dtype=float)
        rel_time[treated_mask] = np.rint(self.time[treated_mask] - self.first_treat[treated_mask])
        raw_events = sorted(int(k) for k in np.unique(rel_time[treated_mask]) if int(k) != self.ref_period)
        if self.min_event is not None:
            raw_events = [k for k in raw_events if k >= self.min_event]
        if self.max_event is not None:
            raw_events = [k for k in raw_events if k <= self.max_event]
        if not raw_events:
            raise ValueError("No event-time periods available after excluding ref_period")

        cohorts = sorted(float(g) for g in np.unique(self.first_treat[treated_mask]))
        if self.estimator == "twfe" or len(cohorts) == 1:
            cols = [((treated_mask) & (rel_time == k)).astype(float) for k in raw_events]
            x_ev = np.column_stack(cols)
            x_all = x_ev if self.exog is None else np.column_stack((x_ev, self.exog))
            panel_res = PanelOLS(
                self.endog, x_all, self.entity, self.time,
                entity_effects=True, time_effects=True,
            ).fit(cov_type="cluster")
            m = len(raw_events)
            ev_params = panel_res.params[:m].copy()
            ev_cov = panel_res.cov_params()[:m, :m]
        else:
            # Sun & Abraham (2021) Interaction-Weighted cohort x relative-time regression.
            # Keep every (cohort, event_time) pair that appears in the data.
            pairs = []
            cols = []
            for g in cohorts:
                g_mask = treated_mask & (self.first_treat == g)
                for k in raw_events:
                    ind = g_mask & (rel_time == k)
                    if np.any(ind):
                        pairs.append((g, k))
                        cols.append(ind.astype(float))
            x_iw = np.column_stack(cols)
            x_all = x_iw if self.exog is None else np.column_stack((x_iw, self.exog))
            panel_res = PanelOLS(
                self.endog, x_all, self.entity, self.time,
                entity_effects=True, time_effects=True,
            ).fit(cov_type="cluster")
            n_pairs = len(pairs)
            beta_iw = panel_res.params[:n_pairs]
            cov_iw = panel_res.cov_params()[:n_pairs, :n_pairs]
            # Weight matrix W (m x n_pairs): W[idx(k), j] = P(G = g | rel_time = k).
            m = len(raw_events)
            w_mat = np.zeros((m, n_pairs), dtype=float)
            for row_i, k in enumerate(raw_events):
                k_mask = treated_mask & (rel_time == k)
                total_k = float(np.sum(k_mask))
                for col_j, (g, kj) in enumerate(pairs):
                    if kj == k:
                        w_mat[row_i, col_j] = float(np.sum(k_mask & (self.first_treat == g))) / total_k
            ev_params = w_mat @ beta_iw
            ev_cov = w_mat @ cov_iw @ w_mat.T

        # Overall post-treatment ATT weighted by treated post-event observation shares.
        post_idx = [i for i, k in enumerate(raw_events) if k >= 0]
        pre_idx = [i for i, k in enumerate(raw_events) if k < 0]
        if post_idx:
            post_counts = np.array([
                float(np.sum(treated_mask & (rel_time == raw_events[i]))) for i in post_idx
            ])
            post_w = post_counts / np.sum(post_counts)
            att = float(post_w @ ev_params[post_idx])
            att_var = float(post_w @ ev_cov[np.ix_(post_idx, post_idx)] @ post_w)
            att_se = math.sqrt(max(att_var, 0.))
        else:
            att, att_se = math.nan, math.nan

        return EventStudyResults(
            self, self.estimator, raw_events, ev_params, ev_cov,
            att, att_se, panel_res.df_resid, panel_res._df_resid_cov, pre_idx,
        )


class RandomEffectsCalibrated:
    """Distribution-free split-conformal prediction intervals for RandomEffects panels.

    Parameters
    ----------
    mode : {"row", "entity_max"}, default "row"
        - ``"row"``: observation-level absolute residuals ``|y - X beta|`` (exact
          marginal coverage on exchangeable held-out rows).
        - ``"entity_max"``: one score per calibration entity equal to
          ``max_{t in entity} |y_it - x_it beta|`` (simultaneous finite-sample
          coverage across all rows of an unseen entity).
    """

    def __init__(self, fit, exog, endog, *, entity=None, mode="row"):
        if mode not in ("row", "entity_max"):
            raise ValueError("mode must be 'row' or 'entity_max'")
        self._fit = fit
        self.mode = mode
        mu = fit.predict(exog)
        y = vector(endog, len(mu))
        abs_err = np.abs(y - mu)
        if mode == "entity_max":
            if entity is None:
                raise ValueError("entity is required when mode='entity_max'")
            uniq, codes = _encode_ids(entity, len(mu), "entity")
            scores = np.full(len(uniq), -math.inf, dtype=float)
            np.maximum.at(scores, codes, abs_err)
        else:
            scores = abs_err
        self._scores = np.sort(scores)
        self._scores.setflags(write=False)

    def quantile(self, alpha=.1):
        check_alpha(alpha)
        k = math.ceil((len(self._scores) + 1) * (1 - Fraction(str(alpha))))
        return float(self._scores[k - 1]) if k <= len(self._scores) else math.inf

    def predict_interval(self, exog, alpha=.1):
        mu = self._fit.predict(exog)
        q = self.quantile(alpha)
        return np.column_stack((mu - q, mu + q))


class RandomEffectsResults:
    """Swamy-Arora Random Effects GLS panel results with robust SEs and conformal calibration."""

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
        sigma2_e,
        sigma2_u,
        theta_by_entity,
        r2_overall,
        r2_within,
        r2_between,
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
        self.sigma2_e = float(sigma2_e)
        self.sigma2_u = float(sigma2_u)
        self.rho = float(sigma2_u / (sigma2_u + sigma2_e)) if (sigma2_u + sigma2_e) > 0.0 else 0.0
        self.theta_ = dict(theta_by_entity)
        self.theta = float(np.mean(list(theta_by_entity.values())))
        self.rsquared_overall = float(r2_overall)
        self.rsquared_within = float(r2_within)
        self.rsquared_between = float(r2_between)
        self.bse = np.sqrt(np.maximum(np.diag(self._cov), 0.0))
        self.fittedvalues = model.exog @ self.params
        self.resid = model.endog - self.fittedvalues
        self.converged = True
        for arr in (self.params, self._cov, self.bse, self.fittedvalues, self.resid):
            arr.setflags(write=False)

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

    def conf_int(self, alpha=.05):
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

    def predict(self, exog=None):
        x = self.model.exog if exog is None else matrix(exog, len(self.params))
        return x @ self.params

    def calibrate(self, exog, endog, *, entity=None, mode="row"):
        """Calibrate split-conformal prediction intervals (row-level or entity-simultaneous)."""
        return RandomEffectsCalibrated(self, exog, endog, entity=entity, mode=mode)

    def summary(self, alpha=.05):
        rows = [
            f"RandomEffects (Swamy-Arora)   n={self.nobs}   df_resid={self.df_resid}   "
            f"sigma2_u={self.sigma2_u:.4g}   sigma2_e={self.sigma2_e:.4g}   rho={self.rho:.4f}   cov={self.cov_type}",
            "column        coef     std err     p-value       lower       upper",
        ]
        for i, (b, se, p, (lo, hi)) in enumerate(zip(self.params, self.bse, self.pvalues, self.conf_int(alpha))):
            rows.append(f"{i:>6} {b:11.5g} {se:11.5g} {p:11.5g} {lo:11.5g} {hi:11.5g}")
        return "\n".join(rows)


class RandomEffects:
    """One-way Random Effects panel GLS estimator (Swamy-Arora 1972 variance components)."""

    def __init__(self, endog, exog, entity):
        self.exog = matrix(exog).copy()
        self.endog = vector(endog, len(self.exog)).copy()
        self.entity = np.asarray(entity).copy()
        if self.entity.ndim != 1 or len(self.entity) != len(self.endog):
            raise ValueError("entity must be a 1D array with one value per row")
        self.exog.setflags(write=False)
        self.endog.setflags(write=False)

    def fit(self, cov_type="nonrobust", cov_kwds=None, use_t=None):
        n, p = self.exog.shape
        e_uniq, e_codes = _encode_ids(self.entity, n, "entity")
        n_e = len(e_uniq)
        if n_e < 2:
            raise ValueError("RandomEffects requires at least two entities")

        counts = np.bincount(e_codes, minlength=n_e).astype(float)
        if np.max(counts) < 2:
            raise ValueError("RandomEffects requires entities with repeated observations")

        # Entity means for y and X.
        y_means = np.bincount(e_codes, weights=self.endog, minlength=n_e) / counts
        x_sums = np.zeros((n_e, p), dtype=float)
        np.add.at(x_sums, e_codes, self.exog)
        x_means = x_sums / counts[:, None]

        # 1. Within (FE) variance estimate sigma2_e using all time-varying columns.
        y_dm = self.endog - y_means[e_codes]
        x_dm = self.exog - x_means[e_codes]
        col_norms = np.linalg.norm(x_dm, axis=0)
        varying = col_norms > 1e-12 * max(float(np.max(np.abs(self.exog))), 1.0)
        k_w = int(np.sum(varying))
        df_w = n - n_e - k_w
        if df_w <= 0:
            raise ValueError("Insufficient within degrees of freedom for Swamy-Arora estimation")
        if k_w > 0:
            xw = x_dm[:, varying]
            uw, scw = decompose(xw)
            bw = scw @ (uw.T @ y_dm)
            rw = y_dm - xw @ bw
        else:
            rw = y_dm
        sigma2_e = float(rw @ rw) / df_w

        # 2. Between variance estimate sigma2_b from group means.
        df_b = n_e - p
        if df_b <= 0:
            raise ValueError("Need more entities than regressors for Swamy-Arora between regression")
        ub, scb = decompose(x_means)
        bb = scb @ (ub.T @ y_means)
        rb = y_means - x_means @ bb
        sigma2_b = float(rb @ rb) / df_b

        # 3. Unbalanced Swamy-Arora harmonic mean T_bar = G / sum(1 / T_i).
        t_harm = float(n_e / np.sum(1.0 / counts))
        sigma2_u = max(0.0, sigma2_b - sigma2_e / t_harm)

        # 4. Exact quasi-demeaning GLS: y* = y - theta_i * y_bar_i, X* = X - theta_i * X_bar_i.
        if sigma2_e <= 0.0:
            theta_e = np.ones(n_e, dtype=float)
        else:
            theta_e = 1.0 - np.sqrt(sigma2_e / (sigma2_e + counts * sigma2_u))
        theta_row = theta_e[e_codes]
        y_gls = self.endog - theta_row * y_means[e_codes]
        x_gls = self.exog - theta_row[:, None] * x_means[e_codes]

        df_resid = n - p
        u, scaled = decompose(x_gls)
        params = scaled @ (u.T @ y_gls)
        resid_gls = y_gls - x_gls @ params
        scale_gls = float(resid_gls @ resid_gls) / df_resid

        kw = {} if cov_kwds is None else dict(cov_kwds)
        if cov_type == "cluster" and "groups" not in kw:
            kw["groups"] = self.entity
        cov = covariance(u, scaled, resid_gls, scale_gls, cov_type, kw, df_resid=df_resid)
        df_cov = int(np.unique(np.asarray(kw["groups"])).size) - 1 if cov_type == "cluster" else df_resid
        eff_use_t = (cov_type in ("nonrobust", "cluster")) if use_t is None else bool(use_t)

        # Overall, within, and between R^2 (squared correlation / variance explained).
        def _corr_r2(a, b):
            ac = a - float(np.mean(a))
            bc = b - float(np.mean(b))
            den = float(ac @ ac) * float(bc @ bc)
            return float((ac @ bc) ** 2 / den) if den > 0.0 else 0.0

        r2_overall = _corr_r2(self.endog, self.exog @ params)
        r2_within = _corr_r2(y_dm, x_dm @ params)
        r2_between = _corr_r2(y_means, x_means @ params)
        theta_map = dict(zip(e_uniq.tolist(), theta_e.tolist()))

        return RandomEffectsResults(
            self,
            params,
            cov,
            scale_gls,
            cov_type,
            eff_use_t,
            df_resid,
            df_cov,
            sigma2_e,
            sigma2_u,
            theta_map,
            r2_overall,
            r2_within,
            r2_between,
        )


class BetweenResults:
    """Between-effects (entity-means) panel regression results with conformal calibration."""

    def __init__(self, model, params, cov, scale, cov_type, use_t, df_resid, rsquared, n_entities):
        self.model = model
        self.params = np.asarray(params, dtype=float)
        self._cov = np.asarray(cov, dtype=float)
        self.scale = float(scale)
        self.cov_type = cov_type
        self.use_t = bool(use_t)
        self.nobs = int(n_entities)
        self.df_resid = int(df_resid)
        self.rsquared = float(rsquared)
        self.bse = np.sqrt(np.maximum(np.diag(self._cov), 0.0))
        self.fittedvalues = model._x_means @ self.params
        self.resid = model._y_means - self.fittedvalues
        self.converged = True
        for arr in (self.params, self._cov, self.bse, self.fittedvalues, self.resid):
            arr.setflags(write=False)

    @property
    def tvalues(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.params / self.bse

    @property
    def pvalues(self):
        df = self.df_resid if self.use_t else None
        return np.array(
            [p_two_sided(float(t), df) if not np.isnan(t) else math.nan for t in self.tvalues],
            dtype=float,
        )

    def cov_params(self):
        return self._cov.copy()

    def conf_int(self, alpha=.05):
        q = critical(check_alpha(alpha), self.df_resid if self.use_t else None)
        return np.column_stack((self.params - q * self.bse, self.params + q * self.bse))

    def predict(self, exog=None):
        x = self.model._x_means if exog is None else matrix(exog, len(self.params))
        return x @ self.params

    def calibrate(self, exog, endog):
        """Split-conformal prediction intervals on held-out entity means."""
        return RandomEffectsCalibrated(self, exog, endog, mode="row")

    def summary(self, alpha=.05):
        rows = [
            f"BetweenOLS   entities={self.nobs}   df_resid={self.df_resid}   "
            f"R2_between={self.rsquared:.4f}   cov={self.cov_type}",
            "column        coef     std err     p-value       lower       upper",
        ]
        for i, (b, se, p, (lo, hi)) in enumerate(zip(self.params, self.bse, self.pvalues, self.conf_int(alpha))):
            rows.append(f"{i:>6} {b:11.5g} {se:11.5g} {p:11.5g} {lo:11.5g} {hi:11.5g}")
        return "\n".join(rows)


class BetweenOLS:
    """Between-effects panel estimator (OLS on entity time averages)."""

    def __init__(self, endog, exog, entity):
        self.exog = matrix(exog).copy()
        self.endog = vector(endog, len(self.exog)).copy()
        self.entity = np.asarray(entity).copy()
        if self.entity.ndim != 1 or len(self.entity) != len(self.endog):
            raise ValueError("entity must be a 1D array with one value per row")
        n, p = self.exog.shape
        uniq, codes = _encode_ids(self.entity, n, "entity")
        n_e = len(uniq)
        if n_e <= p:
            raise ValueError("BetweenOLS requires more entities than regressors")
        counts = np.bincount(codes, minlength=n_e).astype(float)
        self._y_means = np.bincount(codes, weights=self.endog, minlength=n_e) / counts
        x_sums = np.zeros((n_e, p), dtype=float)
        np.add.at(x_sums, codes, self.exog)
        self._x_means = x_sums / counts[:, None]
        for arr in (self.exog, self.endog, self._y_means, self._x_means):
            arr.setflags(write=False)

    def fit(self, cov_type="nonrobust", cov_kwds=None, use_t=None):
        n_e, p = self._x_means.shape
        df_resid = n_e - p
        u, scaled = decompose(self._x_means)
        params = scaled @ (u.T @ self._y_means)
        resid = self._y_means - self._x_means @ params
        ssr = float(resid @ resid)
        yc = self._y_means - float(np.mean(self._y_means))
        tss = float(yc @ yc)
        r2 = 1.0 - ssr / tss if tss > 0.0 else 0.0
        scale = ssr / df_resid
        cov = covariance(u, scaled, resid, scale, cov_type, cov_kwds, df_resid=df_resid)
        eff_use_t = (cov_type == "nonrobust") if use_t is None else bool(use_t)
        return BetweenResults(self, params, cov, scale, cov_type, eff_use_t, df_resid, r2, n_e)
