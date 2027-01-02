"""Tests for LMomentExtremeConformal, SubgroupREBConformal, SUREConformalClassifier, and BarrierCP."""

from __future__ import annotations

import math

import numpy as np
import pytest

import pyconformal as pc
from pyconformal.clustered import SUREConformalClassifier
from pyconformal.conditional import SubgroupREBConformal
from pyconformal.extreme import LMomentExtremeConformal, _OMEGA_TABLE, _fit_lme_bound, _lookup_omega
from pyconformal.online import AdaptiveConformalInference, BarrierCP


# ---------------------------------------------------------------------------
# 1. LMomentExtremeConformal (Park, Shin & Park, 2026 — arXiv:2612.44624)
# ---------------------------------------------------------------------------

class TestLMomentExtremeConformal:
    def test_table3_exact_grid_and_interpolation(self):
        # Exact knot values from Table 1 / Table 3 of arXiv:2612.44624
        assert _lookup_omega(-0.5, 20, 0.1) == pytest.approx(2.05, abs=1e-12)
        assert _lookup_omega(-0.1, 100, 0.01) == pytest.approx(0.73, abs=1e-12)
        assert _lookup_omega(0.2, 200, 0.001) == pytest.approx(0.82, abs=1e-12)
        assert _lookup_omega(0.5, 500, 1e-4) == pytest.approx(3.11, abs=1e-12)
        assert _OMEGA_TABLE.shape == (9, 14, 4)

        # Paper example (Section F.2): nu=38 between 30 and 50 has psi_2 ~= 0.51
        x30, x50, x38 = -30.0 ** -0.5, -50.0 ** -0.5, -38.0 ** -0.5
        psi2 = (x50 - x38) / (x50 - x30)
        assert psi2 == pytest.approx(0.51, abs=0.01)
        expected = psi2 * 1.90 + (1.0 - psi2) * 1.63
        assert _lookup_omega(-0.5, 38, 0.1) == pytest.approx(expected, abs=1e-10)

        # Shape clipping outside [-0.5, 0.5]
        assert _lookup_omega(-1.2, 100, 0.01) == pytest.approx(_lookup_omega(-0.5, 100, 0.01))
        assert _lookup_omega(1.4, 100, 0.01) == pytest.approx(_lookup_omega(0.5, 100, 0.01))

    def test_hajek_covariance_matches_bruteforce(self):
        rng = np.random.default_rng(7)
        s = rng.exponential(scale=1.5, size=1000)
        res = _fit_lme_bound(s, alpha=0.001)

        # Independent O(nu^2) Hájek covariance check
        nu = res.n_exceedances
        s_sorted = np.sort(s)
        u = s_sorted[s.size - nu - 1]
        z = s_sorted[s.size - nu:] - u
        l1 = float(np.mean(z))
        l2 = float(np.mean(((2.0 * np.arange(nu)) / (nu - 1.0) - 1.0) * z))
        h_brute = np.array([np.sum(np.abs(z[i] - z)) / (2.0 * (nu - 1.0)) for i in range(nu)])
        W = np.column_stack([z - l1, 2.0 * (h_brute - l2)])
        V = (W.T @ W) / (nu * nu)
        k_hat = l1 / l2 - 2.0
        a = res.conditional_level
        la = math.log(a)
        ak = math.exp(k_hat * la)
        g = (1.0 - ak) / k_hat
        gp = (-k_hat * la * ak - (1.0 - ak)) / (k_hat * k_hat)
        z_hat = (1.0 + k_hat) * l1 * g
        D = 1.0 / (1.0 + k_hat) + gp / g
        d = np.array([z_hat * (1.0 / l1 + D / l2), -z_hat * (D * l1 / (l2 * l2))])
        se_brute = math.sqrt(float(d @ V @ d))
        assert res.se_z == pytest.approx(se_brute, rel=1e-11, abs=1e-12)

    def test_beats_infinite_split_cp_at_extreme_alpha(self):
        # n_cal = 500, alpha = 0.001 => Split CP returns +inf (alpha < 1/501)
        # LMomentExtremeConformal returns a tight finite upper bound with >= 99.9% coverage
        rng = np.random.default_rng(42)
        n_trials = 60
        exceeds = []
        bounds = []
        for _ in range(n_trials):
            cal = rng.exponential(scale=1.0, size=500)
            test = rng.exponential(scale=1.0, size=4000)
            ext = LMomentExtremeConformal(alpha=0.001).calibrate(scores=cal)
            b = ext.score_bound()
            assert math.isfinite(b) and b > 0.0
            bounds.append(b)
            exceeds.append(float(np.mean(test > b)))
        # Mean exceedance rate should stay below or close to alpha=0.001
        assert np.mean(exceeds) <= 0.0018
        # True 99.9% Exp(1) quantile is ln(1000) ~= 6.908; bound shouldn't explode wildly
        assert np.median(bounds) < 25.0

    def test_normalized_heteroscedastic_mode_and_two_sided(self):
        rng = np.random.default_rng(123)
        n = 1000
        x = rng.uniform(0.5, 3.0, size=n)
        y = 2.0 * x + x * rng.standard_t(df=5, size=n)
        q_ref = 2.0 * x + 0.84 * x
        q_high = 2.0 * x + 3.0 * x

        ext = LMomentExtremeConformal(alpha=0.002).calibrate(y=y, q_high=q_high, q_ref=q_ref)
        iv = ext.predict(q_high=q_high[:20], q_ref=q_ref[:20])
        assert iv.shape == (20, 2)
        assert np.all(iv[:, 0] == -np.inf)
        assert np.all(np.isfinite(iv[:, 1]))
        # Scale-invariance check (Proposition 3 of paper): doubling y, q_high, q_ref doubles bound
        ext2 = LMomentExtremeConformal(alpha=0.002).calibrate(y=2.0 * y, q_high=2.0 * q_high, q_ref=2.0 * q_ref)
        iv2 = ext2.predict(q_high=2.0 * q_high[:20], q_ref=2.0 * q_ref[:20])
        assert np.allclose(iv2[:, 1], 2.0 * iv[:, 1], rtol=1e-10)

        # Two-sided absolute-residual mode + multi-alpha
        ext_ts = LMomentExtremeConformal(alpha=0.005, two_sided=True).calibrate(y_pred=2.0 * x, y=y)
        iv_multi = ext_ts.predict(y_pred=2.0 * x[:10], alpha=[0.01, 0.002])
        assert iv_multi.shape == (10, 2, 2)
        assert np.all(iv_multi[:, 1, 1] > iv_multi[:, 1, 0])

    def test_edge_cases_and_fail_closed(self):
        # Constant scores -> zero excess, finite bound equal to constant
        ext = LMomentExtremeConformal(alpha=0.001).calibrate(scores=np.ones(200))
        assert ext.bound_ == pytest.approx(1.0)
        assert ext.result_.se_z == 0.0

        # Idempotent recalibrate
        rng = np.random.default_rng(1)
        s = rng.exponential(size=500)
        e1 = LMomentExtremeConformal(alpha=0.001).calibrate(scores=s)
        b1 = e1.bound_
        e1.calibrate(scores=s)
        assert e1.bound_ == pytest.approx(b1)

        with pytest.raises(ValueError):
            LMomentExtremeConformal(alpha=0.001).calibrate(scores=np.array([1.0, np.nan] * 50))
        with pytest.raises(ValueError):
            LMomentExtremeConformal(alpha=0.001).calibrate(scores=np.ones(5))
        with pytest.raises(ValueError):
            LMomentExtremeConformal(alpha=0.001).calibrate(
                y=np.ones(50), q_high=np.ones(50), q_ref=np.ones(50)
            )


# ---------------------------------------------------------------------------
# 2. SubgroupREBConformal (Shen, Pan & Xia, 2026 — arXiv:2612.41729)
# ---------------------------------------------------------------------------

class TestSubgroupREBConformal:
    def test_coverage_and_efficiency_compatible_vs_conflicting(self):
        rng = np.random.default_rng(2027)
        alpha = 0.1

        # Case A: Compatible sources with shared model bias (mu ~ 2.0, small target n_g = 12)
        reb_cov_a, reb_len_a, dta_len_a, dto_len_a = [], [], [], []
        for _ in range(40):
            res_list, grp_list = [], []
            for h in range(9):
                mu_h = rng.normal(2.0, 0.25)
                res_list.append(rng.normal(mu_h, 1.0, size=60))
                grp_list.append(np.full(60, h))
            # Target group 9 with small n_g = 12 sharing the subgroup bias
            r_tgt_cal = rng.normal(2.1, 1.0, size=12)
            r_tgt_test = rng.normal(2.1, 1.0, size=50)
            res_list.append(r_tgt_cal)
            grp_list.append(np.full(12, 9))
            r_all = np.concatenate(res_list)
            g_all = np.concatenate(grp_list)

            reb = SubgroupREBConformal(alpha=alpha, mode="reb").calibrate(residuals=r_all, groups=g_all)
            dta = SubgroupREBConformal(alpha=alpha, mode="dta").calibrate(residuals=r_all, groups=g_all)
            iv_reb = reb.predict(y_pred=np.zeros(50), groups=np.full(50, 9))
            cov = float(np.mean((r_tgt_test >= iv_reb[:, 0]) & (r_tgt_test <= iv_reb[:, 1])))
            reb_cov_a.append(cov)
            reb_len_a.append(reb.subgroup_results_[9].total_length)
            dta_len_a.append(dta.subgroup_results_[9].total_length)
            q_dto = pc.conformal_quantile(np.abs(r_tgt_cal), alpha)
            dto_len_a.append(2.0 * q_dto)

        assert np.mean(reb_cov_a) >= 0.88  # exact >= 0.90 finite-sample (allowing tiny MC noise)
        assert np.mean(reb_len_a) < np.mean(dta_len_a)
        assert np.mean(reb_len_a) < np.mean(dto_len_a)

        # Case B: Severe source-target conflict (sources at 0.0, target shifted to +6.0)
        reb_cov_b, reb_len_b, eb_len_b = [], [], []
        for _ in range(40):
            res_list, grp_list = [], []
            for h in range(9):
                res_list.append(rng.normal(0.0, 1.0, size=60))
                grp_list.append(np.full(60, h))
            r_tgt_cal = rng.normal(6.0, 1.0, size=15)
            r_tgt_test = rng.normal(6.0, 1.0, size=50)
            res_list.append(r_tgt_cal)
            grp_list.append(np.full(15, 9))
            r_all = np.concatenate(res_list)
            g_all = np.concatenate(grp_list)

            reb = SubgroupREBConformal(alpha=alpha, mode="reb").calibrate(residuals=r_all, groups=g_all)
            eb = SubgroupREBConformal(alpha=alpha, mode="eb").calibrate(residuals=r_all, groups=g_all)
            iv_reb = reb.predict(y_pred=np.zeros(50), groups=np.full(50, 9))
            reb_cov_b.append(float(np.mean((r_tgt_test >= iv_reb[:, 0]) & (r_tgt_test <= iv_reb[:, 1]))))
            reb_len_b.append(reb.subgroup_results_[9].total_length)
            eb_len_b.append(eb.subgroup_results_[9].total_length)

        assert np.mean(reb_cov_b) >= 0.88
        # REB gate protects against conflicting sources -> much shorter than un-gated EB!
        assert np.mean(reb_len_b) < np.mean(eb_len_b)

    def test_edge_cases_and_predict_sets(self):
        # Small group where alpha < 1/(n_g + 1) -> infinite set
        r = np.array([0.1, -0.2, 0.3, 0.0, 0.2, -0.1, 0.5, 0.6])
        g = np.array([0, 0, 0, 0, 0, 0, 1, 1])  # group 1 has n_g=2, N=3 -> 1/3 > 0.1
        m = SubgroupREBConformal(alpha=0.1).calibrate(residuals=r, groups=g)
        iv = m.predict(y_pred=np.array([10.0, 10.0]), groups=np.array([0, 1]))
        assert np.all(np.isinf(iv[1]))
        sets = m.predict_sets(y_pred=np.array([10.0]), groups=np.array([0]))
        assert len(sets) == 1 and len(sets[0]) >= 1

        # Constant residuals -> finite tight set without crashing
        m_const = SubgroupREBConformal(alpha=0.1).calibrate(
            residuals=np.zeros(30), groups=np.repeat([0, 1], 15)
        )
        iv_c = m_const.predict(y_pred=np.array([5.0]), groups=np.array([0]))
        assert iv_c[0, 0] <= 5.0 <= iv_c[0, 1]

        with pytest.raises(ValueError):
            m.predict(y_pred=np.array([0.0]), groups=np.array([999]))
        with pytest.raises(ValueError):
            SubgroupREBConformal(mode="invalid")
        with pytest.raises(ValueError):
            SubgroupREBConformal().calibrate(residuals=np.array([1.0, np.nan]), groups=np.array([0, 1]))


# ---------------------------------------------------------------------------
# 3. SUREConformalClassifier (Feng et al., AAAI 2027 — arXiv:2612.12149)
# ---------------------------------------------------------------------------

class TestSUREConformalClassifier:
    def _make_scarce_many_class(self, seed: int = 11, K: int = 30, n_sup: int = 2, n_cal: int = 2, n_test: int = 30):
        rng = np.random.default_rng(seed)
        d = 12
        # 3 latent super-groups with distinct difficulty (noise levels)
        centers = rng.normal(0, 2.0, size=(3, d))
        class_group_true = np.repeat(np.arange(3), K // 3)
        class_mu = centers[class_group_true] + rng.normal(0, 0.35, size=(K, d))
        class_noise = np.where(class_group_true == 0, 0.35, np.where(class_group_true == 1, 0.9, 1.8))

        def draw(n_per_class):
            feats, ys = [], []
            for c in range(K):
                z = class_mu[c] + rng.normal(0, class_noise[c], size=(n_per_class, d))
                feats.append(z)
                ys.append(np.full(n_per_class, c))
            F = np.vstack(feats)
            Y = np.concatenate(ys)
            # Softmax classifier logits from noisy cosine similarity to class prototypes
            logits = (F @ class_mu.T) / 2.5
            logits -= logits.max(axis=1, keepdims=True)
            P = np.exp(logits)
            P /= P.sum(axis=1, keepdims=True)
            return F, P, Y

        return draw(n_sup), draw(n_cal), draw(n_test), class_group_true

    def test_sure_cp_coverage_and_scarce_class_reliability(self):
        (F_sup, P_sup, y_sup), (F_cal, P_cal, y_cal), (F_te, P_te, y_te), _ = self._make_scarce_many_class(seed=42)
        alpha = 0.1

        sure = SUREConformalClassifier(alpha=alpha, score="lac", resolution=0.05, n_bootstrap=30, random_state=42)
        sure.calibrate(proba=P_cal, y=y_cal, features_sup=F_sup, y_sup=y_sup)
        sets = sure.predict_set(proba=P_te)

        assert sets.shape == P_te.shape
        assert sure.affinity_matrix_.shape == (30, 30)
        # All groups must satisfy calibration-feasible resolution -> finite thresholds
        assert all(math.isfinite(v) for v in sure.group_thresholds_.values())
        marg_cov = float(np.mean(sets[np.arange(y_te.size), y_te]))
        assert marg_cov >= 0.87  # target 0.90

        # Determinism with same seed
        sure2 = SUREConformalClassifier(alpha=alpha, score="lac", resolution=0.05, n_bootstrap=30, random_state=42)
        sure2.calibrate(proba=P_cal, y=y_cal, features_sup=F_sup, y_sup=y_sup)
        assert np.array_equal(sure.class_groups_, sure2.class_groups_)
        assert np.array_equal(sets, sure2.predict_set(proba=P_te))

    def test_scores_and_auto_split_and_fail_closed(self):
        (F_sup, P_sup, y_sup), (_, P_cal, y_cal), (_, P_te, y_te), _ = self._make_scarce_many_class(seed=9, K=12, n_cal=4)
        for sc in ("lac", "aps", "raps", "saps"):
            clf = SUREConformalClassifier(alpha=0.1, score=sc, n_bootstrap=15, random_state=0)
            clf.calibrate(proba=P_cal, y=y_cal)  # auto-stratified support split
            s_te = clf.predict_set(proba=P_te)
            assert s_te.shape == P_te.shape
            assert clf.predict(proba=P_te).shape == (P_te.shape[0],)

        # Multi-alpha output
        clf = SUREConformalClassifier(alpha=0.1, n_bootstrap=10, random_state=0).calibrate(
            proba=P_cal, y=y_cal, features_sup=F_sup, y_sup=y_sup
        )
        m_sets = clf.predict_set(proba=P_te[:10], alpha=[0.2, 0.05])
        assert m_sets.shape == (10, 12, 2)
        assert np.all(m_sets[:, :, 1] >= m_sets[:, :, 0])

        with pytest.raises(ValueError):
            SUREConformalClassifier(n_bootstrap=1)
        with pytest.raises(ValueError):
            SUREConformalClassifier().calibrate(proba=np.full((10, 3), np.nan), y=np.zeros(10, dtype=int))


# ---------------------------------------------------------------------------
# 4. BarrierCP (Liang, Ren & Chen, 2026 — arXiv:2612.42565)
# ---------------------------------------------------------------------------

class TestBarrierCP:
    def test_theorem32_exact_adversarial_long_term_bound(self):
        # Theorem 3.2: |cum_miscvg(1, t)| / t <= c * t^(-a_lt) for EVERY t >= 1 on ANY stream!
        rng = np.random.default_rng(101)
        T = 400
        # Adversarial stream: sudden 100x jump, monotone ramp, and zero bursts
        adv_scores = np.concatenate([
            np.linspace(1.0, 50.0, 100),
            np.full(100, 1000.0),
            np.zeros(100),
            rng.exponential(scale=500.0, size=100),
        ])
        for a_lt in (0.5, 0.75, 0.9):
            bcp = BarrierCP(alpha=0.1, a_lt=a_lt, c=1.0, c_eta=1.0)
            res = bcp.run(scores=adv_scores)
            cum = np.cumsum(0.1 - res.errors.astype(float))
            t = np.arange(1, T + 1, dtype=float)
            lt_err = np.abs(cum) / t
            bound = 1.0 * np.power(t, -a_lt)
            assert np.all(lt_err <= bound + 1e-12), f"Violated Theorem 3.2 for a_lt={a_lt}"

    def test_theorem33_iid_training_conditional_outperforms_aci(self):
        # Under i.i.d. Exp(1) scores, exact conditional miscoverage at step t is exp(-q_t).
        # BarrierCP (a_lt=0.5) achieves O(t^-1/2) training-conditional RMSE, much tighter than ACI!
        rng = np.random.default_rng(55)
        alpha = 0.1
        T = 500
        bcp_rmses, aci_rmses = [], []
        for _ in range(15):
            scores = rng.exponential(scale=1.0, size=T)
            res_bcp = BarrierCP(alpha=alpha, a_lt=0.5, c=1.0, c_eta=1.0).run(scores=scores)
            res_aci = AdaptiveConformalInference(alpha=alpha, gamma=0.05).run(scores=scores)

            # Evaluate instantaneous conditional miscoverage on second half t in [250, 500]
            def tc_rmse(qs):
                # P(Exp(1) > q) = 1 if q < 0, 0 if q == inf, exp(-q) otherwise
                p_miss = np.where(qs < 0.0, 1.0, np.where(np.isinf(qs), 0.0, np.exp(-np.maximum(qs, 0.0))))
                return math.sqrt(float(np.mean((p_miss[250:] - alpha) ** 2)))

            bcp_rmses.append(tc_rmse(res_bcp.thresholds))
            aci_rmses.append(tc_rmse(res_aci.thresholds))

        assert np.mean(bcp_rmses) < np.mean(aci_rmses)

    def test_step_by_step_matches_run_and_edge_cases(self):
        rng = np.random.default_rng(3)
        s = rng.exponential(size=80)
        b1 = BarrierCP(alpha=0.1, a_lt=0.75)
        r1 = b1.run(scores=s)

        b2 = BarrierCP(alpha=0.1, a_lt=0.75)
        errs = []
        qs = []
        for v in s:
            qs.append(b2.threshold())
            errs.append(b2.update(score=float(v)))
        assert np.allclose(qs, r1.thresholds, equal_nan=True)
        assert np.array_equal(errs, r1.errors)
        assert b2.cum_error_ == pytest.approx(b1.cum_error_)

        # Predictions + intervals
        yhat = np.zeros(20)
        y = rng.normal(0, 1, size=20)
        res_iv = BarrierCP(alpha=0.1, a_lt=0.6, window=15).run(y_pred=yhat, y=y)
        assert res_iv.intervals is not None and res_iv.intervals.shape == (20, 2)

        with pytest.raises(ValueError):
            BarrierCP(a_lt=1.5)
        with pytest.raises(ValueError):
            BarrierCP(c=0.5)
        with pytest.raises(ValueError):
            BarrierCP().update(score=float("nan"))


def test_top_level_exports():
    for name in (
        "LMomentExtremeConformal",
        "ExtremeResult",
        "SubgroupREBConformal",
        "SubgroupREBResult",
        "SUREConformalClassifier",
        "BarrierCP",
    ):
        assert hasattr(pc, name), f"Missing top-level export {name}"
