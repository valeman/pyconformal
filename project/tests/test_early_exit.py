"""Unit & Hypothesis property-based tests for pyconformal.early_exit.

Verifies:
- Zero third-party dependencies beyond NumPy (no scipy, sklearn, pandas, numba).
- Exact API contract: fit(scores_by_depth, correct_by_depth, alpha, mode, delta)
  and predict_exit(scores_by_depth) -> (exit_depth, p0, p1, p_reg, loops_saved_pct).
- Zero calibration/test leakage (disjoint VA-fit & risk-cal indices; test isolation).
- Exact finite-sample monotonicity in alpha, delta, and sample-wise exit depths.
- Venn-Abers probability ordering 0 <= p0 <= p_reg <= p1 <= 1.
- Finite-sample CRC expected-risk control (with non-monotone overthinking trajectories)
  and LTT (Clopper-Pearson & Hoeffding-Bentkus) high-probability (1 - delta) risk control.
- Zero-shot cross-depth transfer (transfer_depth=3 and transfer_depth="pooled").
- Adversarial edge cases (n=1, constant targets, tied scores, NaN/Inf, atomic rollback).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

try:
    from hypothesis import given, settings
    from hypothesis import strategies as st
    from hypothesis.extra import numpy as hnp
    _HAS_HYPOTHESIS = True
except ImportError:
    _HAS_HYPOTHESIS = False

import pyconformal as pc
from pyconformal import ConformalEarlyExit


def _simulate_looped_outputs(
    rng: np.random.Generator,
    n: int,
    depths=(1, 2, 3, 5, 8),
    *,
    overconf_bias: float = 0.16,
    overthink_rate: float = 0.04,
):
    """Simulate overconfident looped-transformer trajectories with overthinking."""
    latent_difficulty = rng.normal(0.0, 1.0, size=n)
    scores_by_depth: dict[int, np.ndarray] = {}
    correct_by_depth: dict[int, np.ndarray] = {}
    for idx, d in enumerate(depths):
        # True accuracy improves up to middle depth, then slightly degrades (overthinking)
        depth_bonus = 0.45 * math.log1p(min(d, 5)) - (0.04 * max(0, d - 5))
        logit_true = 1.15 * latent_difficulty + depth_bonus - 0.15
        p_true = 1.0 / (1.0 + np.exp(-logit_true))
        corr = rng.uniform(0.0, 1.0, size=n) < p_true
        # Inject occasional overthinking flip-flops past depth 3
        if d > 3 and overthink_rate > 0:
            flip = rng.uniform(0.0, 1.0, size=n) < overthink_rate
            corr = np.where(flip, ~corr, corr)
        # Raw softmax is systematically overconfident
        logit_raw = logit_true + overconf_bias * (1.0 + 0.3 * idx) + rng.normal(0.0, 0.25, size=n)
        s_raw = 1.0 / (1.0 + np.exp(-logit_raw))
        scores_by_depth[d] = np.clip(s_raw, 1e-4, 1.0 - 1e-4)
        correct_by_depth[d] = corr
    return scores_by_depth, correct_by_depth


def test_zero_third_party_dependencies_beyond_numpy():
    """Verify early_exit.py and its import graph require only stdlib + NumPy."""
    src_path = Path(__file__).resolve().parents[1] / "src" / "pyconformal" / "early_exit.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])

    forbidden = {"scipy", "sklearn", "scikit_learn", "pandas", "torch", "statsmodels", "numba"}
    assert imported_roots.isdisjoint(forbidden), f"Unexpected deps in early_exit.py: {imported_roots & forbidden}"

    # Runtime isolation check blocking scipy, sklearn, pandas, numba
    code = """
import sys
blocked = {'scipy', 'sklearn', 'pandas', 'numba', 'statsmodels'}
class Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in blocked:
            raise ImportError(f'blocked {fullname}')
sys.meta_path.insert(0, Blocker())
import numpy as np
from pyconformal import ConformalEarlyExit
rng = np.random.default_rng(7)
S = {1: rng.uniform(0.2, 0.9, 120), 2: rng.uniform(0.3, 0.95, 120), 3: rng.uniform(0.4, 0.99, 120)}
C = {d: (S[d] > 0.55) for d in S}
ee = ConformalEarlyExit().fit(S, C, alpha=0.05, mode='ltt', delta=0.05)
ed, p0, p1, preg, saved = ee.predict_exit(S)
assert ed.shape == (120,)
assert np.all((0.0 <= p0) & (p0 <= preg) & (preg <= p1) & (p1 <= 1.0))
"""
    src_root = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env={"PYTHONPATH": src_root, "PATH": ""},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Pure-NumPy subprocess failed:\n{proc.stderr}"


@pytest.mark.parametrize("mode", ["crc", "ltt"])
@pytest.mark.parametrize("ltt_bound", ["clopper_pearson", "hb"])
def test_api_contract_dict_and_array(mode, ltt_bound):
    rng = np.random.default_rng(123)
    S_cal, C_cal = _simulate_looped_outputs(rng, 1200, depths=(1, 2, 3, 5))
    S_te, C_te = _simulate_looped_outputs(rng, 600, depths=(1, 2, 3, 5))

    ee = ConformalEarlyExit(ltt_bound=ltt_bound, random_state=42)
    ret = ee.fit(S_cal, C_cal, alpha=0.02, mode=mode, delta=0.05)
    assert ret is ee
    assert ee.alpha == pytest.approx(0.02)
    assert ee.mode == mode
    assert ee.delta == pytest.approx(0.05)

    exit_d, p0, p1, p_reg, saved_pct = ee.predict_exit(S_te)
    assert exit_d.shape == (600,)
    assert p0.shape == (600,) and p1.shape == (600,) and p_reg.shape == (600,)
    assert isinstance(saved_pct, float)
    assert 0.0 <= saved_pct <= 100.0
    assert set(exit_d.tolist()) <= {1, 2, 3, 5}
    assert np.all((0.0 <= p0) & (p0 <= p_reg + 1e-15) & (p_reg <= p1 + 1e-15) & (p1 <= 1.0))

    metrics = ee.evaluate(S_te, C_te)
    assert metrics["acc_delta_pp"] == pytest.approx(
        100.0 * (metrics["avoided_overthink"] - metrics["excess_error"]), abs=1e-12
    )
    assert metrics["loops_saved_pct"] == pytest.approx(saved_pct, abs=1e-12)

    # 2-D array equivalence when depths are 1..K
    S_cal_14, C_cal_14 = _simulate_looped_outputs(np.random.default_rng(123), 1200, depths=(1, 2, 3, 4))
    S_te_14, _ = _simulate_looped_outputs(np.random.default_rng(124), 600, depths=(1, 2, 3, 4))
    ee_14 = ConformalEarlyExit(ltt_bound=ltt_bound, random_state=42).fit(
        S_cal_14, C_cal_14, alpha=0.02, mode=mode, delta=0.05
    )
    ed_14, p0_14, p1_14, preg_14, saved_14 = ee_14.predict_exit(S_te_14)
    S_cal_arr = np.column_stack([S_cal_14[d] for d in (1, 2, 3, 4)])
    C_cal_arr = np.column_stack([C_cal_14[d] for d in (1, 2, 3, 4)])
    S_te_arr = np.column_stack([S_te_14[d] for d in (1, 2, 3, 4)])
    ee_arr = ConformalEarlyExit(ltt_bound=ltt_bound, random_state=42).fit(
        S_cal_arr, C_cal_arr, alpha=0.02, mode=mode, delta=0.05
    )
    assert ee_arr.lambda_hat_ == pytest.approx(ee_14.lambda_hat_)
    ed_arr, p0_arr, p1_arr, preg_arr, saved_arr = ee_arr.predict_exit(S_te_arr)
    assert np.array_equal(ed_arr, ed_14)
    assert np.allclose(p0_arr, p0_14) and np.allclose(p1_arr, p1_14) and np.allclose(preg_arr, preg_14)
    assert saved_arr == pytest.approx(saved_14)


def test_zero_calibration_test_leakage_and_oracle_depth_isolation():
    rng = np.random.default_rng(77)
    S_cal, C_cal = _simulate_looped_outputs(rng, 1000, depths=(1, 2, 3, 5, 10))
    S_te, _ = _simulate_looped_outputs(rng, 300, depths=(1, 2, 3, 5, 10))

    ee1 = ConformalEarlyExit(oracle_depth=5, random_state=99).fit(S_cal, C_cal, alpha=0.01, mode="crc")
    # Disjoint VA-fit and risk-cal indices
    assert ee1.va_indices_ is not None and ee1.risk_indices_ is not None
    assert set(ee1.va_indices_.tolist()).isdisjoint(set(ee1.risk_indices_.tolist()))
    assert ee1.va_indices_.size + ee1.risk_indices_.size == 1000

    # Mutating OOD depth 10 (> oracle_depth=5) in calibration must not affect threshold or exit
    S_cal_mut = {k: v.copy() for k, v in S_cal.items()}
    C_cal_mut = {k: v.copy() for k, v in C_cal.items()}
    S_cal_mut[10] = np.zeros_like(S_cal_mut[10])
    C_cal_mut[10] = ~C_cal_mut[10]
    ee2 = ConformalEarlyExit(oracle_depth=5, random_state=99).fit(S_cal_mut, C_cal_mut, alpha=0.01, mode="crc")
    assert ee2.lambda_hat_ == pytest.approx(ee1.lambda_hat_)

    out1 = ee1.predict_exit(S_te)
    out2 = ee2.predict_exit(S_te)
    assert np.array_equal(out1[0], out2[0])
    assert np.allclose(out1[1], out2[1])
    # Oracle depth cap prevents stopping at L=10
    assert max(out1[0].tolist()) <= 5


def test_single_depth_zero_shot_transfer_and_ece_reduction():
    rng = np.random.default_rng(314)
    S_cal, C_cal = _simulate_looped_outputs(rng, 2500, depths=(1, 2, 3, 5), overconf_bias=0.30)
    S_te, C_te = _simulate_looped_outputs(rng, 2000, depths=(1, 2, 3, 5, 10, 16), overconf_bias=0.30)

    ee = ConformalEarlyExit(transfer_depth=3, oracle_depth=None, random_state=5).fit(
        S_cal, C_cal, alpha=0.02, mode="crc"
    )
    metrics = ee.evaluate(S_te, C_te)
    # Transferred calibrator from L=3 reduces ECE substantially on unseen L=10 and L=16
    assert metrics["ece_va_by_depth"][10] < 0.5 * metrics["ece_raw_by_depth"][10]
    assert metrics["ece_va_by_depth"][16] < 0.5 * metrics["ece_raw_by_depth"][16]

    ee_pool = ConformalEarlyExit(transfer_depth="pooled", random_state=5).fit(
        S_cal, C_cal, alpha=0.02, mode="ltt", delta=0.05
    )
    ed_pool, p0, p1, preg, _ = ee_pool.predict_exit(S_te)
    assert ed_pool.shape == (2000,)
    assert np.all((0.0 <= p0) & (p0 <= preg + 1e-15) & (preg <= p1 + 1e-15) & (p1 <= 1.0))


if _HAS_HYPOTHESIS:
    @given(
        n=st.integers(min_value=40, max_value=180),
        k=st.integers(min_value=2, max_value=5),
        seed=st.integers(min_value=0, max_value=10_000),
        alphas=hnp.arrays(
            dtype=np.float64,
            shape=3,
            elements=st.floats(min_value=0.01, max_value=0.45, allow_nan=False, allow_infinity=False),
        ),
    )
    @settings(max_examples=25, deadline=None)
    def test_hypothesis_finite_sample_monotonicity(n, k, seed, alphas):
        rng = np.random.default_rng(seed)
        depths = tuple(range(1, k + 1))
        S_cal, C_cal = _simulate_looped_outputs(rng, n, depths=depths)
        S_te, _ = _simulate_looped_outputs(rng, 50, depths=depths)

        a_sorted = sorted(float(a) for a in alphas)
        for mode in ("crc", "ltt"):
            ee = ConformalEarlyExit(mode=mode, ltt_bound="clopper_pearson", random_state=0).fit(
                S_cal, C_cal, alpha=a_sorted[0], mode=mode, delta=0.05
            )
            lams = [ee.threshold(alpha=a, mode=mode, delta=0.05) for a in a_sorted]
            assert lams[0] >= lams[1] - 1e-12
            assert lams[1] >= lams[2] - 1e-12

            exits = []
            for a in a_sorted:
                ee_a = ConformalEarlyExit(mode=mode, ltt_bound="clopper_pearson", random_state=0).fit(
                    S_cal, C_cal, alpha=a, mode=mode, delta=0.05
                )
                ed, p0, p1, preg, saved = ee_a.predict_exit(S_te)
                assert np.all((0.0 <= p0) & (p0 <= preg + 1e-15) & (preg <= p1 + 1e-15) & (p1 <= 1.0))
                exits.append((ed, saved))
            assert np.all(exits[0][0] >= exits[1][0])
            assert np.all(exits[1][0] >= exits[2][0])
            assert exits[0][1] <= exits[1][1] + 1e-12
            assert exits[1][1] <= exits[2][1] + 1e-12

        ee_ltt = ConformalEarlyExit(mode="ltt", ltt_bound="hb", random_state=0).fit(
            S_cal, C_cal, alpha=0.10, mode="ltt", delta=0.05
        )
        assert ee_ltt.threshold(alpha=0.10, mode="ltt", delta=0.01) >= ee_ltt.threshold(
            alpha=0.10, mode="ltt", delta=0.10
        ) - 1e-12


def test_crc_and_ltt_monte_carlo_guarantees_and_tight_alpha_stabilization():
    """Verify CRC expected risk <= alpha and LTT single-split exceedance <= delta."""
    rng = np.random.default_rng(2026)
    alpha = 0.01
    delta = 0.05
    crc_excess = []
    ltt_cp_exceed = []
    ltt_hb_exceed = []

    for trial in range(40):
        S_cal, C_cal = _simulate_looped_outputs(rng, 1000, depths=(1, 2, 3, 5), overthink_rate=0.05)
        S_te, C_te = _simulate_looped_outputs(rng, 1500, depths=(1, 2, 3, 5), overthink_rate=0.05)

        ee_crc = ConformalEarlyExit(random_state=trial).fit(S_cal, C_cal, alpha=alpha, mode="crc")
        m_crc = ee_crc.evaluate(S_te, C_te)
        crc_excess.append(m_crc["excess_error"])

        ee_cp = ConformalEarlyExit(ltt_bound="clopper_pearson", random_state=trial).fit(
            S_cal, C_cal, alpha=alpha, mode="ltt", delta=delta
        )
        m_cp = ee_cp.evaluate(S_te, C_te)
        ltt_cp_exceed.append(m_cp["excess_error"] > alpha)
        # LTT threshold is at least as conservative as CRC on finite samples
        assert ee_cp.lambda_hat_ >= ee_crc.lambda_hat_ - 1e-12

        ee_hb = ConformalEarlyExit(ltt_bound="hb", random_state=trial).fit(
            S_cal, C_cal, alpha=alpha, mode="ltt", delta=delta
        )
        m_hb = ee_hb.evaluate(S_te, C_te)
        ltt_hb_exceed.append(m_hb["excess_error"] > alpha)

    assert float(np.mean(crc_excess)) <= alpha + 0.002
    assert float(np.mean(ltt_cp_exceed)) <= delta + 0.05
    assert float(np.mean(ltt_hb_exceed)) <= delta + 0.05


def test_ltt_bounds_and_corrections_variants():
    rng = np.random.default_rng(11)
    S_cal, C_cal = _simulate_looped_outputs(rng, 1500, depths=(1, 2, 3, 5))
    S_te, C_te = _simulate_looped_outputs(rng, 500, depths=(1, 2, 3, 5))

    for bound in ("clopper_pearson", "binomial", "hb", "hoeffding", "bentkus"):
        for corr in ("fixed_sequence", "holm", "bonferroni"):
            ee = ConformalEarlyExit(ltt_bound=bound, ltt_correction=corr, random_state=0)
            ee.fit(S_cal, C_cal, alpha=0.05, mode="ltt", delta=0.05)
            ed, p0, p1, preg, saved = ee.predict_exit(S_te)
            assert ed.shape == (500,)
            assert 0.0 <= saved <= 100.0
            m = ee.evaluate(S_te, C_te)
            assert m["excess_error"] <= 0.05 + 0.02


def test_adversarial_edge_cases_and_atomic_rollback():
    # 1. n = 1 boundary: unachievable risk -> lambda_hat = +inf, zero early exits
    ee1 = ConformalEarlyExit().fit({1: [0.9], 2: [0.95]}, {1: [1], 2: [1]}, alpha=0.05, mode="crc")
    assert math.isinf(ee1.lambda_hat_) and ee1.lambda_hat_ > 0
    ed, p0, p1, preg, saved = ee1.predict_exit({1: [0.9, 0.2], 2: [0.95, 0.3]})
    assert np.all(ed == 2) and saved == 0.0

    # 2. Constant targets and tied scores
    n = 60
    S_tied = {1: np.full(n, 0.8), 2: np.full(n, 0.8)}
    C_const = {1: np.ones(n, dtype=bool), 2: np.ones(n, dtype=bool)}
    ee_tied = ConformalEarlyExit().fit(S_tied, C_const, alpha=0.1, mode="ltt", delta=0.05)
    ed_t, p0_t, p1_t, preg_t, _ = ee_tied.predict_exit({1: np.full(10, 0.8), 2: np.full(10, 0.8)})
    assert np.all(np.isfinite(p0_t)) and np.all((0.0 <= p0_t) & (p0_t <= p1_t) & (p1_t <= 1.0))

    # 3. Single depth (K = 1)
    ee_k1 = ConformalEarlyExit().fit({1: [0.2, 0.8, 0.6, 0.9]}, {1: [0, 1, 1, 1]}, alpha=0.1)
    ed1, _, _, _, saved1 = ee_k1.predict_exit({1: [0.5, 0.9]})
    assert np.all(ed1 == 1) and saved1 == 0.0

    # 4. Deterministic repeated fit() + atomic rollback on invalid fit()
    rng = np.random.default_rng(9)
    S_ok, C_ok = _simulate_looped_outputs(rng, 200, depths=(1, 2, 3))
    ee = ConformalEarlyExit(random_state=7).fit(S_ok, C_ok, alpha=0.05, mode="crc")
    lam_before = ee.lambda_hat_
    ee_repeat = ConformalEarlyExit(random_state=7).fit(S_ok, C_ok, alpha=0.05, mode="crc")
    assert ee_repeat.lambda_hat_ == pytest.approx(lam_before)

    with pytest.raises(ValueError, match="finite"):
        ee.fit({1: [0.5, np.nan], 2: [0.6, 0.7]}, {1: [1, 0], 2: [1, 1]})
    # State preserved after failed fit
    assert ee.lambda_hat_ == pytest.approx(lam_before)

    # 5. Fail-closed parameter & input validation
    with pytest.raises(ValueError):
        ConformalEarlyExit(alpha=1.2)
    with pytest.raises(ValueError):
        ConformalEarlyExit(mode="invalid")
    with pytest.raises(ValueError):
        ConformalEarlyExit(ltt_bound="invalid")
    with pytest.raises(ValueError):
        ConformalEarlyExit(ltt_correction="invalid")
    with pytest.raises(ValueError):
        ConformalEarlyExit(criterion="invalid")
    with pytest.raises(ValueError):
        ConformalEarlyExit().fit({1: [0.5, 0.6]}, {1: [0, 2]})
    with pytest.raises(ValueError):
        ConformalEarlyExit().fit({1: [0.5, 0.6], 2: [0.7, 0.8]}, {1: [0, 1]})
    with pytest.raises(RuntimeError):
        ConformalEarlyExit().predict_exit({1: [0.5]})

    # Lazy export matches direct import
    assert pc.ConformalEarlyExit is ConformalEarlyExit
