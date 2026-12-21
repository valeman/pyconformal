"""Comprehensive test suite for ConformalAB (pure-NumPy and optional Numba)."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

import pyconformal.ab as conformal_ab
from pyconformal.ab import (
    NUMBA_AVAILABLE,
    ABTestResult,
    ConformalAB,
    SequentialABResult,
    SequentialConformalAB,
    SRMResult,
    check_srm,
)
from pyconformal.ab import _kernels as K


# ---------------------------------------------------------------------------
# 1. Dependency Hygiene (Zero Heavy Imports in src/)
# ---------------------------------------------------------------------------
def test_zero_forbidden_imports_in_src():
    src_dir = Path(__file__).resolve().parents[1] / "src" / "pyconformal" / "ab"
    forbidden = {"scipy", "sklearn", "statsmodels", "pandas", "torch", "jax"}
    py_files = list(src_dir.glob("*.py"))
    assert len(py_files) >= 4
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, f"Forbidden import {top!r} in {path.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden, f"Forbidden import {top!r} in {path.name}"


# ---------------------------------------------------------------------------
# 2. Exact Mathematical Equivalence: Fast O(B) Quadratic vs Brute-Force Chung-Romano
# ---------------------------------------------------------------------------
def _bruteforce_chung_romano_pval(T: np.ndarray, y_adj: np.ndarray, tau0: float, perms: np.ndarray, perm_is_control: bool) -> float:
    n = T.shape[0]
    t_mask = T > 0.5
    n1 = int(np.sum(t_mask))
    n0 = n - n1
    y0 = y_adj - tau0 * T
    m1 = float(np.mean(y0[t_mask]))
    m0 = float(np.mean(y0[~t_mask]))
    se2_obs = float(np.var(y0[t_mask], ddof=1)) / n1 + float(np.var(y0[~t_mask], ddof=1)) / n0
    t_obs2 = ((m1 - m0) ** 2) / se2_obs
    ge = 0
    for b in range(perms.shape[0]):
        sel = np.zeros(n, dtype=bool)
        sel[perms[b]] = True
        if perm_is_control:
            sel = ~sel
        pm1 = float(np.mean(y0[sel]))
        pm0 = float(np.mean(y0[~sel]))
        se2 = float(np.var(y0[sel], ddof=1)) / n1 + float(np.var(y0[~sel], ddof=1)) / n0
        if ((pm1 - pm0) ** 2) >= t_obs2 * max(se2, 1e-24) * (1.0 - 1e-12):
            ge += 1
    return (ge + 1.0) / (perms.shape[0] + 1.0)


@pytest.mark.parametrize("pi", [0.15, 0.5, 0.85])
def test_studentized_perm_quadratic_matches_bruteforce_and_parity(pi: float):
    rng = np.random.default_rng(123 + int(pi * 100))
    n = 120
    T = (rng.random(n) < pi).astype(np.float64)
    # Include huge offset 1e6 to test cancellation-free centering!
    y_adj = 1e6 + 0.6 * T + rng.standard_normal(n) * (1.0 + 1.5 * T)
    n1 = int(np.sum(T > 0.5))
    n0 = n - n1
    perm_is_control = n0 < n1
    k = n0 if perm_is_control else n1
    perms = np.vstack([rng.choice(n, size=k, replace=False) for _ in range(199)])

    res_np = K._studentized_2sample_perm_ci_np(T, y_adj, perms, 0.05, perm_is_control)
    bf_p0 = _bruteforce_chung_romano_pval(T, y_adj, 0.0, perms, perm_is_control)
    assert math.isclose(res_np[3], bf_p0, abs_tol=1e-12)

    # Check boundary p-values around CI endpoints match brute-force
    eps = 1e-4
    assert _bruteforce_chung_romano_pval(T, y_adj, res_np[1] + eps, perms, perm_is_control) >= 0.05
    assert _bruteforce_chung_romano_pval(T, y_adj, res_np[1] - eps, perms, perm_is_control) < 0.05
    assert _bruteforce_chung_romano_pval(T, y_adj, res_np[2] - eps, perms, perm_is_control) >= 0.05
    assert _bruteforce_chung_romano_pval(T, y_adj, res_np[2] + eps, perms, perm_is_control) < 0.05

    if NUMBA_AVAILABLE:
        res_nb = K._studentized_2sample_perm_ci_nb(T, y_adj, perms, 0.05, perm_is_control)
        for a, b in zip(res_nb, res_np):
            assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


@pytest.mark.skipif(not NUMBA_AVAILABLE, reason="Numba not installed")
def test_numba_vs_numpy_full_kernel_parity():
    rng = np.random.default_rng(77)
    n = 150
    T = (rng.random(n) < 0.35).astype(np.float64)
    # Include ties in Y to verify tie-safe midrank parity
    Y = np.round(0.5 * T + rng.standard_normal(n), 1)
    n1 = int(np.sum(T > 0.5))
    perms = np.vstack([rng.choice(n, size=n1, replace=False) for _ in range(149)])

    # Rank p-value parity
    for tau0 in (-0.5, 0.0, 0.4, 1.2):
        p_nb, d_nb = K._rank_2sample_perm_pval_nb(T, Y, tau0, perms, False)
        p_np, d_np = K._rank_2sample_perm_pval_np(T, Y, tau0, perms, False)
        assert math.isclose(p_nb, p_np, abs_tol=1e-12)
        assert math.isclose(d_nb, d_np, abs_tol=1e-12)

    # Wild CI parity (with large mean shift 1e5)
    phi = 1e5 + rng.standard_normal(n) * 2.0 + 0.5
    W = np.where(rng.integers(0, 2, size=(199, n)) == 0, -1.0, 1.0)
    w_nb = K._mean_wild_ci_nb(phi, W, 0.05)
    w_np = K._mean_wild_ci_np(phi, W, 0.05)
    for a, b in zip(w_nb, w_np):
        assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)

    # Predictable DR stream chunk parity
    X = rng.standard_normal((n, 4))
    G1 = np.eye(5) * 5.0
    G2 = G1.copy()
    r1 = np.zeros(5)
    r2 = np.zeros(5)
    b1 = np.zeros(5)
    b2 = np.zeros(5)
    out_nb = K._predictable_dr_stream_chunk_nb(T, Y, X, True, 0.35, 0, 0.0, 0.0, 0.0, 0.0, G1, r1, b1)
    out_np = K._predictable_dr_stream_chunk_np(T, Y, X, True, 0.35, 0, 0.0, 0.0, 0.0, 0.0, G2, r2, b2)
    np.testing.assert_allclose(out_nb[0], out_np[0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(b1, b2, rtol=1e-10, atol=1e-10)

    # Betting ONS & CI parity
    u = rng.uniform(0.05, 0.95, size=200)
    s_nb = K._betting_ons_stream_nb(u, 0.5, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)
    s_np = K._betting_ons_stream_np(u, 0.5, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)
    for a, b in zip(s_nb, s_np):
        assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)

    ci_nb = K._betting_ci_from_u_nb(u, 0.1, 0.9, 0.05)
    ci_np = K._betting_ci_from_u_np(u, 0.1, 0.9, 0.05)
    for a, b in zip(ci_nb, ci_np):
        assert math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-8)


def test_draw_perms_valid_subsets():
    rng = np.random.default_rng(42)
    perms = K.draw_perms(50, 12, 100, rng)
    assert perms.shape == (100, 12)
    assert perms.dtype == np.int64
    for b in range(100):
        row = perms[b]
        assert np.all((row >= 0) & (row < 50))
        assert np.unique(row).size == 12


# ---------------------------------------------------------------------------
# 3. Fixed-Horizon ConformalAB API & Statistical Properties
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["auto", "wild", "signflip", "rank"])
def test_fixed_horizon_all_methods_basic_and_summary(method: str):
    rng = np.random.default_rng(2026)
    n = 400
    T = (rng.random(n) < 0.5).astype(np.float64)
    X = rng.standard_normal((n, 3))
    Y = 2.0 + 1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * T + rng.standard_normal(n)

    ab = ConformalAB(alpha=0.05, method=method, n_perm=499, target_ratio=0.5, random_state=42)
    res = ab.fit(T, Y, X)
    assert isinstance(res, ABTestResult)
    assert res.ci[0] < res.ate < res.ci[1]
    assert res.ci[0] <= 0.5 <= res.ci[1]
    assert res.significant is True
    assert res.p_value < 0.05
    assert res.variance_reduction > 0.55
    assert res.srm is not None
    assert not res.srm.is_srm
    txt = res.summary()
    assert f"method={method}" in txt
    assert "CUPED/CUPAC" in txt


def test_fixed_horizon_cuped_high_variance_reduction():
    rng = np.random.default_rng(7)
    n = 600
    T = (rng.random(n) < 0.5).astype(np.float64)
    X = rng.standard_normal((n, 2))
    # R^2 ~ 0.80
    Y = 5.0 + 2.0 * X[:, 0] + 0.25 * T + rng.standard_normal(n)
    res_no_x = ConformalAB(n_perm=399, random_state=1).fit(T, Y)
    res_with_x = ConformalAB(n_perm=399, random_state=1).fit(T, Y, X)
    w_no_x = res_no_x.ci[1] - res_no_x.ci[0]
    w_with_x = res_with_x.ci[1] - res_with_x.ci[0]
    assert res_with_x.variance_reduction > 0.70
    assert w_with_x < 0.60 * w_no_x


def test_fixed_horizon_whale_97_3_rollout_bounded_and_sane():
    rng = np.random.default_rng(99)
    n = 800
    T = (rng.random(n) < 0.03).astype(np.float64)
    if T.sum() < 15:
        T[:20] = 1.0
    X = np.where(rng.random(n) < 0.18, np.exp(rng.normal(0.0, 1.2, size=n)), 0.0)
    post = np.where(rng.random(n) < 0.18, np.exp(rng.normal(0.0, 1.35, size=n)), 0.0)
    Y = 0.55 * X + post + 0.4 * T

    res = ConformalAB(method="auto", n_perm=499, random_state=12).fit(T, Y, X)
    assert math.isfinite(res.ci[0]) and math.isfinite(res.ci[1])
    assert res.ci[1] > res.ci[0]


def test_fixed_horizon_rank_crushes_pareto_whales():
    rng = np.random.default_rng(314)
    n = 400
    T = (rng.random(n) < 0.5).astype(np.float64)
    X = rng.standard_normal((n, 2))
    signs = np.where(rng.integers(0, 2, size=n) == 0, -1.0, 1.0)
    Y = 1.0 + 1.0 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * T + signs * rng.pareto(1.35, size=n)

    res_auto = ConformalAB(method="auto", n_perm=399, random_state=5).fit(T, Y, X)
    res_rank = ConformalAB(method="rank", n_perm=399, random_state=5).fit(T, Y, X)
    assert res_rank.ci[0] <= 0.5 <= res_rank.ci[1]
    assert (res_rank.ci[1] - res_rank.ci[0]) < 0.5 * (res_auto.ci[1] - res_auto.ci[0])


def test_fixed_horizon_no_covariates_and_binary():
    rng = np.random.default_rng(11)
    n = 800
    T = (rng.random(n) < 0.5).astype(np.float64)
    Y = (rng.random(n) < np.where(T > 0.5, 0.14, 0.08)).astype(np.float64)
    res = ConformalAB(method="auto", n_perm=499, random_state=3).fit(T, Y)
    assert res.variance_reduction == 0.0
    assert res.significant is True
    assert res.ci[0] > 0.0


# ---------------------------------------------------------------------------
# 4. Anytime-Valid SRM Detection
# ---------------------------------------------------------------------------
def test_check_srm_detects_bug_and_passes_clean_split():
    clean = check_srm(5020, 4980, target_ratio=0.5, alpha=0.001)
    assert isinstance(clean, SRMResult)
    assert not clean.is_srm
    assert clean.e_value < 10.0
    assert "OK" in clean.summary()

    broken = check_srm(5500, 4500, target_ratio=0.5, alpha=0.001)
    assert broken.is_srm
    assert broken.e_value > 1e10
    assert broken.p_value_anytime < 1e-10
    assert "SRM DETECTED" in broken.summary()

    # Empty sample edge case
    empty = check_srm(0, 0, target_ratio=0.5)
    assert not empty.is_srm and empty.e_value == 1.0


# ---------------------------------------------------------------------------
# 5. Anytime-Valid SequentialConformalAB (Streaming & Batch Parity + Power/FPR)
# ---------------------------------------------------------------------------
def test_sequential_dr_cs_streaming_equals_batch_bit_exact():
    rng = np.random.default_rng(88)
    n = 1200
    T = (rng.random(n) < 0.5).astype(np.float64)
    X = rng.standard_normal((n, 4))
    Y = 1.0 + X @ np.array([1.2, -0.9, 0.7, -0.5]) + 0.35 * T + rng.standard_normal(n)

    # Batch run
    seq_batch = SequentialConformalAB(alpha=0.05, pi=0.5, method="dr_cs")
    res_batch = seq_batch.run(T, Y, X, peek_every=100)
    assert isinstance(res_batch, SequentialABResult)
    assert res_batch.rejected is True
    assert res_batch.stop_time is not None and res_batch.stop_time <= n
    assert res_batch.ci[0] > 0.0
    assert "REJECTED" in res_batch.summary()
    assert len(res_batch.history["t"]) == 12

    # Streaming mini-batches of irregular sizes
    seq_stream = SequentialConformalAB(alpha=0.05, pi=0.5, method="dr_cs")
    splits = [17, 63, 140, 311, 600, 889, 1200]
    prev = 0
    for s in splits:
        seq_stream.update(T[prev:s], Y[prev:s], X[prev:s])
        prev = s
    res_stream = seq_stream.result()
    assert math.isclose(res_batch.ate, res_stream.ate, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(res_batch.ci[0], res_stream.ci[0], rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(res_batch.ci[1], res_stream.ci[1], rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(res_batch.e_value, res_stream.e_value, rel_tol=1e-12, abs_tol=1e-12)


def test_sequential_betting_exact_bounded_and_streaming_parity():
    rng = np.random.default_rng(101)
    n = 1500
    T = (rng.random(n) < 0.5).astype(np.float64)
    # Rescaled bounded revenue in [10, 20] (tests non-[0,1] bounds!)
    p_i = np.where(T > 0.5, 0.28, 0.14)
    Y = 10.0 + 10.0 * (rng.random(n) < p_i).astype(np.float64)

    seq1 = SequentialConformalAB(alpha=0.05, pi=0.5, method="auto", bounds=(10.0, 20.0))
    res1 = seq1.run(T, Y, peek_every=150)
    assert res1.method == "betting"
    assert res1.rejected is True
    assert res1.e_value >= 20.0
    assert res1.ci[0] > 0.0 and res1.ci[1] <= 10.0

    seq2 = SequentialConformalAB(alpha=0.05, pi=0.5, method="betting", bounds=(10.0, 20.0))
    seq2.update(T[:400], Y[:400], compute_ci=False)
    seq2.update(T[400:1000], Y[400:1000], compute_ci=False)
    res2 = seq2.update(T[1000:], Y[1000:], compute_ci=True)
    assert math.isclose(res1.e_value, res2.e_value, rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(res1.ci[0], res2.ci[0], rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(res1.ci[1], res2.ci[1], rel_tol=1e-9, abs_tol=1e-9)


def test_sequential_anytime_fpr_controlled_under_continuous_peeking():
    # Fast smoke verification across 80 null streams x 40 peeks each
    rng = np.random.default_rng(2027)
    rej_dr = 0
    rej_bet = 0
    for _ in range(80):
        n = 600
        T = (rng.random(n) < 0.5).astype(np.float64)
        X = rng.standard_normal((n, 2))
        Y_cont = 1.0 + X[:, 0] - 0.5 * X[:, 1] + rng.standard_normal(n)
        Y_bin = (rng.random(n) < 0.03).astype(np.float64)

        if SequentialConformalAB(alpha=0.05, pi=0.5, method="dr_cs").run(T, Y_cont, X, peek_every=15).rejected:
            rej_dr += 1
        if SequentialConformalAB(alpha=0.05, pi=0.5, method="betting", bounds=(0.0, 1.0)).run(
            T, Y_bin, peek_every=15, compute_history_ci=False
        ).rejected:
            rej_bet += 1

    # Target <= 5% (<= 11/80 leaves wide binomial margin while catching peeking inflation ~35%!)
    assert rej_dr <= 10
    assert rej_bet <= 6


# ---------------------------------------------------------------------------
# 6. Input Validation & Edge Cases
# ---------------------------------------------------------------------------
def test_validation_errors():
    with pytest.raises(ValueError, match="alpha"):
        ConformalAB(alpha=1.2)
    with pytest.raises(ValueError, match="method"):
        ConformalAB(method="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="binary"):
        ConformalAB().fit(np.array([0, 1, 2, 0]), np.array([1.0, 2.0, 3.0, 4.0]))
    with pytest.raises(ValueError, match="at least 2"):
        ConformalAB().fit(np.array([1, 0, 0, 0]), np.array([1.0, 2.0, 3.0, 4.0]))
    with pytest.raises(ValueError, match="bounds"):
        SequentialConformalAB(method="betting", bounds=None)
    with pytest.raises(ValueError, match="outside declared bounds"):
        SequentialConformalAB(method="betting", bounds=(0.0, 1.0)).update(np.array([0, 1]), np.array([0.0, 1.5]))
    with pytest.raises(ValueError, match="target_ratio"):
        check_srm(50, 50, target_ratio=1.0)
    import pyconformal as pc
    assert pc.ConformalAB is ConformalAB
    assert pc.SequentialConformalAB is SequentialConformalAB
    assert pc.check_srm is check_srm
