"""Part I Benchmark Study: pyconformal.CalibratedExplainer vs calibrated-explanations vs SHAP.

Evaluates speed, feature-ranking fidelity, uncertainty calibration, noise
uncertainty detection, and ensured counterfactual rates across real and
synthetic classification & regression benchmarks.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
from scipy.stats import spearmanr
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split

import calibrated_explanations as ce_ref
import pyconformal as pc
import shap

warnings.filterwarnings("ignore")


def _top_k_overlap(a: np.ndarray, b: np.ndarray, k: int = 3) -> float:
    ta = set(np.argsort(-np.abs(a))[:k].tolist())
    tb = set(np.argsort(-np.abs(b))[:k].tolist())
    return len(ta & tb) / float(k)


def _mean_spearman(A: np.ndarray, B: np.ndarray) -> float:
    vals = []
    for i in range(A.shape[0]):
        r = spearmanr(np.abs(A[i]), np.abs(B[i])).statistic
        if np.isfinite(r):
            vals.append(float(r))
    return float(np.mean(vals)) if vals else float("nan")


def _bench_classification(name: str, X: np.ndarray, y: np.ndarray, n_test: int = 80, signal_idx=None):
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.45, random_state=42, stratify=y)
    X_cal, X_te, y_cal, y_te = train_test_split(X_tmp, y_tmp, test_size=0.45, random_state=42, stratify=y_tmp)
    X_te, y_te = X_te[:n_test], y_te[:n_test]
    n_classes = int(np.unique(y).size)

    clf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=1).fit(X_tr, y_tr)

    # 1. pyconformal CalibratedExplainer (warmup Numba JIT on 5 rows)
    _ = pc.CalibratedExplainer(clf, random_state=0).calibrate(X_cal, y_cal).explain_factual(X_te[:5])

    t0 = time.perf_counter()
    pce = pc.CalibratedExplainer(clf, random_state=0).calibrate(X_cal, y_cal)
    t_pc_cal = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    pc_fact = pce.explain_factual(X_te)
    t_pc_fact = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    pc_alt = pce.explore_alternatives(X_te, ensured=True)
    t_pc_alt = (time.perf_counter() - t0) * 1000

    # Fast CE: precompute once + test-time explain
    t0 = time.perf_counter()
    pce._ensure_fast_cache()
    t_pc_fast_init = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    pc_fast = pce.explain_fast(X_te)
    t_pc_fast = (time.perf_counter() - t0) * 1000

    # 2. Reference calibrated-explanations (Moffran)
    t0 = time.perf_counter()
    m_ce = ce_ref.CalibratedExplainer(clf, X_cal, y_cal, mode="classification")
    t_ref_cal = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    ref_fact = m_ce.explain_factual(X_te)
    t_ref_fact = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    _ = m_ce.explore_alternatives(X_te)
    t_ref_alt = (time.perf_counter() - t0) * 1000

    # Extract Moffran feature weights for parity check
    ref_w = np.zeros_like(pc_fact.weights)
    for i in range(len(X_te)):
        fw = ref_fact[i].feature_weights["predict"]
        if len(fw) == X.shape[1]:
            ref_w[i] = fw

    # 3. SHAP TreeExplainer
    t0 = time.perf_counter()
    sh_exp = shap.TreeExplainer(clf)
    sh_vals = sh_exp.shap_values(X_te)
    t_shap = (time.perf_counter() - t0) * 1000
    # Extract explained-class SHAP values
    if isinstance(sh_vals, list):
        sh_arr = np.stack(sh_vals, axis=-1)  # (n, d, C)
    else:
        sh_arr = np.asarray(sh_vals)
    if sh_arr.ndim == 3:
        rows = np.arange(len(X_te))
        cls_idx = pc_fact.predicted_class if n_classes > 2 else np.ones(len(X_te), dtype=int)
        sh_w = sh_arr[rows, :, cls_idx]
    else:
        sh_w = sh_arr

    # Metrics
    sp_shap = _mean_spearman(pc_fact.weights, sh_w)
    top3_shap = np.mean([_top_k_overlap(pc_fact.weights[i], sh_w[i], 3) for i in range(len(X_te))])
    sp_ref = _mean_spearman(pc_fact.weights, ref_w) if np.any(ref_w != 0) else float("nan")
    ens_avg = float(np.mean([len(r) for r in pc_alt.rules]))

    noise_str = ""
    if signal_idx is not None:
        sig = set(signal_idx)
        noise_cols = [j for j in range(X.shape[1]) if j not in sig]
        top3_true = np.mean([len(set(np.argsort(-np.abs(pc_fact.weights[i]))[: len(sig)]) & sig) / len(sig) for i in range(len(X_te))])
        top3_sh_true = np.mean([len(set(np.argsort(-np.abs(sh_w[i]))[: len(sig)]) & sig) / len(sig) for i in range(len(X_te))])
        zero_in_noise = float(
            np.mean((pc_fact.weights_low[:, noise_cols] <= 1e-9) & (pc_fact.weights_high[:, noise_cols] >= -1e-9))
        )
        noise_str = f" | SignalTopK: pc={top3_true:.3f} vs SHAP={top3_sh_true:.3f} | Noise-CI-covers-0={zero_in_noise:.1%}"

    print(f"\n[{name}] (n_cal={len(X_cal)}, n_test={len(X_te)}, d={X.shape[1]}, C={n_classes})")
    print(f"  pyconformal CE : cal={t_pc_cal:6.1f}ms | factual={t_pc_fact:6.1f}ms | alt(ens)={t_pc_alt:6.1f}ms | fast={t_pc_fast:5.2f}ms (init {t_pc_fast_init:5.1f}ms)")
    print(f"  Moffran CE     : cal={t_ref_cal:6.1f}ms | factual={t_ref_fact:6.1f}ms | alt     ={t_ref_alt:6.1f}ms")
    print(f"  SHAP Tree      : explain={t_shap:6.1f}ms (no uncertainty intervals, no counterfactuals)")
    print(f"  Speedup vs Moffran: factual={t_ref_fact / max(t_pc_fact, 1e-6):5.1f}x | alt={t_ref_alt / max(t_pc_alt, 1e-6):5.1f}x | fast={t_ref_fact / max(t_pc_fast, 1e-6):6.0f}x")
    print(f"  Agreement: Spearman(|w|, |SHAP|)={sp_shap:.3f}, Top-3 overlap={top3_shap:.3f}, Spearman vs Moffran={sp_ref:.3f}, avg ensured alts={ens_avg:.1f}{noise_str}")


def _bench_regression(name: str, X: np.ndarray, y: np.ndarray, n_test: int = 80, signal_idx=None):
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.45, random_state=42)
    X_cal, X_te, y_cal, y_te = train_test_split(X_tmp, y_tmp, test_size=0.45, random_state=42)
    X_te, y_te = X_te[:n_test], y_te[:n_test]

    reg = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=1).fit(X_tr, y_tr)

    # Warmup
    _ = pc.CalibratedExplainer(reg, mode="regression", alpha=0.10, random_state=0).calibrate(X_cal, y_cal).explain_factual(X_te[:5])

    t0 = time.perf_counter()
    pce = pc.CalibratedExplainer(reg, mode="regression", alpha=0.10, random_state=0).calibrate(X_cal, y_cal)
    t_pc_cal = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    pc_fact = pce.explain_factual(X_te)
    t_pc_fact = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    pc_alt = pce.explore_alternatives(X_te, ensured=True)
    t_pc_alt = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    pce._ensure_fast_cache()
    t_pc_fast_init = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    _ = pce.explain_fast(X_te)
    t_pc_fast = (time.perf_counter() - t0) * 1000

    # Moffran CE regression
    t0 = time.perf_counter()
    m_ce = ce_ref.CalibratedExplainer(reg, X_cal, y_cal, mode="regression")
    t_ref_cal = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    _ = m_ce.explain_factual(X_te)
    t_ref_fact = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    _ = m_ce.explore_alternatives(X_te)
    t_ref_alt = (time.perf_counter() - t0) * 1000

    # SHAP TreeExplainer
    t0 = time.perf_counter()
    sh_w = np.asarray(shap.TreeExplainer(reg).shap_values(X_te))
    t_shap = (time.perf_counter() - t0) * 1000

    cov90 = float(np.mean((y_te >= pc_fact.low) & (y_te <= pc_fact.high)))
    sp_shap = _mean_spearman(pc_fact.weights, sh_w)
    top3_shap = np.mean([_top_k_overlap(pc_fact.weights[i], sh_w[i], 3) for i in range(len(X_te))])
    ens_avg = float(np.mean([len(r) for r in pc_alt.rules]))

    noise_str = ""
    if signal_idx is not None:
        sig = set(signal_idx)
        noise_cols = [j for j in range(X.shape[1]) if j not in sig]
        top3_true = np.mean([len(set(np.argsort(-np.abs(pc_fact.weights[i]))[: len(sig)]) & sig) / len(sig) for i in range(len(X_te))])
        top3_sh_true = np.mean([len(set(np.argsort(-np.abs(sh_w[i]))[: len(sig)]) & sig) / len(sig) for i in range(len(X_te))])
        zero_in_noise = float(
            np.mean((pc_fact.weights_low[:, noise_cols] <= 1e-9) & (pc_fact.weights_high[:, noise_cols] >= -1e-9))
        )
        noise_str = f" | SignalTopK: pc={top3_true:.3f} vs SHAP={top3_sh_true:.3f} | Noise-CI-covers-0={zero_in_noise:.1%}"

    print(f"\n[{name}] (n_cal={len(X_cal)}, n_test={len(X_te)}, d={X.shape[1]})")
    print(f"  pyconformal CE : cal={t_pc_cal:6.1f}ms | factual={t_pc_fact:6.1f}ms | alt(ens)={t_pc_alt:6.1f}ms | fast={t_pc_fast:5.2f}ms (init {t_pc_fast_init:5.1f}ms)")
    print(f"  Moffran CE     : cal={t_ref_cal:6.1f}ms | factual={t_ref_fact:6.1f}ms | alt     ={t_ref_alt:6.1f}ms")
    print(f"  SHAP Tree      : explain={t_shap:6.1f}ms (no uncertainty intervals, no counterfactuals)")
    print(f"  Speedup vs Moffran: factual={t_ref_fact / max(t_pc_fact, 1e-6):5.1f}x | alt={t_ref_alt / max(t_pc_alt, 1e-6):5.1f}x | fast={t_ref_fact / max(t_pc_fast, 1e-6):6.0f}x")
    print(f"  90% CPS coverage={cov90:.3f} | Spearman(|w|, |SHAP|)={sp_shap:.3f}, Top-3={top3_shap:.3f}, avg ensured alts={ens_avg:.1f}{noise_str}")


def main():
    print("=== PART I BENCHMARK: pyconformal.CalibratedExplainer vs Moffran CE vs SHAP ===")
    bc = load_breast_cancer()
    _bench_classification("Breast Cancer (binary)", bc.data, bc.target, n_test=100)

    wine = load_wine()
    _bench_classification("Wine (3-class)", wine.data, wine.target, n_test=35)

    # Synthetic classification with 3 signal + 12 noise features
    rng = np.random.default_rng(7)
    X_s = rng.normal(size=(2000, 15))
    logits = 2.5 * X_s[:, 0] - 2.0 * X_s[:, 1] + 1.8 * X_s[:, 2]
    y_s = (rng.random(2000) < 1.0 / (1.0 + np.exp(-logits))).astype(int)
    _bench_classification("Synthetic Clf (3 signal + 12 noise)", X_s, y_s, n_test=150, signal_idx=[0, 1, 2])

    diab = load_diabetes()
    _bench_regression("Diabetes (regression)", diab.data, diab.target, n_test=80)

    # Synthetic heteroscedastic regression with 3 signal + 12 noise features
    X_r = rng.normal(size=(2500, 15))
    y_r = 3.0 * X_r[:, 0] - 2.5 * X_r[:, 1] + 2.0 * X_r[:, 2] + (0.4 + 0.8 * np.abs(X_r[:, 0])) * rng.normal(size=2500)
    _bench_regression("Heteroscedastic Reg (3 signal + 12 noise)", X_r, y_r, n_test=150, signal_idx=[0, 1, 2])


if __name__ == "__main__":
    main()
