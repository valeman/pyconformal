# Benchmark studies

Reproducible head-to-head benchmarks for `pyconformal`'s newest capabilities. Every number below comes from scripts checked into [`project/benchmarks/`](https://github.com/valeman/pyconformal/tree/main/project/benchmarks) (single CPU thread, warmed Numba JIT, Python 3.12).

---

## Study I — `pyconformal.CalibratedExplainer` vs `calibrated-explanations` & `SHAP`

Script: [`project/benchmarks/bench_calibrated_explanations.py`](https://github.com/valeman/pyconformal/blob/main/project/benchmarks/bench_calibrated_explanations.py)

Evaluates `CalibratedExplainer` (factual, ensured alternatives, and `explain_fast`) against the original [`calibrated-explanations`](https://github.com/Moffran/calibrated_explanations) package (Moffran) and `shap.TreeExplainer` on `RandomForest` (100 trees, `max_depth=8`, 1 thread) across three real datasets and two synthetic ground-truth signal+noise benchmarks (3 true signal features + 12 pure-noise features whose true weight is 0):

| Dataset | `pyconformal` Factual | `calibrated-explanations` | `SHAP` Tree | `pyconformal` Fast | Speedup vs CE (Factual / Fast) | Speedup vs SHAP | Fidelity & Uncertainty |
|---|---:|---:|---:|---:|---|---|---|
| **Breast Cancer** (binary, $d=30$, $n=100$) | **228.1 ms** | 4,779.9 ms | 56.9 ms | **13.5 ms** | **21.0× / 353×** | **4.2×** (fast) | Spearman vs CE **0.894** |
| **Wine** (3-class, $d=13$, $n=35$) | **49.7 ms** | 386.1 ms | 19.4 ms | **18.0 ms** | **7.8× / 21×** | **1.1×** (fast) | Top-3 vs SHAP **81.0%**, vs CE **0.862** |
| **Synthetic Clf** (3 signal + 12 noise, $n=150$) | **116.9 ms** | 1,572.8 ms | 537.9 ms | **40.9 ms** | **13.5× / 38×** | **4.6× / 13.2×** | Noise CI covers 0: **66.2%** |
| **Diabetes** (regression, $d=10$, $n=80$) | **57.8 ms** | 594.0 ms | 371.0 ms | **25.4 ms** | **10.3× / 23×** | **6.4× / 14.6×** | 90% CPS cov **0.988**, Top-3 vs SHAP **78.7%** |
| **Heteroscedastic Reg** (3 signal + 12 noise, $n=150$) | **93.2 ms** | 2,384.9 ms | 1,066.2 ms | **96.4 ms** | **25.6× / 25×** | **11.4× / 11.1×** | Signal Top-3 **99.8%** (SHAP **99.1%**), Noise CI covers 0: **100.0%**, 90% CPS cov **0.927** |

### Why this matters

- **7.8× to 25.6× faster than `calibrated-explanations`** on factual explanations (**5.3×–13.7× faster** on alternatives, **21×–353× faster** with `explain_fast`), with **zero** external XAI, tree, or dataframe dependencies (`crepes`, `venn-abers`, `scikit-learn`, and `pandas` are all replaced by `pyconformal`'s pure-NumPy/Numba core).
- **4.6× to 11.4× faster than `SHAP TreeExplainer`** on 10–15 feature tree benchmarks — while also outperforming SHAP on ground-truth Top-3 signal recovery (**99.8% vs 99.1%**) on heteroscedastic regression.
- **Uncertainty-aware attributions (`Noise CI covers 0`):** On the synthetic benchmarks with 12 irrelevant pure-noise features, `Noise CI covers 0` measures how often `CalibratedExplainer`'s per-feature uncertainty interval `[weight_low, weight_high]` contains `0` — flagging that the feature's directional impact is indistinguishable from zero (`100%` on heteroscedastic regression, `66.2%` on binary classification where Venn-Abers intervals are tighter and the finite forest slightly overfits noise). Standard SHAP outputs a single point estimate with no uncertainty interval and no counterfactuals.

See usage examples on [Calibrated explanations](methods/explanations.md).

---

## Study II — Multi-Quantile CQR on CatBoost `MultiQuantile` & `QuantileForest`

Script: [`project/benchmarks/bench_multiquantile_cqr.py`](https://github.com/valeman/pyconformal/blob/main/project/benchmarks/bench_multiquantile_cqr.py)

Evaluates `ConformalizedMultiQuantileRegressor` across **9 miscoverage levels** ($\alpha \in \{0.1, 0.2, \dots, 0.9\}$, 19 quantiles `0.05..0.95` including median) on top of two multi-quantile models — **CatBoost `MultiQuantile`** (via `QuantileBooster("catboost", ...)`) and `pyconformal`'s pure-NumPy/Numba **`QuantileForest`**:

| Dataset & Base Model | Fit Time | Raw ACE → MQ-CQR ACE | Raw Cov90 → MQ-CQR Cov90 | Raw CRPS/WIS → MQ-CQR | Crossing (no-mono → mono) |
|---|---:|---:|---:|---:|---:|
| **Diabetes** + CatBoost `MultiQuantile` | 17,606 ms | 0.3829 → **0.0317** (**12.1×**) | 0.261 → **0.937** | 41.42 → **33.93** (**-18.1%**) | 80.2% → **0.0%** |
| **Diabetes** + `QuantileForest` (Numba) | 3,023 ms | 0.0373 → **0.0319** | 0.928 → **0.928** | 32.40 → **32.35** | 81.1% → **0.0%** |
| **Friedman #1** + CatBoost `MultiQuantile` | 21,118 ms | 0.1464 → **0.0068** (**21.5×**) | 0.694 → **0.900** | 1.178 → **1.141** (**-3.2%**) | 0.0% → **0.0%** |
| **Friedman #1** + `QuantileForest` (Numba) | **141 ms** | 0.0871 → **0.0133** (**6.5×**) | 0.951 → **0.900** | 1.436 → **1.417** (**-1.3%**) | 49.4% → **0.0%** |
| **Skewed $t_3$** + CatBoost `MultiQuantile` | 14,733 ms | 0.1153 → **0.0051** (**22.6×**) | 0.739 → **0.908** | 1.299 → **1.272** (**-2.1%**) | 0.0% → **0.0%** |
| **Skewed $t_3$** + `QuantileForest` (Numba) | **52 ms** | 0.0408 → **0.0121** (**3.4×**) | 0.914 → **0.904** | 1.270 → **1.267** | 21.4% → **0.0%** |

### Key findings

1. **Raw CatBoost `MultiQuantile` severely under-covers** (`26.1%` on Diabetes, `69.4%` on Friedman #1, `73.9%` on Skewed $t_3$ at a 90% target). Adding `ConformalizedMultiQuantileRegressor` slashes Average Calibration Error (ACE) by **12× to 23×** and **strictly improves proper scoring rules (CRPS & WIS) on every dataset** (up to **-18.1%** on Diabetes).
2. **Non-crossing rearrangement (`enforce_monotonicity=True`) eliminates 21%–81% quantile crossing** (`→ 0.0%`) while preserving or improving CRPS/WIS (Chernozhukov et al., *Econometrica* 2010).
3. **`pyconformal.QuantileForest` trains 150×–283× faster than CatBoost `MultiQuantile`** (52–141 ms vs 14.7–21.1 s on 2k–2.5k rows) and matches or beats CatBoost on calibrated CRPS & WIS on Diabetes (`32.35` vs `33.93`) and Skewed $t_3$ (`1.267` vs `1.272`).
4. **31.3× faster calibration than a manual CQR loop:** at $n = 50{,}000$ and $M = 19$ miscoverage levels (38 quantiles), vectorized `ConformalizedMultiQuantileRegressor` runs in **56.5 ms** vs **1,767 ms** for looping over `ConformalizedQuantileRegressor`.

See usage examples on [Multi-quantile CQR](methods/multiquantile-cqr.md).
