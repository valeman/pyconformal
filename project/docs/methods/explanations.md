# Calibrated explanations

> [!TIP] Guarantee
> **Uncertainty-aware local explanations** built directly on `VennAbers` (calibrated probability intervals $[p_0, p_1]$ for classification and probabilistic threshold regression) and `ConformalPredictiveSystem` (calibrated medians and $(1-\alpha)$ intervals for regression) — implementing Löfström et al. (*Expert Systems with Applications* 2024; *Machine Learning* 2025; *Fast Calibrated Explanations* 2025) in **pure NumPy + optional Numba** with zero external XAI, tree, or dataframe dependencies.

Unlike standard XAI methods (SHAP, LIME) that output point-estimate feature attributions for potentially overconfident raw models, `CalibratedExplainer` calibrates the underlying model first and gives **every feature attribution and counterfactual rule a rigorous uncertainty interval**:

* **Factual explanations (`explain_factual`):** depth-1 supervised split rules with signed weights and `[weight_low, weight_high]` uncertainty intervals (an interval crossing `0` flags uncertain directional impact).
* **Alternative / counterfactual explanations (`explore_alternatives`):** multi-bin what-if rules with calibrated `(prediction, low, high)` and `ensured=True` filtering (rejecting out-of-distribution alternatives whose uncertainty interval is wider than the factual prediction).
* **Fast Calibrated Explanations (`explain_fast`):** precomputes calibration-set perturbation tables once so test-time explanations require **zero model perturbations**.
* **Conjunctive rules (`add_conjunctions`):** pairwise interaction rules (`rule_a AND rule_b`) evaluated in one batched pass.
* **Opt-in on any `pyconformal` model:** call `.explain(X_test, X_cal=..., y_cal=..., kind="factual"|"alternative"|"fast")` directly on any estimator-backed `VennAbers`, `ConformalPredictiveSystem`, `SplitConformalRegressor`, or `SplitConformalClassifier` — zero overhead when unused.

```python
import numpy as np
from pyconformal import CalibratedExplainer, ConformalPredictiveSystem
from pyconformal.point_models import Ridge

rng = np.random.default_rng(0)
X = rng.normal(size=(800, 5))
# Features 0 and 1 drive y; features 2..4 are noise
y = 3.0 * X[:, 0] - 2.0 * X[:, 1] + 0.5 * rng.normal(size=800)

model = Ridge(alpha=0.1).fit(X[:300], y[:300])

# 1. Standalone CalibratedExplainer (regression + probabilistic threshold)
exp = CalibratedExplainer(
    model,
    mode="regression",
    alpha=0.10,
    feature_names=["x0", "x1", "noise2", "noise3", "noise4"],
    difficulty="knn",
).calibrate(X[300:600], y[300:600])

factual = exp.explain_factual(X[600:620])
print(factual.summary(0, k=3))

alts = exp.explore_alternatives(X[600:605], ensured=True)
fast = exp.explain_fast(X[600:620])
prob = exp.explain_factual(X[600:605], threshold=0.0)  # calibrated P(Y <= 0 | X)

# 2. Opt-in .explain() layer directly on an existing calibrated model
cps = ConformalPredictiveSystem(model, alpha=0.10).calibrate(X[300:600], y[300:600])
layer_exp = cps.explain(X[600:610], X_cal=X[300:600], y_cal=y[300:600], kind="factual")
assert layer_exp.weights.shape == (10, 5)
```

## Benchmark summary (`pyconformal` vs `calibrated-explanations` vs `SHAP`)

Head-to-head on `RandomForest` across 5 classification & regression benchmarks (single CPU thread, warmed JIT):

| Benchmark | `pyconformal` Factual | `calibrated-explanations` | `SHAP` Tree | `pyconformal` Fast | Speedup vs CE / SHAP | Quality & Uncertainty |
|---|---:|---:|---:|---:|---|---|
| **Breast Cancer** (binary, $d=30$) | **228 ms** | 4,780 ms | 57 ms | **13.5 ms** | **21×** factual / **353×** fast | Spearman vs CE **0.894** |
| **Wine** (3-class, $d=13$) | **50 ms** | 386 ms | 19 ms | **18.0 ms** | **7.8×** factual / **21×** fast | Top-3 vs SHAP **81%**, vs CE **0.862** |
| **Synthetic Clf** (3 signal + 12 noise) | **117 ms** | 1,573 ms | 538 ms | **40.9 ms** | **13.5×** vs CE / **4.6×** vs SHAP | Noise CI covers 0: **66%** |
| **Diabetes** (regression, $d=10$) | **58 ms** | 594 ms | 371 ms | **25.4 ms** | **10.3×** vs CE / **6.4×** vs SHAP | 90% CPS cov **0.988** |
| **Heteroscedastic Reg** (3 signal + 12 noise) | **93 ms** | 2,385 ms | 1,066 ms | **96.4 ms** | **25.6×** vs CE / **11.4×** vs SHAP | Signal Top-3 **99.8%** (SHAP 99.1%), Noise CI covers 0: **100%** |

Full reproducible study and methodology: [Benchmark studies](../benchmarks.md#study-i-pyconformalcalibratedexplainer-vs-calibrated-explanations-shap).
