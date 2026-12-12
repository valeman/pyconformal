---
name: pyconformal
description: >-
  Decision guide and implementation runbook for selecting, configuring, and
  verifying conformal prediction methods in pyconformal (83 estimator classes,
  NumPy-only core). Use this skill whenever the user wants prediction intervals,
  prediction sets, Venn-Abers probability calibration, predictive distributions,
  time-series or panel conformal forecasting, conformal risk control, FDR
  selection, LLM factuality filtering, conformal object detection, anomaly
  detection, calibrated explanations, or asks which pyconformal method to use
  for a given dataset or guarantee.
---

# pyconformal Method Selection & Usage Guide

`pyconformal` exposes 83 conformal and forecasting estimator classes behind one uniform interface with **NumPy as the only required dependency** (`pip install "pyconformal[fast]"` adds optional Numba speed-ups).

## 1. Pick the Right Method (Top-Level Router)

Identify the user's **data regime**, **target type**, and **coverage requirement**, then open the matching reference guide for exact parameters, trade-offs, and runnable code templates:

| Problem / Regime | Default First Choice | Detailed Reference |
|---|---|---|
| **Tabular regression (exchangeable, point model)** | `SplitConformalRegressor` (plain, `groups=`, `sigma=`, `weights=`) | [tabular-regression.md](./references/tabular-regression.md) |
| **Tabular regression — conditional coverage / nonlinear heteroscedasticity / high-$d$** | `QuantileBoostMondrianRegressor` (exact strata) or `RelevanceWeightedLocalizedRegressor` (smooth kernel) or `ConditionalConformalRegressor` (overlapping $\Phi(X)$) | [tabular-regression.md](./references/tabular-regression.md) |
| **Tabular regression — tiny dataset (cannot spare a calibration split)** | `CrossConformalRegressor` (CV+/Jackknife+) or `FullConformalRegressor` (exact transductive Ridge) | [tabular-regression.md](./references/tabular-regression.md) |
| **Quantile regression / full quantile grid (CatBoost, LightGBM, XGBoost, Forest)** | Single level: `ConformalizedQuantileRegressor` · Full grid: `ConformalizedMultiQuantileRegressor` (`scale_mode="adaptive"`) · Multi-modal: `ConformalThresholdedIntervals` | [tabular-regression.md](./references/tabular-regression.md) |
| **Multi-output `(N, D)` / survival / causal & econometrics (ITE, IV, Synthetic Control)** | `CopulaConformalRegressor` / `EllipsoidalConformalRegressor` · `ConformalSurvivalRegressor` · `ConformalITE` / `ConformalSensitivityITE` · `ConformalIVRegressor` / `ConformalIVParameter` (`Sieve2SLS`) · `ConformalSyntheticControl` | [tabular-regression.md](./references/tabular-regression.md) |
| **Classification prediction sets (tabular, many-class, label shift, graphs)** | `SplitConformalClassifier` (`score="aps"|"raps"|"socop"|"lac"|"saps"`) · `ClusteredConformalClassifier` · `LabelShiftConformalClassifier` · `GraphConformalClassifier` | [classification-and-prob.md](./references/classification-and-prob.md) |
| **Calibrated probabilities or full predictive CDF / CRPS** | `VennAbers` / `CrossVennAbers` · `ConformalPredictiveSystem` · `ConformalDistributionRegressor` | [classification-and-prob.md](./references/classification-and-prob.md) |
| **Time series — series only (no base model)** | `CSPAuto` (#1 in 66-method study on 50,143 series) | [timeseries-and-panels.md](./references/timeseries-and-panels.md) |
| **Time series — one-step forecasts under drift / shift** | `RCI`, `DtACI`, `AgACI`, `ConformalPID`, or `AdaptiveConformalInference` | [timeseries-and-panels.md](./references/timeseries-and-panels.md) |
| **Time series — streaming multi-quantile grid under shift & spikes** | `OnlineMultiQuantileConformalRegressor` (`DynaMQCQR`) or `MultiQT` | [timeseries-and-panels.md](./references/timeseries-and-panels.md) |
| **Time series — no calibration split / multi-step horizons** | `EnbPI` / `SPCI` / `KOWCPI` · `MultiStepSplitConformal` / `AcMCP` | [timeseries-and-panels.md](./references/timeseries-and-panels.md) |
| **Panel of many series (cross-sectional / partial feedback)** | `WeightedTQA` (sets/intervals) or `PanelPredictiveSystem` (full CDFs) | [timeseries-and-panels.md](./references/timeseries-and-panels.md) |
| **Bounded risk, decisions, FDR screening, e-values, LLM claims** | `ConformalRiskControl`, `LearnThenTest`, `ConformalDecisionControl`, `ConformalSelector`, `ConformalEPredictor`, `ConformalLanguageFilter` | [risk-xai-vision-llm.md](./references/risk-xai-vision-llm.md) |
| **Object detection, anomaly detection, drift martingales, XAI** | `ConformalObjectDetector`, `ConformalAnomalyDetector`, `ConformalMartingale`, `CalibratedExplainer` (or `.explain()` on any model) | [risk-xai-vision-llm.md](./references/risk-xai-vision-llm.md) |

## 2. Uniform Interface Pattern

Every tabular estimator supports **both** a model-wrapping route and a model-free route (when predictions come from PyTorch, CatBoost, SQL, or another service):

```python
# Route A: wrap any model with .fit() / .predict() (or .predict_proba())
cp = SplitConformalRegressor(model, alpha=0.1)
cp.fit(X_train, y_train)          # skip if model is already fitted
cp.calibrate(X_cal, y_cal)        # MUST be disjoint from X_train
intervals = cp.predict_interval(X_test)  # shape (n, 2)

# Route B: model-free from precomputed predictions
cp = SplitConformalRegressor(alpha=0.1)
cp.calibrate(y_pred=pred_cal, y=y_cal)
intervals = cp.predict_interval(y_pred=pred_test)
```

Online / time-series estimators add `.threshold()`, `.update(...)`, and `.run(...)` (which replays a stream strictly causally, issuing each interval before revealing the outcome).

## 3. Critical Pitfalls & Guarantee Rules

Always check these seven rules before recommending or writing `pyconformal` code:

1. **Never calibrate on training data.** Residuals on `X_train` are artificially small and destroy finite-sample validity. If you cannot hold out a calibration split, use `CrossConformalRegressor`, `FullConformalRegressor`, or `EnbPI`.
2. **Do not use static split CP on drifting time series.** Under temporal shift or autocorrelation, exchangeability fails—use `CSPAuto`, `RCI`, `DtACI`, `AgACI`, `ConformalPID`, `MultiQT`, or `DynaMQCQR`.
3. **Be explicit about approximate vs. exact guarantees.**
   - Exact finite-sample marginal validity (under exchangeability): `SplitConformalRegressor`, `SplitConformalClassifier`, `ConformalizedQuantileRegressor`, `ConformalizedMultiQuantileRegressor` (`scale_mode="additive"` or `"adaptive"`), `QuantileBoostMondrianRegressor` (stratum-conditional), `LocalizedConformalRegressor` (`mode="rlcp"`), `FullConformalRegressor`, `ConformalPredictiveSystem`, `ConformalRiskControl`, `ConformalSelector`, `ConformalObjectDetector`, `ConformalAnomalyDetector`, `GraphConformalClassifier`.
   - Exact long-run adversarial coverage: `AdaptiveConformalInference`, `DtACI`, `ConformalPID`, `DynaMQCQR`, `MultiQT` (fixed step) — **only when `clip=False`**. Setting `clip=True` guarantees finite intervals at the cost of dropping the formal coverage guarantee.
   - Approximate / heuristic (no finite-sample guarantee): `AgACI`, `NonexchangeableConformal`, `EnbPI`, `SPCI`, `CSPAuto`, `RelevanceWeightedLocalizedRegressor`, and `ConformalInterquantileRegressor(window="shortest")`.
4. **Use `scale_mode="adaptive"` for multi-quantile GBDTs.** Multiplicative CQR-r (`scale_mode="multiplicative"`) explodes in width whenever a tree leaf predicts collapsed local IQR $w_k(x)\approx 0$. `ConformalizedMultiQuantileRegressor(..., scale_mode="adaptive", enforce_monotonicity=True)` avoids width explosion, keeps exact split-conformal validity, and enforces 0% quantile crossing.
5. **Respect small-sample stratification limits.** Mondrian (`groups=`) and `QuantileBoostMondrianRegressor` (`n_bins=4`) need at least ~30 calibration points per stratum. For tiny calibration sets ($n_{\mathrm{cal}} < 150$), lower `n_bins=2` or use `SplitConformalRegressor` / `CrossConformalRegressor`.
6. **Avoid `scikit-learn` / `scipy` if the user wants zero extra deps.** `pyconformal` ships fast pure-NumPy/Numba built-ins: `QuantileForest`, `QuantileBooster`, `pyconformal.point_models` (`Ridge`, `KNeighbors`, `ExtraTrees`, `linear_quantile_regression`), `stl`, `mstl`, and `pyconformal.evaluation`.
7. **Always verify coverage and conditional quality.** Check marginal coverage, interval sharpness, crossing rate (for multi-quantile grids), and conditional coverage via `pyconformal.evaluation` (`worst_slab_coverage`, `conditional_coverage_diagnostic`, `interval_metrics`, `rcwis`).

## 4. Quick Verification Snippet

After generating code for the user, verify intervals or sets before finishing:

```python
import numpy as np
from pyconformal import evaluation as ev

# Regression interval sanity check
cov = float(np.mean((y_test >= iv[:, 0]) & (y_test <= iv[:, 1])))
assert np.all(iv[:, 0] <= iv[:, 1]), "inverted intervals"
wsc = ev.worst_slab_coverage(X_test, (y_test >= iv[:, 0]) & (y_test <= iv[:, 1]))
print(f"target={1 - alpha:.2f}  marginal={cov:.3f}  worst_slab={wsc['wsc']:.3f}  search_wsc={wsc['search_wsc']:.3f}")
```
