# Classification, Probability Calibration & Predictive Distributions

Use this reference for finite-sample prediction sets, calibrated class probabilities, full predictive CDFs, and distribution-valued outcomes.

## Classification Prediction Sets

| Situation | Recommended Class | Nonconformity Score | Guarantee |
|---|---|---|---|
| **Smallest average set size (can under-cover hard inputs)** | `SplitConformalClassifier` | `score="lac"` (`LAC`) | Exact marginal $\ge 1-\alpha$ |
| **Adaptive sets reflecting per-input difficulty** | `SplitConformalClassifier` | `score="aps"` (`APS`) | Exact marginal $\ge 1-\alpha$ |
| **Adaptive sets with noisy tail probabilities (many classes)** | `SplitConformalClassifier` | `score="raps"` (`RAPS`) or `score="saps"` (`SAPS`) | Exact marginal $\ge 1-\alpha$ |
| **Maximize singleton (size-1) prediction sets** | `SplitConformalClassifier` | `score="socop"` (`SOCOP`) | Exact marginal $\ge 1-\alpha$ |
| **Per-class coverage guarantees (imbalanced classes, enough samples per class)** | `SplitConformalClassifier` | Any score + `class_conditional=True` | Exact per-class $\ge 1-\alpha$ |
| **Per-group coverage guarantees** | `SplitConformalClassifier` | Any score + `groups=` | Exact per-group $\ge 1-\alpha$ |
| **Many classes (50–1,000+) with rare labels** | `ClusteredConformalClassifier` | `LAC` / `APS` / `RAPS` | Exact cluster-conditional $\ge 1-\alpha$ |
| **Test class priors differ from calibration (label shift)** | `LabelShiftConformalClassifier` | + `estimate_label_shift_weights` (MLLS EM) | Valid under true label-shift weights |
| **Node classification on homophilous graphs** | `GraphConformalClassifier` | `method="daps"` (diffusion) or `"cfgnn"` | Exact transductive node marginal $\ge 1-\alpha$ |
| **Multimodal / multiview classification ensembles** | `MultiviewConformalClassifier` | `LAC` / `APS` / `RAPS` / `SAPS` + `pooling="arithmetic"|"geometric"` | Exact finite-sample marginal $\ge 1-\alpha$ + inductive Venn-Abers |

```python
from pyconformal import SplitConformalClassifier

clf = SplitConformalClassifier(alpha=0.1, score="raps", random_state=0)
clf.calibrate(proba=proba_cal, y=y_cal)
pred_sets = clf.predict_set(proba=proba_test)  # boolean mask (n_test, K)
```

## Probability Calibration (Venn-Abers)

Use Venn-Abers when you need **calibrated probabilities** (not sets or intervals) from any binary or multiclass scorer without parametric assumptions (unlike Platt scaling or isotonic regression):

| Situation | Class | Notes |
|---|---|---|
| **Standard calibration split available** | `VennAbers` | Binary (`scores=` or `proba=`) and multiclass (`proba=`). Call `.predict_p0_p1(...)` in binary mode to inspect epistemic uncertainty `[p0, p1]`. |
| **Small $n$ / CV calibration** | `CrossVennAbers` | $K$-fold cross Venn-Abers (`cv=5`). |

```python
from pyconformal import VennAbers

va = VennAbers().calibrate(scores=raw_scores_cal, y=y_bin_cal)
p_cal = va.predict_proba(scores=raw_scores_test)
p0, p1 = va.predict_p0_p1(scores=raw_scores_test)  # exact calibration interval
```

## Full Predictive Distributions

| Situation | Class | Capabilities |
|---|---|---|
| **Full calibrated CDF, arbitrary quantiles, intervals & CRPS for scalar $Y$** | `ConformalPredictiveSystem` | Supports plain, normalized (`sigma=`), Mondrian (`groups=`), and covariate-shift (`weights=`). Methods: `predict_interval`, `predict_quantile`, `predict_cdf`, `crps`. |
| **Target $Y$ is itself an entire distribution (D2D)** | `ConformalDistributionRegressor` | Uses orthogonal cosine basis (`cosine_coefficients`, `cosine_cdf`, `cosine_density`) to produce conformal CDF bands. |
| **Out-of-fold proper-score-guided multi-quantile scale blending** | `ScoreGuidedConformal` | Tunes `rho` on OOF predictions for `objective="crps"|"wis"|"energy_0.5"` while preserving exact split-conformal coverage on untouched calibration rows. |
| **Post-hoc conformalizer for native distributional Foundation Models** | `DistributionalFMConformalizer` | Supports `mode="dcp"` (native bar/CDF density from TabPFNv2.5) and `mode="cqr"` (TabICLv2, Chronos, TimesFM, TiRex quantile grids with optional `nested_union=True`). |

```python
from pyconformal import ConformalPredictiveSystem

cps = ConformalPredictiveSystem().calibrate(y_pred=pred_cal, y=y_cal, sigma=sig_cal)
q = cps.predict_quantile(y_pred=pred_test, q=[0.1, 0.5, 0.9], sigma=sig_test)
cdf = cps.predict_cdf(y_pred=pred_test, y=y_test, sigma=sig_test)
```
