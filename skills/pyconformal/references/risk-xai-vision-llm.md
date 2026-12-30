# Risk Control, Decisions, Selection, E-Values, Vision, LLMs, XAI & Evaluation

Use this reference for generalized conformal guarantees beyond standard prediction intervals/sets, plus calibrated explanations and evaluation diagnostics.

## Specialized Conformal Families

| Problem | Recommended Class | Guarantee | Key Notes |
|---|---|---|---|
| **Bounded monotone loss $\ell(\lambda)\in[0,B]$ (e.g. FNR, IoU, recall)** | `ConformalRiskControl` | Exact $\E[\ell(\hat{\lambda})] \le \alpha$ | Tune threshold $\lambda$ on a 1-D grid of calibration losses |
| **Arbitrary / non-monotone bounded loss with high-prob control** | `LearnThenTest` | $\Prob(R(\hat{\lambda}) \le \alpha) \ge 1-\delta$ | Log-space Binomial / Hoeffding / Bentkus / HB p-values + FWER (`bonferroni`, `holm`, `fixed_sequence`) |
| **Online decision-parameter calibration on drifting streams** | `ConformalDecisionControl` | Long-run decision risk $\le \alpha$ | Returns `DecisionResult` |
| **Candidate screening / shortlisting ($Y_j > c_j$)** | `ConformalSelector` | Exact finite-sample FDR $\le q$ | Distribution-free Benjamini–Hochberg conformal selection |
| **Conformal e-values & combining multiple predictors** | `ConformalEPredictor` | Exact e-value validity ($\E[E]\le 1$) | `calibrator="power"|"ratio"`; valid arithmetic merging under arbitrary dependence |
| **LLM claim-level factuality filtering** | `ConformalLanguageFilter` | Exact `guarantee="all_factual"` or `"fdr"` | Zero-SDK; operates on claim confidence scores with $O(NK\log(NK))$ sweep-line |
| **Adaptive-depth / looped-transformer early-exit calibration** | `ConformalEarlyExit` | Exact CRC ($\E[\text{excess}] \le \alpha$) or LTT ($\Prob \ge 1-\delta$) | Venn-Abers per-depth calibration (`transfer_depth=`) + stopping threshold $\hat{\lambda}$ |
| **2-D object detection bounding boxes `(N, 4)`** | `ConformalObjectDetector` | Exact finite-sample box containment $\ge 1-\alpha$ | Modes: `additive`, `multiplicative`, `additive_coordinate`, `multiplicative_coordinate`; supports `groups=` & `clip_bounds=` |
| **Outlier / anomaly detection (p-values + FDR)** | `ConformalAnomalyDetector` | Exact deterministic or smoothed p-values + BH FDR | Supports `groups=` and `.bh_select(...)` |
| **Online exchangeability / drift testing** | `ConformalMartingale` | All-time false-alarm control $\le 1/c$ (Ville) | Modes: `"jumper"`, `"power"`, `"mixture"`; returns `MartingaleResult` |
| **Uncertainty-aware local feature explanations (XAI)** | `CalibratedExplainer` (or `model.explain(...)`) | Calibrated `[low, high]` rule weights via `VennAbers` / `ConformalPredictiveSystem` | Supports factual rules, `explore_alternatives(ensured=True)`, `add_conjunctions()`, and `explain_fast()`; ships 4 discretizers (`BinaryEntropyDiscretizer`, `EntropyDiscretizer`, `BinaryRegressorDiscretizer`, `RegressorDiscretizer`) |

## Built-In Diagnostics (`pyconformal.evaluation`)

Always validate conformal predictors beyond raw marginal coverage:

- **Conditional coverage diagnostics:** `worst_slab_coverage` (WSC, Cauchois et al. 2021), `conditional_coverage_diagnostic` (ERT, Brier gain, worst-decile coverage), `size_stratified_coverage`.
- **Time-series & study evaluation:** `rolling_origin_design`, `SplitConformalReference`, `rolling_coverage`, `interval_metrics`, `point_metrics`, `distribution_metrics`, `rcwis`, `pfva`.
- **Probabilistic & calibration curves:** `reliability_curve`, `pit_calibration`.

## Copy-Paste Templates

### Conformal Risk Control & Calibrated Explanations

```python
from pyconformal import ConformalRiskControl, CalibratedExplainer
from pyconformal.point_models import ExtraTrees

# 1. Exact expected-risk control for any bounded monotone loss L_cal of shape (n_cal, n_lambdas)
crc = ConformalRiskControl(alpha=0.1, B=1.0).calibrate(losses=L_cal, lambdas=lambda_grid)
lam_hat = crc.lambda_hat_

# 2. Uncertainty-aware factual & ensured counterfactual explanations
model = ExtraTrees(n_estimators=50, random_state=0).fit(X_train, y_train)
explainer = CalibratedExplainer(model, mode="regression").calibrate(X_cal, y_cal)
exps = explainer.explain_factual(X_test[:5])
alts = explainer.explore_alternatives(X_test[:5], ensured=True)
```
