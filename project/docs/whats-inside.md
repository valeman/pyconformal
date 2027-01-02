# What's inside

**83 conformal and forecasting estimator classes** (covering **115+ methods and variants**), **5 classification nonconformity scores**, **17 built-in point models, discretizers, decompositions and building blocks**, and a full **forecast evaluation & conditional diagnostics module** — with **NumPy as the only required dependency**.

## Methods at a glance

| Category | Available | What is included |
|---|---:|---|
| **[Regression, multivariate, survival & causal](#regression)** | **18** *(+ 5 quantile/boosting)* | Split, Full (transductive Burnaev–Vovk ridge), Mondrian (`groups=`), Normalized (`sigma=`), Localized (`RLCP`/`LCP`/`RW-LCP`), Conditional (`Phi(X)` & `QB-Mondrian`), Weighted covariate shift (`weights=`), Jackknife+ & CV+, Multivariate (`CopulaConformalRegressor`, `EllipsoidalConformalRegressor`), Survival (`ConformalSurvivalRegressor`), Causal & Econometrics (`ConformalITE`, `ConformalSensitivityITE`, `ConformalIVRegressor`, `ConformalIVParameter`, `Sieve2SLS`, `ConformalSyntheticControl`); plus [Quantile regression](#quantile-regression) (CQR, Multi-Quantile CQR, CIR, CIR+, CTI) |
| **[Classification & graphs](#classification)** | **4** *(× 5 scores, Mondrian, clustered, label shift, graph)* | `SplitConformalClassifier` (`LAC`, `APS`, `RAPS`, `SAPS`, `SOCOP`, `groups=`, `class_conditional=True`), `ClusteredConformalClassifier` (many classes), `LabelShiftConformalClassifier` (MLLS/weighted), and `GraphConformalClassifier` (DAPS & CF-GNN node classification) |
| **[Probability calibration](#probability-calibration)** | **2** | Inductive `VennAbers` (binary & multiclass) and `CrossVennAbers` |
| **[Predictive distributions](#predictive-distributions)** | **2** *(+ 3 cosine helpers)* | `ConformalPredictiveSystem` (standard, normalized, Mondrian, weighted) and `ConformalDistributionRegressor` (global & localised balls, CDF bands) |
| **[Time series & online](#time-series)** | **45** *(all 66 study configs + DynaMQ-CQR)* | 5 core online (`ACI`, `DtACI`, `AgACI`, `ConformalPID`, `NexCP`), 17 online trackers, 3 bootstrap ensembles (`EnbPI`, `SPCI`, `KOWCPI`), 2 multi-step (`MSCP`, `AcMCP`), 5 online quantile, 3 reservoir/residual/regime, 6 univariate series-only, 2 seasonal pools (`CSP`, `CSPAuto`), `MultiQT`, `DynaMQCQR` |
| **[Panel data](#panel-data)** | **2** | `WeightedTQA` (W-TQA & TQA) and `PanelPredictiveSystem` |
| **[Risk control, decision, selection, e-values, LLMs & XAI](#conformal-risk-control)** | **7** | `ConformalRiskControl`, `LearnThenTest`, `ConformalDecisionControl`, `ConformalSelector` (FDR), `ConformalEPredictor` (e-values & merging), `ConformalLanguageFilter` (LLM factuality), and `CalibratedExplainer` (factual, alternative/ensured, conjunctive & fast calibrated explanations + opt-in `.explain()` on all models) |
| **[Computer vision (object detection)](#computer-vision)** | **1** *(4 box score modes)* | `ConformalObjectDetector` (`additive`, `multiplicative`, `additive_coordinate`, `multiplicative_coordinate`, plus Mondrian `groups=` and `clip_bounds`) |
| **[Anomaly detection & exchangeability](#anomaly-detection)** | **2** | `ConformalAnomalyDetector` (exact/smoothed conformal p-values, Mondrian `groups=`, BH FDR control) and `ConformalMartingale` (Simple Jumper, Power, Mixture) |
| **[Core models & utilities](#core-models-and-utilities)** | **13** *(+ `evaluation`)* | `QuantileForest`, `QuantileBooster`, `Ridge`, `KNeighbors`, `ExtraTrees`, `linear_quantile_regression`, `NadarayaWatsonQuantile`, `MarkovSwitchingAR`, `stl`, `mstl`, `conformal_quantile`, `kaplan_meier`, `estimate_label_shift_weights`, `pyconformal.evaluation` |

Click any method name below for a runnable minimal example.

---

## Regression

| Method | What it gives you | Class or function |
|---|---|---|
| [Split conformal regression](methods/split-regression.md) | Prediction intervals around any regression model. | `SplitConformalRegressor` |
| [Mondrian (group-conditional) conformal prediction](methods/mondrian.md) | One threshold per category, so coverage holds inside every category and not only on average. | `SplitConformalRegressor`, `SplitConformalClassifier`, `ConformalPredictiveSystem` |
| [Normalized (locally adaptive) intervals](methods/normalized.md) | Intervals that are wider where the model is less sure, using a difficulty estimate `sigma`. | `SplitConformalRegressor` |
| [Localized conformal regression (RLCP, LCP & RW-LCP)](methods/localized.md) | Kernel-localized intervals (`RLCP`/`LCP`) and relevance-weighted high-dimensional localization (`RW-LCP`) adapting to feature-space heteroscedasticity. | `LocalizedConformalRegressor`, `RelevanceWeightedLocalizedRegressor` |
| [Conditional conformal regression (overlapping & QB-Mondrian)](methods/conditional.md) | Linear subgroup/basis conditional intervals (`Phi(X)`) and nonlinear depth-2 quantile-boosted Mondrian strata (`QB-Mondrian`) with exact stratum-conditional validity. | `ConditionalConformalRegressor`, `QuantileBoostMondrianRegressor` |
| [Subgroup Robust Empirical Bayes (Subgroup-REB)](methods/subgroup-reb.md) | Borrows strength across subgroups for small-$n_g$ target groups while automatically gating off conflicting sources with exact finite-sample subgroup coverage. | `SubgroupREBConformal`, `SubgroupREBResult` |
| [Extreme conformal prediction (L-Moments)](methods/extreme.md) | Fast closed-form L-moment GPD table-lookup upper bounds for extreme tails ($\alpha = 10^{-3}\text{--}10^{-5}$) where standard split conformal returns $+\infty$. | `LMomentExtremeConformal`, `ExtremeResult` |
| [Weighted conformal prediction (covariate shift)](methods/weighted.md) | Intervals that stay valid when the test inputs come from a different distribution than the calibration inputs. | `SplitConformalRegressor` |
| [Jackknife+ and CV+](methods/jackknife-plus.md) | Intervals without setting data aside for calibration. | `CrossConformalRegressor` |
| [Full (transductive) conformal regression](methods/full-conformal.md) | Exact Burnaev–Vovk transductive full CP for Ridge regression with zero data split and exact analytical intervals (no $y$-grid). | `FullConformalRegressor` |
| [Multivariate copula & ellipsoidal conformal](methods/multivariate.md) | Joint prediction regions for multi-target `(N, D)` and multi-step `(N, H)` outputs, tighter than Bonferroni. | `CopulaConformalRegressor`, `EllipsoidalConformalRegressor` |
| [Convex conformal prediction (CoCoNet)](methods/convex.md) | Volume-minimizing rotated asymmetric convex boxes/polytopes (`norm="linf"\|"l1"`) with exact `A(x)y <= b(x)` LP constraints and pure-NumPy ICNN sets. | `CoCoNetSpline` (`ConvexConformalRegressor`), `CoCoNetICNN` |
| [Multimodal & multiview conformal](methods/multiview.md) | Conformal intervals, sets, online/multimodal forecasting, Venn-Abers probability calibration, and marginal + score-memorization shift diagnostics for multimodal ensembles. | `MultiviewConformalRegressor`, `MultiviewConformalClassifier`, `OnlineMultiviewConformalRegressor`, `embedding_shift_diagnostic` |
| [Conformalized survival analysis](methods/survival.md) | Distribution-free lower prediction bounds for right-censored time-to-event outcomes. | `ConformalSurvivalRegressor`, `kaplan_meier` |
| [Conformal causal inference & econometrics](methods/causal.md) | Distribution-free intervals for counterfactuals & ITE (`ConformalITE` with Weighted CQR, one-sided bounds, nested ITE & FCR selection; `ConformalMetaITE` DR meta-learner; `ConformalSensitivityITE`), Instrumental Variable regression & weak-IV-proof elasticities (`ConformalIVRegressor`, `ConformalIVParameter`, `Sieve2SLS`), and panel Synthetic Control / DiD (`ConformalSyntheticControl`). | `ConformalITE`, `ConformalMetaITE`, `ConformalSensitivityITE`, `ConformalIVRegressor`, `ConformalIVParameter`, `Sieve2SLS`, `ConformalSyntheticControl` |

## Quantile regression

| Method | What it gives you | Class or function |
|---|---|---|
| [Conformalized quantile regression (CQR)](methods/cqr.md) | Shifts a lower and an upper predicted quantile until they cover. | `ConformalizedQuantileRegressor` |
| [Multi-quantile CQR](methods/multiquantile-cqr.md) | Calibrates all miscoverage levels simultaneously from a multi-quantile matrix, CatBoost `MultiQuantile`, or competition dict with non-crossing rearrangement. | `ConformalizedMultiQuantileRegressor` |
| [Conformal interquantile regression (CIR, CIR+)](methods/cir.md) | Grows one interval from a grid of predicted quantiles. | `ConformalInterquantileRegressor` |
| [Conformal thresholded intervals (CTI)](methods/cti.md) | Keeps the shortest interquantile intervals; the result can be a union of intervals. | `ConformalThresholdedIntervals` |
| [Quantile forest](methods/quantile-forest.md) | A fast quantile regression forest, usable on its own or under CQR, CIR and CTI. | `QuantileForest` |
| [Quantile models from CatBoost, XGBoost and LightGBM](methods/quantile-booster.md) | One wrapper that makes any of the three libraries predict a grid of quantiles. | `QuantileBooster` |

## Classification

| Method | What it gives you | Class or function |
|---|---|---|
| [Split conformal classification (LAC, APS, RAPS, SAPS)](methods/classification.md) | Prediction sets that contain the true class with the chosen probability. | `SplitConformalClassifier`, `LAC`, `APS`, `RAPS`, `SAPS` |
| [Mondrian classification: by category or by class](methods/mondrian-classification.md) | Prediction sets with one threshold per category (`groups=`) or per class (`class_conditional=True`). | `SplitConformalClassifier` |
| [Clustered conformal classification](methods/clustered-classification.md) | Cluster-conditional prediction sets for many-class problems with rare labels. | `ClusteredConformalClassifier` |
| [Support-driven grouped classification (SURE-CP)](methods/sure-cp.md) | Decouples Dirichlet-bootstrapped support-set class grouping from calibration for extreme data scarcity (1–3 calibration examples/class) with exact group-conditional coverage. | `SUREConformalClassifier` |
| [Label-shift conformal classification](methods/label-shift.md) | Weighted prediction sets under class-prior shift with automatic MLLS weight estimation. | `LabelShiftConformalClassifier`, `estimate_label_shift_weights` |
| [Graph conformal node classification (DAPS & CF-GNN)](methods/graph.md) | Transductive node-classification prediction sets exploiting graph homophily via DAPS score diffusion or CF-GNN neighbourhood smoothing. | `GraphConformalClassifier` |

## Probability calibration

| Method | What it gives you | Class or function |
|---|---|---|
| [Venn-Abers calibration](methods/venn-abers.md) | Calibrated probabilities from any classifier's scores, binary or multi-class. | `VennAbers`, `CrossVennAbers` |

## Predictive distributions

| Method | What it gives you | Class or function |
|---|---|---|
| [Conformal predictive systems](methods/predictive-systems.md) | A whole calibrated predictive distribution for each prediction, not one interval. | `ConformalPredictiveSystem` |
| [When the outcome is a whole distribution](methods/distributions.md) | Conformal sets for vector-valued predictions, such as the coefficients of a predicted distribution. | `ConformalDistributionRegressor`, `cosine_coefficients`, `cosine_cdf`, `cosine_density` |

## Time series

Not sure where to start? [Which forecasting method, when](methods/forecasting-quickstart.md) picks one by situation.

| Method | What it gives you | Class or function |
|---|---|---|
| [Adaptive conformal inference (ACI)](methods/aci.md) | Intervals that widen and narrow online so the long-run miss rate stays on target, whatever the data does. | `AdaptiveConformalInference` |
| [Barrier-adjusted online conformal (BarrierCP)](methods/barrier-cp.md) | Achieves the provably optimal Pareto frontier between arbitrary-stream long-term coverage ($O(t^{-a_{\mathrm{lt}}})$) and i.i.d. training-conditional coverage ($O(t^{-\min(1/2, 1-a_{\mathrm{lt}})})$). | `BarrierCP` |
| [DtACI, AgACI, Conformal PID and NexCP](methods/dtaci-agaci-pid-nexcp.md) | Four more online methods with the same interface as ACI. | `DtACI`, `AgACI`, `ConformalPID`, `NonexchangeableConformal` |
| [More online trackers](methods/online-trackers.md) | SAOCP, scale-free OGD, decaying-step OCP, linear quantile tracker, ACI by betting, Bellman CI, bias-corrected ACI, rolling-origin CP, drift-detecting OCP and rolling conformal inference. | `SAOCP`, `SFOGD`, `DecayOCP`, `LinearQuantileTracker`, `ACIBet`, `BellmanCI`, `BCACI`, `RollingOriginCP`, `DriftOCP`, `RCI` |
| [Clipping and the weighted empirical quantile](methods/benchmark-variants.md) | `clip=True` keeps intervals finite at the price of the guarantee; what it changes, and the forecasting study's ranking. | `clip=True` on `AdaptiveConformalInference`, `DtACI`, `AgACI`, `BCACI`; `WeightedQuantileConformal` |
| [Multi-step forecasts: MSCP and AcMCP](methods/multi-step.md) | Intervals for forecasts several steps ahead, one calibration per horizon. | `MultiStepSplitConformal`, `AcMCP` |
| [EnbPI, SPCI and KOWCPI](methods/enbpi-spci.md) | Bootstrap ensembles that give intervals without a calibration set, with residuals sliding forward; SPCI and KOWCPI predict the next residual's quantiles. | `EnbPI`, `SPCI`, `KOWCPI`, `NadarayaWatsonQuantile` |
| [Online quantile regression and adaptive ensemble CQR](methods/online-quantile.md) | Intervals from a quantile model, refitted online, or corrected by out-of-bag CQR scores and an ACI step. | `QuantileRegressionInterval`, `AdaptiveEnbCQR` |
| [From the series alone](methods/univariate.md) | One-step intervals with no features: naive changes, conformal prediction with STL decomposition (CP-TSD), and Peter Cotton's Laplace forecaster. | `NaiveDiffInterval`, `CPTSD`, `LaplaceSkater` |
| [Conformal Seasonal Pools](methods/csp.md) | A training-free probabilistic forecaster for seasonal series; `CSPAuto` chooses the target and period on the history. | `ConformalSeasonalPool`, `CSPAuto` |
| [MultiQT](methods/multiqt.md) | Quantile forecasts at many levels kept calibrated under drift, never crossing. | `MultiQT` |
| [DynaMQ-CQR (online multi-quantile CQR)](methods/dynamq-cqr.md) | Strictly causal online multi-quantile calibration with SNR-shrunk scorecasting, scale-relative soft scaling, predictable adaptive gains, $O(1)$ bounded PID, and zero crossings. | `OnlineMultiQuantileConformalRegressor`, `DynaMQCQR` |
| [Additional forecasting study methods (places 31–66)](methods/places-31-66.md) | Error-quantified and dual-feedback trackers, universal-portfolio OCP, Wang–Hyndman methods, reservoir CP, conditional quantile adjusted CP, change-point CP, ensemble CQR, HQR-WACI, and plain naive/marginal references. | `DDCI`, `ECI`, `UPOCP`, `WangHyndmanSCP`, `WangHyndmanACP`, `WangHyndmanPID`, `ResCP`, `CQACP`, `CPTC`, `EnCQR`, `EnsCQR`, `HQRWACI`, `NaiveInterval`, `SeasonalNaiveInterval`, `MarginalInterval` |

## Panel data

| Method | What it gives you | Class or function |
|---|---|---|
| [Panel data: W-TQA and TQA](methods/panel-wtqa.md) | Prediction sets for one unit of a panel, calibrated on the other units in the same round. | `WeightedTQA` |
| [Predictive distributions for panels](methods/panel-distribution.md) | A full predictive distribution for each unit of a panel, corrected online with the unit's own outcomes. | `PanelPredictiveSystem` |

## Conformal risk control

| Method | What it gives you | Class or function |
|---|---|---|
| [Conformal risk control and Learn Then Test](methods/risk-control.md) | Exact finite-sample expected-risk control for bounded monotone losses (CRC) and high-probability control for arbitrary non-monotone losses (LTT). | `ConformalRiskControl`, `LearnThenTest` |
| [Conformal decision theory](methods/decision.md) | Online decision-parameter calibration controlling long-run decision risk on drifting streams. | `ConformalDecisionControl`, `DecisionResult` |
| [Conformal selection (FDR screening)](methods/selection.md) | Shortlist test candidates with $Y_j > c_j$ under exact finite-sample False Discovery Rate control. | `ConformalSelector` |
| [Conformal e-prediction (e-values)](methods/evalues.md) | Finite-sample conformal e-values and valid merging of multiple conformal predictors under arbitrary dependence. | `ConformalEPredictor` |
| [LLM factuality filtering](methods/llm.md) | Zero-SDK claim-level factuality cutoff controlling hallucination probability or false-claim rate. | `ConformalLanguageFilter` |

## Computer vision

| Method | What it gives you | Class or function |
|---|---|---|
| [Conformal object detection (bounding boxes)](methods/object-detection.md) | Finite-sample enclosing bounding boxes on `(N, 4)` `[x1, y1, x2, y2]` arrays (additive, multiplicative, coordinate-wise, Mondrian `groups=`). | `ConformalObjectDetector` |

## Anomaly detection

| Method | What it gives you | Class or function |
|---|---|---|
| [Conformal anomaly detection and exchangeability martingales](methods/anomaly-detection.md) | Exact finite-sample conformal p-values, Benjamini–Hochberg conformal FDR control, and online Simple Jumper / Power test martingales for drift detection. | `ConformalAnomalyDetector`, `ConformalMartingale`, `MartingaleResult` |
| [Calibrated explanations](methods/explanations.md) | Uncertainty-aware factual, alternative (ensured counterfactual), conjunctive, and fast local explanations via `VennAbers` & `ConformalPredictiveSystem` (plus opt-in `.explain()` on all models). | `CalibratedExplainer`, `CalibratedExplanation` |

## Core models and utilities

| Building block | What it gives you | Class or function |
|---|---|---|
| [Core methods written from scratch](methods/core-methods.md) | Every model, decomposition and quantile pyconformal implements itself, what it replaces and how much faster it is. | `QuantileForest`, `Ridge`, `KNeighbors`, `ExtraTrees`, `linear_quantile_regression`, `stl`, `mstl`, `NadarayaWatsonQuantile`, `MarkovSwitchingAR` |
| [Point models](methods/point-models.md) | Fast ridge regression, nearest neighbours, extremely randomised trees and linear quantile regression, so no method needs scikit-learn or statsmodels. | `Ridge`, `KNeighbors`, `ExtraTrees`, `linear_quantile_regression` |
| [STL and MSTL decomposition](methods/stl-mstl.md) | Fast trend and seasonal decomposition, for one or several seasonal periods. | `stl`, `mstl` |
| [The conformal quantile, on its own](methods/conformal-quantile.md) | The exact split-conformal threshold for a set of scores, in exact arithmetic. | `conformal_quantile` |
| [Evaluating interval forecasts](methods/evaluation.md) | Rolling-origin protocol, split-conformal reference, interval/point/distribution metrics, rcWIS and PFVA. | `pyconformal.evaluation` |

## Find it by the name you know

| You are looking for | It is here |
|---|---|
| Mondrian, group-conditional, category-wise coverage | [Mondrian regression](methods/mondrian.md), [Mondrian classification](methods/mondrian-classification.md) |
| Class-conditional, label-conditional | [Mondrian classification](methods/mondrian-classification.md) (`class_conditional=True`) |
| Inductive conformal prediction (ICP) | [Split conformal regression](methods/split-regression.md), [classification](methods/classification.md) |
| Locally adaptive, normalized, difficulty estimate | [Normalized intervals](methods/normalized.md) |
| Covariate shift, importance weights | [Weighted conformal prediction](methods/weighted.md); for whole distributions, [Conformal predictive systems](methods/predictive-systems.md) |
| CV+, jackknife+, cross-conformal | [Jackknife+ and CV+](methods/jackknife-plus.md) |
| CQR, quantile regression | [CQR](methods/cqr.md), [CIR](methods/cir.md), [CTI](methods/cti.md) |
| CatBoost, XGBoost, LightGBM | [Quantile models from boosting libraries](methods/quantile-booster.md) |
| Probability calibration, Platt or isotonic replacement | [Venn-Abers](methods/venn-abers.md) |
| Predictive distribution, CDF, CRPS | [Conformal predictive systems](methods/predictive-systems.md) |
| Online, distribution shift, drift | [ACI](methods/aci.md), [DtACI, AgACI, PID, NexCP](methods/dtaci-agaci-pid-nexcp.md), [More online trackers](methods/online-trackers.md) |
| Panel data, cross-section, many series, hierarchical retail | [Panel data: W-TQA and TQA](methods/panel-wtqa.md), [Panel distributions](methods/panel-distribution.md) |
| Quantile forecasts under drift, calibrated quantiles, quantile crossing | [MultiQT](methods/multiqt.md) |
| Forecast horizons | [Multi-step forecasts](methods/multi-step.md) |
| APS, RAPS, SAPS, LAC, THR | [Classification scores](methods/classification.md) |
| Risk control, CRC, Learn Then Test, FNR, F1 | [Conformal risk control and Learn Then Test](methods/risk-control.md) |
| Object detection, bounding boxes, YOLO, Faster R-CNN | [Conformal object detection](methods/object-detection.md) |
| Anomaly detection, novelty, outlier, p-values, FDR, exchangeability martingale | [Conformal anomaly detection and martingales](methods/anomaly-detection.md) |
| Calibrated explanations, XAI, SHAP alternative, counterfactuals, factual rules | [Calibrated explanations](methods/explanations.md) |
| Multi-quantile CQR, CatBoost MultiQuantile, non-crossing quantiles, CRPS, WIS | [Multi-quantile CQR](methods/multiquantile-cqr.md) |
| Graph conformal, GNN, node classification, DAPS, CF-GNN | [Graph conformal node classification](methods/graph.md) |
| Full conformal, transductive CP, Burnaev–Vovk, RRCM, zero-split regression | [Full (transductive) conformal regression](methods/full-conformal.md) |

## Requesting a method

Have a specific conformal paper or domain workflow you would like added? Open an [issue](https://github.com/valeman/pyconformal/issues) to propose or vote on it.
