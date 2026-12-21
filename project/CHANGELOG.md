# Changelog

## 0.3.0 (21 December 2026)

- **Complete Pure-NumPy Statistical & Econometric Suite (`pyconformal.statsmodels` & top-level `ConformalOLS`/`ConformalElasticNet`):**
  - **Linear & Diagnostics:** `OLS`, `WLS`, `GLS` with `nonrobust`, `HC0`–`HC3`, `cluster` (CR1), and `HAC` (Newey–West Bartlett) covariance, `fvalue`/`f_pvalue`, `f_test`, `wald_test`, `get_influence()` (leverage, internal/external Studentized residuals, Cook's distance), and held-out split-conformal intervals (`1e-10`–`1e-12` parity with `statsmodels 0.15.0`).
  - **GLMs & Discrete Choice:** `GLM`, `Logit`, `Probit`, `Poisson` (with `offset` & `exposure`), estimated-dispersion **`NegativeBinomial`** (NB2 analytical Newton–Raphson with exact tail-count identity — **3.2×–5.6× faster** than `statsmodels`, `9.9e-15` Newton parity), **`ZeroInflatedPoisson`**, **`MNLogit`** (block-Hessian Newton + split-conformal LAC multi-class `predict_set`, **2.4×–3.0× faster**), and **`OrderedModel`** (logit/probit with gap-free contiguous ordinal conformal sets, **4.85× faster**).
  - **Survival & Censored:** **`CoxPH`** (`PHReg`) with vectorized Breslow/Efron partial likelihood, Breslow baseline hazard, C-index, and IPCW censoring-aware conformal survival lower bounds (**16.84× faster**, `1e-8` parity), plus **`Tobit`** (left/right/two-sided Olsen globally concave MLE with boundary-respecting conformal intervals).
  - **Robust & Quantile:** **`RLM`** (Cholesky/QR Huber IRLS, **4.26× faster**) and **`QuantReg`** (Portnoy–Koenker Frisch–Newton interior-point with exact dual vertex optimality certification, **4.90× faster**, `5.55e-17` parity).
  - **Hierarchical, Panel & Causal DiD:** **`MixedLM`** (vectorized BLAS Woodbury-profiled REML/ML, BLUPs, Dunn–Wasserman–Ramdas cluster-level & simultaneous conformal intervals, **15.03× faster**), **`GEE`** (`Independence`, `Exchangeable`, `Autoregressive`, **3.00× faster**), **`PanelOLS`** (one-way/two-way balanced & unbalanced FE with entity-clustered CR1 SEs, `1e-10` LSDV parity), and **`EventStudyDiD`** (Sun–Abraham interaction-weighted & TWFE event study with joint pre-trend F-test).
  - **Time-Series Econometrics (`sm.tsa`):** **`VAR`** (AIC/BIC/HQIC/FPE lag selection, orthogonalized IRF, FEVD, Granger causality F-test, rolling-origin marginal & joint ellipsoidal conformal forecast bands, **6.39× faster**, `1e-11` parity), **`GARCH(p, q)`** (Gaussian QML + volatility-scaled conformal return intervals), **`adfuller`**, and **`kpss`**.
  - **Top-Level Regularized Regression Exports:** `ConformalOLS`, `ConformalRidge`, `ConformalLasso`, and `ConformalElasticNet` (with exact small-sample CV+/jackknife+ split-rank handling) plus `pyconformal.statsmodels.formula.api`.
- **Distribution-Free A/B Testing & Sequential Monitoring (`pyconformal.ab` & top-level exports):**
  - Added `ConformalAB` (cross-fitted LOO-Ridge CUPAC variance reduction + exact $O(B)$ Chung–Romano Studentized randomization / wild / rank CIs), `SequentialConformalAB` (anytime-valid peeking-safe confidence sequences in `dr_cs` and bounded `betting` modes at 2.44M rows/sec), and `check_srm` (exact anytime-valid Beta-Binomial e-value Sample Ratio Mismatch detection).
- **Pure-NumPy Neural Basis Forecasters (`ConformalNBEATS` & `ConformalNHITS`):**
  - Added pure-NumPy (+ optional Numba) N-BEATS and N-HiTS multi-horizon forecasters with native rolling-origin conformal prediction intervals and zero PyTorch dependency.

## 0.2.0 (13 December 2026)

- **Full Three-Tier Conformal Seasonal Pools Suite (`pyconformal.csp` & top-level exports):**
  - Integrated the complete `CSP v1.1.0` 3-tier forecasting engine: `CSPForecaster`, `CSP` (`mode="fast"`), `CSPPlus` (`mode="plus"`), `CSPUltra` (`mode="ultra"`), and `PredictionInterval`, preserving 100% backward compatibility with `ConformalSeasonalPool`, `CSPAuto`, and `CSPResult`.
  - Includes bit-exact `3.3x–26.1x` acceleration (`_fast_quantiles.py`, `predict_multi`, validation-model caching), `LogHoltRobPool` full-series positivity guard, and native direct `H > 1` horizon-calibrated conformal residual pools (`forecast(h)` and monotonic `forecast_quantiles(h)`).
  - Updated bundled agent skill documentation (`skills/pyconformal/references/timeseries-and-panels.md`) with full estimator coverage.
- Includes all `0.1.19` Conformal Econometrics & Causal Inference (`ConformalIVRegressor`, `ConformalIVParameter`, `ConformalSyntheticControl`, `ConformalSensitivityITE`) and forensic reliability upgrades below.

## 0.1.19 (12 December 2026)

- **Conformal Econometrics & Causal Inference Suite (`pyconformal.causal`).**
  - Added `ConformalIVRegressor` and `Sieve2SLS` (Kato 2026 IV-CCP) with Chen–Christensen wild-multiplier uniform structural curve and elasticity bands (`predict_confidence_band`, `predict_elasticity_band`).
  - Added `ConformalIVParameter` for weak-IV-robust structural parameter confidence intervals (`method="ar_exact"` with exact finite-sample $F_{k_z, \text{df}}$ reference, HC1 `"ar_robust"`, and `"permutation"`) with rank-revealing control projection.
  - Added `ConformalSyntheticControl` (adaptive-restart FISTA synthetic control with exact spectral Lipschitz bound, difference-in-differences, and ridge counterfactuals with disjoint out-of-sample split interval calibration and CWZ moving-block sharp-null p-values) and `ConformalSensitivityITE` (Jin–Ren–Candès 2023 Marginal Sensitivity Model conformal ITE bounds).
  - Vectorized weighted conformal quantile sorting in `ConformalITE` and `ConformalSurvivalRegressor` (`O(n log n + m log n)` across heterogeneous test weights), plus optional untruncated propensity/survival weighting (`min_propensity=None`, `min_survival=None`) and strict binary indicator validation.
- **Forensic Audit Reliability & Speed Hardening.**
  - `ConformalizedMultiQuantileRegressor`: added coverage-preserving outward nested-interval envelope (`monotonicity_mode="envelope"`, default) guaranteeing per-level finite-sample coverage alongside 0% crossings, with `"rearrange"` available for pure Chernozhukov rearrangement.
  - `pyconformal.evaluation`: rejected silent shape-broadcasting mismatches and invalid `alpha` in `interval_metrics`; upgraded `worst_slab_coverage` to group tied projections and search all admissible slabs of length $\ge \lceil \delta n_{\text{search}} \rceil$.
  - `pyconformal.multiqt`: preserved delayed-feedback queues across chunked `reset=False` replays and rejected negative/non-integer delays.
  - `pyconformal.auto` & `pyconformal.intermittent`: made `fit()`/`update()` exogenous state transitions atomic and aligned, guarded ultra-short zero-heavy histories against damped-Holt overshoot, unified `AutoMFLES` Numba/NumPy parity, skipped discarded validation quantiles in `ConformalAutoIntermittent`, deduplicated `LearnThenTest` binomial CDF calls, and added bounded LRU caching for exact split ranks.
  - `pyconformal.conditional`, `pyconformal.label_shift`, `pyconformal.online`: made `ConditionalConformalRegressor.calibrate` atomic, made `LabelShiftConformalClassifier` weight scaling invariant (dispatching equal weights to exact split rank), and validated finite tuning parameters in `ConformalPID`.
- **Cross-Domain Forecasting Upgrades & Paper Fixes (`project/paper/conformal_autoforecast_paper.pdf`).**
  - Fixed Proposition 1 (unnormalized pre-test weighting and exact mixture ESS identity) and synchronized algorithm descriptions with the implementation.
- **AI Agent Skill & Docs Fixes (`README.md`, `skills/pyconformal/`, `project/docs/`).**
  - Corrected `ConformalRiskControl(B=1.0)`, `FullConformalRegressor(lam=1.0)`, and `worst_slab_coverage` dict indexing in the bundled agent skill and aligned guarantee statements across causal, conditional, and multi-quantile docs.

## 0.1.18 (9 December 2026)

- **Conformal Automatic Forecasting Suite (`pyconformal.auto`).**
  - Added four pure-NumPy (+ optional Numba JIT) drop-in conformal replacers for Nixtla `statsforecast` automatic models plus a unified meta-forecaster (zero `statsmodels`, `statsforecast`, `scipy`, or `R` dependencies, **0.00%** quantile crossings, optional causal exogenous regressors `X` / `X_future`):
    - `ConformalAutoARIMA`: exact multiplicative CSS + 2-pass Hannan–Rissanen SARIMA engine (**1,720× faster** than `statsforecast.AutoARIMA`, **0.6698 WRMSSE** and **0.1979 WSPL** across all 42,840 official M5 series, beating all 24 organizers' baselines and **39/50** Kaggle Top-50 winners on L12).
    - `ConformalAutoTheta`: complete Fiorucci Dynamic Optimized Theta (`STM`/`OTM`/`DSTM`/`DOTM`) engine (**100× faster** than `statsforecast.AutoTheta`, **-19.0%** MAE, **-19.4%** Pinball, **91.0%** vs 74.0% coverage; **0.1975 WSPL** on M5).
    - `ConformalAutoMFLES`: boosted stagewise multi-seasonal MFLES engine (**436× faster** than `statsforecast.AutoMFLES`, **-10.6%** MAE, **-12.9%** Pinball, **90.8%** vs 72.1% coverage; **0.6688 WRMSSE** on M5 beating all 24 organizers).
    - `ConformalAutoTBATS`: orthogonal innovation-form trigonometric TBATS engine with automatic Box-Cox and multi-seasonality (**557× faster** than `statsforecast.AutoTBATS`, **0.1957 WSPL** on M5 — #1 individual conformal model on M5 Uncertainty).
    - `ConformalAutoForecast`: unified causal meta-forecaster combining ETS, Theta, MFLES, TBATS, and AutoARIMA (with automatic Conformal Hurdle intermittent routing and optional exogenous `X` de-calendarizing). Across all 42,840 official M5 series in 4.9 min on 6 CPU cores, achieves **0.6123 WRMSSE** (closing **61.8%** of the gap from the #1 organizer `ES_bu` to Kaggle Top-50) and **0.1905 WSPL** (closing **55.1%** of the gap to Kaggle Top-50).
  - Powered by **Recency-Center + GEB-Stabilized Conformal Tails** (exponentially weighted center quantiles blended with full-history Guided Empirical Bayes extreme tails) and causal EWMA scale floors. Also available standalone as [`conformal-autoarima`](https://github.com/valeman/ConformalAutoARIMA), [`conformal-autotheta`](https://github.com/valeman/ConformalAutoTheta), [`conformal-automfles`](https://github.com/valeman/ConformalAutoMFLES), and [`conformal-autotbats`](https://github.com/valeman/ConformalAutoTBATS).
- **Complete Conformal Intermittent Demand Suite (`pyconformal.intermittent`).**
  - Added six pure-NumPy (+ optional Numba JIT) drop-in conformal replacers for every intermittent-demand model in `statsforecast`: `ConformalCrostonClassic`, `ConformalCrostonOptimized`, `ConformalCrostonSBA`, `ConformalADIDA`, `ConformalIMAPA`, and `ConformalAutoIntermittent` (alongside `ConformalTSB` in `pyconformal.ets`).
  - On 1,000 stratified M5 L12 intermittent retail SKUs (9 quantiles, H=28), wins **6-for-6** over `statsforecast` + `ConformalIntervals` with **-18.7% to -22.6%** lower WSPL, **94.7%–95.4%** Cov95 (vs 69.9%–70.8%), and better WRMSSE at **0.59–0.65 ms/series**.

## 0.1.17 (9 December 2026)

- **Conformal MSTL (`ConformalMSTL` in `pyconformal.ets`).**
  - Added strictly causal multi-seasonal decomposition + damped-trend AR(1) ETS + local-volatility conformal intervals replacing Hyndman `mstl()` + ETS and `statsforecast.MSTL` (Bandara, Hyndman & Bergmeir 2021). Supports explicit multi-season periods (e.g. `seasonal_periods=(24, 168)`) or automatic causal autocorrelation detection, in both linear and log space, with `0.0e+00` causality and `0.00%` quantile crossings.

## 0.1.16 (9 December 2026)

- **Conformal Exponential Smoothing Replacer Suite (`pyconformal.ets`).**
  - Added 10 pure-NumPy (+ optional Numba JIT) drop-in conformal replacers for the complete Hyndman Exponential Smoothing library (zero `statsmodels`, `statsforecast`, `scipy`, or `R` dependencies): `ConformalAutoETS`, `ConformalSES`, `ConformalHolt`, `ConformalDampedHolt`, `ConformalHoltWinters`, `ConformalMultHoltWinters`, `ConformalSTLF`, `ConformalTheta`, `ConformalTBATS`, and `ConformalTSB`, plus `ForecastResult`.
  - Implements the unified `_Univariate` streaming interface (`fit`, `predict`, `predict_interval`, `update`, `run`) as well as non-mutating multi-step `forecast(h, level=(80, 95))` with verified `0.0e+00` strict causality, `0.00%` quantile crossings, and exact unsorted-alpha invariance.
  - On the 208-series held-out multi-domain benchmark (M4 Yearly/Quarterly/Monthly/Hourly-Other + BOOM sub-hourly/high-dimensional), `ConformalAutoETS` beats official `statsforecast.AutoETS` by **-32.3% WIS** and **-16.0% Point MAE** at **12.1×** the speed, winning all 6 strata. Also available standalone as [`conformal-ets`](https://github.com/valeman/conformal-ets).
- **Open-Standard AI Agent Skill (`skills/pyconformal/`).**
  - Added progressive-disclosure method-selection skill files (`SKILL.md` + 4 task-family reference tables covering 100% of public estimator classes in `pyconformal.__all__`) with automated sync verification (`test_agent_skill.py`).

## 0.1.15 (8 December 2026)

- **Online Multi-Quantile Conformal Calibration (`OnlineMultiQuantileConformalRegressor`, alias `DynaMQCQR`, in `pyconformal.dynamq`).**
  - Strictly causal simultaneous calibration of full predictive quantile grids under gradual drift, abrupt regime shifts, GARCH volatility clustering, autocorrelated residual bursts, and $20\sigma$–$25\sigma$ isolated spikes.
  - Three modes: `"adaptive"` (Huberized James–Stein SNR-shrunk AR(1) + drift scorecaster, scale-relative soft width/MAD-volatility scaling, strictly $\mathcal{F}_{t-1}$-predictable shock-adaptive decay & ACI gain, and Chernozhukov row-wise rearrangement), `"is_blend"` (online Interval-Score Hedge over three scale experts), and `"bounded_pid"` ($O(1)$-per-step IQR-scaled continuous PID with zero buffer sorting).
  - Eliminates contemporaneous covariance bias in adaptive ACI updates, satisfies exact affine equivariance and bounded single-spike influence, and cuts worst-window 90% coverage error by **2.31×** and rolling 90% coverage error by **2.24×** vs. `MultiQT` with **0.00%** quantile crossings.
- **Conditional Coverage & High-Dimensional Localization (`QuantileBoostMondrianRegressor` & `RelevanceWeightedLocalizedRegressor` in `pyconformal.conditional`).**
  - `QuantileBoostMondrianRegressor` (**QB-Mondrian**): Pure-NumPy depth-2 pinball-boosted residual-quantile trees on a reserved split (`frac_fit`), equal-mass difficulty stratification, and exact finite-sample stratum-conditional conformal calibration on the untouched fold. Across 10 real UCI/OpenML datasets × 2 GBDTs × 3 seeds (60 cells), ranks **#1 overall** (`-9.55%` Interval Score vs. `SplitCP`, `-46.9%` subgroup conditional error, exact `90.05%` marginal coverage), significantly beating `SplitCP`, `NormalizedCP`, `RLCP_Gaussian`, `KNN_LocalCP`, and `ConditionalConformalRegressor` at the independent dataset level ($N=10$).
  - `RelevanceWeightedLocalizedRegressor` (**RW-LCP**): Learns sparse heteroscedasticity feature importances via pure-NumPy depth-2 log-residual trees on a reserved split to cure the curse of dimensionality in isotropic Gaussian-kernel LCP (beats isotropic `RLCP_Gaussian` on `WSC_err` on **8/10** real UCI/OpenML datasets, $p=0.0137$, and `CondCE90` on **9/10**, $p=0.0371$).
- **Exact Affine Equivariance Fix (`ConformalizedMultiQuantileRegressor` in `pyconformal.quantile`).**
  - Replaced the fixed `1e-4` denominator guard in `predict_quantiles()` with the scale-relative guard $\varepsilon_k = \max(10^{-4}\,w_{\mathrm{med},k}, 10^{-12})$, guaranteeing exact affine equivariance across target scales from $10^{-6}$ to $10^{+6}$.
- **Documentation & Research Paper Links.** Added runnable `methods/dynamq-cqr.md`, expanded `methods/conditional.md` (`QB-Mondrian`), `methods/localized.md` (`RW-LCP`), and `methods/multiquantile-cqr.md`, updated `api.md` (**114/114** public exports), `whats-inside.md` (**80 estimator classes / 110+ methods**), `mkdocs.yml` (**59** nav pages), `llms.txt`, `CITATION.cff`, and added a complete **Research Papers** section linking all published DOIs/arXiv IDs and companion preprints in both `README.md` and `docs/index.md`.

## 0.1.14 (7 December 2026)

- **Tier 3 Conformal Methods — Graph & Exact Full (Transductive) CP (77 estimator classes, 110 public exports, zero remaining catalog gaps).**
  - `GraphConformalClassifier` (`pyconformal.graph`): Transductive node-classification conformal prediction implementing **DAPS** (Zargarbashi et al., ICML 2023) and **CF-GNN** (Huang et al., NeurIPS 2023) with sparse edge-list / adjacency parsing, Numba-accelerated message passing (**375.4 ms** on 20k nodes / 200k edges), and pure-NumPy fallback.
  - `FullConformalRegressor` (`pyconformal.full`): Exact Burnaev–Vovk (COLT 2014) transductive Full Conformal Prediction for Ridge regression via Sherman–Morrison rank-1 updates and an exact $O(n \log n)$ piecewise-linear root sweep — zero data split, zero $y$-grid (**64.6 ms** for `n=500, n_test=200, d=10`).
- **Adaptive-Scale, Spread-Stratified Mondrian & Spread-Kernel Multi-Quantile CQR (`ConformalizedMultiQuantileRegressor` in `pyconformal.quantile`).**
  - Added `scale_mode` (`"additive"`, `"multiplicative"`, `"soft_fixed"`, `"adaptive"` [**AS-MQCQR**, exact finite-sample split-tuned], `"adaptive_full"`, and `"spread_kernel"` [**SpreadKernel-MQCQR**, smooth Gaussian-kernel localization in pooled spread rank space]), `scale_rho`, `tune_frac`, `rho_grid`, `n_spread_bins` (**MS-MQCQR**, pooled-spread Mondrian stratification), and `kernel_bandwidth`.
  - Across a balanced 192-cell benchmark (12 datasets × 4 models × 4 seeds) and 28-cell real UCI/OpenML validation, `AS-MQCQR` avoids CQR-r's 3.8× IQR-collapse explosion while statistically beating standard additive CQR and CQR-r on WIS/CRPS; `MS-MQCQR (3-Bin)` further cuts worst-quartile conditional coverage error by **15.8%** ($p = 2.26\times 10^{-3}$ vs additive CQR) with **0.00%** quantile crossings.
- **Documentation.** Added runnable `methods/graph.md` and `methods/full-conformal.md`, expanded `methods/multiquantile-cqr.md` with `AS-MQCQR`, `MS-MQCQR`, and `SpreadKernel-MQCQR` examples, updated `index.md`, `whats-inside.md` (**77 estimator classes / 105+ methods**, zero "Not yet implemented" gaps), `api.md` (**110/110** exports), `llms.txt`, and `mkdocs.yml` (**58** nav pages).

## 0.1.13 (7 December 2026)

- **Calibrated Explanations (`pyconformal.explanations`) + opt-in `.explain()` layer on all models.** Added pure-NumPy/Numba `CalibratedExplainer`, `CalibratedExplanation`, and four supervised discretizers (`BinaryEntropyDiscretizer`, `EntropyDiscretizer`, `BinaryRegressorDiscretizer`, `RegressorDiscretizer`) built directly on `VennAbers`, `ConformalPredictiveSystem`, and `KNeighbors` (zero `crepes`, `venn-abers`, `scikit-learn`, or `pandas` dependencies). Supports factual rules with calibrated `[weight_low, weight_high]` uncertainty intervals, alternative / ensured counterfactual rules (`explore_alternatives(ensured=True)`), Fast Calibrated Explanations (`explain_fast`, zero test-time perturbations), pairwise conjunctions (`add_conjunctions`), binary/multiclass classification, regression (with optional k-NN difficulty & Mondrian `groups=`), and probabilistic threshold regression `P(Y <= threshold | X)`. Also added opt-in `.explain()` to `_Conformal` so any estimator-backed `pyconformal` model supports calibrated explanations with zero cost when unused. Head-to-head benchmarks: **7.8x–25.6x faster** than `calibrated-explanations` (**21x–353x** fast mode) and **4.6x–11.4x faster** than `SHAP TreeExplainer` on 10–15 feature tree benchmarks, with **99.8% vs 99.1%** signal Top-3 recovery and **100%** pure-noise uncertainty intervals covering 0.
- **Simultaneous Multi-Quantile CQR (`ConformalizedMultiQuantileRegressor` in `pyconformal.quantile`).** Calibrates all miscoverage levels `alpha = [alpha_1, ..., alpha_M]` in a single vectorized NumPy/Numba pass against each level's matched `(alpha_k/2, 1 - alpha_k/2)` quantile pair. Accepts multi-quantile estimators (`QuantileBooster`, `QuantileForest`, raw CatBoost `MultiQuantile`), 2-D `(n, Q)` `multiquantiles=` / `quantiles=` matrices, or competition dicts `{alpha_k: (n, 2)}`, with optional Chernozhukov non-crossing rearrangement (`enforce_monotonicity=True`) and `predict_quantiles()` / `predict_interval(..., as_dict=True)`. Benchmarks across CatBoost `MultiQuantile` and `QuantileForest`: **12x–23x lower ACE**, up to **-18.1% CRPS/WIS**, **0.0%** quantile crossing (down from 21%–81%), and **31.3x faster** than a manual per-level CQR loop at `n=50,000, M=19`.
- **Documentation & README benchmarks.** Added dedicated [Benchmark studies](https://valeman.github.io/pyconformal/benchmarks/) page (`project/docs/benchmarks.md`), checked reproducible benchmark scripts into `project/benchmarks/`, added runnable `methods/explanations.md` and `methods/multiquantile-cqr.md`, updated `README.md`, `index.md`, `whats-inside.md` (**75 estimator classes / 100+ methods**, **108 public exports**), `api.md`, `llms.txt`, and `mkdocs.yml` (56 nav pages).

## 0.1.12 (5 December 2026)

- **Tier 1 conformal methods (5 pure-NumPy modules).**
  - `ClusteredConformalClassifier` (`pyconformal.clustered`; Ding et al., NeurIPS 2023) for many-class prediction sets with cluster-conditional coverage via pure-NumPy quantile-profile k-means.
  - `LocalizedConformalRegressor` (`pyconformal.localized`; Hore & Barber, JRSS-B 2025 RLCP and Guan, Biometrika 2023 LCP) for kernel-localized heteroscedastic regression intervals with exact finite-sample marginal validity.
  - `ConformalSelector` (`pyconformal.selection`; Jin & Candès, JMLR 2023) for distribution-free candidate selection with exact Benjamini–Hochberg FDR control.
  - `ConformalSurvivalRegressor` and `kaplan_meier` (`pyconformal.survival`; Candès, Lei & Ren, JRSS-B 2023) for distribution-free lower prediction bounds under right-censored time-to-event outcomes (`cutoff` and `ipcw` modes).
  - `LabelShiftConformalClassifier` and `estimate_label_shift_weights` (`pyconformal.label_shift`; Podkopaev & Ramdas, UAI 2021) for weighted conformal classification under label shift with MLLS EM importance-weight estimation.
- **Tier 2 conformal methods, score & conditional diagnostics (6 pure-NumPy modules + `SOCOP` + WSC/ERT).**
  - `CopulaConformalRegressor` and `EllipsoidalConformalRegressor` (`pyconformal.multivariate`; Messoudi, Destercke & Rousseau, 2021/2022) for joint multi-output `(N, D)` / multi-step `(N, H)` prediction regions tighter than Bonferroni.
  - `ConditionalConformalRegressor` (`pyconformal.conditional`; Gibbs, Cherian & Candès, 2025) for subgroup- and basis-conditional regression intervals over arbitrary feature maps `Phi(X)`.
  - `ConformalEPredictor` (`pyconformal.evalues`; Vovk & Wang, 2021; Gauthier et al., 2025) for valid conformal e-values (`power` and `ratio` calibrators), e-value prediction intervals, and `merge_evalues` arithmetic aggregation.
  - `ConformalDecisionControl` and `DecisionResult` (`pyconformal.decision`; Lekeufack et al., 2024) for online distribution-free long-run decision risk control on arbitrary streams.
  - `SOCOP` (`pyconformal.scores`; Wang, Sun & Dobriban, ICLR 2026) — 5th classification nonconformity score maximizing singleton prediction sets (`gamma=0` reduces to `LAC`).
  - `ConformalITE` (`pyconformal.causal`; Lei & Candès, 2021) for propensity-weighted counterfactual and Individual Treatment Effect intervals.
  - `ConformalLanguageFilter` (`pyconformal.llm`; Mohri & Hashimoto, ICML 2024) for distribution-free LLM claim factuality filtering (`all_factual` and `fdr` guarantees).
  - `worst_slab_coverage` (WSC; Cauchois, Gupta & Duchi, JMLR 2021) and `conditional_coverage_diagnostic` (ERT / Brier gain / worst-decile coverage) in `pyconformal.evaluation` (now 19 diagnostic & metric functions).
- **Hot-path performance optimisations (verified bit-for-bit identical in `test_fast_kernels_exact_parity`).** Replaced the quadratic grid scan in `ConformalLanguageFilter(guarantee="fdr")` with an exact `O(N K log(N K))` event-diff sweep-line + optional Numba kernel (**355x faster** with Numba, **97x** pure NumPy); added parallel Numba kernels and zero-matrix `label_scores` paths to `SOCOP` (**48x faster**) and `LAC`; fused distance + kernel + weighted quantile in `LocalizedConformalRegressor` (**8.4x faster** RLCP, **6.0x** LCP); rewrote `estimate_label_shift_weights` EM into zero-allocation BLAS `dgemv` (**3.2x faster**); batched `worst_slab_coverage` projections into one BLAS GEMM.
- **Documentation.** Added 11 new runnable method pages (all executed by `pytest`), updated `classification.md`, `evaluation.md`, `index.md` Grid Cards & Mermaid flowchart, `whats-inside.md` (**73 estimator classes**, **5 scores**, **101** public exports), `api.md` (100% `__all__` coverage), `llms.txt`, and `mkdocs.yml` (53 nav pages).

## 0.1.11 (4 December 2026)

- **Conformal Risk Control & Learn Then Test (`pyconformal.risk`).** Added pure-NumPy `ConformalRiskControl` (Angelopoulos et al., ICLR 2024) for exact finite-sample expected-risk control of any bounded monotone loss in `[0, B]`, and `LearnThenTest` (Angelopoulos et al., JACM 2025) for high-probability `1 - delta` simultaneous risk control of arbitrary (including non-monotone) bounded losses using exact log-space Binomial, Hoeffding, Bentkus, and Hoeffding–Bentkus p-values with Bonferroni, Holm, and Fixed-Sequence FWER control.
- **Conformal Object Detection (`pyconformal.detection`).** Added zero-dependency `ConformalObjectDetector` operating directly on `(N, 4)` `[x1, y1, x2, y2]` bounding boxes with exact finite-sample containment guarantees across four modes (`additive`, `multiplicative`, `additive_coordinate`, `multiplicative_coordinate`), safe `min_size` clamping on tiny/degenerate boxes, Mondrian `groups=`, optional image-frame `clip_bounds=`, and `contains` / `box_area` / `box_iou` helpers.
- **Conformal Anomaly Detection & Exchangeability Martingales (`pyconformal.anomaly`).** Added `ConformalAnomalyDetector` (exact deterministic and smoothed conformal p-values, Mondrian `groups=`, estimator adapter with `score_method`/`negate`, and Benjamini–Hochberg conformal FDR control via `bh_select`) and `ConformalMartingale` (`jumper`, `power`, `mixture` online exchangeability test martingales in log-space with Ville's inequality all-time false-alarm control).
- **Production hardening & diagnostics.** Added PEP 561 `py.typed` typing marker; upgraded `SortedWindow` in `_tracker_kernel.py` to a two-level sorted block list (`_SortedBlocks`, `O(T√T)`, 2.3x faster at `T=30,000`); added four pure-NumPy diagnostics to `pyconformal.evaluation` (`size_stratified_coverage`, `rolling_coverage`, `reliability_curve`, `pit_calibration`); fixed `sklearn.base.clone` compliance on `DtACI` and `AgACI`; added `test_serialization_and_clone.py` verifying `pickle`, `copy.deepcopy`, `get_params`, and `sklearn.base.clone` across all public classes; added a targeted `ruff` fatal-error lint job in CI.
- **Documentation overhaul.** Reorganised navigation into 5 sticky tabs with landing Grid Cards, Mermaid method-selection flowchart, exact total and per-category counts in `whats-inside` (**61 estimator classes**, **85** public exports), family-grouped `api.md`, `llms.txt`, reproducible pure-NumPy SVG comparison plots, KaTeX math rendering, standardised Guarantee callout boxes, and two runnable Open-in-Colab quickstart notebooks (`quickstart_tabular.ipynb` and `quickstart_timeseries.ipynb`).

## 0.1.10 (4 December 2026)

- **NumPy is the only requirement, with no exception.** `CQACP` no longer needs SciPy: its normal quantile is Wichura's AS 241 (within 1e-15 of SciPy's and Python's `statistics.NormalDist`) and its constrained Cornish-Fisher fit is an exact active-set solver. SLSQP, used before, fell back to a straight line in 392 of 2,301 random test curves where the constraint was active; the exact solver always reaches the optimum. On the study's stored stream the intervals agree with the study's to 1.2e-8 of the widest interval. `HQRWACI(estimators="study")` is removed (it imported scikit-learn); pass any point models as `estimators=`. The docs examples make their data with NumPy and use pyconformal's own models. A test fails if any module imports a package other than NumPy, numba and the optional adapters (catboost, xgboost and lightgbm in `QuantileBooster`, skaters in `LaplaceSkater`), and a CI job runs the tests with NumPy alone.
- New docs page [core methods written from scratch](https://valeman.github.io/pyconformal/methods/core-methods/): every model, decomposition and quantile pyconformal implements itself, with its call, what it replaces and the measured speed-up. `linear_quantile_regression` is also 9x to 61x faster than scikit-learn's `QuantileRegressor` (HiGHS).
- New module `pyconformal.point_models`: `Ridge`, `KNeighbors`, `ExtraTrees` and `linear_quantile_regression`, pyconformal's own fast point models. Against scikit-learn: ridge 1.4x to 9x and nearest neighbours 1.7x to 9x faster with the same predictions; extremely randomised trees 2.7x to 4x faster (own random draws). Against statsmodels' `QuantReg`: 11x to 21x faster, coefficients agree to the iteration's tolerance. Docs page: [point models](https://valeman.github.io/pyconformal/methods/point-models/).
- **Performance optimisations.** Top-level `import pyconformal` now uses PEP 562 lazy loading (30x faster cold import, 1.13 s to 37 ms). `NonexchangeableConformal` stepwise updates are 13.9x faster via incremental sorted moving-origin buffers; `NadarayaWatsonQuantile` AIC grid search is 12.6x faster (parallel Numba with distance pruning); `PanelPredictiveSystem.base_quantiles` is 8.1x faster via a fused streaming Numba kernel; `SplitConformalClassifier` grouped prediction is 2.8x faster; `DriftOCP` is 2.8x faster via incremental prefix sums; `SeasonalNaiveInterval` uses a bounded `deque` (2.3x faster, O(season) memory); `VennAbers` builds convex hulls once in a thread-safe single pass; `ExtraTrees` trims unused node slots; `QuantileBooster.fit` skips wasted training-row inference when calibrating.
- **Study parity is now opt-in (`study=True`); defaults follow the methods as written.** `HQRWACI` (the study's code takes `ceil(n + 1)(1 - a) / n`, a misplaced parenthesis; the default is now the exact rank `ceil((n + 1)(1 - a))`, infinite when it exceeds n), `AdaptiveEnbCQR` (the default adds the plain CQR score of each outcome to the window and counts the bounds as covered; the study subtracted the correction in force), `MarginalInterval` (the default bounds are the exact order statistics, infinite on too short a history, so the coverage claim holds; the study's always-finite bounds covered 60% at a 90% target on 5 values). `study=True` gives the study's intervals exactly, as before. `CPTC` already defaulted to the paper's order (`order="code"` is the authors' function).
- **Exact ranks & edge-case hardening.** Exact rational conformal ranks (`_rank`) in `MarginalInterval`, `HQRWACI`, and `csp.py`; `SPCI(conformalize=True, quantile="conformal")` now uses exact `conformal_quantile` (while `quantile="empirical"` preserves study parity); `CSPAuto` honors `orientation=True` on `"change"` targets and leaves medians unshifted. Fixed `online.py` `clip=True` `.fit()` and `set_params()`, `AgACI.run()` updating `weights_`, `WeightedTQA(finite=True)` underflow `-inf`, `evaluation.py` infinite point/interval handling, atomic `calibrate()` in `SplitConformalRegressor` and `ConformalPredictiveSystem`, `crps(y=±inf)` returning `+inf`, `ConformalDistributionRegressor` list-valued `alpha`, `QuantileForest(max_samples < 1)`, `point_models.set_params()` clearing fitted state, `LinearQuantileTracker(p > 2)`, `UPOCP` log-wealth overflow, `ACIBet` non-negative wealth under batches, `_BOA` prior weighting, `SortedWindow(cap=0)`, `WangHyndmanACP.update()` one-sided `inf` misses, `WangHyndmanSCP(weighted=True)` weight-underflow guard, `ResCP` tiny-`alpha` & nilpotent reservoir guards, `EnCQR.update()` before predict, `HQRWACI` tail-bin updates, `CPTSD.fit()` cache reset, and `CPTC` input validation.
- **API consistency.** `ResCP` and `CQACP` return `lower_margins` as a distance below the forecast, like `WangHyndmanACP` (before: the signed offset). `evaluation.SplitConformalReference.predict_interval` returns `(n, 2, A)` like every other `predict_interval` (before: `(A, n, 2)`).
- **Own point models fixed.** `ExtraTrees` and `QuantileForest` split on centred sums, so an offset in y no longer costs accuracy (`ExtraTrees` was 6x worse at y + 1e10); `KNeighbors` measures distances on centred features. `Ridge`, `KNeighbors`, `ExtraTrees`: inputs checked (NaN, infinite, empty, wrong number of columns), `get_params`/`set_params`, and `predict` before `fit` raises. `linear_quantile_regression` rejects levels outside (0, 1) (a level of 0 crashed with `SystemError`). `ExtraTrees` and `QuantileForest` now run without numba (the same trees, in plain Python, slower) instead of raising `ImportError`.
- `NadarayaWatsonQuantile` (used by `KOWCPI`): quantiles come only from values of positive weight (level 0 returned a zero-weight outlier); the moment tilt is solved by safeguarded Newton with bisection (it could stop at the edge of its range); `predict` checks the number of columns and the levels. `MarkovSwitchingAR` accepts 1-D features and rejects fewer than 10 rows with a clear error.
- **Docs & metadata.** The site is now built with `--strict` on every pull request and deployed only from release tags, so it always documents the version on PyPI; API pages use NumPy docstring style and deduplicated submodule rendering; fixed missing `__doc__` on `SplitConformalClassifier`, `ConformalPredictiveSystem`, and `VennAbers`; converted relative README links to absolute GitHub URLs for PyPI; fixed stale/misplaced documentation notes in `guide.md`, `places-31-66.md`, `enbpi-spci.md`, `faq.md`, and `CITATION.cff`.
- `HQRWACI` no longer needs scikit-learn or statsmodels: its default point models are pyconformal's own and its quantile regressions are compiled (`solver="fast"`). 6.8x faster than the study's code with the study's rcWIS on 13 series (3.394 against 3.395). The study's own point models passed as `estimators=`, with `solver="statsmodels"`, give the study's intervals exactly.

## 0.1.9 (2 December 2026)

Why: with these, every configuration ranked by the conformal forecasting study (Manokhin, Nurmatov, Sreenivas and Liang 2026, doi:10.5281/zenodo.24715782; 66 configurations on 50,143 series) runs in pyconformal, places 31 to 66 included, so the whole ranking can be rerun with one library. Each new method was checked against the study's code on 13 series at 11 levels with outcomes revealed in batches of 10. New docs page: [places 31 to 66](https://valeman.github.io/pyconformal/methods/places-31-66/).

- New trackers in `pyconformal.trackers`: `ECI` (error-quantified conformal inference, Wu et al. 2025, with the study's `cutoff` and `integral` variants, 32nd to 35th), `DDCI` (dynamic dual-feedback CI, Du, Luo and Aickelin, 31st), `UPOCP` (online CP by universal portfolios, Liu, Dobriban and Orabona, 45th), and Wang and Hyndman's methods from the R package conformalForecast: `WangHyndmanACP` (64th; with `clip=True` 36th, documented: clipping drops the guarantee), `WangHyndmanSCP` (58th; `weighted=True` 66th) and `WangHyndmanPID` (53rd). Same intervals as the study's code to 1e-15 to 6e-14.
- `ConformalPID(unit_free=True)` and `run(..., batch_size=k)`: the study's quantile tracker (`KI=0`, 33rd) and conformal PI (55th), to 2e-14.
- New module `pyconformal.reservoir`: `ResCP` (reservoir CP, Neglia et al., ICLR 2026; 38th, 37th with `temperature="tune"`). Identical intervals.
- New module `pyconformal.residual_quantile`: `CQACP` (conditional quantile adjusted CP, Yu, Zhu and Zhu, ICML 2026; 40th; needs SciPy). Identical intervals with the study's quantile forest.
- New module `pyconformal.regimes`: `CPTC` (CP for time series with change points, Sun and Yu, NeurIPS 2025; 43rd) on `MarkovSwitchingAR`, a Markov-switching regression fitted by EM. Same intervals to 1e-12.
- `pyconformal.online_quantile`: `EnCQR` (Jensen, Bianchi and Anfinsen, 44th), `EnsCQR` (bagged CQR with an online correction, 46th) and `HQRWACI` (heteroscedastic quantile regression with width-adaptive CI, Sebastian, González-Guillén and Juan 2024, 62nd; its quantile regressions repeat statsmodels' iterations, so statsmodels is not needed). Same intervals to 3e-15.
- `pyconformal.univariate`: `NaiveInterval` (56th), `SeasonalNaiveInterval` (42nd) and `MarginalInterval` (static, rolling and seasonal: the study's SMCI, RMCI and SeMCI, 57th, 51st and 52nd). Same intervals to 2e-14.
- Speed, full protocol on four series against the study's code with the same intervals: 2x to 112x for most; CPTC 10x (forward-backward passes compiled), Wang and Hyndman's methods 2x to 9x (compiled), HQR-WACI 1.6x. Where the time is a quantile forest (CQACP, EnCQR, EnsCQR), 1x with the same forest and 4x with pyconformal's. `benchmarks/speed_places31.py` times them against the public alternatives.
- README and docs home: the whole study (all 66 places) in one library, about seventy methods; the PyPI page shows this README.
- Tests: `tests/test_places31.py` checks every new method against the study's intervals on a stored stream (`tests/data/places31_reference.npz`), with and without numba.

## 0.1.8 (2 December 2026)

- README: the forecasting study's top 30 with their scores, and the new methods in "What you get" (the PyPI page shows the README of the latest release).
- New docs page: [which forecasting method, when](https://valeman.github.io/pyconformal/methods/forecasting-quickstart/), by situation, with the study's places and one example each.
- Tests: the exactness checks against the study's models (quantile-forest, skaters) now run on GitHub (extra `study`); GitHub Actions moved to Node 24 versions.

## 0.1.7 (2 December 2026)

Why: the large-scale study of conformal prediction for time-series forecasting (Manokhin, Nurmatov, Sreenivas and Liang 2026, doi:10.5281/zenodo.24715782) ranked 66 configurations on 50,143 series. Every configuration in its top 20 can now be run from pyconformal, with the same intervals as the study's code.

- New module `pyconformal.trackers`, nine online methods with the interface of ACI (`calibrate`, `threshold`, `update`, `run`, and `run(..., batch_size=k)` for outcomes revealed in batches): `SAOCP` (Bhatnagar et al. 2023), `DecayOCP` (Angelopoulos, Barber and Bates 2024), `LinearQuantileTracker` (LQT, Areces et al. 2025, with the authors' tuning grid), `ACIBet` (Podkopaev, Xu and Lee 2024), `BellmanCI` (Yang, Candès and Lei 2024), `BCACI` (bias-corrected ACI, Lade et al. 2026), `RollingOriginCP` (Halkiewicz 2026), `DriftOCP` (Liang, Ren and Chen 2026) and `RCI` (Feldman, Ringel, Bates and Romano 2023); and `WeightedQuantileConformal` (recency-weighted empirical quantile, the study's `NexCP` and `WeightedConformal`).
- New option `clip=True` on `AdaptiveConformalInference`, `DtACI`, `AgACI` and `BCACI`: the always-finite rules that libraries and the study run (working levels held inside [0, 1], plain empirical quantile; for AgACI the authors' two-sided BOA aggregation). Documented effect: the guarantee of the method no longer holds; in exchange no interval is infinite. Default unchanged (`clip=False`, guaranteed). `run(..., batch_size=k)` with `clip=True`.
- Checked against the study's implementations on 13 series, 11 levels, batch sizes 1 and 10: the same intervals to 1e-13, except `AgACI(clip=True)` (same scores; the study's code loses digits in its aggregation weights when the experts nearly agree). Reference radii in `tests/data/trackers_reference.npz`.
- New: `CSPAuto`, Conformal Seasonal Pools with the target (levels or one-step changes) and the seasonal period (none, declared, the hour of sub-hourly data, and with `acf_peak=True` the highest autocorrelation peak) chosen by weighted interval score on the history: the study's `CSP_auto` and `CSP_auto_acf`, first and second of 66, and csp-forecaster 0.3.0's `CSPAuto`. Same choice as the study's code on 11 of 13 series; the other two are ties within sampling noise. `update()` appends new values.
- New module `pyconformal.evaluation`: the study's rolling-origin protocol (`rolling_origin_design`), its reference (`SplitConformalReference`: split conformal prediction with the plain empirical quantile), per-series metrics (coverage, tail misses, width, Winkler, MSIS, shares of infinite, inverted and missing intervals; MAE, RMSE, bias, MASE, RMSSE, sMAPE, MAPE; WIS and quantile CRPS with the study's failure rules) and the headline score `rcwis` with `pfva`. Identical to the study's scorer on 286 method-series runs, and to its aggregation including the bootstrap interval.
- `MultiQT.run(..., batch_size=k, reset=False)`: outcomes revealed in batches (one step size per batch, the authors' delayed-feedback rule) and continuation after a warm-up. With these, `MultiQT` gives the study's `MultiQT` and `MultiQT_scaled` intervals to 1e-13.
- Speed (`benchmarks/speed_trackers.py`, time per step on 5,000 calibration errors): SAOCP 7.5 µs, 119 times faster than salesforce/online_conformal; DtACI with clipping 14 times faster than salesforce's FACI; LQT 2.8 times faster than conformalopt; every tracker under 130 µs per step. Against the study's own implementations: 2 to 82 times faster with the same intervals.
- Places 21 to 30 of the study, each checked against the study's code on 13 series at 11 levels with outcomes revealed in batches of 10:
  - `SFOGD` (scale-free online gradient descent, 26th): same radii to 1e-14.
  - New module `pyconformal.univariate`, forecasters that read only the series (`fit(y)`, `predict_interval`, `update`, `run(y, alpha, batch_size)`): `NaiveDiffInterval` (21st, same intervals to 1e-14); `CPTSD` (conformal prediction with STL decomposition, Prinzhorn et al. 2024, 30th; on pyconformal's STL, which gives statsmodels' decomposition to 1e-13; same intervals as the study's code to 1e-10 when fed the same histories; inside a batch it uses every earlier value, where the study's code dropped values on series with fewer lags than the batch); `LaplaceSkater` (Peter Cotton's `laplace` forecaster, 24th; needs `pip install skaters`; same intervals to 1e-12, twice as fast as the study's loop).
  - New module `pyconformal.online_quantile`: `QuantileRegressionInterval` (23rd; identical intervals with the study's quantile forest) and `AdaptiveEnbCQR` (adaptive ensemble CQR, Sousa, Tomé and Moreira 2023, 25th; same intervals to 1e-14). Any model with `predict(X, quantiles=...)`; pyconformal's quantile forest by default, 4 to 6 times faster.
  - `KOWCPI` (Lee, Xu and Xie, ICLR 2025, 28th) with `NadarayaWatsonQuantile` (weighted Nadaraya-Watson quantile regression with the Hall-Presnell tilt and AIC bandwidth, compiled): same intervals as the study's code to 1e-15, 8 times faster.
  - `SPCI` options for the study's variant (29th): `batch_size` (one quantile model per step of a batch, the authors' multi-step code), `conformalize` (CQR widening), `beta_grid="closed"`, `quantile_model=` (any quantile model). Same intervals to 1e-14. Defaults unchanged.
  - `EnbPI(quantile="empirical")`: NumPy's `1 - alpha` quantile, as in the paper's code and the study (`EnbPI_RF`, 27th; same intervals given the study's ensemble). `EnbPI.run(..., alpha=[...])` and `SPCI.run(..., alpha=[...])` give several levels from one pass of the members.
- `THIRD_PARTY_NOTICES.md`: the Apache 2.0 notice for the code that follows salesforce/online_conformal, and credits for the Bellman CI programme (ZitongYang/bellman-conformal-inference) and the BOA aggregation (R package opera).

## 0.1.6 (26 November 2026)

- New: `ConformalPredictiveSystem` accepts weights (`calibrate(..., weights=)`, then `weights=` for the test points in `predict_quantile`, `predict_interval` and `predict_cdf`): the weighted conformal predictive system of Jonkers et al. (2024) for covariate shift. Works with `sigma` and `groups`; CRPS uses the weighted masses. Equal weights reproduce the unweighted system exactly. One million weighted intervals from 100,000 calibration points take 0.1 seconds. Checked against crepes-weighted 0.1.3 (`benchmarks/weighted_cps/`): the distribution functions agree to 9e-16; the quantile rule here reduces exactly to the unweighted one, theirs is one to two ranks more conservative.

## 0.1.5 (25 November 2026)

- Fix: a classifier's `calibrate` that fails (for example on a label that is not a class) now leaves the object exactly as it was. Before, a failed call with a different number of classes changed the class count and kept the old scores, so later `predict_set` calls answered with stale calibration. Found by an outside review, 25 November 2026.
- Fix: `QuantileResult.frequencies` and `calibration_error` are `nan` for a series with no observed outcome (they were 0 and 0.5); new `n_observed`. `cdf` and `cdf_bounds` return `nan` for a `nan` query; `interval` rejects a level that is not a number between 0 and 1; `MultiQT` rejects non-finite levels.
- Benchmarks: `exactness.py` now counts a refusal, an unexpected error and a package that is not installed separately (it counted all three as exact when no finite interval was valid). New `batch_invariance.py`.
- New: `WeightedTQA`, online conformal prediction for panel data (W-TQA, Tu and Giesecke, arXiv:2605.17705; TQA as the equal-weight case). Identical to a line-by-line reference of the paper's Algorithm 1, reproduces the paper's M5 and SGSC tables, 250x to 370x faster than the reference loop. Infinite sets are kept by default (`finite=False`); `finite=True` gives the paper's finitization.
- New: `MultiQT` (Ding, Gibbs and Tibshirani, arXiv:2512.23671): calibrated quantile forecasts at many levels at once, online, never crossing. Same forecasts as the authors' code to 1e-15, 15 times faster; many series in one call; missing outcomes.
- New: `PanelPredictiveSystem`: a predictive distribution for each unit of a panel (W-TQA's weighted cross-section as the base, MultiQT as the online correction under partial feedback).
- `PanelPredictiveSystem`: about 1.2 to 2 times faster with identical forecasts (nothing is computed for the tracker on rounds with no outcome revealed; weights are reused when the features have not changed).
- `QuantileResult.cdf` is now a proper distribution function (it was not right-continuous at the highest quantile) and handles tied quantiles; new `cdf_bounds`; `interval` raises an error for levels that are not on the grid instead of silently using the nearest ones.
- Docs and docstrings: the calibration guarantees of `MultiQT` and `PanelPredictiveSystem` are for a fixed step; the default adaptive step is a heuristic.
- `PanelPredictiveSystem.run(lower=...)`: keeps the quantiles above a lower bound of the outcome.

## 0.1.4 (23 November 2026)

- `SplitConformalClassifier`: `groups=` at `calibrate` and `predict_set` for Mondrian conformal prediction by any category, with `group_thresholds()`.
- Documentation site: one page per method with a runnable minimal example, a "What's inside" index and an FAQ. Every example is run by the tests.

## 0.1.3 (22 November 2026)

- New: `ConformalDistributionRegressor`, conformal sets when the outcome is a
  whole probability distribution (distribution-to-distribution regression,
  arXiv:2611.06320), or any vector: global and localised radii, the paper's
  weighted score and volume, and a band for the distribution function.
  `cosine_coefficients`, `cosine_cdf` and `cosine_density` turn samples into
  coefficients and back.
- New benchmark, `benchmarks/d2d_reference.py`, against the authors' code.

## 0.1.2 (22 November 2026)

- New: `QuantileBooster`, quantile predictions from CatBoost, XGBoost or
  LightGBM in the form CQR, CTI and CIR expect
  (`ConformalInterquantileRegressor(QuantileBooster("catboost"))`). The
  libraries are optional: `pip install "pyconformal[catboost]"`, `[xgboost]`
  or `[lightgbm]`.
- New benchmark, `benchmarks/quantile_models.py`: both of pyconformal's
  quantile models against Zillow's quantile-forest on five datasets.
- Front page: the first example uses CatBoost.

## 0.1.1 (22 November 2026)

Fixes from an independent forensic audit of 0.1.0. Upgrade if you use any of
the methods below; every fix has a regression test built from the audit's
counterexample.

**Coverage and correctness**
- ACI, DtACI, AgACI, NexCP and conformal PID: the reported coverage now always
  equals the share of outcomes inside the issued intervals. An empty
  prediction set was returned as a single point, which could contain the
  outcome while being counted as a miss; it is now `(nan, nan)`.
- Conformal PID: on a constant series the step size became zero and the
  threshold stuck below zero. When the recent scores are all equal a nonzero
  step is kept. Elsewhere results are unchanged.
- EnbPI: residuals of rows that every member had seen were computed from
  in-bag predictions. Only out-of-bag residuals are used now; `fit` trains
  extra members when needed. With two bootstraps coverage at 90% rose from
  84% to 90%. SPCI refuses member predictions without an out-of-bag value.
- EnbPI with `batch_size > 1`: splitting a stream into several `run` calls
  now gives the same intervals as one call.
- Conformal predictive systems: CRPS lost precision when all values shared a
  large offset and could turn negative; it is now translation invariant. A
  NaN threshold in `predict_cdf` gives NaN instead of a tail probability.
- Weighted split conformal: the mass boundary was lowered by a tolerance; it
  is now never lowered. Equal weights give exactly the unweighted interval;
  all-zero weights are rejected; very large weights no longer overflow.
- ACI, DtACI, AgACI and NexCP at the configured level use the exact decimal
  rank, as split conformal does; a tolerance gave one rank too low at
  boundary levels. Levels reached by the adaptive updates use a stated
  floating-point rule.
- Refitting a model through `fit` clears the old calibration, so a new model
  can no longer be used with the previous model's residuals.
  `set_params` checks new values before changing anything and keeps the
  calibration only when `alpha` alone changes.
- Classification: probabilities are checked (finite, in [0, 1], rows summing
  to 1, the calibrated number of columns); distinct classes are required.
- Venn-Abers with Boolean labels now honours the order of `classes`.
- `sample_weight` and other per-row fit parameters are resampled with the
  rows in EnbPI, jackknife+/CV+ and cross Venn-Abers.
- DtACI: `update` straight after `calibrate` raised `TypeError`.
- CIR: `window="shortest"` (the authors' rule) has no coverage guarantee and
  now warns; on a simple exchangeable example it covers 0% at a 90% target.
- AcMCP: documented that the default `Csat` depends on the length of the
  replayed history, as in the R package; pass `Csat` to avoid that.

**Speed**
- Classification thresholds are computed once per level instead of on every
  prediction.
- Predictive-system quantiles no longer copy all calibration scores on every
  call.

**Testing**
- The test suite runs with warnings as errors.

## 0.1.0 (22 November 2026)

First working release. Version 0.0.1 only reserved the name.

One scheme for every method: `fit` trains the model, `calibrate` uses held-out
data, `predict_*` gives the output, `update` takes one new observation. Every
method works from model outputs or from a model.

**Regression**
- Split conformal regression, with normalized (`sigma=`), Mondrian
  (`groups=`) and weighted (`weights=`) variants
- Jackknife+ and CV+ (`CrossConformalRegressor`)
- Conformalized quantile regression (CQR), conformal thresholded intervals
  (CTI), conformal interquantile regression (CIR and CIR+)
- Conformal predictive systems: standard, normalized and Mondrian, with exact
  CRPS
- `QuantileForest`: a parallel quantile regression forest, with out-of-bag
  calibration

**Classification**
- Split conformal classification with LAC, APS, RAPS and SAPS scores and
  class-conditional sets
- Venn-Abers calibration, binary and multiclass, and cross Venn-Abers

**Time series**
- Adaptive conformal inference (ACI), DtACI, AgACI, NexCP, conformal PID
- EnbPI and SPCI
- Multi-step split conformal prediction and AcMCP
- Conformal seasonal pools (CSP)
- STL and MSTL decomposition

**Other**
- Optional numba kernels (`pip install pyconformal[fast]`); results are
  identical with and without numba where both paths exist. `QuantileForest`
  and `SPCI` need numba.
