# Tabular Regression, Quantile, Multivariate, Survival & Causal Methods

Use this reference when the data are exchangeable (i.i.d. or weighted covariate shift) and the outcome is continuous, multi-output, right-censored, or counterfactual.

## Decision Matrix

| Situation | Recommended Class | Guarantee | Key Arguments |
|---|---|---|---|
| **Baseline homoscedastic intervals** | `SplitConformalRegressor` | Exact marginal $\ge 1-\alpha$ | `alpha=0.1` |
| **Known discrete groups (regions, demographics)** | `SplitConformalRegressor` | Exact per-group $\ge 1-\alpha$ | `calibrate(..., groups=g_cal)`, `predict_interval(..., groups=g_test)` |
| **Good pre-existing uncertainty proxy $\hat{\sigma}(X)$** | `SplitConformalRegressor` | Exact marginal $\ge 1-\alpha$ | `calibrate(..., sigma=s_cal)`, `predict_interval(..., sigma=s_test)` |
| **Unknown/nonlinear heteroscedasticity, high-$d$, or noisy proxy** | `QuantileBoostMondrianRegressor` | Exact stratum-conditional & marginal $\ge 1-\alpha$ | `n_bins=4`, `n_trees=20`, `frac_fit=0.45`, optional `sigma=` |
| **Smooth local intervals in low-$d$** | `LocalizedConformalRegressor` | Exact marginal (`mode="rlcp"`) | `mode="rlcp"`, `kernel="gaussian"`, `bandwidth=` |
| **Smooth local intervals in high-$d$ (many noise features)** | `RelevanceWeightedLocalizedRegressor` | Asymptotic local validity | `n_trees=24`, `bandwidth=0.75`, optional `sigma=` |
| **Overlapping subgroups or custom basis $\Phi(X)$** | `ConditionalConformalRegressor` | Exact marginal (`frac_fit > 0`) + basis-adaptive widths | `calibrate(..., phi=phi_cal)`, `predict_interval(..., phi=phi_test)` |
| **Covariate shift with known/estimated likelihood ratios** | `SplitConformalRegressor` | Exact under true likelihood ratios | `calibrate(..., weights=w_cal)`, `predict_interval(..., weights=w_test)` |
| **Small $n$ — cannot spare calibration split** | `CrossConformalRegressor` | $\ge 1-2\alpha$ worst-case ($\approx 1-\alpha$ empirically) | `cv=5` (CV+) or `cv=None` (Jackknife+) |
| **Tiny $n$ with linear/Ridge model (zero split)** | `FullConformalRegressor` | Exact marginal $\ge 1-\alpha$ (no grid) | `lam=1.0`, `alpha=0.1` |
| **Single-level quantile regressor (lower + upper)** | `ConformalizedQuantileRegressor` | Exact marginal $\ge 1-\alpha$ | Works with `QuantileForest`, `QuantileBooster`, or `quantiles=(n, 2)` |
| **Full multi-quantile grid (CatBoost/LGBM/XGB/Forest)** | `ConformalizedMultiQuantileRegressor` | Exact per-level $\ge 1-\alpha$ (`"additive"` or `"adaptive"`) | `alpha=[0.1, 0.2, 0.5]`, `quantile_levels=[...]`, `scale_mode="adaptive"`, `enforce_monotonicity=True`, optional `n_spread_bins=3` |
| **Skewed unimodal target from quantile grid** | `ConformalInterquantileRegressor` | Exact marginal (default window; not `"shortest"`) | `QuantileForest` or `quantiles=` |
| **Multimodal target (disjoint union of intervals)** | `ConformalThresholdedIntervals` | Exact marginal $\ge 1-\alpha$ | `QuantileForest` or `quantiles=` |
| **Multi-target `(N, D)` or joint multi-step `(N, H)`** | `CopulaConformalRegressor` or `EllipsoidalConformalRegressor` | Exact joint marginal $\ge 1-\alpha$ (tighter than Bonferroni) | `y` shape `(n, D)` |
| **Volume-minimizing convex multi-target sets with LP/MILP constraints** | `CoCoNetSpline` (alias `ConvexConformalRegressor`) or `CoCoNetICNN` | Exact finite-sample joint coverage $\ge 1-\alpha$ via disjoint score/cal split | `norm="linf"|"l1"`, `.linear_constraints()`, `.epigraph_constraints()` |
| **Multimodal / multiview regression ensembles** | `MultiviewConformalRegressor` | Exact finite-sample marginal $\ge 1-\alpha$ | `Y_views` `(n, n_views)`, `sigma_mode="none"|"std"|"iqr"|"tuned_frozen_gap"` |
| **High-dimensional / functional anisotropic residual geometry** | `YurinskiiHilbertCP` (with `yurinskii_spectral_constant`, `yurinskii_tail_probability`, `yurinskii_tail_radius`) | Exact finite-sample marginal $\ge 1-\alpha$ (det-1 spectral whitening) | `fit_metric(R_train).calibrate(R_cal)` |
| **Right-censored time-to-event outcomes** | `ConformalSurvivalRegressor` | Exact lower prediction bound $\ge 1-\alpha$ | `mode="cutoff"` or `"ipcw"` (`kaplan_meier` helper) |
| **Counterfactuals & Individual Treatment Effects** | `ConformalITE` | Exact under true propensities | `propensity=` weights |
| **Doubly-robust meta-learner ITE / uplift intervals (CATE)** | `ConformalMetaITE` | Exact split/CQR calibration on DR pseudo-outcomes (avoids $2\times$ baseline penalty) | `min_propensity=0.02`, `.select_positive_ite()` (BY FCR) |
| **ITE sensitivity analysis under hidden confounding ($\Gamma \ge 1$)** | `ConformalSensitivityITE` | Exact finite-sample under MSM $\Gamma$ | `gamma=1.5`, `propensity=` (reduces to `ConformalITE` at `gamma=1.0`) |
| **Moment-constrained DRO & sensitivity conformal ($\Gamma$ + target moment box)** | `ErmolievMeasureDRO`, `ErmolievConformalSensitivity` | Exact pure-NumPy LP + Bonferroni PAC moment box + min-$\ell_1$ slack repair | `gamma=1.5`, `cal_moments=`, `target_moments=` |
| **Instrumental Variable outcome prediction under endogeneity** | `ConformalIVRegressor` (with `Sieve2SLS` or external NPIV) | Per-stratum (`mode="bins"`, `finite=False`), weighted shift (`"single_shift"`), marginal + linear radius (`"linear"`) | `mode="bins"` (default), `index="z"\|"xz"`, `n_bins=4` |
| **Weak-IV-proof structural parameter / elasticity $\beta$** | `ConformalIVParameter` | Permutation AR (`"permutation"`, under $(e, Z)$ invariance); HC1 AR (`"ar_robust"`); exact Gaussian $F$ AR (`"ar_exact"`) | `method="permutation"`, `n_permutations=999`, optional `controls=` |
| **Nonlinear IV structural curve & elasticity bands** | `Sieve2SLS` | Asymptotic simultaneous uniform bands (wild multiplier bootstrap) | `.predict_confidence_band(..., uniform=True)`, `.predict_elasticity_band(..., feature=0)` |
| **Panel Synthetic Control, DiD & geo-experiments** | `ConformalSyntheticControl` | Out-of-sample split pointwise intervals + CWZ moving-block sharp-null p-value | `method="sc"\|"did"\|"ridge"`, `t0=` pre-period length, `cal_frac=0.4` |
| **Fixed-horizon A/B testing with CUPAC variance reduction** | `ConformalAB` (plus anytime-valid `check_srm`) | Finite-sample Chung–Romano Studentized randomization / wild / rank (`method="auto"`) | `fit(T, y, X=X)`, handles heavy tails/whales & heteroscedasticity |
| **Anytime-valid sequential A/B testing (peeking-safe)** | `SequentialConformalAB` | Simultaneous $\forall t$ confidence sequence (`method="dr_cs"` or `"betting"`) | `update(T_batch, y_batch, X=X_batch)`, `bounds=(lo, hi)` for bounded metrics |

## Selection Notes

- **`QuantileBoostMondrianRegressor` vs `SplitConformalRegressor(sigma=...)`:** When the base spread proxy $\hat{\sigma}(X)$ can collapse or be misspecified on part of feature space, `QuantileBoostMondrianRegressor` treats `sigma=` as an optional tree feature and ignores it when uninformative—avoiding multiplicative width blow-ups while cutting subgroup conditional error.
- **`RelevanceWeightedLocalizedRegressor` vs `LocalizedConformalRegressor`:** Isotropic Gaussian kernels (`LocalizedConformalRegressor`) lose localization power as irrelevant noise dimensions grow ($d \ge 10$). Use `RelevanceWeightedLocalizedRegressor` whenever $d$ is moderate-to-high and smooth (non-binned) intervals are desired.
- **`ConformalizedMultiQuantileRegressor` scale modes:**
  - `scale_mode="adaptive"` (**AS-MQCQR**): exact finite-sample split-tuned soft scale; recommended default for GBDT quantile models.
  - `n_spread_bins=3` (**MS-MQCQR**): adds exact pooled-spread Mondrian stratification for stronger conditional coverage.
  - `scale_mode="spread_kernel"`: smooth rank-space kernel localization (no bin edges).
- **Built-in fast quantile models:** `QuantileForest` (pure NumPy/Numba, 40×–55× faster than multi-quantile GBDTs) and `QuantileBooster("catboost"|"xgboost"|"lightgbm", ...)`.

## Copy-Paste Templates

### Nonlinear Conditional Coverage (`QuantileBoostMondrianRegressor`)

```python
from pyconformal import QuantileBoostMondrianRegressor
from pyconformal.point_models import Ridge

model = Ridge(alpha=1.0).fit(X_train, y_train)
qb = QuantileBoostMondrianRegressor(model, alpha=0.1, n_bins=4, n_trees=20, random_state=0)
qb.calibrate(X_cal, y_cal)
intervals = qb.predict_interval(X_test)  # shape (n_test, 2)
```

### Multi-Quantile Grid Calibration (`ConformalizedMultiQuantileRegressor`)

```python
from pyconformal import ConformalizedMultiQuantileRegressor, QuantileForest

qlevels = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
mq = ConformalizedMultiQuantileRegressor(
    QuantileForest(n_estimators=50, min_samples_leaf=8, random_state=0),
    alpha=[0.1, 0.2, 0.5],
    quantile_levels=qlevels,
    scale_mode="adaptive",
    enforce_monotonicity=True,
)
mq.fit(X_train, y_train).calibrate(X_cal, y_cal)
Q_cal = mq.predict_quantiles(X_test)                  # non-crossing (n_test, 7)
iv_dict = mq.predict_interval(X_test, as_dict=True)   # {0.1: (n, 2), ...}
```

## Statistical models

Use `import pyconformal.statsmodels.api as sm` with an explicit intercept from `sm.add_constant`.
For an outcome followed by a design matrix use `OLS`, `WLS`, `GLS`, `GLM`, `Logit`, `Probit`, `Poisson`, `NegativeBinomial` (estimated-dispersion NB2), `ZeroInflatedPoisson`, or `MNLogit`.
Linear models support `cov_type="nonrobust"|"HC0"|"HC1"|"HC2"|"HC3"|"cluster"|"HAC"`, `f_test`, `wald_test`, and `get_influence()`.
GLMs and count models accept `offset=` and `exposure=`.
Use `RLM` for Huber regression or `QuantReg` for Frisch–Newton linear quantile regression. Both return point estimates and support calibration.
For panel and causal workflows use `PanelOLS` (one-way or two-way fixed effects with entity-clustered SEs) and `EventStudyDiD` (Sun–Abraham interaction-weighted or TWFE event study with pre-trend F-test).
For hierarchical/longitudinal data use `MixedLM` (Woodbury REML/ML with cluster-level conformal intervals) or `GEE` (`Independence`, `Exchangeable`, `Autoregressive`).
For ordinal, survival, or censored data use `OrderedModel` (contiguous conformal sets), `CoxPH` (Breslow/Efron + IPCW conformal survival lower bounds), or `Tobit`.
For multivariate and volatility econometrics use `VAR` (IRF/FEVD, Granger causality, marginal/ellipsoidal conformal bands), `GARCH` (volatility-scaled conformal return intervals), `adfuller`, and `kpss`.
Fit on training rows. Call `result.calibrate(X_cal, y_cal)` on separate exchangeable rows.
Use `predict_set` for binary (`Logit`, `Probit`) or multi-class (`MNLogit`) responses and `predict_interval` for continuous or count outcomes.
Classical `result.conf_int()` concerns coefficients. Its assumptions differ from split prediction.
The separate `ConformalOLS`, `ConformalRidge`, `ConformalLasso` and `ConformalElasticNet` estimators
take `fit(X, y)` with automatic intercepts. Resampling intervals for coefficients depend on their
own assumptions. Avoid unconditional coverage claims about selected features.
