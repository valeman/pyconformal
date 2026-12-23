# Time-Series, Online Drift & Panel Forecasting Methods

Use this reference whenever observations arrive sequentially, exhibit autocorrelation, seasonality, volatility clustering, distribution shift, or form a panel of many series.

## Decision Matrix (Grounded in the 66-Method Study on 50,143 Series)

| Situation | Recommended Class | Guarantee | Notes |
|---|---|---|---|
| **Only the series (no base model), seasonal or non-seasonal** | `CSPAuto` (or `ConformalSeasonalPool`) | Approximate | #1 & #2 in 66-config study (`rcWIS 0.757`); auto-selects target (levels/diffs) & seasonal period |
| **Three-tier adaptive Conformal Seasonal Pools (H=1 & direct H>1)** | `CSPForecaster`, `CSP`, `CSPPlus`, `CSPUltra` (returns `PredictionInterval`) | Empirical / online conformal + direct `k`-step residual pools | Unified 3-tier API (`mode="fast"`, `"plus"`, `"ultra"`) with `predict()`, `update()`, `run()`, `forecast(h)`, and monotonic `forecast_quantiles(h)` |
| **Exponential smoothing (ETS) drop-in conformal replacers** | `ConformalAutoETS`, `ConformalSES`, `ConformalHolt`, `ConformalDampedHolt`, `ConformalHoltWinters`, `ConformalMultHoltWinters`, `ConformalSTLF`, `ConformalMSTL`, `ConformalTheta`, `ConformalTBATS`, `ConformalTSB` | Online / empirical conformal, 0% crossing | Pure NumPy + optional Numba; `ConformalAutoETS` beats `statsforecast.AutoETS` on both WIS (`-32.3%`) and MAE (`-16.0%`) at `12x` speed; supports `run()` and multi-step `forecast(h, level=...)` |
| **Auto* statistical forecaster drop-in conformal replacers** | `ConformalAutoARIMA`, `ConformalAutoTheta`, `ConformalAutoMFLES`, `ConformalAutoTBATS`, `ConformalAutoForecast` | Horizon-specific empirical conformal + Recency-Center & GEB-Tail, 0% crossing | Pure NumPy + optional Numba; `100x–1,700x` faster than `statsforecast` counterparts; supports multi-seasonal `season_length=[24, 168]`, optional exogenous regressors `fit(y, X=X)` / `forecast(h, X_future=X_future)`, `forecast(h, level=...)`, `forecast_quantiles(h, quantiles=...)`, and `run()` |
| **Intermittent demand conformal replacers (zero-inflated counts)** | `ConformalAutoIntermittent`, `ConformalCrostonClassic`, `ConformalCrostonOptimized`, `ConformalCrostonSBA`, `ConformalADIDA`, `ConformalIMAPA` | Conformal Hurdle Quantiles + GEB shrinkage, 0% crossing, non-negative | Exact zero-mass at `tau <= 1 - p_hat` and recency-weighted positive-size quantiles; beats `statsforecast` intermittent models by `-19% to -23%` WSPL with ~95% exact coverage at `0.6 ms/series` |
| **Pure-NumPy deep neural basis forecasters (N-BEATS / N-HiTS)** | `ConformalNBEATS`, `ConformalNHITS` (configured via `ConformalNBEATSConfig`, `ConformalNHITSConfig`) | Rolling-origin horizon-specific split conformal intervals | Pure NumPy + optional Numba multi-horizon trend/seasonality/hierarchical interpolation stacks with native conformal intervals and zero PyTorch dependency |
| **One-step point forecasts with drifting errors** | `RCI`, `DtACI`, `AgACI`, `ConformalPID`, `AdaptiveConformalInference` | Long-run $\to 1-\alpha$ for `ACI`, `DtACI`, `ConformalPID` when `clip=False` | `RCI` (#4, `0.796`), `AgACI(clip=True)` (#3, `0.793`), `DtACI` (#8, `0.830`). Setting `clip=True` avoids $\pm\infty$ intervals but drops the formal guarantee |
| **Streaming multi-quantile grid `(T, M)` under shift, autocorrelation & $25\sigma$ spikes** | `OnlineMultiQuantileConformalRegressor` (`DynaMQCQR`) | Long-run $\to 1-\alpha_k$, 0% crossing, affine equivariant | Modes: `"adaptive"` (SNR-shrunk AR(1) scorecaster + predictable gains), `"is_blend"` (IS Hedge), `"bounded_pid"` ($O(1)$/step, spike-bounded) |
| **Streaming multi-quantile grid — additive isotonic tracker** | `MultiQT` | Long-run $\to 1-\alpha_k$ (fixed step), 0% crossing | Supports multi-series & missing outcomes; `MultiQT_scaled` ranked #12 (`0.850`) |
| **Model provided, no separate calibration split** | `EnbPI`, `SPCI`, or `KOWCPI` | Approximate | Bootstrap OOB residuals; `EnbPI` (#5, `0.804`); `SPCI`/`KOWCPI` model residual quantiles (`NadarayaWatsonQuantile`) |
| **Multi-step ahead horizons $h=1,\dots,H$** | `MultiStepSplitConformal` or `AcMCP` | Per-horizon (exchangeable / online long-run) | Pass explicit `Csat` to `AcMCP` to avoid history-length dependence |
| **Online quantile regression / ensemble CQR** | `QuantileRegressionInterval`, `AdaptiveEnbCQR`, `EnCQR`, `EnsCQR`, `HQRWACI` | Approximate / online | Streaming quantile model refits or OOB CQR + ACI |
| **Regime switching / change points / reservoir** | `CPTC` (with `MarkovSwitchingAR`), `ResCP`, `CQACP` | Approximate | Designed for discrete regime switches & non-stationary error distributions |
| **Other online trackers (study parity & benchmarks)** | `SAOCP`, `SFOGD`, `DecayOCP`, `LinearQuantileTracker`, `ACIBet`, `BellmanCI`, `BCACI`, `RollingOriginCP`, `DriftOCP`, `ECI`, `DDCI`, `UPOCP`, `WangHyndmanACP`, `WangHyndmanSCP`, `WangHyndmanPID`, `NonexchangeableConformal`, `WeightedQuantileConformal` | Varies (see `methods/online-trackers.md`) | Uniform `calibrate` / `threshold` / `update` / `run(..., batch_size=k)` API |
| **Univariate series-only baselines** | `CPTSD` (uses built-in `stl`/`mstl`), `NaiveDiffInterval`, `NaiveInterval`, `SeasonalNaiveInterval`, `MarginalInterval`, `LaplaceSkater` | Exact (exchangeable) / approximate | `LaplaceSkater` requires optional `skaters` |
| **Panel of many series (cross-sectional sets/intervals)** | `WeightedTQA` | Valid cross-sectionally (`finite=False`) | Supports `finite=True` for finite bounds |
| **Panel of many series (full predictive CDFs + partial feedback)** | `PanelPredictiveSystem` | Approximate / online | Combines `WeightedTQA` base + `MultiQT` online correction |

## Copy-Paste Templates

### Three-Tier Conformal Seasonal Pools (`CSPForecaster`, `CSP`, `CSPPlus`, `CSPUltra`)

```python
from pyconformal import CSP, CSPForecaster, CSPPlus, CSPUltra, PredictionInterval

mdl = CSPPlus(seasonal_period=24, alpha=0.1, random_state=42).fit(history)
pi_next: PredictionInterval = mdl.predict(alpha=0.05)          # 1-step ahead
pi_multi = mdl.forecast(h=24, alpha=0.05)                      # direct H>1 horizon calibration
q_grid = mdl.forecast_quantiles(h=24)                          # monotonic multi-step quantile grid
```

### Training-Free Seasonal Forecasting (`CSPAuto`)

```python
from pyconformal import CSPAuto

csp = CSPAuto(random_state=0, max_origins=100).fit(history, seasonal_period=24)
res = csp.predict(H=24, alpha=0.1, n_samples=200)
```

### Online One-Step Point Forecast Calibration (`DtACI` / `RCI`)

```python
from pyconformal import DtACI, RCI

res = RCI(alpha=0.1).calibrate(residuals=cal_errors).run(y_pred=f_stream, y=y_stream)
# Or exact long-run guaranteed adaptive step:
res_dt = DtACI(alpha=0.1, clip=False).calibrate(residuals=cal_errors).run(y_pred=f_stream, y=y_stream)
```

### Online Multi-Quantile Grid Under Shift & Spikes (`DynaMQCQR`)

```python
from pyconformal import DynaMQCQR

qlevels = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
dmq = DynaMQCQR(quantile_levels=qlevels, mode="adaptive")  # or "is_blend" / "bounded_pid"
dmq.calibrate(Q_hist, y_hist)
Q_cal = dmq.run(Q_stream, y_stream)  # strictly causal, 0.00% crossing
```

### Conformal Exponential Smoothing (`ConformalAutoETS`)

```python
from pyconformal import ConformalAutoETS

ets = ConformalAutoETS(seasonal_period=12).fit(history)
fc = ets.forecast(h=12, level=(80, 95))            # multi-step point + non-crossing intervals
res = ets.run(y_stream, alpha=[0.05, 0.1], batch_size=6)  # strictly causal streaming
```

### Conformal Auto Forecasters & Intermittent Demand (`ConformalAutoForecast`, `ConformalAutoIntermittent`)

```python
from pyconformal import ConformalAutoARIMA, ConformalAutoForecast, ConformalAutoIntermittent, ConformalAutoMFLES, ConformalAutoTBATS, ConformalAutoTheta, ConformalCrostonSBA, ConformalIMAPA

fc_arima = ConformalAutoARIMA(season_length=12).fit(history).forecast(h=12, level=(80, 95))
fc_theta = ConformalAutoTheta(season_length=12).fit(history).forecast(h=12, alpha=0.1)
fc_mfles = ConformalAutoMFLES(season_length=[24, 168]).fit(hourly).forecast(h=24, level=(80, 95))
pt, Q = ConformalAutoTBATS(season_length=[24, 168]).fit(hourly).forecast_quantiles(h=24, quantiles=(0.05, 0.5, 0.95))
# Unified multi-family router with optional exogenous regressors X:
fc_uni = ConformalAutoForecast(season_length=7, nonnegative=True).fit(sales, X=X_train).forecast(h=28, X_future=X_test)
# Intermittent zero-inflated SKUs with Conformal Hurdle Quantiles:
fc_int = ConformalAutoIntermittent(season_length=7).fit(sparse_sku).forecast(h=28, level=(80, 95))
```

### Multivariate Singular Spectrum Analysis (`ConformalSSA`, `ConformalMSSA`)

Use `ConformalSSA` (univariate) or `ConformalMSSA` (multivariate panels with missing data) for pure-NumPy spectral decomposition, forecasting, simultaneous joint bands, and conformal imputation.

```python
from pyconformal import ConformalMSSA, ConformalSSA

ssa = ConformalSSA(season_length=12).fit(history).predict(horizon=12, alpha=0.10)
mssa = ConformalMSSA(season_length=12).fit(panel_matrix).predict(horizon=12, alpha=0.10)
```

### Temporal Leakage & Causal Certification (`certify_causal_conformal`, `CausalConformalCertificate`, `CausalAuditCheck`)

Use `certify_causal_conformal` (returning a JSON-serializable `CausalConformalCertificate` composed of `CausalAuditCheck` entries) to black-box audit any time-series forecaster or sequential conformal wrapper for strict filtration causality (prefix perturbation/NaN poisoning, counterfactual batch leakage, martingale impossibility, and calibration causality).

```python
from pyconformal import CausalAuditCheck, CausalConformalCertificate, certify_causal_conformal

cert: CausalConformalCertificate = certify_causal_conformal(forecaster_fn)
assert cert.certified
```

### Conformal Econometrics, VECM, Volatility & Model Selection (`pyconformal.statsmodels.api`)

Pure-NumPy econometric estimators with distribution-free conformal calibration:
- **Cointegration & VECM:** `coint_johansen` (with wild-bootstrap finite-sample rank p-values), `VECM`, `VECMCalibrated`, `VECMSpreadCalibrated`.
- **Asymmetric & Fat-Tailed Volatility:** `GARCH`, `GJRGARCH`, `EGARCH`, `APARCH` (`dist="normal"|"t"`), `VolatilityCalibrated` (intervals, direct multi-step Conformal VaR/ES, online ACI).
- **Conformal Model Selection:** `ConformalMCS` (finite-sample randomization & anytime-valid ONS e-value SMCS), `ConformalModelSelector` (`vfcp`, `efcp`, `mcs_ensemble`), `combine_conformal_intervals`, `select_volatility_model`, `select_vecm_rank`.
