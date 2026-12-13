# Multi-quantile CQR

> [!TIP] Guarantee
> **Exact per-level finite-sample marginal coverage** $\ge 1 - \alpha_k$ for every miscoverage level $\alpha_k \in \{\alpha_1, \dots, \alpha_M\}$ under exchangeability (Romano, Patterson & Candès, NeurIPS 2019), preserved under non-crossing enforcement via the default outward nested-interval envelope (`monotonicity_mode="envelope"`). Optional row-wise Chernozhukov monotone rearrangement (`monotonicity_mode="rearrange"`) is also available when optimizing WIS/CRPS over full quantile grids.

When a multi-quantile model such as CatBoost `MultiQuantile`, XGBoost `reg:quantileerror`, `QuantileBooster`, or `QuantileForest` outputs an entire quantile grid `(n, Q)` in one forward pass, `ConformalizedMultiQuantileRegressor` calibrates **all** miscoverage levels simultaneously in a single vectorized pass — eliminating manual Python loops over `ConformalizedQuantileRegressor`.

It accepts three input styles seamlessly:

1. A multi-quantile estimator (`QuantileForest`, `QuantileBooster("catboost", ...)`, or a raw `CatBoostRegressor(loss_function="MultiQuantile:...")`).
2. A 2-D multi-quantile matrix `multiquantiles=Q` (or `quantiles=Q`) of shape `(n, Q)`.
3. A competition dictionary `multiquantiles={alpha_k: (n, 2)}` mapping each miscoverage level to its `(lower, upper)` pair (with `predict_interval(..., as_dict=True)` returning the matching calibrated dict).

```python
import numpy as np
from pyconformal import ConformalizedMultiQuantileRegressor, QuantileForest

rng = np.random.default_rng(0)
X = rng.uniform(-2.0, 2.0, size=(1500, 3))
y = np.sin(X[:, 0]) + (0.25 + 0.75 * np.abs(X[:, 0])) * rng.normal(size=1500)

alphas = [0.1, 0.2, 0.5]
qlevels = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]

mq = ConformalizedMultiQuantileRegressor(
    QuantileForest(n_estimators=50, min_samples_leaf=8, random_state=0),
    alpha=alphas,
    quantile_levels=qlevels,
    enforce_monotonicity=True,
)
mq.fit(X[:500], y[:500]).calibrate(X[500:1000], y[500:1000])

# Full calibrated, non-crossing (n, 7) quantile matrix ready for CRPS / pinball / WIS
Q_cal = mq.predict_quantiles(X[1000:])
assert np.all(np.diff(Q_cal, axis=1) >= -1e-12)

# Or calibrated intervals for every miscoverage level as a dict {alpha: (n, 2)}
intervals = mq.predict_interval(X[1000:], as_dict=True)
for a in alphas:
    lo, hi = intervals[a][:, 0], intervals[a][:, 1]
    cov = ((y[1000:] >= lo) & (y[1000:] <= hi)).mean()
    print(f"target {1 - a:.0%} -> empirical {cov:.3f}")
```

## Benchmark summary (CatBoost `MultiQuantile` & `QuantileForest`)

Evaluated across 9 miscoverage levels ($\alpha \in \{0.1, \dots, 0.9\}$, 19 quantiles including median) on Diabetes, Friedman #1 Heteroscedastic ($n=4{,}000$), and Skewed Heavy-Tailed ($t_3 + \text{Exp}$, $n=5{,}000$):

| Dataset & Base Model | Raw ACE → MQ-CQR ACE | Raw Cov90 → MQ-CQR Cov90 | Raw CRPS/WIS → MQ-CQR | Crossing (no-mono → mono) |
|---|---:|---:|---:|---:|
| **Diabetes** + CatBoost MultiQuantile | 0.3829 → **0.0317** (12×) | 0.261 → **0.937** | 41.42 → **33.93** (-18%) | 80.2% → **0.0%** |
| **Friedman #1** + CatBoost MultiQuantile | 0.1464 → **0.0068** (21×) | 0.694 → **0.900** | 1.178 → **1.141** | 0.0% → **0.0%** |
| **Friedman #1** + QuantileForest (Numba) | 0.0871 → **0.0133** (6.5×) | 0.951 → **0.900** | 1.436 → **1.417** | 49.4% → **0.0%** |
| **Skewed $t_3$** + CatBoost MultiQuantile | 0.1153 → **0.0051** (23×) | 0.739 → **0.908** | 1.299 → **1.272** | 0.0% → **0.0%** |
| **Skewed $t_3$** + QuantileForest (Numba) | 0.0408 → **0.0121** (3.4×) | 0.914 → **0.904** | 1.270 → **1.267** | 21.4% → **0.0%** |

At $n = 50{,}000$ and $M = 19$ miscoverage levels (38 quantiles), vectorized `ConformalizedMultiQuantileRegressor` runs in **56.5 ms** vs **1,767 ms** for a manual per-level `ConformalizedQuantileRegressor` loop (**31.3× faster**).

Full reproducible study and methodology: [Benchmark studies](../benchmarks.md#study-ii-multi-quantile-cqr-on-catboost-multiquantile-quantileforest).

## Adaptive-Scale Multi-Quantile CQR (`scale_mode="adaptive"`)

Under strong heteroscedasticity, constant additive CQR shifts can under-cover noisy regions while raw multiplicative CQR-r (`scale_mode="multiplicative"`) inflates whenever a tree model predicts collapsed local widths $w_k(x) \approx 0$. Setting `scale_mode="adaptive"` (**AS-MQCQR**) uses a dimensionless convex width scale $\sigma_k(x;\,\rho) = (1 - \rho)\,w_{\text{med},k} + \rho\,w_k(x)$, selecting $\hat{\rho}_k \in [0, 1)$ via 2-fold Interval Score on the reserved `tune_frac` slice of calibration data and computing the conformal quantile strictly on the remaining untouched calibration fold — preserving **exact finite-sample marginal coverage** $\ge 1 - \alpha_k$.

```python
import numpy as np
from pyconformal import ConformalizedMultiQuantileRegressor

rng = np.random.default_rng(7)
x = rng.normal(size=1200)
sig = 0.3 + 1.8 * np.abs(x)
y = np.sin(x) + sig * rng.normal(size=1200)
z = np.array([-1.645, -1.282, -0.674, 0.0, 0.674, 1.282, 1.645])
Q = np.sin(x)[:, None] + (0.55 * sig)[:, None] * z[None, :]

mq = ConformalizedMultiQuantileRegressor(
    alpha=(0.1, 0.2, 0.5),
    quantile_levels=[0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95],
    scale_mode="adaptive",
).calibrate(multiquantiles=Q[:600], y=y[:600])

Q_hat = mq.predict_quantiles(multiquantiles=Q[600:])
print("Learned per-level rho:", np.round(mq.scale_rhos_, 2))
print("90% coverage:", float(((y[600:] >= Q_hat[:, 0]) & (y[600:] <= Q_hat[:, -1])).mean()))
```

### Spread-Stratified Mondrian (`n_spread_bins`) & Rank-Space Kernel Localization (`scale_mode="spread_kernel"`)

For even stronger conditional coverage across low- vs. high-uncertainty strata without external features, pool the model's own multi-quantile spread index $S(x)$ either via Mondrian strata (`n_spread_bins=3`, **MS-MQCQR**) or smooth Gaussian-kernel localization (`scale_mode="spread_kernel"`, **SpreadKernel-MQCQR**):

```python
import numpy as np
from pyconformal import ConformalizedMultiQuantileRegressor

rng = np.random.default_rng(11)
x = rng.normal(size=1200)
sig = 0.25 + 2.0 * np.abs(x)
y = np.sin(x) + sig * rng.normal(size=1200)
z = np.array([-1.645, -1.282, -0.674, 0.0, 0.674, 1.282, 1.645])
Q = np.sin(x)[:, None] + (0.4 + 0.7 * np.abs(x))[:, None] * z[None, :]

# 3-bin Spread-Stratified Mondrian AS-MQCQR (exact stratum-conditional validity)
ms = ConformalizedMultiQuantileRegressor(
    alpha=(0.1, 0.2, 0.5),
    quantile_levels=[0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95],
    scale_mode="adaptive",
    n_spread_bins=3,
).calibrate(multiquantiles=Q[:600], y=y[:600])

# Smooth continuous rank-space SpreadKernel-MQCQR (zero bin boundaries)
sk = ConformalizedMultiQuantileRegressor(
    alpha=(0.1, 0.2, 0.5),
    quantile_levels=[0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95],
    scale_mode="spread_kernel",
    kernel_bandwidth=0.22,
).calibrate(multiquantiles=Q[:600], y=y[:600])

for name, est in (("MS-MQCQR (3-bin)", ms), ("SpreadKernel-MQCQR", sk)):
    Qh = est.predict_quantiles(multiquantiles=Q[600:])
    cov = float(((y[600:] >= Qh[:, 0]) & (y[600:] <= Qh[:, -1])).mean())
    print(f"{name}: 90% coverage={cov:.3f}, non-crossing={bool(np.all(np.diff(Qh, axis=1) >= -1e-12))}")
```

*Companion paper:* Manokhin (2026), *Adaptive-Scale Multi-Quantile Conformal Prediction: Fixing Coverage Collapse, Quantile Crossing, and Width Explosion in Gradient Boosted Trees* ([valeriy.ai](https://valeriy.ai)). The scale-relative denominator guard $\varepsilon_k = \max(10^{-4}\,w_{\mathrm{med},k}, 10^{-12})$ preserves exact affine equivariance across arbitrary target scales.

*Online streaming counterpart:* [DynaMQ-CQR](dynamq-cqr.md) (`OnlineMultiQuantileConformalRegressor`).
