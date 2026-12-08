<!-- requires: -->
# DynaMQ-CQR (online multi-quantile CQR)

Strictly causal, simultaneous online calibration for multi-quantile forecasting streams under gradual drift, abrupt regime shifts, volatility clustering, autocorrelated residual bursts, and isolated extreme spikes.

| | |
|---|---|
| **Use it when** | A streaming forecaster emits a full quantile grid `(T, M)` (e.g., 5%, 10%, 25%, 50%, 75%, 90%, 95%) under distribution shift and you need tight local rolling coverage, zero quantile crossings, and immunity to $20\sigma$–$25\sigma$ spikes. |
| **Guarantee** | Long-run asymptotic marginal coverage $\to 1 - \alpha_k$ at every level under arbitrary non-stationary sequences with zero contemporaneous covariance bias (strictly $\mathcal{F}_{t-1}$-predictable adaptive gains), exact affine equivariance, bounded single-spike influence, and 0.00% quantile crossing via Chernozhukov rearrangement. |
| **In the library** | `OnlineMultiQuantileConformalRegressor` (alias `DynaMQCQR`), modes `"adaptive"`, `"is_blend"`, `"bounded_pid"` |
| **Source** | Manokhin (2026), *DynaMQ-CQR: Dynamic Adaptive-Scale Multi-Quantile Conformal Prediction Under Distribution Shift, Autocorrelation, and Extreme Spikes* ([valeriy.ai](https://valeriy.ai)) |
| **Example needs** | pyconformal |

!!! success "Strictly causal & spike-resilient multi-quantile tracking"
    `DynaMQCQR` combines (i) a Huberized James–Stein SNR-shrunk online AR(1) + drift scorecaster, (ii) scale-relative soft width/MAD-volatility scaling (or online Interval-Score Hedge in `mode="is_blend"`), (iii) strictly $\mathcal{F}_{t-1}$-predictable shock-adaptive memory decay and ACI gain, and (iv) row-wise monotone rearrangement. Setting `mode="bounded_pid"` runs in $O(1)$ per step with zero buffer sorting while bounding spike blow-up on heavy-tailed streams.

## Minimal example

Copy, paste, run.

```python
import numpy as np
from pyconformal import DynaMQCQR

rng = np.random.default_rng(7)
T = 900
qlevels = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
z = np.array([-1.645, -1.282, -0.674, 0.0, 0.674, 1.282, 1.645])

# Non-stationary stream with an abrupt mean + variance shift at t=450 and an extreme spike
t = np.arange(T)
mu_true = np.where(t >= 450, 2.5, 0.0)
sig_true = np.where(t >= 450, 1.8, 0.8)
y = mu_true + sig_true * rng.normal(size=T)
y[600] += 22.0 * 1.8  # isolated 22-sigma spike

# Raw miscalibrated quantile forecasts that miss the regime shift
Q_raw = 0.7 * z[None, :] + rng.normal(0.0, 0.05, size=(T, len(qlevels)))

dmq = DynaMQCQR(quantile_levels=qlevels, mode="adaptive")
dmq.calibrate(Q_raw[:250], y[:250])
Q_cal = dmq.run(Q_raw[250:], y[250:])

cov90 = np.mean((y[250:] >= Q_cal[:, 0]) & (y[250:] <= Q_cal[:, -1]))
cross = np.mean(np.any(np.diff(Q_cal, axis=1) < -1e-12, axis=1))
print(f"90% coverage: {cov90:.3f}  crossing rate: {cross:.4f}")

# Ultra-fast O(1)-per-step bounded PID mode
pid = DynaMQCQR(quantile_levels=qlevels, mode="bounded_pid")
pid.calibrate(Q_raw[:250], y[:250])
Q_pid = pid.run(Q_raw[250:], y[250:])
print(f"BoundedPID 90% coverage: {np.mean((y[250:] >= Q_pid[:, 0]) & (y[250:] <= Q_pid[:, -1])):.3f}")
```

## More

- Static multi-quantile calibration: [Multi-quantile CQR](multiquantile-cqr.md)
- Online additive multi-quantile tracking: [MultiQT](multiqt.md)
- Full argument list: [API reference](../api.md)
- All methods: [what's inside](../whats-inside.md)
