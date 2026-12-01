<!-- requires:  -->
# Conformal Seasonal Pools

A training-free probabilistic forecaster for seasonal series.

| | |
|---|---|
| **Use it when** | You need forecast intervals from the history alone, with no model to train. |
| **Guarantee** | Calibrated on held-out past values; see the user guide for the conditions. |
| **In the library** | `ConformalSeasonalPool`, `CSPAuto` |
| **Example needs** | pyconformal |

## Minimal example

Copy, paste, run.

```python
import numpy as np
from pyconformal import ConformalSeasonalPool

rng = np.random.default_rng(0)
t = np.arange(24 * 60)
history = 10 + 3 * np.sin(2 * np.pi * t / 24) + rng.normal(scale=0.5, size=t.size)

csp = ConformalSeasonalPool(random_state=0).fit(history, seasonal_period=24)
forecast = csp.predict(H=48, alpha=0.05, n_samples=100)
print(forecast.lower.shape, forecast.upper.shape)  # (48,) each: central 95% interval
median = forecast.quantiles[0.5]
```

## Choosing the target and the period: CSPAuto

Why: in the large-scale study of conformal forecasting
([Manokhin, Nurmatov, Sreenivas and Liang 2026, doi:10.5281/zenodo.24715782](https://doi.org/10.5281/zenodo.24715782))
`CSP_auto_acf` and `CSP_auto` ranked first and second of 66 configurations (rcWIS 0.757 and 0.760: about 24% smaller
interval scores than split conformal prediction on the same series).

`CSPAuto` chooses, by weighted interval score one step ahead on the last fifth of the history, between levels and
one-step changes (anchored on the last value) and between no season, the declared period, the hour of sub-hourly
data and, with `acf_peak=True`, the highest autocorrelation peak. This is the rule of `CSP_auto` and
`CSP_auto_acf`, first and second of 66 configurations in the large-scale study of conformal forecasting
(Manokhin et al. 2026), and of `CSPAuto` in csp-forecaster 0.3.0. On 13 test series it made the study's choice on
11; the other two were ties within sampling noise.

```python
from pyconformal import CSPAuto

auto = CSPAuto(acf_peak=True, random_state=0, max_origins=100).fit(history, seasonal_period=24)   # CSP_auto_acf
plain_auto = CSPAuto(random_state=0, max_origins=100).fit(history, seasonal_period=24)            # CSP_auto
print(auto.target_, auto.seasonal_period_)     # e.g. level 24
step = auto.predict(H=1, alpha=0.1, n_samples=200)
auto.update(history[-1:])                      # append new values; the choice is kept
```

`max_origins=None` (the default) scores every validation point, as the study did.

## More

- Full argument list: [API reference](../api.md)
- Longer walk-through and results on real data: [user guide](../guide.md)
- All methods: [what's inside](../whats-inside.md)
