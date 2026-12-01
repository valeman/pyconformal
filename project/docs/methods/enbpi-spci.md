<!-- requires: sklearn numba -->
# EnbPI, SPCI and KOWCPI

Bootstrap ensembles that give intervals without a calibration set, with residuals sliding forward.

| | |
|---|---|
| **Use it when** | A time series with features, and not enough data to hold out a calibration set. |
| **Guarantee** | Approximate coverage under conditions on the errors; no finite-sample guarantee under drift. |
| **In the library** | `EnbPI`, `SPCI`, `KOWCPI`, `NadarayaWatsonQuantile` |
| **Source** | Xu and Xie (2021, 2023); Lee, Xu and Xie (2025) |
| **Example needs** | pyconformal, scikit-learn |

## Minimal example

Copy, paste, run.

```python
import numpy as np
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression

X, y = make_regression(n_samples=1500, n_features=5, noise=20.0, random_state=0)
X_train, y_train = X[:500], y[:500]
X_cal, y_cal = X[500:1000], y[500:1000]
X_test, y_test = X[1000:], y[1000:]
model = LinearRegression().fit(X_train, y_train)

from pyconformal import EnbPI

enb = EnbPI(LinearRegression(), alpha=0.1, n_bootstraps=20, random_state=0).fit(X[:1000], y[:1000])
result = enb.run(X_test, y_test)                   # intervals, residuals updated as actuals arrive
print(result.intervals.shape)
```

SPCI predicts the next residual's quantiles from the residuals before it, so the interval can lean to one side:

```python
from pyconformal import SPCI

spci = SPCI(LinearRegression(), alpha=0.1, n_bootstraps=20, random_state=0).fit(X[:1000], y[:1000])
print("SPCI coverage", round(spci.run(X_test[:100], y_test[:100]).coverage, 3))
```

KOWCPI does the same with kernel-weighted quantiles of past residuals instead of a quantile forest:

```python
from pyconformal import KOWCPI

kow = KOWCPI(LinearRegression(), alpha=0.1, n_bootstraps=20, random_state=0).fit(X[:1000], y[:1000])
res = kow.run(X_test, y_test, alpha=[0.1, 0.2])
print("KOWCPI bandwidth", kow.bandwidth_, "coverage", res.intervals.shape)
```

## The study's settings

The study of conformal prediction for time-series forecasting
([Manokhin, Nurmatov, Sreenivas and Liang 2026, doi:10.5281/zenodo.24715782](https://doi.org/10.5281/zenodo.24715782))
ran these with outcomes revealed in batches of 10. Its places: `EnbPI_Ridge` 5th, `EnbPI_RF` 27th (rcWIS 1.117), `KOWCPI` 28th
(1.158) and `SPCI_Ridge` 29th (1.185) of 66. Its settings differ from the papers' defaults in four ways, all available here:

| Option | Paper default here | The study |
|---|---|---|
| `quantile` | `"conformal"`: finite-sample conformal quantile | `"empirical"`: NumPy's linear `1 - alpha` quantile |
| `batch_size` (SPCI, KOWCPI) | 1 | 10, with one quantile model per step of the batch (the authors' multi-step code) |
| `conformalize` (SPCI, KOWCPI) | False | True: a CQR widening from the last 20% of the residual pairs |
| `beta_grid` (SPCI, KOWCPI) | `"open"` | `"closed"`: 0 to `alpha` inclusive |

Given the study's bootstrap ensembles (`calibrate(y_pred=..., in_bag=...)`) and, for SPCI, its quantile forest
(`quantile_model=quantile_forest.RandomForestQuantileRegressor(n_estimators=5, min_samples_leaf=5, max_samples_leaf=None)`,
`refit_every=1000`), the intervals are the study's on 13 series at 11 levels, to 1e-14. With pyconformal's own
ensembles (other bootstrap draws) the scores agree: rcWIS 1.038 against the study's 1.045 for `EnbPI_RF`.

```python
study = dict(n_bootstraps=20, batch_size=10, refit_every=1000, conformalize=True, beta_grid="closed",
             quantile="empirical", random_state=0)
res = KOWCPI(LinearRegression(), **study).fit(X[:1000], y[:1000]).run(X_test, y_test, alpha=[0.05, 0.1, 0.5])
print(res.intervals.shape)                        # (500, 2, 3)
```

## More

- Full argument list: [API reference](../api.md)
- Longer walk-through and results on real data: [user guide](../guide.md)
- All methods: [what's inside](../whats-inside.md)
