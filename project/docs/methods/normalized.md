<!-- requires: -->
# Normalized (locally adaptive) intervals

Intervals that are wider where the model is less sure, using a difficulty estimate `sigma`.

| | |
|---|---|
| **Use it when** | Errors are clearly larger in some regions than in others. |
| **Guarantee** | Same marginal guarantee as split conformal. |
| **In the library** | `SplitConformalRegressor` |
| **Source** | Papadopoulos, Gammerman and Vovk (2008) |
| **Example needs** | pyconformal |

!!! success "Finite-sample guarantee"
    Using normalized scores $s_i = |y_i - \hat{f}(x_i)| / \hat{\sigma}(x_i)$ with positive $\hat{\sigma}(x) > 0$ produces locally adaptive intervals $[\hat{f}(x) - q\,\hat{\sigma}(x),\, \hat{f}(x) + q\,\hat{\sigma}(x)]$ while retaining the exact finite-sample marginal guarantee $\mathbb{P}(Y_{n+1} \in \hat{C}(X_{n+1})) \ge 1 - \alpha$.

![Comparison of Split, Normalized, and CQR intervals on heteroscedastic data](../img/heteroscedastic_intervals.svg)

## Minimal example

Copy, paste, run.

```python
import numpy as np
from pyconformal.point_models import Ridge

rng = np.random.default_rng(0)
X = rng.standard_normal((1500, 5))
y = X @ np.array([40.0, 30.0, 20.0, 10.0, 5.0]) + 20.0 * rng.standard_normal(1500)
X_train, y_train = X[:500], y[:500]
X_cal, y_cal = X[500:1000], y[500:1000]
X_test, y_test = X[1000:], y[1000:]
model = Ridge(alpha=1.0).fit(X_train, y_train)

from pyconformal import SplitConformalRegressor

# Any positive difficulty estimate. Here: a second model for the size of the error.
err_model = Ridge(alpha=1.0).fit(np.abs(X_train), np.abs(y_train - model.predict(X_train)))
sigma = lambda Z: np.maximum(err_model.predict(np.abs(Z)), 1e-3)

cp = SplitConformalRegressor(model, alpha=0.1)
cp.calibrate(X_cal, y_cal, sigma=sigma(X_cal))
intervals = cp.predict_interval(X_test, sigma=sigma(X_test))
```

## More

- Full argument list: [API reference](../api.md)
- Longer walk-through and results on real data: [user guide](../guide.md)
- All methods: [what's inside](../whats-inside.md)
