<!-- requires: -->
# Conformal interquantile regression (CIR, CIR+)

Grows one interval from a grid of predicted quantiles.

| | |
|---|---|
| **Use it when** | You have a model that predicts many quantiles and want one interval. |
| **Guarantee** | At least 1 - alpha coverage on average. |
| **In the library** | `ConformalInterquantileRegressor` |
| **Source** | Guo, Luo and Zhou |
| **Example needs** | pyconformal |

!!! success "Finite-sample guarantee"
    CIR and CIR+ calibrate over a full quantile grid while preserving the exact finite-sample marginal guarantee $\mathbb{P}(Y_{n+1} \in \hat{C}(X_{n+1})) \ge 1 - \alpha$ under exchangeability.

![CQR vs CIR+ vs CTI on a bimodal outcome](../img/skewed_cqr_cir_cti.svg)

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

# Any quantile model works. Here: the fitted mean plus normal quantiles.
from statistics import NormalDist
levels = np.linspace(0.05, 0.95, 19)
z = np.array([NormalDist().inv_cdf(p) for p in levels])
spread = np.std(y_train - model.predict(X_train))
Q_cal = model.predict(X_cal)[:, None] + spread * z
Q_test = model.predict(X_test)[:, None] + spread * z

from pyconformal import ConformalInterquantileRegressor

cir = ConformalInterquantileRegressor(alpha=0.1, plus=True)
cir.calibrate(quantiles=Q_cal, y=y_cal)
intervals = cir.predict_interval(quantiles=Q_test)
```

## More

- Full argument list: [API reference](../api.md)
- Longer walk-through and results on real data: [user guide](../guide.md)
- All methods: [what's inside](../whats-inside.md)
