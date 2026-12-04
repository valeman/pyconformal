<!-- requires: -->
# Conformal thresholded intervals (CTI)

Keeps the shortest interquantile intervals; the result can be a union of intervals.

| | |
|---|---|
| **Use it when** | The outcome may have several modes, or you want the smallest set. |
| **Guarantee** | At least 1 - alpha coverage on average. |
| **In the library** | `ConformalThresholdedIntervals` |
| **Source** | Luo and Zhou (2025) |
| **Example needs** | pyconformal |

!!! success "Finite-sample guarantee"
    CTI keeps the shortest interquantile bins needed to reach the conformal threshold, achieving exact finite-sample coverage $\mathbb{P}(Y_{n+1} \in \hat{C}(X_{n+1})) \ge 1 - \alpha$ while dropping empty gaps in multimodal distributions.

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

from pyconformal import ConformalThresholdedIntervals

cti = ConformalThresholdedIntervals(alpha=0.1).calibrate(quantiles=Q_cal, y=y_cal)
kept = cti.predict_set(quantiles=Q_test)           # which interquantile intervals are kept
size = cti.predict_size(quantiles=Q_test)          # total length per sample
```

## More

- Full argument list: [API reference](../api.md)
- Longer walk-through and results on real data: [user guide](../guide.md)
- All methods: [what's inside](../whats-inside.md)
