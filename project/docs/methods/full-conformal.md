# Full (transductive) conformal regression

> [!TIP] Guarantee
> **Exact finite-sample marginal coverage** $\ge 1 - \alpha$ under exchangeability using **100% of labeled data** for both fitting and calibration (zero data splitting; Burnaev & Vovk, COLT 2014). Computed in exact closed form via Sherman–Morrison rank-1 updates and piecewise-linear root sweeping in $O(n \log n)$ per test point — no discrete $y$-grid approximation.

When labeled data is scarce ($n = 20\text{–}300$), holding out a separate calibration split reduces statistical efficiency. `FullConformalRegressor` performs exact transductive conformalized ridge regression using every single labeled point simultaneously.

```python
import numpy as np
from pyconformal import FullConformalRegressor

rng = np.random.default_rng(0)
X = rng.normal(size=(80, 4))
y = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.6 * rng.normal(size=80)

fc = FullConformalRegressor(alpha=0.10, lam=1.0).fit(X[:50], y[:50])
intervals = fc.predict_interval(X[50:])
cov = ((y[50:] >= intervals[:, 0]) & (y[50:] <= intervals[:, 1])).mean()
print(f"Exact full conformal 90% coverage (n_train=50, zero split): {cov:.3f}")
```
