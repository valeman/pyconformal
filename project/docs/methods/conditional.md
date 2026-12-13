<!-- requires: -->
# Conditional conformal regression

Conformal prediction intervals with conditional coverage over any user-specified feature or overlapping subgroup basis $\Phi(X)$ — powered by `pyconformal`'s fast pure-NumPy linear quantile regression.

| | |
|---|---|
| **Use it when** | You want simultaneous conditional coverage across overlapping demographic groups, splines, or continuous feature slices where Mondrian `groups=` cannot overlap. |
| **Guarantee** | `ConditionalConformalRegressor`: exact finite-sample marginal coverage $\ge 1 - \alpha$ (when `frac_fit > 0`) with basis-adaptive widths across $\Phi(X)$ (note: a single pooled shift does not guarantee finite-sample coverage on arbitrarily rare subgroups; use Mondrian or `QuantileBoostMondrianRegressor` for hard per-stratum guarantees). |
| **In the library** | `ConditionalConformalRegressor`, `QuantileBoostMondrianRegressor` (**QB-Mondrian**) |
| **Source** | Gibbs, Cherian and Candès (JRSS-B 2025); Manokhin (2026), *Quantile-Boosted Mondrian and Relevance-Weighted Localized Conformal Regression* ([valeriy.ai](https://valeriy.ai)) |
| **Example needs** | pyconformal |

!!! success "Marginal & subgroup-conditional guarantee"
    - `ConditionalConformalRegressor` fits linear quantile regression of calibration residuals on $\Phi(X)$ at level $1 - \alpha$ via `linear_quantile_regression`, followed by an exact finite-sample conformal shift on the disjoint calibration split.
    - `QuantileBoostMondrianRegressor` (**QB-Mondrian**) fits pure-NumPy depth-2 pinball-boosted residual quantile trees on a reserved split (`frac_fit`), partitions covariate space into $B$ difficulty strata, and calibrates exact finite-sample stratum-conditional conformal multipliers on the untouched fold — capturing nonlinear interactions and ignoring irrelevant noise features automatically.

## Minimal example

Copy, paste, run.

```python
import numpy as np
from pyconformal import ConditionalConformalRegressor
from pyconformal.point_models import Ridge

rng = np.random.default_rng(0)
n = 1500
g1 = rng.integers(0, 2, size=n).astype(float)
g2 = rng.integers(0, 2, size=n).astype(float)
x = rng.normal(size=n)
y = 2.0 * x + rng.normal(0.0, 0.5 + 1.5 * g1 + 1.2 * g2)
X = np.column_stack([x, g1, g2])
phi = np.column_stack([g1, g2, g1 * g2])

model = Ridge(alpha=1.0).fit(X[:400], y[:400])
ccr = ConditionalConformalRegressor(model, alpha=0.1, random_state=0)
ccr.calibrate(X[400:1000], y[400:1000], phi=phi[400:1000])
iv = ccr.predict_interval(X[1000:], phi=phi[1000:])
cov = (y[1000:] >= iv[:, 0]) & (y[1000:] <= iv[:, 1])
print(f"overall: {cov.mean():.3f}  g1=1: {cov[g1[1000:] == 1].mean():.3f}  g2=1: {cov[g2[1000:] == 1].mean():.3f}")
```

## Nonlinear conditional coverage (`QuantileBoostMondrianRegressor`)

When conditional variance depends nonlinearly on covariates or lives in a sparse subset of high-dimensional features (no manual basis $\Phi(X)$ required), use `QuantileBoostMondrianRegressor`:

```python
import numpy as np
from pyconformal import QuantileBoostMondrianRegressor
from pyconformal.point_models import Ridge

rng = np.random.default_rng(42)
X = rng.normal(size=(1600, 10))
sig_true = 0.4 + 2.2 * (X[:, 0] ** 2 + X[:, 1] ** 2 > 2.2)
y = 1.5 * X[:, 0] - 0.8 * X[:, 1] + rng.normal(0.0, sig_true)

model = Ridge(alpha=1.0).fit(X[:400], y[:400])
qb = QuantileBoostMondrianRegressor(model, alpha=0.1, n_bins=4, n_trees=20, random_state=0)
qb.calibrate(X[400:1100], y[400:1100])
iv = qb.predict_interval(X[1100:])

cov = (y[1100:] >= iv[:, 0]) & (y[1100:] <= iv[:, 1])
hard = X[1100:, 0] ** 2 + X[1100:, 1] ** 2 > 2.2
print(f"QB-Mondrian overall: {cov.mean():.3f}  easy: {cov[~hard].mean():.3f}  hard: {cov[hard].mean():.3f}")
```

## More

- Full argument list: [API reference](../api.md)
- All methods: [what's inside](../whats-inside.md)
