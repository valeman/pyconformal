<!-- requires: -->
# Conformal causal inference (ITE & Instrumental Variables)

Distribution-free prediction intervals for counterfactual potential outcomes $Y(0), Y(1)$, Individual Treatment Effects $\text{ITE} = Y(1) - Y(0)$, and Nonparametric Instrumental Variable (NPIV) regression under endogeneity.

| | |
|---|---|
| **Use it when** | You estimate individual treatment effects from an A/B test or observational study (`ConformalITE`), or predict outcomes $Y = h_0(X) + \varepsilon$ when $X$ is endogenous and you have instruments $Z$ (`ConformalIVRegressor`, `Sieve2SLS`). |
| **Guarantee** | `ConformalITE`: exact finite-sample coverage $\ge 1 - \alpha$ under known propensities and strong ignorability. `ConformalIVRegressor`: exact finite-sample shift-robust coverage across IV distribution tilts (`mode="bins"`, Theorem 6.2; `mode="linear"`, Theorems 6.1–6.2; `mode="single_shift"`, Theorem 6.6). |
| **In the library** | `ConformalITE`, `ConformalIVRegressor`, `Sieve2SLS` |
| **Source** | Lei and Candès (JRSS-B 2021); Kato (`arXiv:2603.25509`, 2026) |
| **Example needs** | pyconformal |

!!! success "Finite-sample counterfactual & ITE guarantee"
    Using inverse propensity weights $1/e(X_i)$ for treated units and $1/(1 - e(X_i))$ for control units, `ConformalITE` delivers exact finite-sample intervals for both counterfactual arms and the unobserved Individual Treatment Effect $Y(1) - Y(0)$.

## Minimal example

Copy, paste, run.

```python
import numpy as np
from pyconformal import ConformalITE

rng = np.random.default_rng(0)
n = 1600
x = rng.normal(size=n)
e = 1.0 / (1.0 + np.exp(-0.8 * x))
T = (rng.random(n) < e).astype(int)
mu0, mu1 = 1.0 + 0.5 * x, 3.0 + 1.2 * x
Y0 = mu0 + rng.normal(0.0, 0.7, size=n)
Y1 = mu1 + rng.normal(0.0, 0.9, size=n)
Y_obs = np.where(T == 1, Y1, Y0)

ite = ConformalITE(alpha=0.1).calibrate(
    y=Y_obs[:800], treatment=T[:800], mu0_pred=mu0[:800], mu1_pred=mu1[:800], propensity=e[:800]
)
bounds = ite.predict_ite(mu0_pred=mu0[800:], mu1_pred=mu1[800:], propensity=e[800:])
true_ite = Y1[800:] - Y0[800:]
print(f"ITE coverage: {np.mean((true_ite >= bounds[:, 0]) & (true_ite <= bounds[:, 1])):.3f}")
```

## Instrumental variable regression under endogeneity (`ConformalIVRegressor` & `Sieve2SLS`)

When a regressor $X$ (such as price or treatment intensity) is correlated with unobserved confounders $U$, naive regression is biased and standard conformal intervals can fail under policy shifts in the instrument $Z$. `ConformalIVRegressor` pairs a built-in pure-NumPy `Sieve2SLS` (or any external NPIV estimator / `y_pred=`) with exact finite-sample IV-shift-robust calibration (`mode="bins"`, `"linear"`, or `"single_shift"`):

```python
import numpy as np
from pyconformal import ConformalIVRegressor, Sieve2SLS

rng = np.random.default_rng(42)
n = 2200
Z = rng.uniform(-1.0, 1.0, size=n)
U = rng.normal(size=n)
X = 1.05 * np.sin(np.pi * Z) + 0.55 * U + 0.12 * rng.normal(size=n)
h0 = np.sin(np.pi * X) / (1.0 + 0.45 * X ** 2)
sig = 0.35 + 0.10 * np.abs(X) + 0.12 * (Z + 1.0) / 2.0
Y = h0 + 0.55 * U + sig * rng.normal(size=n)

iv = ConformalIVRegressor(Sieve2SLS(degree=3), alpha=0.10, mode="bins", n_bins=4, random_state=0)
iv.fit(X[:1000], Z[:1000], Y[:1000]).calibrate(X[1000:1200], Z[1000:1200], Y[1000:1200])
bounds = iv.predict_interval(X[1200:], Z[1200:])

hit = ((Y[1200:] >= bounds[:, 0]) & (Y[1200:] <= bounds[:, 1])).astype(float)
w_step = np.where(Z[1200:] > 0.0, np.e, 1.0)  # policy shift in IV distribution
print(f"Observed cov: {hit.mean():.3f}  Shifted-IV cov: {np.sum(w_step * hit) / np.sum(w_step):.3f}")
```

## More

- Full argument list: [API reference](../api.md)
- All methods: [what's inside](../whats-inside.md)
