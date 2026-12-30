<!-- requires: -->
# Conformal causal inference & econometrics

Distribution-free finite-sample inference for counterfactual potential outcomes $Y(0), Y(1)$, Individual Treatment Effects $\text{ITE} = Y(1) - Y(0)$ (including unobserved-confounding sensitivity analysis), Instrumental Variable regression (`IV-CCP`, weak-IV-proof structural elasticities, and uniform nonlinear demand/elasticity bands), and panel Synthetic Control / Difference-in-Differences.

| | |
|---|---|
| **Use it when** | You estimate ITEs from an A/B test or observational study (`ConformalITE`, `ConformalSensitivityITE`), model endogenous outcomes or elasticities with instruments $Z$ (`ConformalIVRegressor`, `ConformalIVParameter`, `Sieve2SLS`), or evaluate a single-treated-unit policy / geo-experiment over time (`ConformalSyntheticControl`). |
| **Guarantee** | `ConformalITE`: exact finite-sample coverage $\ge 1 - \alpha$ under strong ignorability and untruncated known propensities (`min_propensity=None`). `ConformalSensitivityITE`: exact finite-sample sharp coverage under Marginal Sensitivity Model confounding $\Gamma \ge 1$ (with untruncated known propensities). `ConformalIVRegressor`: per-stratum finite-sample coverage in `mode="bins"` (`finite=False`), weighted-shift coverage in `mode="single_shift"` (when `sup_weight >= max(iv_weights)`), and marginal split coverage with basis-adaptive widths in `mode="linear"`. `ConformalIVParameter`: exact finite-sample permutation Anderson–Rubin coverage (`method="permutation"`) under $(e(\beta_0), Z)$ permutation invariance, HC1 asymptotic AR (`"ar_robust"`), and exact finite-sample Gaussian $F_{k_z,\text{df}}$ AR (`"ar_exact"`). `Sieve2SLS` bands: asymptotically valid simultaneous uniform curve & elasticity bands (Chen–Christensen wild multiplier bootstrap) over the evaluated grid. `ConformalSyntheticControl`: out-of-sample split pointwise conformal intervals under exchangeable errors (`cal_frac=0.4`) and CWZ moving-block sharp-null p-value under cyclic-shift invariance. |
| **In the library** | `ConformalITE`, `ConformalMetaITE`, `ConformalSensitivityITE`, `ConformalIVRegressor`, `ConformalIVParameter`, `IVParameterResult`, `Sieve2SLS`, `ConformalSyntheticControl`, `SyntheticControlResult` |
| **Source** | Lei & Candès (JRSS-B 2021); Alaa, Ahmad & van der Laan (NeurIPS 2023); Benjamini & Yekutieli (JASA 2005); Jin, Ren & Candès (Biometrika 2023); Kato (`arXiv:2603.25509`, 2026); Imbens & Rosenbaum (JRSS-A 2005); Chernozhukov & Hansen (2008); Chen & Christensen (Econometrica 2018); Chernozhukov, Wüthrich & Zhu (JASA 2021) |
| **Example needs** | pyconformal |

!!! success "Zero SciPy, zero statsmodels — pure NumPy (+ optional Numba)"
    Every causal and econometric estimator runs on NumPy alone, with optional compiled Numba kernels (`pip install "pyconformal[fast]"`) delivering millisecond runtimes for permutation Anderson–Rubin, wild multiplier uniform bands, and simplex FISTA synthetic control.

## Minimal example: Counterfactuals & ITE (`ConformalITE` & `ConformalSensitivityITE`)

Copy, paste, run.

```python
import numpy as np
from pyconformal import ConformalITE, ConformalSensitivityITE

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

# Sensitivity intervals allowing unobserved confounding up to odds ratio Gamma = 1.5
sens = ConformalSensitivityITE(alpha=0.1, gamma=1.5).calibrate(
    y=Y_obs[:800], treatment=T[:800], mu0_pred=mu0[:800], mu1_pred=mu1[:800], propensity=e[:800]
)
s_bounds = sens.predict_ite(mu0_pred=mu0[800:], mu1_pred=mu1[800:], propensity=e[800:])
print(f"Gamma=1.5 mean width: {np.mean(s_bounds[:, 1] - s_bounds[:, 0]):.3f}")
```

## Heteroscedastic CQR, one-sided bounds, DR meta-learner & FCR selection (`ConformalITE` & `ConformalMetaITE`)

For real-world uplift targeting (`lo > 0`), three upgrades directly address heteroscedastic noise, two-arm Bonferroni conservativeness, and post-selection error among picked units:

1. **Weighted CQR / normalized residuals & one-sided lower bounds (`side="lower"`):** adapts widths to heteroscedastic noise and cuts wasted upper-tail error budget in half when testing $\text{ITE} > 0$.
2. **Conformal DR meta-learner (`ConformalMetaITE`, Alaa et al. NeurIPS 2023):** calibrates any uplift model (S/T/X/DR-learner, causal forest) directly on doubly-robust pseudo-outcomes so shared baseline variance $Y(0)$ cancels out.
3. **Benjamini–Yekutieli FCR-adjusted selection (`select_positive_ite(..., fcr=True)`):** adjusts $\alpha_{\text{eff}} = \alpha \cdot R / m$ for the selected subset $S = \{\hat{L}_i > 0\}$.

```python
import numpy as np
from pyconformal import ConformalITE, ConformalMetaITE

rng = np.random.default_rng(7)
n = 2400
X = rng.normal(size=(n, 3))
e = np.full(n, 0.5)
T = (rng.random(n) < e).astype(int)
y0_base = 10.0 + 4.0 * X[:, 0] + rng.normal(0.0, 2.5, size=n)
tau_mean = 2.0 * X[:, 1] + 0.5
tau_sd = 0.5 + 0.8 * np.abs(X[:, 1])  # heteroscedastic ITE noise
true_ite = tau_mean + rng.normal(0.0, tau_sd)
Y_obs = y0_base + T * true_ite

mu0_hat = 10.0 + 4.0 * X[:, 0]
mu1_hat = mu0_hat + tau_mean
sig0_hat = np.full(n, 2.5)
sig1_hat = np.sqrt(2.5**2 + tau_sd**2)

# 1. One-sided heteroscedastic ConformalITE + Nested mode
ite = ConformalITE(alpha=0.20).calibrate(
    y=Y_obs[:1200], treatment=T[:1200], propensity=e[:1200],
    mu0_pred=mu0_hat[:1200], mu1_pred=mu1_hat[:1200],
    sigma0_pred=sig0_hat[:1200], sigma1_pred=sig1_hat[:1200], X=X[:1200],
)
lo_1s = ite.predict_ite(
    propensity=e[1200:], mu0_pred=mu0_hat[1200:], mu1_pred=mu1_hat[1200:],
    sigma0_pred=sig0_hat[1200:], sigma1_pred=sig1_hat[1200:], side="lower",
)[:, 0]
print(f"One-sided lower cov: {np.mean(true_ite[1200:] >= lo_1s):.3f}")

# 2. ConformalMetaITE (DR pseudo-outcomes) + Benjamini-Yekutieli FCR selection
meta = ConformalMetaITE(alpha=0.20).calibrate(
    y=Y_obs[:1200], treatment=T[:1200], propensity=e[:1200],
    mu0_pred=mu0_hat[:1200], mu1_pred=mu1_hat[:1200],
    tau_pred=tau_mean[:1200], sigma_pred=tau_sd[:1200],
)
sel = meta.select_positive_ite(
    tau_pred=tau_mean[1200:], sigma_pred=tau_sd[1200:], threshold=0.0, alpha=0.20, fcr=True
)
picked = sel["selected"]
wrong = np.mean(true_ite[1200:][picked] <= 0) if sel["n_selected"] > 0 else 0.0
print(f"MetaITE FCR picked={sel['n_selected']}  wrong={wrong:.3f}  alpha_eff={sel['alpha_eff']:.4f}")
```

## Weak-IV-proof structural parameter & elasticity inference (`ConformalIVParameter`)

Standard 2SLS Wald confidence intervals collapse under weak instruments ($F < 10$) or heavy-tailed errors. `ConformalIVParameter` inverts the instrument-exclusion null $H_0: \beta = \beta_0$ using exact finite-sample permutation Anderson–Rubin (`method="permutation"`), HC1 heteroscedasticity-robust AR (`method="ar_robust"`), or closed-form analytical AR (`method="ar_exact"`):

```python
import numpy as np
from pyconformal import ConformalIVParameter

rng = np.random.default_rng(7)
n = 400
Z = rng.normal(size=(n, 2))
u = rng.standard_t(df=3, size=n)
X = 0.25 * Z[:, 0] + 0.15 * Z[:, 1] + 0.8 * u + 0.3 * rng.normal(size=n)
Y = -1.5 * X + u + 0.3 * rng.normal(size=n)  # true elasticity beta = -1.5

res = ConformalIVParameter(alpha=0.05, method="permutation", n_permutations=499, random_state=0).fit(X, Z, Y)
print(f"2SLS={res.estimate:.3f}  95% CI={res.ci}  F={res.first_stage_f:.2f}  weak_iv={res.weak_iv}")
```

## Nonparametric IV intervals & uniform elasticity bands (`ConformalIVRegressor` & `Sieve2SLS`)

When the structural relationship $Y = h_0(X) + \varepsilon$ is nonlinear and $X$ is endogenous, `Sieve2SLS` estimates both $h_0(X)$ and its local elasticity $\partial h_0(X)/\partial X_j$ with Chen–Christensen (2018) wild multiplier bootstrap uniform confidence bands, while `ConformalIVRegressor` builds exact finite-sample IV-shift-robust prediction intervals for future outcomes $Y$:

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

sieve = Sieve2SLS(degree=3).fit(X[:1000], Z[:1000], Y[:1000])
x_grid = np.linspace(-1.0, 1.0, 20)
el, el_lo, el_hi = sieve.predict_elasticity_band(x_grid, alpha=0.05, uniform=True, n_boot=500, random_state=0)
print(f"Midpoint elasticity: {el[10]:.3f}  95% uniform band: [{el_lo[10]:.3f}, {el_hi[10]:.3f}]")

iv = ConformalIVRegressor(sieve, alpha=0.10, mode="bins", n_bins=4, random_state=0)
iv.calibrate(X[1000:1200], Z[1000:1200], Y[1000:1200])
bounds = iv.predict_interval(X[1200:], Z[1200:])

hit = ((Y[1200:] >= bounds[:, 0]) & (Y[1200:] <= bounds[:, 1])).astype(float)
w_step = np.where(Z[1200:] > 0.0, np.e, 1.0)  # policy shift in IV distribution
print(f"Observed cov: {hit.mean():.3f}  Shifted-IV cov: {np.sum(w_step * hit) / np.sum(w_step):.3f}")
```

## Conformal Synthetic Control & Difference-in-Differences (`ConformalSyntheticControl`)

For single-treated-unit panel policy evaluation, geo-experiments, and marketing lift studies, `ConformalSyntheticControl` computes exact finite-sample moving-block conformal p-values and post-treatment effect intervals without Gaussian or asymptotic assumptions:

```python
import numpy as np
from pyconformal import ConformalSyntheticControl

rng = np.random.default_rng(12)
t0, t1, J = 80, 10, 15
Y_donors = rng.normal(loc=10.0, scale=1.0, size=(t0 + t1, J))
w_true = np.array([0.5, 0.3, 0.2] + [0.0] * (J - 3))
y_treated = Y_donors @ w_true + rng.standard_t(df=4, size=t0 + t1) * 0.25
y_treated[t0:] += 1.8  # true post-intervention policy lift

res = ConformalSyntheticControl(alpha=0.10, method="sc").fit(y_treated, Y_donors, t0=t0)
print(f"ATT={res.att:.3f}  exact p={res.p_value:.4f}  pre_RMSE={res.pre_rmse:.3f}")
```

## More

- Full argument list: [API reference](../api.md)
- All methods: [what's inside](../whats-inside.md)
