<!-- requires: -->
# Extreme conformal prediction (L-Moments)

Finite, non-overconservative conformal upper bounds and intervals at very high coverage levels ($99.5\%$, $99.9\%$, $99.99\%$) when standard split conformal returns $+\infty$.

| | |
|---|---|
| **Use it when** | You need tail-risk bounds at extreme $\alpha$ (e.g. $\alpha = 0.001$ or $10^{-4}$ for financial risk, insurance, SLA tails, or safety margins) and $n_{\mathrm{cal}}$ is too small for empirical split conformal ($\alpha < 1 / (n_{\mathrm{cal}} + 1)$). |
| **Guarantee** | Table-calibrated Generalized Pareto Distribution (GPD) exceedance control: keeps mean exceedance probability $\le \alpha$ across tail shapes $k \in [-0.5, 0.5]$ without MLE/bootstrap over-conservatism. |
| **In the library** | `LMomentExtremeConformal`, `ExtremeResult` |
| **Source** | Park, Shin and Park (2026), *Learning from Few Extremes: Conformal Prediction Using L-Moments* ([arXiv:2612.44624](https://arxiv.org/abs/2612.44624)) |
| **Example needs** | pyconformal (NumPy only) |

## What it does

Standard split conformal prediction takes the $\lceil (1 - \alpha)(n_{\mathrm{cal}} + 1)\rceil$-th smallest calibration score. Whenever $\alpha < 1 / (n_{\mathrm{cal}} + 1)$ (for example, $99.9\%$ coverage with $n_{\mathrm{cal}} = 500$ calibration points), that rank exceeds $n_{\mathrm{cal}}$ and split conformal outputs $+\infty$. Existing extreme-value conformal wrappers fit a GPD by maximum likelihood and inflate the bound with profile likelihood or bootstrap, which is slow and often far wider than necessary.

`LMomentExtremeConformal` fits a GPD to the top $n_u \approx \mathrm{round}(1.2\sqrt{n_{\mathrm{cal}}})$ exceedances above threshold $u$ in **closed form** via sample L-moments (Hosking & Wallis, 1987), computes the nonparametric Hájek-projection delta-method standard error $\mathrm{se}(\hat z_a)$, and looks up a precomputed shape-adaptive multiplier $\omega(\hat k_L; n_u, a)$ via bilinear interpolation in $(-n_u^{-1/2}, \log a)$:

$$
U_T = u + \hat z_a + \omega(\hat k_L; n_u, a)\,\mathrm{se}(\hat z_a).
$$

It supports three workflows:

1. **Raw scores:** `calibrate(scores=s_cal)`
2. **Point-model residuals:** `calibrate(X_cal, y_cal)` or `calibrate(y_pred=..., y=...)` (upper-tail by default, or `two_sided=True` for symmetric intervals)
3. **Heteroscedastic extreme quantiles (Algorithm 1):** `calibrate(y=y_cal, q_high=q999_cal, q_ref=q80_cal)` using normalized tail scores $\tilde S_i = (Y_i - \hat Q_{1-\alpha}(X_i)) / (\hat Q_{1-\alpha}(X_i) - \hat Q_{0.8}(X_i))$

## Minimal example

Copy, paste, run.

```python
import numpy as np
from pyconformal import LMomentExtremeConformal

rng = np.random.default_rng(42)
# Only 500 calibration points, but we want a 99.9% upper bound (alpha = 0.001)
y_pred_cal = np.zeros(500)
y_cal = rng.exponential(scale=1.0, size=500)

ext = LMomentExtremeConformal(alpha=0.001).calibrate(y_pred=y_pred_cal, y=y_cal)
bounds = ext.predict(y_pred=np.zeros(5))
diag = ext.diagnose()

print(f"99.9% upper bound U_T : {ext.bound_:.3f}  (true Exp(1) 99.9% quantile = {np.log(1000):.3f})")
print(f"tail excesses n_u     : {diag.n_exceedances},  shape k_hat = {diag.k_hat:.3f},  omega = {diag.omega:.2f}")
print(f"interval[0]           : [{bounds[0, 0]}, {bounds[0, 1]:.3f}]")
```

## Demo: L-Moment Extreme CP vs. Split Conformal (`n_cal = 500`, `alpha = 0.001`)

With $n_{\mathrm{cal}} = 500$ and $\alpha = 0.001$, ordinary split conformal returns $+\infty$ on **100% of trials** because $0.001 < 1/501$. `LMomentExtremeConformal` produces tight finite bounds in ~0.03 ms while hitting the 99.9% target across light-, medium-, and heavy-tailed score distributions (100 Monte Carlo trials, 5,000 test points per trial):

| Score distribution | True 99.9% quantile | Split CP (`+inf` rate) | `LMomentExtremeConformal` coverage | Median bound $U_T$ | Median runtime |
|---|---:|---:|---:|---:|---:|
| Exponential(1) | `6.908` | `100 / 100` (`+inf`) | **99.915%** | `8.654` | `0.03 ms` |
| Student-$t_4$ ($|z|$) | `7.173` | `100 / 100` (`+inf`) | **99.887%** | `11.750` | `0.03 ms` |
| Half-Normal ($|N(0,1)|$) | `3.291` | `100 / 100` (`+inf`) | **99.935%** | `3.711` | `0.03 ms` |

```python
import math
import numpy as np
import pyconformal as pc

rng = np.random.default_rng(42)
for name, draw in [
    ("Exponential(1)", lambda n: rng.exponential(1.0, size=n)),
    ("Student-t(df=4) |z|", lambda n: np.abs(rng.standard_t(4.0, size=n))),
    ("Half-Normal |N(0,1)|", lambda n: np.abs(rng.normal(0.0, 1.0, size=n))),
]:
    split_inf, covs, bounds = 0, [], []
    for _ in range(100):
        cal, te = draw(500), draw(5000)
        split_inf += int(math.isinf(pc.conformal_quantile(cal, 0.001)))
        ext = pc.LMomentExtremeConformal(alpha=0.001).calibrate(scores=cal)
        covs.append(float(np.mean(te <= ext.bound_)))
        bounds.append(ext.bound_)
    print(f"{name:20s} | SplitCP inf={split_inf}/100 | LME cov={np.mean(covs)*100:.3f}% | med U_T={np.median(bounds):.3f}")
```

## More

- Full argument list: [API reference](../api.md)
- All methods: [what's inside](../whats-inside.md)
