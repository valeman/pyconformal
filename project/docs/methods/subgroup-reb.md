<!-- requires: -->
# Subgroup Robust Empirical Bayes (Subgroup-REB)

Exact finite-sample subgroup-conditional intervals that borrow statistical strength from other subgroups when they agree, and automatically shut off borrowing when source subgroups conflict with the target.

| | |
|---|---|
| **Use it when** | You need subgroup-conditional coverage (e.g. per hospital, region, clinic, store, or demographic cohort), some target subgroups have small calibration sample sizes ($n_g \approx 10\text{--}30$), and plain Mondrian intervals are too wide. |
| **Guarantee** | **Exact finite-sample target-subgroup coverage** $\mathbb{P}(Y_{g,N_g} \in C_g^{\mathrm{REB}}(\alpha) \mid \mathcal{F}_{-g}) \ge 1 - \alpha$ under within-subgroup exchangeability—even if source subgroups are severely misspecified or conflicting. |
| **In the library** | `SubgroupREBConformal`, `SubgroupREBResult` (`mode="reb"`, `"eb"`, or `"dta"`) |
| **Source** | Shen, Pan and Xia (2026), *Robust Empirical Bayes for Subgroup Conformal Prediction* ([arXiv:2612.41729](https://arxiv.org/abs/2612.41729)) |
| **Example needs** | pyconformal (NumPy only) |

## What it does

In multi-site applications (hospitals, branches, regions), a global predictor often carries subgroup-level bias. Standard target-only Mondrian split conformal (`DTO`, centered at zero) wastes width covering that bias; target-only Distance-to-Average (`DTA`) estimates the subgroup mean from only $n_g$ points; and ordinary Empirical Bayes (`EB`) borrows from other subgroups blindly—shrinking intervals nicely when subgroups agree, but blowing up widths when the target subgroup shifts away from the rest.

`SubgroupREBConformal` computes precision-weighted source priors $(\hat\mu_{-g}, \hat\tau_{-g}^2)$ from all other subgroups $h \ne g$, then evaluates a **permutation-invariant augmented score** for every candidate residual $r$ gated by a standardized source–target discrepancy $D_g(r)$:

$$
\rho_g(r) = \bigl(1 + (D_g(r)/c)^\kappa\bigr)^{-1}, \qquad
m_g^{\mathrm{REB}}(r) = \bigl(1 - b_g^{\mathrm{REB}}(r)\bigr)\bar R_g^+(r) + b_g^{\mathrm{REB}}(r)\hat\mu_{-g},
$$

and inverts the conformal p-value $p_g^{\mathrm{REB}}(r) > \alpha$ using conservative interval-arithmetic cell bisection. Both exact union-of-intervals sets (`predict_sets`) and outer-hull intervals (`predict`) preserve the exact finite-sample target-subgroup coverage guarantee.

## Minimal example

Copy, paste, run.

```python
import numpy as np
from pyconformal import SubgroupREBConformal

rng = np.random.default_rng(0)
# 9 large source subgroups (n_h=60) + 1 small target subgroup (n_g=12) sharing a model bias ~ +2.0
res_src = [rng.normal(rng.normal(2.0, 0.25), 1.0, size=60) for _ in range(9)]
res_tgt_cal = rng.normal(2.1, 1.0, size=12)
residuals = np.concatenate(res_src + [res_tgt_cal])
groups = np.concatenate([np.full(60, h) for h in range(9)] + [np.full(12, 9)])

reb = SubgroupREBConformal(alpha=0.1, mode="reb").calibrate(residuals=residuals, groups=groups)

y_pred_test = np.full(5, 10.0)
intervals = reb.predict(y_pred=y_pred_test, groups=np.full(5, 9))
info = reb.subgroup_results_[9]
print(f"target subgroup 9 | source prior mu={info.mu_source:.2f} | set length={info.total_length:.3f}")
print("first interval:", intervals[0])
```

## Demo: Subgroup-REB vs. EB vs. DTA vs. Mondrian DTO (`n_g = 12`, `alpha = 0.1`)

Across 80 Monte Carlo replications (9 source subgroups of $n_h = 60$ centered near `2.0`, 1 target subgroup of $n_g = 12$, target coverage $90\%$):

- When sources agree with the target, **Subgroup-REB** cuts width by **46%** versus Mondrian DTO (`4.105` vs `7.600`) and beats target-only DTA (`4.264`).
- When the target shifts severely (`7.0` vs `2.0`), un-gated **EB** explodes to `12.531`, while **Subgroup-REB** automatically closes its discrepancy gate and matches target-only DTA (`4.211`) with exact coverage intact.

| Regime (source $\mu = 2.0$, target $n_g = 12$) | Mondrian DTO (cov / len) | Target-only DTA (cov / len) | Un-gated EB (cov / len) | **Subgroup-REB** (cov / len) |
|---|---|---|---|---|
| **Compatible** (target $\mu = 2.1$) | 92.66% / `7.600` | 92.54% / `4.264` | 92.21% / `4.084` | **92.28% / `4.105`** |
| **Moderate shift** (target $\mu = 3.5$) | 92.76% / `10.246` | 93.18% / `4.194` | 92.69% / `5.622` | **93.04% / `4.367`** |
| **Severe conflict** (target $\mu = 7.0$) | 91.78% / `17.154` | 92.92% / `4.211` | 91.78% / `12.531` | **92.92% / `4.211`** |

```python
import numpy as np
import pyconformal as pc

rng = np.random.default_rng(2027)
for label, target_mu in [("Compatible (2.1)", 2.1), ("Moderate (3.5)", 3.5), ("Conflict (7.0)", 7.0)]:
    lens = {m: [] for m in ("DTO", "DTA", "EB", "REB")}
    for _ in range(80):
        r_src = [rng.normal(rng.normal(2.0, 0.25), 1.0, size=60) for _ in range(9)]
        r_cal = rng.normal(target_mu, 1.0, size=12)
        r_all = np.concatenate(r_src + [r_cal])
        g_all = np.concatenate([np.full(60, h) for h in range(9)] + [np.full(12, 9)])
        lens["DTO"].append(2.0 * pc.conformal_quantile(np.abs(r_cal), 0.1))
        for name, mode in [("DTA", "dta"), ("EB", "eb"), ("REB", "reb")]:
            m = pc.SubgroupREBConformal(alpha=0.1, mode=mode).calibrate(residuals=r_all, groups=g_all)
            lens[name].append(m.subgroup_results_[9].total_length)
    print(label, {k: round(float(np.mean(v)), 3) for k, v in lens.items()})
```

## More

- Full argument list: [API reference](../api.md)
- Related conditional methods: [Conditional conformal regression](conditional.md) · [Mondrian](mondrian.md)
- All methods: [what's inside](../whats-inside.md)
