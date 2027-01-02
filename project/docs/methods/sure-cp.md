<!-- requires: -->
# Support-driven grouped classification (SURE-CP)

Grouped conformal classification for many-class problems with extreme calibration scarcity (1–3 calibration examples per class), decoupling structural class grouping from calibration.

| | |
|---|---|
| **Use it when** | You have dozens or hundreds of classes with only 1–3 calibration samples per class, so class-conditional Mondrian returns all classes and standard Clustered CP drops rare classes into a single fallback cluster. |
| **Guarantee** | **Exact finite-sample group-conditional coverage** $\mathbb{P}(Y_{n+1} \in C(X_{n+1}) \mid g(Y_{n+1}) = m) \ge 1 - \alpha$ (and marginal coverage $\ge 1 - \alpha$) because the class partition is frozen strictly from the disjoint support set before calibration begins. |
| **In the library** | `SUREConformalClassifier` |
| **Source** | Feng, Zhang, Long, Chen, Xu and Hu (AAAI 2027), *SURE-CP: Support-Driven Calibration Sharing for Grouped Conformal Prediction with Extremely Data-Scarce Classes* ([arXiv:2612.12149](https://arxiv.org/abs/2612.12149)) |
| **Example needs** | pyconformal (NumPy only) |

## What it does

With only 2 calibration examples per class at $\alpha = 0.1$, class-conditional Mondrian conformal prediction needs at least 9 samples per class and outputs trivial all-class sets. Standard `ClusteredConformalClassifier` estimates class score quantile vectors directly from calibration data—which also fails when each class has fewer than ~5 calibration examples.

`SUREConformalClassifier` separates grouping from calibration:

1. On a separate **support set** (`features_sup`, `y_sup` — or `proba_sup` / an automatic stratified split), it draws $R$ Dirichlet(1)-weighted bootstrap class prototypes $\tilde p_y^{(r)}$.
2. It fuses cosine prototype affinity with Jensen–Shannon affinity over softmax prototype-confusion profiles, then penalizes bootstrap edge uncertainty $U_{ij}$ and within-class instability $v_y$ to form $A_{ij}^{\mathrm{sure}}$.
3. It greedily merges classes maximizing cross-group structural reliability until every group has enough calibration samples to achieve quantile-grid resolution $\Delta(G) \le \rho$ (guaranteeing finite thresholds).
4. It freezes the partition and computes exact split-conformal thresholds per group on the untouched calibration set for any score (`lac`, `aps`, `raps`, `saps`).

## Minimal example

Copy, paste, run.

```python
import numpy as np
from pyconformal import SUREConformalClassifier

rng = np.random.default_rng(7)
K, d = 40, 12
mu = rng.normal(0, 1.5, size=(K, d))

def draw(n_per_class):
    F = np.vstack([mu[c] + rng.normal(0, 0.7, size=(n_per_class, d)) for c in range(K)])
    y = np.repeat(np.arange(K), n_per_class)
    logits = -np.sum((F[:, None, :] - mu[None, :, :]) ** 2, axis=2) / 2.0
    logits -= logits.max(axis=1, keepdims=True)
    P = np.exp(logits)
    P /= P.sum(axis=1, keepdims=True)
    return F, P, y

F_sup, _, y_sup = draw(3)       # disjoint support set (3 samples/class)
_, P_cal, y_cal = draw(2)       # extremely scarce calibration set (2 samples/class!)
_, P_test, y_test = draw(30)

clf = SUREConformalClassifier(alpha=0.1, score="lac", resolution=0.05, random_state=0)
clf.calibrate(proba=P_cal, y=y_cal, features_sup=F_sup, y_sup=y_sup)
sets = clf.predict_set(proba=P_test)

cov = sets[np.arange(y_test.size), y_test].mean()
print(f"groups learned: {len(clf.group_thresholds_)}  marginal coverage: {cov:.3f}  avg set size: {sets.sum(axis=1).mean():.2f}")
```

## Demo: SURE-CP vs. Standard CP, Mondrian, and Clustered CP (`K = 60`, 2 cal/class)

On 60 classes spanning 4 latent difficulty tiers with only **2 calibration examples per class** (20 trials, 50 test samples per class, `score="lac"`, $\alpha = 0.1$):

- **Class-conditional Mondrian** collapses to trivial all-class sets (`60.00` classes per prediction).
- **Standard CP** and **Clustered CP** leave ~25% of classes below 85% coverage with a `6.9–7.5 pp` mean undercoverage gap.
- **`SUREConformalClassifier`** cuts the mean class undercoverage gap **by more than half** (`7.53 pp` → `3.58 pp`) and cuts under-covered classes by **27%** while keeping sets compact (`3.38` classes).

| Method (`K = 60`, 2 cal/class, $\alpha = 0.1$) | Marginal coverage | Avg set size | Classes below 85% cov | Mean undercoverage gap |
|---|---:|---:|---:|---:|
| Standard `SplitConformalClassifier` | 89.17% | `2.09` | 24.8% | `7.53 pp` |
| Class-conditional Mondrian | 100.00% | `60.00` *(trivial)* | 0.0% | `0.00 pp` |
| `ClusteredConformalClassifier` | 89.86% | `2.19` | 24.5% | `6.86 pp` |
| **`SUREConformalClassifier` (SURE-CP)** | **90.81%** | **`3.38`** | **18.1%** | **`3.58 pp`** |

```python
import numpy as np
import pyconformal as pc

rng = np.random.default_rng(77)
K, d = 60, 16
centers = rng.normal(0, 3.0, size=(4, d))
grp_true = np.repeat(np.arange(4), K // 4)
sep = np.array([1.8, 1.0, 0.45, 0.18])[grp_true]
mu = centers[grp_true] + sep[:, None] * rng.normal(0, 1.0, size=(K, d))

def sample(npc):
    F = np.vstack([mu[c] + rng.normal(0, 0.65, size=(npc, d)) for c in range(K)])
    y = np.repeat(np.arange(K), npc)
    logits = -np.sum((F[:, None, :] - mu[None, :, :]) ** 2, axis=2) / 2.0
    logits -= logits.max(axis=1, keepdims=True)
    P = np.exp(logits); P /= P.sum(axis=1, keepdims=True)
    return F, P, y

F_sup, _, y_sup = sample(3)
_, P_cal, y_cal = sample(2)
_, P_te, y_te = sample(50)

for name, sets in [
    ("Standard ", pc.SplitConformalClassifier(alpha=0.1).calibrate(proba=P_cal, y=y_cal).predict_set(proba=P_te)),
    ("Clustered", pc.ClusteredConformalClassifier(alpha=0.1, random_state=0).calibrate(proba=P_cal, y=y_cal).predict_set(proba=P_te)),
    ("SURE-CP  ", pc.SUREConformalClassifier(alpha=0.1, resolution=0.05, random_state=0).calibrate(proba=P_cal, y=y_cal, features_sup=F_sup, y_sup=y_sup).predict_set(proba=P_te)),
]:
    hit = sets[np.arange(y_te.size), y_te]
    ccov = np.array([hit[y_te == c].mean() for c in range(K)])
    print(f"{name} | cov={hit.mean()*100:.2f}% | size={sets.sum(axis=1).mean():.2f} | <85%={(ccov<0.85).mean()*100:.1f}% | gap={np.maximum(0.9-ccov,0).mean()*100:.2f}pp")
```

## More

- Full argument list: [API reference](../api.md)
- Related classification methods: [Clustered classification](clustered-classification.md) · [Mondrian classification](mondrian-classification.md)
- All methods: [what's inside](../whats-inside.md)
