# Graph conformal prediction (DAPS & CF-GNN)

> [!TIP] Guarantee
> **Exact finite-sample transductive node coverage** $\ge 1 - \alpha$ under random node splits on a fixed graph $G = (V, E)$ (Zargarbashi et al., ICML 2023; Huang et al., NeurIPS 2023), while exploiting graph homophily to produce much tighter prediction sets than plain split CP — with **NumPy as the only required dependency** (optional Numba sparse edge-list message passing; zero PyTorch Geometric or SciPy required).

`GraphConformalClassifier` supports two landmark neighborhood-smoothing strategies:

* `method="daps"` (**Diffusion-Adaptive Prediction Sets**, ICML 2023): computes base classification scores (`LAC`, `APS`, `RAPS`, `SAPS`, or `SOCOP`) and diffuses the `(N, K)` score matrix across `n_hops` neighborhoods with weight `lam`.
* `method="cfgnn"` (**Topology-Aware Conformalized GNN**, NeurIPS 2023): diffuses the `(N, K)` node probabilities across neighborhoods before conformal scoring.

```python
import numpy as np
from pyconformal import GraphConformalClassifier

rng = np.random.default_rng(0)
n_per_class, K = 150, 4
N = n_per_class * K
y = np.repeat(np.arange(K), n_per_class)

# Homophilic graph edge list of shape (2, E)
src, dst = [], []
for i in range(N):
    same = rng.choice(np.flatnonzero(y == y[i]), size=6, replace=False)
    for nb in same:
        if nb != i:
            src.append(i); dst.append(int(nb))
edge_index = np.vstack([src, dst])

# Noisy GNN class probabilities for all N nodes
logits = rng.normal(0.0, 1.2, size=(N, K))
logits[np.arange(N), y] += 1.6
P = np.exp(logits - logits.max(axis=1, keepdims=True))
P /= P.sum(axis=1, keepdims=True)

perm = rng.permutation(N)
cal_idx, test_idx = perm[:300], perm[300:]

daps = GraphConformalClassifier(alpha=0.10, method="daps", score="aps", lam=0.6, n_hops=2, random_state=0)
daps.calibrate(proba=P, edge_index=edge_index, cal_idx=cal_idx, y_cal=y[cal_idx])
sets = daps.predict_set(test_idx)
print(f"DAPS coverage: {sets[np.arange(test_idx.size), y[test_idx]].mean():.3f}, avg set size: {sets.sum(1).mean():.2f}")
```
