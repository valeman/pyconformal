<!-- requires: -->
# Barrier-adjusted online conformal prediction (BarrierCP)

Online conformal prediction that achieves the provably optimal Pareto frontier between arbitrary-stream long-term coverage and i.i.d. training-conditional coverage.

| | |
|---|---|
| **Use it when** | You score sequential streams (online fraud, ad-click, credit, monitoring, or streaming tabular models) and want **both** tight worst-case long-term coverage under sudden shifts *and* stable instantaneous coverage when the stream is stationary. |
| **Guarantee** | **Exact deterministic long-term bound** $|\frac{1}{t}\sum_{j=1}^t (\alpha - \mathrm{err}_j)| \le c\,t^{-a_{\mathrm{lt}}}$ for every $t \ge 1$ on *any* adversarial stream (Theorem 3.2), plus optimal i.i.d. training-conditional RMSE $O(t^{-\min(1/2, 1-a_{\mathrm{lt}})})$ (Theorem 3.3). |
| **In the library** | `BarrierCP`, `ACIResult` |
| **Source** | Liang, Ren and Chen (2026), *Tradeoff between long-term and training-conditional coverage in online conformal prediction* ([arXiv:2612.42565](https://arxiv.org/abs/2612.42565)) |
| **Example needs** | pyconformal (NumPy only) |

## What it does

Liang, Ren and Chen (2026) prove a sharp phase transition: no single online conformal algorithm can achieve long-term coverage rate $O(T^{-a_{\mathrm{lt}}})$ and i.i.d. training-conditional RMSE $O(T^{-a_{\mathrm{tc}}})$ unless $a_{\mathrm{tc}} \le 1/2$ and $a_{\mathrm{lt}} + a_{\mathrm{tc}} \le 1$. Standard `AdaptiveConformalInference` (ACI) cannot reach this frontier: small $\gamma$ adapts sluggishly to regime shifts, while large $\gamma$ causes noisy instantaneous miscoverage on stationary data.

`BarrierCP` regulates the cumulative coverage error $x_{t-1} = \sum_{j=1}^{t-1}(\alpha - \mathrm{err}_j)$ smoothly with a barrier at $|x| = c\,t^{1 - a_{\mathrm{lt}}}$:

$$
\eta_t(x) = \frac{1}{c_\eta\, c^2\, t^{2(1 - a_{\mathrm{lt}})}\,\bigl(1 - (x / (c\,t^{1 - a_{\mathrm{lt}}}))^2\bigr)}, \qquad
q_t = \mathrm{quantile}_t\bigl(1 - \alpha - x_{t-1}\eta_t(x_{t-1})\bigr)
$$

evaluated on the augmented score multiset $S_t = \{s_1, \dots, s_{t-1}, +\infty\}$. Setting `a_lt=0.5` achieves $O(T^{-1/2})$ for *both* long-term and training-conditional error; raising `a_lt` toward `0.75–0.9` tightens worst-case shift tracking smoothly.

## Minimal example

Copy, paste, run.

```python
import numpy as np
from pyconformal import BarrierCP

rng = np.random.default_rng(0)
# Streaming regression errors with a sudden 5x volatility regime shift at t=200
y_pred = np.zeros(400)
y_true = np.concatenate([rng.normal(0, 1.0, 200), rng.normal(0, 5.0, 200)])

bcp = BarrierCP(alpha=0.1, a_lt=0.75, c=1.0, c_eta=1.0)
res = bcp.run(y_pred=y_pred, y=y_true)

cum_err = np.abs(np.cumsum(0.1 - res.errors.astype(float))) / np.arange(1, 401)
max_ratio = np.max(cum_err / (np.arange(1, 401, dtype=float) ** -0.75))
print(f"empirical coverage: {res.coverage:.3f}  |  max (LT-err / t^-0.75) = {max_ratio:.3f} (guaranteed <= 1.0)")
```

## Demo: BarrierCP vs. ACI and AgACI (`T = 600`, `alpha = 0.1`)

Evaluated over 30 streams on both stationary i.i.d. $\mathrm{Exp}(1)$ scores (measuring exact instantaneous training-conditional RMSE on $t \in [301, 600]$) and a $10\times$ adversarial scale shift at $t = 200$:

- `BarrierCP(a_lt=0.5)` beats `ACI(gamma=0.01)` on **both** i.i.d. training-conditional RMSE (`1.70 pp` vs `2.05 pp`) and $10\times$ shift long-term error (`1.34 pp` vs `2.37 pp`).
- `BarrierCP(a_lt=0.75)` cuts shift long-term error to **`0.58 pp`** (nearly $2\times$ tighter than `ACI(gamma=0.05)` and $4\times$ tighter than `ACI(gamma=0.01)`).

| Method ($\alpha = 0.1$, $T = 600$) | i.i.d. Training-Conditional RMSE ↓ | i.i.d. Long-Term Error ↓ | $10\times$ Shift Long-Term Error ↓ |
|---|---:|---:|---:|
| **`BarrierCP(a_lt=0.5)`** | **`1.70 pp`** | `0.57 pp` | **`1.34 pp`** |
| **`BarrierCP(a_lt=0.75)`** | `5.06 pp` | **`0.10 pp`** | **`0.58 pp`** |
| `AdaptiveConformalInference(gamma=0.01)` | `2.05 pp` | `0.33 pp` | `2.37 pp` |
| `AdaptiveConformalInference(gamma=0.05)` | `5.01 pp` | `0.12 pp` | `1.10 pp` |
| `AgACI` | `1.43 pp` | `0.71 pp` | `1.50 pp` |

```python
import math
import numpy as np
import pyconformal as pc

rng = np.random.default_rng(2026)
T, alpha = 600, 0.1
for label, ctor in [
    ("BarrierCP(a_lt=0.5) ", lambda: pc.BarrierCP(alpha=alpha, a_lt=0.5)),
    ("BarrierCP(a_lt=0.75)", lambda: pc.BarrierCP(alpha=alpha, a_lt=0.75)),
    ("ACI(gamma=0.01)     ", lambda: pc.AdaptiveConformalInference(alpha=alpha, gamma=0.01)),
    ("ACI(gamma=0.05)     ", lambda: pc.AdaptiveConformalInference(alpha=alpha, gamma=0.05)),
    ("AgACI               ", lambda: pc.AgACI(alpha=alpha)),
]:
    tc, lt_s = [], []
    for _ in range(30):
        r = ctor().run(scores=rng.exponential(1.0, T))
        qs = r.thresholds
        p_miss = np.where(qs < 0.0, 1.0, np.where(np.isinf(qs), 0.0, np.exp(-np.maximum(qs, 0.0))))
        tc.append(math.sqrt(float(np.mean((p_miss[300:] - alpha) ** 2))))
        s_adv = np.concatenate([rng.exponential(1.0, 200), rng.exponential(10.0, 200), rng.exponential(0.5, 200)])
        lt_s.append(abs(float(ctor().run(scores=s_adv).errors.mean()) - alpha))
    print(f"{label} | i.i.d. TC-RMSE={np.mean(tc)*100:.2f}pp | 10x-shift LT-err={np.mean(lt_s)*100:.2f}pp")
```

## More

- Full argument list: [API reference](../api.md)
- Related online methods: [ACI](aci.md) · [DtACI, AgACI, PID & NexCP](dtaci-agaci-pid-nexcp.md)
- All methods: [what's inside](../whats-inside.md)
