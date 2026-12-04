<!-- requires:  -->
# The conformal quantile, on its own

The exact split-conformal threshold for a set of scores, in exact arithmetic.

| | |
|---|---|
| **Use it when** | You are building your own method and want the rank computed correctly. |
| **Guarantee** | The k-th smallest score with k = ceil((n + 1)(1 - alpha)); infinite when no such rank exists. |
| **In the library** | `conformal_quantile` |
| **Example needs** | pyconformal |

!!! success "Finite-sample guarantee"
    For exchangeable calibration scores $s_1, \dots, s_n$ and a test score $s_{n+1}$, taking the $k$-th order statistic with
    $$k = \lceil (n + 1)(1 - \alpha) \rceil$$
    guarantees $\mathbb{P}(s_{n+1} \le s_{(k)}) \ge 1 - \alpha$ at every finite $n$ (returning $+\infty$ when $k > n$). `pyconformal` computes $k$ in exact rational arithmetic so binary floating-point rounding never lands on the wrong rank.

## Minimal example

Copy, paste, run.

```python
import numpy as np
from pyconformal import conformal_quantile

scores = np.abs(np.random.default_rng(0).normal(size=99))
q = conformal_quantile(scores, alpha=0.1)          # the 90th smallest of 99
print(q)
```

## More

- Full argument list: [API reference](../api.md)
- Longer walk-through and results on real data: [user guide](../guide.md)
- All methods: [what's inside](../whats-inside.md)
