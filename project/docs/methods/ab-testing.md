<!-- requires: -->
# Distribution-free A/B testing and sequential monitoring

`ConformalAB`, `SequentialConformalAB`, and `check_srm` provide pure-NumPy (+ optional Numba) experimentation inference without Gaussian or asymptotic normality assumptions.

## Fixed-horizon A/B testing with cross-fitted CUPAC

`ConformalAB` fits out-of-fold leave-one-out Ridge variance reduction (CUPAC) on pre-experiment covariates `X` and constructs distribution-free treatment-effect confidence intervals via exact $O(B)$ Chung–Romano Studentized randomization (`method="auto"` / `"studentized_perm"` / `"rank"` / `"wild"`).

```python
import numpy as np
from pyconformal import ConformalAB, check_srm

rng = np.random.default_rng(42)
n = 400
X = rng.normal(size=(n, 4))
T = rng.binomial(1, 0.5, size=n)
# Heavy-tailed mixture outcomes (whales + pre-experiment signal)
noise = rng.standard_t(3, size=n) * (1.0 + 0.5 * T)
y = 2.0 * X[:, 0] - X[:, 1] + 0.6 * T + noise

srm = check_srm(int(T.sum()), int((1 - T).sum()), target_ratio=0.5)
assert not srm.is_srm

res = ConformalAB(alpha=0.05, random_state=0).fit(T, y, X=X)
lo, hi = res.ci
assert lo < res.ate < hi
assert res.p_value < 0.05
```

## Anytime-valid sequential monitoring (peeking-safe)

`SequentialConformalAB` maintains a running confidence sequence that remains valid simultaneously at every sample size $t = 1, 2, \dots$ under arbitrary data-dependent stopping (`method="dr_cs"` for unbounded/heavy-tailed outcomes or `method="betting"` for bounded `[lower, upper]` metrics such as conversion rates).

```python
import numpy as np
from pyconformal import SequentialConformalAB

rng = np.random.default_rng(7)
T_stream = rng.binomial(1, 0.5, size=600)
y_stream = rng.binomial(1, np.where(T_stream == 1, 0.28, 0.20)).astype(float)

seq = SequentialConformalAB(alpha=0.05, method="betting", bounds=(0.0, 1.0))
out = seq.update(T_stream, y_stream)
lo, hi = out.ci
assert lo <= out.ate <= hi
```
