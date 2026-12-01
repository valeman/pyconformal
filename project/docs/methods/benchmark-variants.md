<!-- requires:  -->
# Clipped ACI and DtACI, and the weighted empirical quantile

The rules that widely used software runs, and that the large-scale study of conformal forecasting ranked: always
finite, but without the finite-sample or long-run guarantee of the methods they come from.

| | |
|---|---|
| **Use it when** | You need to reproduce a benchmark or a library that clips, or you cannot accept an infinite interval. |
| **Guarantee** | None. Clipping the working level removes the guarantee of ACI and DtACI; the weighted empirical quantile has no weight on the test point. |
| **In the library** | `ClippedACI`, `ClippedDtACI`, `WeightedQuantileConformal`, `BCACI(clip=True)` |
| **Source** | Gibbs and Candès (2021, 2022); salesforce/online_conformal (Apache 2.0); Manokhin et al. (2026) |
| **Example needs** | pyconformal |

For the guaranteed versions use `AdaptiveConformalInference`, `DtACI`, `AgACI`, `BCACI` and
`NonexchangeableConformal`. They can issue the whole real line, and the study's scoring counts an infinite interval
as a failed forecast: in its ranking the clipped ACI on EnbPI was 6th of 66 and the unclipped one 63rd, the clipped
DtACI 8th and the unclipped one 60th. Both versions are here; which one you need depends on whether you can use an
infinite interval.

| Study column (place of 66) | pyconformal |
|---|---|
| `ACI_EnbPI` (6) | `ClippedACI(gamma=0.05, window=n)` on the residual window of `EnbPI` |
| `BCACI_clip` (7) | `BCACI(clip=True)` |
| `DtACI` (8) | `ClippedDtACI(interval=100)` |
| `NexCP` (18) | `WeightedQuantileConformal(decay=0.99, window="calibration")` |
| `WeightedConformal` (19) | `WeightedQuantileConformal(decay=0.95)` |

Checked against the study's implementation on 13 series and 11 levels: the same intervals to 1e-13.

## Minimal example

Copy, paste, run.

```python
import numpy as np
from pyconformal import ClippedACI, ClippedDtACI, WeightedQuantileConformal, BCACI

rng = np.random.default_rng(1)
T = 1000
forecasts = np.zeros(T)
actuals = rng.standard_t(4, size=T) * np.linspace(1, 3, T)
cal_errors = actuals[:300] - forecasts[:300]

for method in (ClippedACI(alpha=0.1, gamma=0.05, window=300), ClippedDtACI(alpha=0.1), WeightedQuantileConformal(alpha=0.1, decay=0.99, window="calibration"),
               BCACI(alpha=0.1, clip=True)):
    method.calibrate(residuals=cal_errors)
    result = method.run(y_pred=forecasts[300:], y=actuals[300:], batch_size=10)
    print(type(method).__name__, "coverage:", round(float(result.coverage), 3),
          "largest half-width:", round(float(np.max(result.thresholds)), 2))
```

## More

- The study's protocol, reference and metrics: [evaluation](evaluation.md)
- Full argument list: [API reference](../api.md)
