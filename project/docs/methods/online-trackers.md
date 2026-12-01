<!-- requires:  -->
# More online trackers: SAOCP, decaying steps, LQT, betting, BC-ACI, rolling origin, drift, RCI

Eight more ways to turn a stream of forecast errors into the half-width of the next interval, with the interface of ACI.

| | |
|---|---|
| **Use it when** | You forecast a series one step at a time and want the interval to follow the errors as they change. |
| **Guarantee** | Long-run coverage for any sequence for DecayOCP, LQT, ACIBet, BCACI (unclipped), RCI and DriftOCP under the conditions of their papers; SAOCP bounds strongly adaptive regret; rolling-origin CP is a heuristic. |
| **In the library** | `SAOCP`, `DecayOCP`, `LinearQuantileTracker`, `ACIBet`, `BCACI`, `RollingOriginCP`, `DriftOCP`, `RCI` |
| **Source** | Bhatnagar et al. (2023); Angelopoulos, Barber and Bates (2024); Areces et al. (2025); Podkopaev, Xu and Lee (2024); Lade et al. (2026); Halkiewicz (2026); Liang, Ren and Chen (2026); Feldman, Bates and Romano (2023) |
| **Example needs** | pyconformal |

All eight were checked against the implementations used in the large-scale study of conformal forecasting
(Manokhin et al. 2026): the same radius at every step, at batch sizes 1 and 10, to 1e-13.

## Minimal example

Copy, paste, run.

```python
import numpy as np
from pyconformal import (SAOCP, DecayOCP, LinearQuantileTracker, ACIBet, BCACI,
                         RollingOriginCP, DriftOCP, RCI)

rng = np.random.default_rng(0)
T = 1200
scale = np.exp(np.cumsum(rng.normal(0, 0.02, T)))        # the error size drifts
forecasts = np.sin(np.arange(T) / 30)
actuals = forecasts + scale * rng.normal(size=T)

cal_errors = actuals[:300] - forecasts[:300]               # errors seen before going online
for method in (SAOCP(alpha=0.1), DecayOCP(alpha=0.1), LinearQuantileTracker(alpha=0.1), ACIBet(alpha=0.1),
               BCACI(alpha=0.1), RollingOriginCP(alpha=0.1), DriftOCP(alpha=0.1),
               RCI(alpha=0.1)):
    method.calibrate(residuals=cal_errors)
    result = method.run(y_pred=forecasts[300:], y=actuals[300:])
    print(type(method).__name__, "coverage:", round(float(result.coverage), 3))

# one step at a time
t = DecayOCP(alpha=0.1).calibrate(residuals=cal_errors)
interval = t.predict_interval(y_pred=forecasts[300:301])    # (1, 2)
missed = t.update(y_pred=forecasts[300:301], y=actuals[300:301])
```

`run(..., batch_size=10)` issues one radius per block of ten steps and reveals the block afterwards, as when outcomes
arrive in batches. BCACI re-centres the interval on a running bias, so it needs signed errors (`residuals=` or
`y_pred=` with `y`).

## Notes

- SAOCP is scale-free in exact arithmetic, but its experts switch on and off at zero weight, so changes at the level
  of rounding can move later radii by 10% to 25%. Coverage is not affected.
- LQT chooses its step, order and bias on the calibration errors from the authors' grid (`selection="paper"`), or
  as the authors' package conformalopt 0.1.0 does (`selection="code"`).
- DecayOCP, LQT, ACIBet and RCI are unit-free by default: their steps scale with the calibration errors.

## More

- Clipped versions of ACI and DtACI, and the weighted empirical quantile: [benchmark variants](benchmark-variants.md)
- Full argument list: [API reference](../api.md)
- All methods: [what's inside](../whats-inside.md)
