<!-- requires: -->
# Predictive distributions for panels

A full predictive distribution for each unit of a panel, every round: built from the unit's peers in the same round, then corrected with the unit's own outcomes whenever they are revealed.

| | |
|---|---|
| **Use it when** | Many units share the same rounds, the peers of a round have already reported, and you need quantiles or probabilities for a unit whose own outcome is seen only on some rounds, or never. |
| **Guarantee** | With a fixed step (`lr=` a number) and bounded errors: on the rounds where a unit's outcome is revealed, every quantile level is right in the long run, for any data; over all rounds too if each round is revealed with the same probability whatever the outcome. Quantiles never cross. The default adaptive step is a heuristic with no such guarantee. |
| **In the library** | `PanelPredictiveSystem` |
| **Source** | Base distribution: similarity weights of Tu and Giesecke (2026), arXiv:2605.17705. Online correction: MultiQT, Ding, Gibbs and Tibshirani (2025), arXiv:2512.23671. The combination is ours. |
| **Example needs** | pyconformal |

!!! note
    Needs pyconformal 0.1.5 or later.

## Minimal example

Copy, paste, run.

```python
import numpy as np
from pyconformal import PanelPredictiveSystem

rng = np.random.default_rng(0)
T, N, M = 300, 200, 40                       # rounds, calibration units, target units
hard = rng.random(N + M) < 0.2               # one unit in five is three times noisier
bias = np.where(rng.random(N + M) < 0.3, 1.0, 0.0)   # and some are forecast with a bias
X = np.where(hard, 2.0, 0.0)[None, :, None] + rng.normal(size=(T, N + M, 2))
y = bias + rng.normal(size=(T, N + M)) * np.where(hard, 3.0, 1.0)
y_pred = np.zeros((T, N + M))                # any forecast

eta = 0.5 * np.abs(y[0, :N] - y_pred[0, :N]).mean()   # a fixed step on the scale of the errors
pps = PanelPredictiveSystem(lr=eta)          # 19 levels: 0.05 ... 0.95
res = pps.run(
    y_pred_cal=y_pred[:, :N], y_cal=y[:, :N], X_cal=X[:, :N],
    y_pred_target=y_pred[:, N:], y_target=y[:, N:], X_target=X[:, N:],
    revealed=rng.random(T) < 0.2,            # a target's outcome is seen on 20% of rounds
)
print(res.quantiles.shape)                   # (300, 40, 19): rounds, targets, levels
print("calibration error per unit:", round(res.calibration_error.mean(), 3))
intervals = res.interval(0.1)                # central 90% interval per round and target
p_below_zero = res.cdf(0.0)                  # P(y <= 0), interpolated between the quantiles
```

## What to know before using it

- It is a nowcast: the unit's distribution for a round is issued after its peers have reported for that round.
- Do not feed it outcomes that are reported because of their value (exception reports). Calibration then holds on the reported rounds only, and the result can be worse than no correction.
- The step must be on the scale of the forecast errors. The example sets it from the peers' errors in the first round.
- The output is a grid of quantiles. `cdf` reads a probability off it by interpolation, with the mass beyond the outer levels placed at the outer quantiles; `cdf_bounds` gives the range the grid alone supports. `interval` accepts only levels on the grid.
- Outcomes that arrive many rounds late make the correction overshoot.
- For outcomes that cannot go below a bound (counts, or `log(1 + y)`), pass `lower=0.0` to `run`: no quantile is issued below it.

## On real panels

Against a plain conformal predictive system on the cross-section (30 splits each, fixed step, outcome revealed on 20% of rounds, model scale `log(1 + y)`):

| Panel | Calibration error per unit | Pinball loss | 90% coverage of the worst-served 10% of units |
|---|---|---|---|
| M5 retail sales | 0.123 to 0.028 | 16% lower | 0.57 to 0.87 |
| SGSC household electricity | 0.109 to 0.030 | 8% lower | 0.61 to 0.85 |

In original units the pinball gain remains (17% and 7%) but the intervals are wider. A tracker that ignores the peers after the first round comes close on M5.

## Scale-normalized & multiview panels

When panel units span orders of magnitude in volume or have multi-model / multimodal forecast views (e.g., product images + text attributes + tabular metadata), pass `y_views_cal`/`y_views_target` (shape `(n_rounds, n_units, n_views)`) and/or strictly positive local scales `sigma_cal`/`sigma_target` to `PanelPredictiveSystem.run` (or `WeightedTQA.run`). W-TQA peer quantiles and MultiQT tracking run in standardized residual space $z_{t,i} = (y_{t,i} - \hat{y}_{t,i}) / \sigma_{t,i}$ and rescale cleanly back to outcome units with exact non-crossing monotonicity and `lower=` clamping:

```python
import numpy as np
from pyconformal import PanelPredictiveSystem

rng = np.random.default_rng(42)
T, N, M, V = 40, 120, 40, 5
unit_scale = np.exp(rng.uniform(0.0, 2.5, size=N + M))
Y = np.maximum(8.0 * unit_scale + rng.normal(size=(T, N + M)) * unit_scale, 0.0)
Y_views = 8.0 * unit_scale[None, :, None] + rng.normal(size=(T, N + M, V)) * (0.4 * unit_scale[None, :, None])

pps = PanelPredictiveSystem(bandwidth=0.6)
res = pps.run(
    y_cal=Y[:, :N],
    y_target=Y[:, N:],
    y_views_cal=Y_views[:, :N],
    y_views_target=Y_views[:, N:],
    sigma_cal=unit_scale[:N],
    sigma_target=unit_scale[N:],
    sigma_mode="hybrid_mad",
    lower=0.0,
)
print(res.quantiles.shape, res.scales.shape)
```

## More

- Intervals only: [W-TQA and TQA](panel-wtqa.md)
- One series: [MultiQT](multiqt.md)
- Full argument list: [API reference](../api.md)
