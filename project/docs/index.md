# pyconformal

Fast, tested conformal prediction for tabular data, time series and panels — behind one uniform interface. **NumPy is the only required dependency.**

=== "pip (recommended, with Numba)"

    ```bash
    pip install "pyconformal[fast]"
    ```

=== "pip (NumPy only)"

    ```bash
    pip install pyconformal
    ```

=== "uv"

    ```bash
    uv add "pyconformal[fast]"
    ```

=== "From a model"

    ```python
    from pyconformal import SplitConformalRegressor

    cp = SplitConformalRegressor(model, alpha=0.1)   # any fitted model with .predict
    cp.calibrate(X_cal, y_cal)                       # data the model was not trained on
    cp.predict_interval(X_test)                      # (n, 2): lower and upper, 90% coverage
    ```

=== "From predictions alone"

    ```python
    from pyconformal import SplitConformalRegressor

    cp = SplitConformalRegressor(alpha=0.1)
    cp.calibrate(y_pred=pred_cal, y=y_cal)           # model can live anywhere
    cp.predict_interval(y_pred=pred_test)            # (n, 2): lower and upper, 90% coverage
    ```

## Explore by task

<div class="grid cards" markdown>

-   **Regression** · *5 classes, 9 methods*

    ---

    Split conformal, Mondrian (`groups=`), normalized (`sigma=`), covariate-shift weighted (`weights=`), Jackknife+ and CV+.

    [Regression methods →](whats-inside.md#regression)

-   **Quantile regression** · *CQR, CIR, CTI + built-in forest*

    ---

    Adaptive intervals from lower/upper quantiles or quantile grids, with built-in `QuantileForest` and CatBoost/XGBoost/LightGBM wrappers.

    [Quantile methods →](whats-inside.md#quantile-regression)

-   **Classification** · *LAC, APS, RAPS, SAPS*

    ---

    Guaranteed prediction sets with marginal, group-conditional (`groups=`) or class-conditional (`class_conditional=True`) coverage.

    [Classification methods →](whats-inside.md#classification)

-   **Probability & distributions** · *Venn-Abers, CPS, D2D*

    ---

    Binary and multiclass Venn-Abers probability calibration, full conformal predictive distributions (CDF, quantiles, CRPS) and distribution-valued outcomes.

    [Calibration & distributions →](whats-inside.md#probability-calibration)

-   **Time series & online** · *44 classes (all 66 study configs)*

    ---

    ACI, DtACI, AgACI, PID, NexCP, 17 online trackers, EnbPI/SPCI/KOWCPI, multi-step MSCP/AcMCP, MultiQT and training-free Conformal Seasonal Pools.

    [Which forecasting method, when →](methods/forecasting-quickstart.md)

-   **Panel data & core models** · *W-TQA, STL/MSTL, point models*

    ---

    Cross-sectional panel prediction sets and distributions (`WeightedTQA`, `PanelPredictiveSystem`), plus fast NumPy/Numba point models and MSTL.

    [Panels & core models →](whats-inside.md#panel-data)

-   **Risk control, vision & anomaly** · *CRC, LTT, boxes, martingales*

    ---

    Bounded-loss `ConformalRiskControl` and `LearnThenTest`, `ConformalObjectDetector` on `(N, 4)` boxes, and `ConformalAnomalyDetector` + `ConformalMartingale`.

    [Risk, vision & anomaly →](whats-inside.md#conformal-risk-control)

</div>

## Which method should I pick?

```mermaid
flowchart TD
    A["What is your problem?"] --> B["Tabular regression"]
    A --> C["Classification"]
    A --> D["Time series / stream"]
    A --> E["Panel of many series"]
    A --> F["Risk / Vision / Anomaly"]

    B --> B1["Point model → SplitConformalRegressor / CrossConformalRegressor"]
    B --> B2["Quantile model → CQR / CIR / CTI"]
    B --> B3["Full CDF & CRPS → ConformalPredictiveSystem"]

    C --> C1["Prediction sets → SplitConformalClassifier (LAC, APS, RAPS, SAPS)"]
    C --> C2["Calibrated probabilities → VennAbers / CrossVennAbers"]

    D --> D1["Online under drift → ACI / DtACI / AgACI / online trackers"]
    D --> D2["Multi-step horizons → MultiStepSplitConformal / AcMCP"]
    D --> D3["No model / training-free → ConformalSeasonalPool / CSPAuto"]

    E --> E1["Intervals / sets → WeightedTQA"]
    E --> E2["Full distributions → PanelPredictiveSystem"]

    F --> F1["Bounded loss → ConformalRiskControl / LearnThenTest"]
    F --> F2["Bounding boxes → ConformalObjectDetector"]
    F --> F3["Outliers & drift test → ConformalAnomalyDetector / ConformalMartingale"]
```

## The pattern is always the same

1. `fit` the model (skip it if the model is already trained).
2. `calibrate` on data the model has not seen.
3. `predict_interval`, `predict_set`, `predict_proba` or `run` (for streams).

Every method also works from predictions alone (`y_pred=`, `proba=`, `quantiles=`), so the model can live anywhere: another library, another machine, or a database column.

## More resources

| I want to | Page |
|---|---|
| See total method counts and every class by category | [What's inside](whats-inside.md) |
| Pick a time-series method by situation | [Which forecasting method, when](methods/forecasting-quickstart.md) |
| Inspect pyconformal's own fast models & decompositions | [Core methods written from scratch](methods/core-methods.md) |
| Read the end-to-end walk-through | [User guide](guide.md) |
| See coverage results on real time series | [Case studies](case_studies.md) |
| Read our module-by-module audits of other libraries | [Audits of other libraries](audits.md) |
| Check optional dependencies or common questions | [FAQ](faq.md) |
| Look up exact arguments and return shapes | [API reference](api.md) |

## Interactive notebooks

Run end-to-end quickstarts directly in Google Colab (zero local setup):

- **Tabular quickstart** (Split regression, Normalized, CQR on `QuantileForest`, RAPS classification, Venn-Abers, Risk Control & Object Detection): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/valeman/pyconformal/blob/main/project/docs/notebooks/quickstart_tabular.ipynb)
- **Time-series & drift quickstart** (ACI vs DtACI vs `clip=True`, Conformal Seasonal Pools, Exchangeability Martingales, rolling coverage & rcWIS): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/valeman/pyconformal/blob/main/project/docs/notebooks/quickstart_timeseries.ipynb)

Every code example on this site is executed by the test suite on every change.
