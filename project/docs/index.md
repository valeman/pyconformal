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

-   **Regression, multivariate, survival & causal** · *15 classes*

    ---

    Split, Full (transductive Burnaev–Vovk ridge), Mondrian (`groups=`), normalized (`sigma=`), localized (`RLCP`/`LCP`/`RW-LCP`), conditional (`Phi(X)` & `QB-Mondrian`), covariate-shift weighted, Jackknife+/CV+, multivariate copula & ellipsoids, right-censored survival, and causal ITE.

    [Regression methods →](whats-inside.md#regression)

-   **Quantile regression** · *CQR, MQ-CQR, CIR, CTI + built-in forest*

    ---

    Single- and simultaneous multi-quantile CQR (non-crossing CRPS/WIS grids & CatBoost `MultiQuantile`), CIR/CTI, built-in `QuantileForest`, and boosting wrappers.

    [Quantile methods →](whats-inside.md#quantile-regression)

-   **Classification & graphs** · *4 classes × 5 scores*

    ---

    Guaranteed prediction sets (`LAC`, `APS`, `RAPS`, `SAPS`, `SOCOP`) with marginal, Mondrian, class-conditional, clustered many-class, MLLS label-shift, and graph node classification (`DAPS` & `CF-GNN`).

    [Classification methods →](whats-inside.md#classification)

-   **Probability & distributions** · *Venn-Abers, CPS, D2D*

    ---

    Binary and multiclass Venn-Abers probability calibration, full conformal predictive distributions (CDF, quantiles, CRPS) and distribution-valued outcomes.

    [Calibration & distributions →](whats-inside.md#probability-calibration)

-   **Time series & online** · *45 classes (all 66 study configs + DynaMQ-CQR)*

    ---

    ACI, DtACI, AgACI, PID, NexCP, 17 online trackers, EnbPI/SPCI/KOWCPI, multi-step MSCP/AcMCP, MultiQT, DynaMQ-CQR, and training-free Conformal Seasonal Pools.

    [Which forecasting method, when →](methods/forecasting-quickstart.md)

-   **Panel data & diagnostics** · *W-TQA, STL/MSTL, WSC & ERT*

    ---

    Cross-sectional panel prediction sets and distributions (`WeightedTQA`, `PanelPredictiveSystem`), fast NumPy/Numba point models, and 19 evaluation & conditional-coverage diagnostics.

    [Panels & diagnostics →](whats-inside.md#panel-data)

-   **Risk, decisions, XAI, vision & LLMs** · *10 classes*

    ---

    `ConformalRiskControl`, `LearnThenTest`, `ConformalDecisionControl`, `ConformalSelector`, `ConformalEPredictor`, `ConformalLanguageFilter`, `CalibratedExplainer` (plus `.explain()` on all models), `ConformalObjectDetector`, and anomaly/martingales.

    [Risk, decisions, vision & LLMs →](whats-inside.md#conformal-risk-control)

</div>

## Which method should I pick?

```mermaid
flowchart TD
    A["What is your problem?"] --> B["Tabular, multivariate, survival & causal"]
    A --> C["Classification & calibration"]
    A --> D["Time series / stream"]
    A --> E["Panel of many series"]
    A --> F["Risk, decisions, vision, LLMs & anomaly"]

    B --> B1["Point / localized / full → Split, Full, RLCP/RW-LCP, Conditional/QB-Mondrian, CV+"]
    B --> B2["Quantile / multi-output → CQR / MQ-CQR / CIR / CTI / Copula / Ellipsoid"]
    B --> B3["Full CDF, survival & causal → CPS / Survival / ConformalITE"]

    C --> C1["Prediction sets → Split, Clustered, LabelShift & Graph (DAPS/CF-GNN)"]
    C --> C2["Calibrated probabilities → VennAbers / CrossVennAbers"]

    D --> D1["Online under drift → ACI / DtACI / AgACI / online trackers / DynaMQ-CQR"]
    D --> D2["Multi-step horizons → MultiStepSplitConformal / AcMCP"]
    D --> D3["No model / training-free → ConformalSeasonalPool / CSPAuto"]

    E --> E1["Intervals / sets → WeightedTQA"]
    E --> E2["Full distributions → PanelPredictiveSystem"]

    F --> F1["Risk, decisions & e-values → CRC / LTT / DecisionControl / EPredictor"]
    F --> F2["Selection & LLM factuality → ConformalSelector / ConformalLanguageFilter"]
    F --> F3["Vision, XAI & outliers → ObjectDetector / CalibratedExplainer / Martingale"]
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
| Install the AI coding agent skill (Claude Code, Cursor, Codex, Antigravity) | [AI Agent Skill](agent-skill.md) |
| See coverage results on real time series | [Case studies](case_studies.md) |
| Compare speed & accuracy vs SHAP, calibrated-explanations & CatBoost | [Benchmark studies](benchmarks.md) |
| Read our module-by-module audits of other libraries | [Audits of other libraries](audits.md) |
| Check optional dependencies or common questions | [FAQ](faq.md) |
| Look up exact arguments and return shapes | [API reference](api.md) |

## Interactive notebooks

Run end-to-end quickstarts directly in Google Colab (zero local setup):

- **Tabular quickstart** (Split regression, Normalized, CQR on `QuantileForest`, RAPS classification, Venn-Abers, Risk Control & Object Detection): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/valeman/pyconformal/blob/main/project/docs/notebooks/quickstart_tabular.ipynb)
- **Time-series & drift quickstart** (ACI vs DtACI vs `clip=True`, Conformal Seasonal Pools, Exchangeability Martingales, rolling coverage & rcWIS): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/valeman/pyconformal/blob/main/project/docs/notebooks/quickstart_timeseries.ipynb)

## Research papers

- **Library paper:** Manokhin (2026), [*pyconformal: Fast, Tested Conformal Prediction for Tabular Data, Time Series and Panels*](https://doi.org/10.5281/zenodo.24555263) (`doi:10.5281/zenodo.24555263`)
- **Large-scale forecasting study (66 configs, 50,143 series):** Manokhin, Nurmatov, Sreenivas & Liang (2026), [*Conformal Prediction for Time-Series Forecasting*](https://doi.org/10.5281/zenodo.24715782) (`doi:10.5281/zenodo.24715782`)
- **Panel distributions:** Manokhin (2026), [*Panel Conformal Predictive Distributions*](https://doi.org/10.5281/zenodo.24562208) (`doi:10.5281/zenodo.24562208`)
- **Conformal Seasonal Pools:** Manokhin (2026), [*Conformal Seasonal Pools*](https://arxiv.org/abs/2605.03789) (`arXiv:2605.03789`)
- **Venn-Abers calibration:** Manokhin (2026), [*Classifier Calibration at Scale*](https://arxiv.org/abs/2601.19944) (`arXiv:2601.19944`)
- **Companion 2026 preprints** ([valeriy.ai](https://valeriy.ai)):
  - *Adaptive-Scale Multi-Quantile Conformal Prediction (AS-MQCQR & MS-MQCQR)* → [Multi-quantile CQR](methods/multiquantile-cqr.md)
  - *DynaMQ-CQR: Dynamic Adaptive-Scale Multi-Quantile Conformal Prediction* → [DynaMQ-CQR](methods/dynamq-cqr.md)
  - *Quantile-Boosted Mondrian and Relevance-Weighted Localized Conformal Regression (QB-Mondrian & RW-LCP)* → [Conditional](methods/conditional.md) & [Localized](methods/localized.md)

Every code example on this site is executed by the test suite on every change.
