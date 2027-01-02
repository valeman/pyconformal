# API reference

Generated from the docstrings in the code, grouped by task family.

## Regression

::: pyconformal
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - SplitConformalRegressor
        - LocalizedConformalRegressor
        - RelevanceWeightedLocalizedRegressor
        - ConditionalConformalRegressor
        - QuantileBoostMondrianRegressor
        - SubgroupREBConformal
        - SubgroupREBResult
        - LMomentExtremeConformal
        - ExtremeResult
        - CrossConformalRegressor
        - FullConformalRegressor
        - CopulaConformalRegressor
        - EllipsoidalConformalRegressor
        - CoCoNetSpline
        - CoCoNetICNN
        - ConvexConformalRegressor
        - MultiviewConformalRegressor
        - MultiviewConformalClassifier
        - OnlineMultiviewConformalRegressor
        - OnlineMultiviewResult
        - embedding_shift_diagnostic
        - ConformalSurvivalRegressor
        - kaplan_meier
        - ConformalITE
        - ConformalMetaITE
        - ConformalSensitivityITE
        - ConformalIVRegressor
        - ConformalIVParameter
        - IVParameterResult
        - Sieve2SLS
        - ConformalSyntheticControl
        - SyntheticControlResult
        - conformal_quantile

## Quantile regression

::: pyconformal
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - ConformalizedQuantileRegressor
        - ConformalizedMultiQuantileRegressor
        - ConformalInterquantileRegressor
        - ConformalThresholdedIntervals
        - QuantileForest
        - QuantileBooster

## Classification and nonconformity scores

::: pyconformal
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - SplitConformalClassifier
        - ClusteredConformalClassifier
        - SUREConformalClassifier
        - LabelShiftConformalClassifier
        - GraphConformalClassifier
        - estimate_label_shift_weights
        - LAC
        - APS
        - RAPS
        - SAPS
        - SOCOP

## Probability calibration

::: pyconformal
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - VennAbers
        - CrossVennAbers

## Predictive distributions and multi-output

::: pyconformal
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - ConformalPredictiveSystem
        - ConformalDistributionRegressor
        - cosine_coefficients
        - cosine_cdf
        - cosine_density

## Time series: online methods and trackers

::: pyconformal
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - AdaptiveConformalInference
        - BarrierCP
        - DtACI
        - AgACI
        - ConformalPID
        - NonexchangeableConformal
        - ACIResult
        - SAOCP
        - SFOGD
        - DecayOCP
        - LinearQuantileTracker
        - ACIBet
        - BellmanCI
        - BCACI
        - RollingOriginCP
        - DriftOCP
        - RCI
        - ECI
        - DDCI
        - UPOCP
        - WangHyndmanACP
        - WangHyndmanSCP
        - WangHyndmanPID
        - WeightedQuantileConformal

## Time series: ensembles, multi-step, quantile, regimes and seasonal pools

::: pyconformal
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - MultiStepSplitConformal
        - AcMCP
        - MultiStepResult
        - EnbPI
        - SPCI
        - KOWCPI
        - EnsembleResult
        - QuantileRegressionInterval
        - AdaptiveEnbCQR
        - EnCQR
        - EnsCQR
        - HQRWACI
        - ResCP
        - CQACP
        - CPTC
        - NaiveDiffInterval
        - NaiveInterval
        - SeasonalNaiveInterval
        - MarginalInterval
        - CPTSD
        - LaplaceSkater
        - UnivariateResult
        - ConformalSeasonalPool
        - CSPAuto
        - CSPResult
        - MultiQT
        - QuantileResult
        - OnlineMultiQuantileConformalRegressor
        - DynaMQCQR

## Time series: conformal exponential smoothing (ETS)

::: pyconformal
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - ConformalAutoETS
        - ConformalSES
        - ConformalHolt
        - ConformalDampedHolt
        - ConformalHoltWinters
        - ConformalMultHoltWinters
        - ConformalSTLF
        - ConformalMSTL
        - ConformalTheta
        - ConformalTBATS
        - ConformalTSB

## Time series: conformal automatic & intermittent forecasting

::: pyconformal
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - ConformalAutoARIMA
        - ConformalAutoTheta
        - ConformalAutoMFLES
        - ConformalAutoTBATS
        - ConformalAutoForecast
        - ConformalCrostonClassic
        - ConformalCrostonOptimized
        - ConformalCrostonSBA
        - ConformalADIDA
        - ConformalIMAPA
        - ConformalAutoIntermittent
        - ForecastResult

## Panel data

::: pyconformal
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - WeightedTQA
        - PanelPredictiveSystem
        - PanelResult

## Risk control, object detection and anomaly detection

::: pyconformal
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - ConformalRiskControl
        - LearnThenTest
        - ConformalDecisionControl
        - DecisionResult
        - ConformalSelector
        - ConformalEPredictor
        - ConformalLanguageFilter
        - ConformalObjectDetector
        - ConformalAnomalyDetector
        - ConformalMartingale
        - MartingaleResult

## Calibrated explanations

::: pyconformal
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - CalibratedExplainer
        - CalibratedExplanation
        - BinaryEntropyDiscretizer
        - EntropyDiscretizer
        - BinaryRegressorDiscretizer
        - RegressorDiscretizer

## Core models and decompositions

::: pyconformal
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - NadarayaWatsonQuantile
        - MarkovSwitchingAR
        - stl
        - mstl

### Module `pyconformal.point_models`

::: pyconformal.point_models
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      heading_level: 4

## Forecast evaluation

### Module `pyconformal.evaluation`

::: pyconformal.evaluation
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      heading_level: 4

## Statistical models & A/B testing (`pyconformal.statsmodels` & `pyconformal.ab`)

::: pyconformal
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      members_order: source
      heading_level: 3
      members:
        - ConformalOLS
        - ConformalRidge
        - ConformalLasso
        - ConformalElasticNet
        - ConformalAB
        - ABTestResult
        - SequentialConformalAB
        - SequentialABResult
        - SRMResult
        - check_srm
        - ConformalNBEATS
        - ConformalNBEATSConfig
        - ConformalNHITS
        - ConformalNHITSConfig

### Module `pyconformal.statsmodels.api`

::: pyconformal.statsmodels.api
    options:
      show_root_heading: false
      show_source: false
      docstring_style: numpy
      heading_level: 4
