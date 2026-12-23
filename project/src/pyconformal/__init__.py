"""pyconformal: conformal prediction for Python."""

from __future__ import annotations

import importlib
import sys
import types
from typing import TYPE_CHECKING

__version__ = "0.3.0"

_EXPORTS: dict[str, tuple[str, str | None]] = {
    "statsmodels": ("pyconformal.statsmodels", None),
    "ab": ("pyconformal.ab", None),
    "ConformalAB": ("pyconformal.ab", "ConformalAB"),
    "ABTestResult": ("pyconformal.ab", "ABTestResult"),
    "SequentialConformalAB": ("pyconformal.ab", "SequentialConformalAB"),
    "SequentialABResult": ("pyconformal.ab", "SequentialABResult"),
    "SRMResult": ("pyconformal.ab", "SRMResult"),
    "check_srm": ("pyconformal.ab", "check_srm"),
    "ConformalOLS": ("pyconformal.statsmodels", "ConformalOLS"),
    "ConformalRidge": ("pyconformal.statsmodels", "ConformalRidge"),
    "ConformalLasso": ("pyconformal.statsmodels", "ConformalLasso"),
    "ConformalElasticNet": ("pyconformal.statsmodels", "ConformalElasticNet"),
    "conformal_quantile": ("pyconformal._quantile", "conformal_quantile"),
    "QuantileBooster": ("pyconformal.booster", "QuantileBooster"),
    "SplitConformalClassifier": ("pyconformal.classification", "SplitConformalClassifier"),
    "CrossConformalRegressor": ("pyconformal.cross", "CrossConformalRegressor"),
    "ConformalDistributionRegressor": ("pyconformal.distribution", "ConformalDistributionRegressor"),
    "cosine_cdf": ("pyconformal.distribution", "cosine_cdf"),
    "cosine_coefficients": ("pyconformal.distribution", "cosine_coefficients"),
    "cosine_density": ("pyconformal.distribution", "cosine_density"),
    "ConformalSeasonalPool": ("pyconformal.csp", "ConformalSeasonalPool"),
    "CSPAuto": ("pyconformal.csp", "CSPAuto"),
    "CSPResult": ("pyconformal.csp", "CSPResult"),
    "CSPForecaster": ("pyconformal.csp", "CSPForecaster"),
    "CSP": ("pyconformal.csp", "CSP"),
    "CSPPlus": ("pyconformal.csp", "CSPPlus"),
    "CSPUltra": ("pyconformal.csp", "CSPUltra"),
    "PredictionInterval": ("pyconformal.csp", "PredictionInterval"),
    "KOWCPI": ("pyconformal.ensemble", "KOWCPI"),
    "SPCI": ("pyconformal.ensemble", "SPCI"),
    "EnbPI": ("pyconformal.ensemble", "EnbPI"),
    "EnsembleResult": ("pyconformal.ensemble", "EnsembleResult"),
    "NadarayaWatsonQuantile": ("pyconformal.nwquantile", "NadarayaWatsonQuantile"),
    "ResCP": ("pyconformal.reservoir", "ResCP"),
    "CQACP": ("pyconformal.residual_quantile", "CQACP"),
    "CPTC": ("pyconformal.regimes", "CPTC"),
    "MarkovSwitchingAR": ("pyconformal.regimes", "MarkovSwitchingAR"),
    "HQRWACI": ("pyconformal.online_quantile", "HQRWACI"),
    "AdaptiveEnbCQR": ("pyconformal.online_quantile", "AdaptiveEnbCQR"),
    "EnCQR": ("pyconformal.online_quantile", "EnCQR"),
    "EnsCQR": ("pyconformal.online_quantile", "EnsCQR"),
    "QuantileRegressionInterval": ("pyconformal.online_quantile", "QuantileRegressionInterval"),
    "CPTSD": ("pyconformal.univariate", "CPTSD"),
    "LaplaceSkater": ("pyconformal.univariate", "LaplaceSkater"),
    "MarginalInterval": ("pyconformal.univariate", "MarginalInterval"),
    "NaiveDiffInterval": ("pyconformal.univariate", "NaiveDiffInterval"),
    "NaiveInterval": ("pyconformal.univariate", "NaiveInterval"),
    "SeasonalNaiveInterval": ("pyconformal.univariate", "SeasonalNaiveInterval"),
    "UnivariateResult": ("pyconformal.univariate", "UnivariateResult"),
    "QuantileForest": ("pyconformal.forest", "QuantileForest"),
    "mstl": ("pyconformal.mstl", "mstl"),
    "stl": ("pyconformal.mstl", "stl"),
    "AcMCP": ("pyconformal.multistep", "AcMCP"),
    "MultiStepResult": ("pyconformal.multistep", "MultiStepResult"),
    "MultiStepSplitConformal": ("pyconformal.multistep", "MultiStepSplitConformal"),
    "ACIResult": ("pyconformal.online", "ACIResult"),
    "AdaptiveConformalInference": ("pyconformal.online", "AdaptiveConformalInference"),
    "AgACI": ("pyconformal.online", "AgACI"),
    "ConformalPID": ("pyconformal.online", "ConformalPID"),
    "DtACI": ("pyconformal.online", "DtACI"),
    "NonexchangeableConformal": ("pyconformal.online", "NonexchangeableConformal"),
    "ConformalPredictiveSystem": ("pyconformal.predictive", "ConformalPredictiveSystem"),
    "ConformalInterquantileRegressor": ("pyconformal.quantile", "ConformalInterquantileRegressor"),
    "ConformalizedQuantileRegressor": ("pyconformal.quantile", "ConformalizedQuantileRegressor"),
    "ConformalThresholdedIntervals": ("pyconformal.quantile", "ConformalThresholdedIntervals"),
    "ConformalizedMultiQuantileRegressor": ("pyconformal.quantile", "ConformalizedMultiQuantileRegressor"),
    "SplitConformalRegressor": ("pyconformal.regression", "SplitConformalRegressor"),
    "APS": ("pyconformal.scores", "APS"),
    "LAC": ("pyconformal.scores", "LAC"),
    "RAPS": ("pyconformal.scores", "RAPS"),
    "SAPS": ("pyconformal.scores", "SAPS"),
    "SOCOP": ("pyconformal.scores", "SOCOP"),
    "ACIBet": ("pyconformal.trackers", "ACIBet"),
    "BCACI": ("pyconformal.trackers", "BCACI"),
    "BellmanCI": ("pyconformal.trackers", "BellmanCI"),
    "DecayOCP": ("pyconformal.trackers", "DecayOCP"),
    "DriftOCP": ("pyconformal.trackers", "DriftOCP"),
    "LinearQuantileTracker": ("pyconformal.trackers", "LinearQuantileTracker"),
    "RCI": ("pyconformal.trackers", "RCI"),
    "RollingOriginCP": ("pyconformal.trackers", "RollingOriginCP"),
    "SAOCP": ("pyconformal.trackers", "SAOCP"),
    "SFOGD": ("pyconformal.trackers", "SFOGD"),
    "ECI": ("pyconformal.trackers", "ECI"),
    "DDCI": ("pyconformal.trackers", "DDCI"),
    "UPOCP": ("pyconformal.trackers", "UPOCP"),
    "WangHyndmanACP": ("pyconformal.trackers", "WangHyndmanACP"),
    "WangHyndmanPID": ("pyconformal.trackers", "WangHyndmanPID"),
    "WangHyndmanSCP": ("pyconformal.trackers", "WangHyndmanSCP"),
    "WeightedQuantileConformal": ("pyconformal.trackers", "WeightedQuantileConformal"),
    "evaluation": ("pyconformal.evaluation", None),
    "point_models": ("pyconformal.point_models", None),
    "CrossVennAbers": ("pyconformal.venn_abers", "CrossVennAbers"),
    "VennAbers": ("pyconformal.venn_abers", "VennAbers"),
    "MultiQT": ("pyconformal.multiqt", "MultiQT"),
    "QuantileResult": ("pyconformal.multiqt", "QuantileResult"),
    "PanelPredictiveSystem": ("pyconformal.panel", "PanelPredictiveSystem"),
    "PanelResult": ("pyconformal.panel", "PanelResult"),
    "WeightedTQA": ("pyconformal.panel", "WeightedTQA"),
    "ConformalRiskControl": ("pyconformal.risk", "ConformalRiskControl"),
    "LearnThenTest": ("pyconformal.risk", "LearnThenTest"),
    "ConformalObjectDetector": ("pyconformal.detection", "ConformalObjectDetector"),
    "ConformalAnomalyDetector": ("pyconformal.anomaly", "ConformalAnomalyDetector"),
    "ConformalMartingale": ("pyconformal.anomaly", "ConformalMartingale"),
    "MartingaleResult": ("pyconformal.anomaly", "MartingaleResult"),
    "ClusteredConformalClassifier": ("pyconformal.clustered", "ClusteredConformalClassifier"),
    "LocalizedConformalRegressor": ("pyconformal.localized", "LocalizedConformalRegressor"),
    "ConformalSelector": ("pyconformal.selection", "ConformalSelector"),
    "ConformalSurvivalRegressor": ("pyconformal.survival", "ConformalSurvivalRegressor"),
    "kaplan_meier": ("pyconformal.survival", "kaplan_meier"),
    "LabelShiftConformalClassifier": ("pyconformal.label_shift", "LabelShiftConformalClassifier"),
    "estimate_label_shift_weights": ("pyconformal.label_shift", "estimate_label_shift_weights"),
    "CopulaConformalRegressor": ("pyconformal.multivariate", "CopulaConformalRegressor"),
    "EllipsoidalConformalRegressor": ("pyconformal.multivariate", "EllipsoidalConformalRegressor"),
    "ConditionalConformalRegressor": ("pyconformal.conditional", "ConditionalConformalRegressor"),
    "ConformalEPredictor": ("pyconformal.evalues", "ConformalEPredictor"),
    "ConformalDecisionControl": ("pyconformal.decision", "ConformalDecisionControl"),
    "DecisionResult": ("pyconformal.decision", "DecisionResult"),
    "ConformalITE": ("pyconformal.causal", "ConformalITE"),
    "ConformalSensitivityITE": ("pyconformal.causal", "ConformalSensitivityITE"),
    "Sieve2SLS": ("pyconformal.causal", "Sieve2SLS"),
    "ConformalIVRegressor": ("pyconformal.causal", "ConformalIVRegressor"),
    "ConformalIVParameter": ("pyconformal.causal", "ConformalIVParameter"),
    "IVParameterResult": ("pyconformal.causal", "IVParameterResult"),
    "ConformalSyntheticControl": ("pyconformal.causal", "ConformalSyntheticControl"),
    "SyntheticControlResult": ("pyconformal.causal", "SyntheticControlResult"),
    "ConformalLanguageFilter": ("pyconformal.llm", "ConformalLanguageFilter"),
    "CalibratedExplainer": ("pyconformal.explanations", "CalibratedExplainer"),
    "CalibratedExplanation": ("pyconformal.explanations", "CalibratedExplanation"),
    "BinaryEntropyDiscretizer": ("pyconformal.explanations", "BinaryEntropyDiscretizer"),
    "EntropyDiscretizer": ("pyconformal.explanations", "EntropyDiscretizer"),
    "BinaryRegressorDiscretizer": ("pyconformal.explanations", "BinaryRegressorDiscretizer"),
    "RegressorDiscretizer": ("pyconformal.explanations", "RegressorDiscretizer"),
    "GraphConformalClassifier": ("pyconformal.graph", "GraphConformalClassifier"),
    "FullConformalRegressor": ("pyconformal.full", "FullConformalRegressor"),
    "OnlineMultiQuantileConformalRegressor": ("pyconformal.dynamq", "OnlineMultiQuantileConformalRegressor"),
    "DynaMQCQR": ("pyconformal.dynamq", "DynaMQCQR"),
    "QuantileBoostMondrianRegressor": ("pyconformal.conditional", "QuantileBoostMondrianRegressor"),
    "RelevanceWeightedLocalizedRegressor": ("pyconformal.conditional", "RelevanceWeightedLocalizedRegressor"),
    "ConformalAutoETS": ("pyconformal.ets", "ConformalAutoETS"),
    "ConformalSES": ("pyconformal.ets", "ConformalSES"),
    "ConformalHolt": ("pyconformal.ets", "ConformalHolt"),
    "ConformalDampedHolt": ("pyconformal.ets", "ConformalDampedHolt"),
    "ConformalHoltWinters": ("pyconformal.ets", "ConformalHoltWinters"),
    "ConformalMultHoltWinters": ("pyconformal.ets", "ConformalMultHoltWinters"),
    "ConformalSTLF": ("pyconformal.ets", "ConformalSTLF"),
    "ConformalMSTL": ("pyconformal.ets", "ConformalMSTL"),
    "ConformalTheta": ("pyconformal.ets", "ConformalTheta"),
    "ConformalTBATS": ("pyconformal.ets", "ConformalTBATS"),
    "ConformalTSB": ("pyconformal.ets", "ConformalTSB"),
    "ForecastResult": ("pyconformal.ets", "ForecastResult"),
    "ConformalAutoARIMA": ("pyconformal.auto", "ConformalAutoARIMA"),
    "ConformalAutoTheta": ("pyconformal.auto", "ConformalAutoTheta"),
    "ConformalAutoMFLES": ("pyconformal.auto", "ConformalAutoMFLES"),
    "ConformalAutoTBATS": ("pyconformal.auto", "ConformalAutoTBATS"),
    "ConformalAutoForecast": ("pyconformal.auto", "ConformalAutoForecast"),
    "ConformalCrostonClassic": ("pyconformal.intermittent", "ConformalCrostonClassic"),
    "ConformalCrostonOptimized": ("pyconformal.intermittent", "ConformalCrostonOptimized"),
    "ConformalCrostonSBA": ("pyconformal.intermittent", "ConformalCrostonSBA"),
    "ConformalADIDA": ("pyconformal.intermittent", "ConformalADIDA"),
    "ConformalIMAPA": ("pyconformal.intermittent", "ConformalIMAPA"),
    "ConformalAutoIntermittent": ("pyconformal.intermittent", "ConformalAutoIntermittent"),
    "ConformalNBEATS": ("pyconformal.nbeats", "ConformalNBEATS"),
    "ConformalNBEATSConfig": ("pyconformal.nbeats", "ConformalNBEATSConfig"),
    "ConformalNHITS": ("pyconformal.nbeats", "ConformalNHITS"),
    "ConformalNHITSConfig": ("pyconformal.nbeats", "ConformalNHITSConfig"),
    "ConformalMSSA": ("pyconformal.mssa", "ConformalMSSA"),
    "ConformalSSA": ("pyconformal.mssa", "ConformalSSA"),
    "MSSAForecastResult": ("pyconformal.mssa", "MSSAForecastResult"),
    "MSSAImputeResult": ("pyconformal.mssa", "MSSAImputeResult"),
}

if TYPE_CHECKING:
    from pyconformal import ab, statsmodels
    from pyconformal.ab import (
        ABTestResult,
        ConformalAB,
        SRMResult,
        SequentialABResult,
        SequentialConformalAB,
        check_srm,
    )
    from pyconformal.statsmodels import (
        ConformalOLS,
        ConformalRidge,
        ConformalLasso,
        ConformalElasticNet,
    )
    from pyconformal import evaluation, point_models
    from pyconformal._quantile import conformal_quantile
    from pyconformal.booster import QuantileBooster
    from pyconformal.classification import SplitConformalClassifier
    from pyconformal.cross import CrossConformalRegressor
    from pyconformal.csp import (
        CSP,
        CSPAuto,
        CSPForecaster,
        CSPPlus,
        CSPResult,
        CSPUltra,
        ConformalSeasonalPool,
        PredictionInterval,
    )
    from pyconformal.distribution import (
        ConformalDistributionRegressor,
        cosine_cdf,
        cosine_coefficients,
        cosine_density,
    )
    from pyconformal.ensemble import KOWCPI, SPCI, EnbPI, EnsembleResult
    from pyconformal.forest import QuantileForest
    from pyconformal.mstl import mstl, stl
    from pyconformal.multiqt import MultiQT, QuantileResult
    from pyconformal.multistep import AcMCP, MultiStepResult, MultiStepSplitConformal
    from pyconformal.nwquantile import NadarayaWatsonQuantile
    from pyconformal.online import (
        ACIResult,
        AdaptiveConformalInference,
        AgACI,
        ConformalPID,
        DtACI,
        NonexchangeableConformal,
    )
    from pyconformal.online_quantile import (
        HQRWACI,
        AdaptiveEnbCQR,
        EnCQR,
        EnsCQR,
        QuantileRegressionInterval,
    )
    from pyconformal.panel import PanelPredictiveSystem, PanelResult, WeightedTQA
    from pyconformal.predictive import ConformalPredictiveSystem
    from pyconformal.quantile import (
        ConformalInterquantileRegressor,
        ConformalizedQuantileRegressor,
        ConformalThresholdedIntervals,
    )
    from pyconformal.regimes import CPTC, MarkovSwitchingAR
    from pyconformal.regression import SplitConformalRegressor
    from pyconformal.reservoir import ResCP
    from pyconformal.residual_quantile import CQACP
    from pyconformal.scores import APS, LAC, RAPS, SAPS, SOCOP
    from pyconformal.trackers import (
        ACIBet,
        BCACI,
        BellmanCI,
        DDCI,
        DecayOCP,
        DriftOCP,
        ECI,
        LinearQuantileTracker,
        RCI,
        RollingOriginCP,
        SAOCP,
        SFOGD,
        UPOCP,
        WangHyndmanACP,
        WangHyndmanPID,
        WangHyndmanSCP,
        WeightedQuantileConformal,
    )
    from pyconformal.univariate import (
        CPTSD,
        LaplaceSkater,
        MarginalInterval,
        NaiveDiffInterval,
        NaiveInterval,
        SeasonalNaiveInterval,
        UnivariateResult,
    )
    from pyconformal.venn_abers import CrossVennAbers, VennAbers
    from pyconformal.risk import ConformalRiskControl, LearnThenTest
    from pyconformal.detection import ConformalObjectDetector
    from pyconformal.anomaly import ConformalAnomalyDetector, ConformalMartingale, MartingaleResult
    from pyconformal.clustered import ClusteredConformalClassifier
    from pyconformal.localized import LocalizedConformalRegressor
    from pyconformal.selection import ConformalSelector
    from pyconformal.survival import ConformalSurvivalRegressor, kaplan_meier
    from pyconformal.label_shift import LabelShiftConformalClassifier, estimate_label_shift_weights
    from pyconformal.multivariate import CopulaConformalRegressor, EllipsoidalConformalRegressor
    from pyconformal.conditional import ConditionalConformalRegressor
    from pyconformal.evalues import ConformalEPredictor
    from pyconformal.decision import ConformalDecisionControl, DecisionResult
    from pyconformal.causal import (
        ConformalITE,
        ConformalIVParameter,
        ConformalIVRegressor,
        ConformalSensitivityITE,
        ConformalSyntheticControl,
        IVParameterResult,
        Sieve2SLS,
        SyntheticControlResult,
    )
    from pyconformal.llm import ConformalLanguageFilter
    from pyconformal.quantile import ConformalizedMultiQuantileRegressor
    from pyconformal.explanations import (
        BinaryEntropyDiscretizer,
        BinaryRegressorDiscretizer,
        CalibratedExplainer,
        CalibratedExplanation,
        EntropyDiscretizer,
        RegressorDiscretizer,
    )
    from pyconformal.graph import GraphConformalClassifier
    from pyconformal.full import FullConformalRegressor
    from pyconformal.dynamq import DynaMQCQR, OnlineMultiQuantileConformalRegressor
    from pyconformal.conditional import QuantileBoostMondrianRegressor, RelevanceWeightedLocalizedRegressor
    from pyconformal.ets import (
        ConformalAutoETS,
        ConformalDampedHolt,
        ConformalHolt,
        ConformalHoltWinters,
        ConformalMultHoltWinters,
        ConformalSES,
        ConformalSTLF,
        ConformalMSTL,
        ConformalTBATS,
        ConformalTheta,
        ConformalTSB,
        ForecastResult,
    )
    from pyconformal.auto import (
        ConformalAutoARIMA,
        ConformalAutoForecast,
        ConformalAutoMFLES,
        ConformalAutoTBATS,
        ConformalAutoTheta,
    )
    from pyconformal.intermittent import (
        ConformalADIDA,
        ConformalAutoIntermittent,
        ConformalCrostonClassic,
        ConformalCrostonOptimized,
        ConformalCrostonSBA,
        ConformalIMAPA,
    )
    from pyconformal.nbeats import (
        ConformalNBEATS,
        ConformalNBEATSConfig,
        ConformalNHITS,
        ConformalNHITSConfig,
    )

__all__ = [
    "statsmodels",
    "ab",
    "ConformalAB",
    "ABTestResult",
    "SequentialConformalAB",
    "SequentialABResult",
    "SRMResult",
    "check_srm",
    "ConformalOLS",
    "ConformalRidge",
    "ConformalLasso",
    "ConformalElasticNet",
    "WeightedTQA",
    "MultiQT",
    "QuantileResult",
    "PanelPredictiveSystem",
    "PanelResult",
    "APS",
    "AcMCP",
    "AgACI",
    "ConformalPID",
    "LAC",
    "RAPS",
    "SAPS",
    "SOCOP",
    "SPCI",
    "KOWCPI",
    "NadarayaWatsonQuantile",
    "ResCP",
    "CQACP",
    "CPTC",
    "MarkovSwitchingAR",
    "AdaptiveEnbCQR",
    "EnCQR",
    "EnsCQR",
    "HQRWACI",
    "QuantileRegressionInterval",
    "CPTSD",
    "LaplaceSkater",
    "NaiveDiffInterval",
    "NaiveInterval",
    "MarginalInterval",
    "SeasonalNaiveInterval",
    "UnivariateResult",
    "ACIResult",
    "AdaptiveConformalInference",
    "CSPResult",
    "CSPAuto",
    "CSPForecaster",
    "CSP",
    "CSPPlus",
    "CSPUltra",
    "PredictionInterval",
    "DtACI",
    "EnbPI",
    "EnsembleResult",
    "CrossConformalRegressor",
    "CrossVennAbers",
    "ConformalInterquantileRegressor",
    "ConformalPredictiveSystem",
    "ConformalThresholdedIntervals",
    "ConformalizedQuantileRegressor",
    "ConformalSeasonalPool",
    "MultiStepResult",
    "MultiStepSplitConformal",
    "NonexchangeableConformal",
    "QuantileForest",
    "SplitConformalClassifier",
    "SplitConformalRegressor",
    "VennAbers",
    "conformal_quantile",
    "mstl",
    "stl",
    "QuantileBooster",
    "ConformalDistributionRegressor",
    "cosine_coefficients",
    "cosine_cdf",
    "cosine_density",
    "ACIBet",
    "BCACI",
    "BellmanCI",
    "DecayOCP",
    "DriftOCP",
    "LinearQuantileTracker",
    "RCI",
    "RollingOriginCP",
    "SAOCP",
    "SFOGD",
    "ECI",
    "DDCI",
    "UPOCP",
    "WangHyndmanACP",
    "WangHyndmanSCP",
    "WangHyndmanPID",
    "WeightedQuantileConformal",
    "evaluation",
    "point_models",
    "ConformalRiskControl",
    "LearnThenTest",
    "ConformalObjectDetector",
    "ConformalAnomalyDetector",
    "ConformalMartingale",
    "MartingaleResult",
    "ClusteredConformalClassifier",
    "LocalizedConformalRegressor",
    "ConformalSelector",
    "ConformalSurvivalRegressor",
    "kaplan_meier",
    "LabelShiftConformalClassifier",
    "estimate_label_shift_weights",
    "CopulaConformalRegressor",
    "EllipsoidalConformalRegressor",
    "ConditionalConformalRegressor",
    "ConformalEPredictor",
    "ConformalDecisionControl",
    "DecisionResult",
    "ConformalITE",
    "ConformalSensitivityITE",
    "Sieve2SLS",
    "ConformalIVRegressor",
    "ConformalIVParameter",
    "IVParameterResult",
    "ConformalSyntheticControl",
    "SyntheticControlResult",
    "ConformalLanguageFilter",
    "ConformalizedMultiQuantileRegressor",
    "CalibratedExplainer",
    "CalibratedExplanation",
    "BinaryEntropyDiscretizer",
    "EntropyDiscretizer",
    "BinaryRegressorDiscretizer",
    "RegressorDiscretizer",
    "GraphConformalClassifier",
    "FullConformalRegressor",
    "OnlineMultiQuantileConformalRegressor",
    "DynaMQCQR",
    "QuantileBoostMondrianRegressor",
    "RelevanceWeightedLocalizedRegressor",
    "ConformalAutoETS",
    "ConformalSES",
    "ConformalHolt",
    "ConformalDampedHolt",
    "ConformalHoltWinters",
    "ConformalMultHoltWinters",
    "ConformalSTLF",
    "ConformalMSTL",
    "ConformalTheta",
    "ConformalTBATS",
    "ConformalTSB",
    "ForecastResult",
    "ConformalAutoARIMA",
    "ConformalAutoTheta",
    "ConformalAutoMFLES",
    "ConformalAutoTBATS",
    "ConformalAutoForecast",
    "ConformalCrostonClassic",
    "ConformalCrostonOptimized",
    "ConformalCrostonSBA",
    "ConformalADIDA",
    "ConformalIMAPA",
    "ConformalAutoIntermittent",
    "ConformalNBEATS",
    "ConformalNBEATSConfig",
    "ConformalNHITS",
    "ConformalNHITSConfig",
    "ConformalMSSA",
    "ConformalSSA",
    "MSSAForecastResult",
    "MSSAImputeResult",
    "__version__",
]


class _Package(types.ModuleType):
    def __setattr__(self, name: str, value) -> None:
        target = _EXPORTS.get(name)
        if target is not None and target[1] is not None and isinstance(value, types.ModuleType):
            value = getattr(value, target[1])
        super().__setattr__(name, value)


def __getattr__(name: str):
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = target
    mod = importlib.import_module(mod_name)
    val = mod if attr is None else getattr(mod, attr)
    globals()[name] = val
    return val


def __dir__():
    return sorted(set(globals()) | set(__all__))


sys.modules[__name__].__class__ = _Package
