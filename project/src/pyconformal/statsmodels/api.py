"""Statistical models with familiar endog-first fits and explicit calibration."""
from . import families, tsa
from .formula import api as formula
from ._common import add_constant
from ._results import Calibrated, Influence, RegressionResults, WaldTestResult
from .linear import GLS, OLS, WLS
from .robust import RLM, QuantReg
from .glm import GLM, Logit, MNLogit, NegativeBinomial, Poisson, Probit, ZeroInflatedPoisson
from .panel import EventStudyDiD, EventStudyResults, PanelOLS, PanelResults
from .mixed import (
    Autoregressive,
    Exchangeable,
    GEE,
    GEEResults,
    Independence,
    MixedLM,
    MixedLMResults,
)
from .ts_econ import GARCH, GARCHResults, VAR, VARResults, adfuller, kpss
from .discrete_extra import (
    CoxPH,
    CoxPHResults,
    OrderedModel,
    OrderedResults,
    Tobit,
    TobitResults,
)
from ._ols import ConformalOLS, OLSResult
from ._elasticnet import ConformalElasticNet, ConformalLasso, ConformalRidge, ElasticNetResult

PHReg = CoxPH

__all__ = [
    "OLS", "RLM", "QuantReg", "WLS", "GLS",
    "GLM", "Logit", "Probit", "Poisson", "NegativeBinomial", "ZeroInflatedPoisson", "MNLogit",
    "PanelOLS", "PanelResults", "EventStudyDiD", "EventStudyResults",
    "MixedLM", "MixedLMResults", "GEE", "GEEResults",
    "Independence", "Exchangeable", "Autoregressive",
    "VAR", "VARResults", "GARCH", "GARCHResults", "adfuller", "kpss",
    "OrderedModel", "OrderedResults", "CoxPH", "PHReg", "CoxPHResults", "Tobit", "TobitResults",
    "add_constant", "families", "tsa", "formula",
    "Calibrated", "RegressionResults", "Influence", "WaldTestResult",
    "ConformalOLS", "OLSResult", "ConformalRidge", "ConformalLasso",
    "ConformalElasticNet", "ElasticNetResult",
]
