"""Statistical models with familiar endog-first fits and explicit calibration."""
from . import diagnostics, families, tsa
from .formula import api as formula
from ._common import add_constant
from ._results import Calibrated, Influence, RegressionResults, WaldTestResult
from .linear import GLS, OLS, WLS
from .robust import RLM, QuantReg
from .glm import GLM, Logit, MNLogit, NegativeBinomial, Poisson, Probit, ZeroInflatedPoisson
from .panel import (
    BetweenOLS,
    BetweenResults,
    EventStudyDiD,
    EventStudyResults,
    PanelOLS,
    PanelResults,
    RandomEffects,
    RandomEffectsResults,
)
from .iv import IV2SLS, IVCalibrated, IVResults, LIML
from .diagnostics import (
    DiagnosticResult,
    acorr_breusch_godfrey,
    acorr_ljungbox,
    bp_lm_panel_test,
    chow_test,
    condition_number,
    doornik_hansen,
    durbin_watson,
    hausman_test,
    het_arch,
    het_breuschpagan,
    het_white,
    jarque_bera,
    reset_ramsey,
    variance_inflation_factor,
)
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
from .vecm import (
    JohansenResult,
    VECM,
    VECMCalibrated,
    VECMResults,
    VECMSpreadCalibrated,
    coint_johansen,
)
from .volatility import (
    APARCH,
    EGARCH,
    GJRGARCH,
    VolatilityCalibrated,
    VolatilityResults,
)
from .model_selection import (
    ConformalMCS,
    ConformalModelSelector,
    ConformalSelectionResult,
    MCSResult,
    combine_conformal_intervals,
    interval_score,
    pinball_loss,
    select_vecm_rank,
    select_volatility_model,
)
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
    "IV2SLS", "LIML", "IVResults", "IVCalibrated",
    "PanelOLS", "PanelResults", "RandomEffects", "RandomEffectsResults",
    "BetweenOLS", "BetweenResults", "EventStudyDiD", "EventStudyResults",
    "MixedLM", "MixedLMResults", "GEE", "GEEResults",
    "Independence", "Exchangeable", "Autoregressive",
    "VAR", "VARResults", "GARCH", "GARCHResults", "adfuller", "kpss",
    "coint_johansen", "JohansenResult", "VECM", "VECMResults", "VECMCalibrated", "VECMSpreadCalibrated",
    "GJRGARCH", "EGARCH", "APARCH", "VolatilityResults", "VolatilityCalibrated",
    "ConformalMCS", "MCSResult", "ConformalModelSelector", "ConformalSelectionResult",
    "combine_conformal_intervals", "interval_score", "pinball_loss",
    "select_volatility_model", "select_vecm_rank",
    "OrderedModel", "OrderedResults", "CoxPH", "PHReg", "CoxPHResults", "Tobit", "TobitResults",
    "diagnostics", "DiagnosticResult",
    "het_breuschpagan", "het_white", "het_arch",
    "durbin_watson", "acorr_breusch_godfrey", "acorr_ljungbox",
    "reset_ramsey", "chow_test", "jarque_bera", "doornik_hansen",
    "variance_inflation_factor", "condition_number",
    "hausman_test", "bp_lm_panel_test",
    "add_constant", "families", "tsa", "formula",
    "Calibrated", "RegressionResults", "Influence", "WaldTestResult",
    "ConformalOLS", "OLSResult", "ConformalRidge", "ConformalLasso",
    "ConformalElasticNet", "ElasticNetResult",
]
