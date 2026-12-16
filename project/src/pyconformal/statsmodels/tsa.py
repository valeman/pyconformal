"""Forecasting models with the native fit(series).forecast(h) API."""
from importlib import import_module

_GROUPS = {
    "auto": ("ConformalAutoARIMA", "ConformalAutoMFLES", "ConformalAutoTBATS",
             "ConformalAutoTheta", "ConformalAutoForecast"),
    "ets": ("ConformalAutoETS", "ConformalSES", "ConformalHolt", "ConformalDampedHolt",
            "ConformalHoltWinters", "ConformalMultHoltWinters", "ConformalSTLF",
            "ConformalMSTL", "ConformalTheta", "ConformalTBATS", "ConformalTSB"),
    "intermittent": ("ConformalCrostonClassic", "ConformalCrostonOptimized",
                     "ConformalCrostonSBA", "ConformalADIDA", "ConformalIMAPA",
                     "ConformalAutoIntermittent"),
    "csp": ("CSP", "CSPPlus", "CSPUltra", "CSPForecaster"),
}
_MODULES = {cls: module for module, classes in _GROUPS.items() for cls in classes}
__all__ = list(_MODULES)


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(name)
    package = __package__.rpartition(".")[0] or f"{__package__}._forecast"
    obj = getattr(import_module(f"{package}.{_MODULES[name]}"), name)
    globals()[name] = obj
    return obj
