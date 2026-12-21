"""Distribution-free A/B testing with cross-fitted CUPAC, anytime-valid CS, and SRM."""

from ._core import ABTestResult, ConformalAB, SequentialABResult, SequentialConformalAB
from ._kernels import NUMBA_AVAILABLE
from ._srm import SRMResult, check_srm

__all__ = [
    "NUMBA_AVAILABLE",
    "ConformalAB",
    "ABTestResult",
    "SequentialConformalAB",
    "SequentialABResult",
    "SRMResult",
    "check_srm",
]
