"""Formulas over named columns, without importing or evaluating user expressions."""
import re
import numpy as np

from .. import glm as _glm
from .. import linear, robust
from .._common import array

_NAME = r"[a-zA-Z_]\w*"


def _column(data, name):
    try:
        v = np.asarray(data[name])
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"Expected column {name!r}") from exc
    if v.ndim != 1 or not v.size:
        raise ValueError(f"Column {name!r} must be a nonempty vector")
    return v


class _Design:
    def __init__(self, formula, data):
        if not isinstance(formula, str) or formula.count("~") != 1:
            raise ValueError("Expected response ~ predictors")
        self.response, rhs = (s.strip() for s in formula.split("~"))
        if not re.fullmatch(_NAME, self.response):
            raise ValueError("Expected one named response")
        rhs = re.sub(r"\s*-\s*1\s*$", " + 0", rhs)
        parts = [s.strip() for s in rhs.split("+")]
        self.intercept = "0" not in parts
        self.terms = []
        self.levels = {}
        self.names = ["Intercept"] if self.intercept else []
        for s in parts:
            if s in ("1", "0"):
                continue
            cat = re.fullmatch(rf"C\(\s*({_NAME})\s*\)", s)
            if cat:
                name = cat.group(1)
                if name == self.response:
                    raise ValueError("Response cannot be a predictor")
                if name in self.levels:
                    continue
                values = _column(data, name)
                self._check_category(values)
                levels = np.unique(values)
                start = int(self.intercept or bool(self.levels))
                self.levels[name] = levels
                for level in levels[start:]:
                    self.terms.append(("category", name, level))
                    self.names.append(f"{s}[{level}]")
                continue
            pair = re.fullmatch(rf"({_NAME})\s*([:*])\s*({_NAME})", s)
            if pair:
                u, op, v = pair.groups()
                if op == "*":
                    self._numeric(u)
                    self._numeric(v)
                self._numeric(u, v)
            elif re.fullmatch(_NAME, s):
                self._numeric(s)
            else:
                raise ValueError(f"Unsupported formula term {s!r}")
        if not self.names:
            raise ValueError("Formula must include at least one column")

    @staticmethod
    def _check_category(v):
        if v.dtype.kind in "iufb":
            if not np.all(np.isfinite(v)):
                raise ValueError("Missing category")
        elif v.dtype.kind not in "US" and not all(isinstance(x,str) for x in v):
            raise ValueError("Categorical values must be finite numbers or strings")

    def _numeric(self, *names):
        if self.response in names:
            raise ValueError("Response cannot be a predictor")
        term = ":".join(names)
        if term not in self.names:
            self.terms.append(("number", *names))
            self.names.append(term)

    def __call__(self, data):
        columns = []
        for name, levels in self.levels.items():
            v = _column(data, name)
            self._check_category(v)
            if not np.all(np.isin(v, levels)):
                raise ValueError(f"Unseen level in {name!r}")
        for kind, first, *other in self.terms:
            a = _column(data, first)
            if kind == "category":
                a = (a == other[0]).astype(float)
            else:
                a = array(a, first)
                if other:
                    b = array(_column(data, other[0]), other[0])
                    if len(a) != len(b):
                        raise ValueError("Mismatched column lengths")
                    a = a*b
            columns.append(a)
        if self.intercept:
            if columns:
                n = len(columns[0])
            elif hasattr(data, "keys"):
                keys = list(data.keys())
                if not keys:
                    raise ValueError("Intercept-only predictions need a column to count rows")
                n = len(_column(data, keys[0]))
            else:
                n = len(data)
            columns.insert(0, np.ones(n))
        return np.column_stack(columns)


def _model(cls, formula, data, **kwargs):
    design = _Design(formula, data)
    model = cls(_column(data, design.response), design(data), **kwargs)
    model.formula_design = design
    model.exog_names = list(design.names)
    return model


def ols(formula, data):
    return _model(linear.OLS, formula, data)


def wls(formula, data, weights=1.):
    return _model(linear.WLS, formula, data, weights=weights)


def gls(formula, data, sigma=None):
    return _model(linear.GLS, formula, data, sigma=sigma)


def glm(formula, data, family=None, *, offset=None, exposure=None):
    return _model(_glm.GLM, formula, data, family=family, offset=offset, exposure=exposure)


def logit(formula, data, *, offset=None):
    return _model(_glm.Logit, formula, data, offset=offset)


def probit(formula, data, *, offset=None):
    return _model(_glm.Probit, formula, data, offset=offset)


def poisson(formula, data, *, offset=None, exposure=None):
    return _model(_glm.Poisson, formula, data, offset=offset, exposure=exposure)


def negativebinomial(formula, data, *, offset=None, exposure=None):
    return _model(_glm.NegativeBinomial, formula, data, offset=offset, exposure=exposure)


def mnlogit(formula, data):
    return _model(_glm.MNLogit, formula, data)


def rlm(formula, data):
    return _model(robust.RLM, formula, data)


def quantreg(formula, data):
    return _model(robust.QuantReg, formula, data)
