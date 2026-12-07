"""Shared plumbing: every method works from model outputs, or from a model.

* Without an estimator, methods take the model's outputs by keyword
  (``y_pred=``, ``proba=`` or ``scores=``).
* With an estimator, methods take ``X`` and call the model themselves.

Either way the same code does the conformal part.
"""

from __future__ import annotations

import inspect

import numpy as np

from pyconformal._quantile import _check_alpha


def _rows(fit_params, idx, n):
    """Fit parameters for a subset or resample of the rows: arrays with one
    entry per training row (such as ``sample_weight``) follow ``idx``;
    everything else is passed unchanged."""
    out = {}
    for k, v in fit_params.items():
        if hasattr(v, "__len__") and not isinstance(v, (str, bytes, dict)):
            a = np.asarray(v)
            if a.ndim >= 1 and a.shape[0] == n:
                out[k] = a[idx]
                continue
        out[k] = v
    return out


class _Conformal:
    _model_method = "predict"  # what to call on the estimator
    _given = "y_pred"  # keyword that carries model outputs
    # attributes that hold the calibration; cleared when the model is refitted
    _calibration_attrs: tuple = ("calibration_scores_",)

    estimator = None

    def _forget_calibration(self):
        for a in self._calibration_attrs:
            if hasattr(self, a):
                setattr(self, a, None)
        if hasattr(self, "_explainer_"):
            self._explainer_ = None

    def fit(self, X, y, **fit_params):
        """Train the underlying model on the proper training set. Skip this
        when the model is already trained."""
        if self.estimator is None:
            raise TypeError(
                "fit() trains the underlying model, and no estimator was given. "
                "With model outputs, go straight to calibrate()."
            )
        self.estimator.fit(X, y, **fit_params)
        # a new model makes the old calibration invalid: calibrate again
        self._forget_calibration()
        return self

    def _output(self, X, given):
        """Model outputs, from the keyword or by calling the estimator."""
        name = self._given
        if given is not None:
            if X is not None:
                raise TypeError(f"Pass X or {name}=, not both.")
            return np.asarray(given, dtype=float)
        if X is None:
            raise TypeError(f"Pass X (with an estimator) or {name}= (model outputs).")
        if self.estimator is None:
            raise TypeError(
                "No estimator was given, so the first argument cannot be X. "
                f"Pass the model's outputs by keyword: {name}=..."
            )
        return np.asarray(getattr(self.estimator, self._model_method)(X), dtype=float)

    def _alphas(self, alpha):
        """(list of levels, whether a single number was asked for)."""
        if alpha is None:
            return [self.alpha], True
        if np.isscalar(alpha):
            return [_check_alpha(alpha)], True
        return [_check_alpha(a) for a in alpha], False

    # scikit-learn conventions, without depending on scikit-learn
    def get_params(self, deep: bool = False):
        names = [p for p in inspect.signature(type(self).__init__).parameters if p != "self"]
        return {n: getattr(self, n) for n in names}

    def set_params(self, **params):
        """Change parameters. They are checked by building a new object
        first, so a bad value leaves this one unchanged. Changing only
        ``alpha`` keeps the calibration; any other change clears it."""
        valid = self.get_params()
        for k in params:
            if k not in valid:
                raise ValueError(f"Unknown parameter {k!r} for {type(self).__name__}.")
        fresh = type(self)(**{**valid, **params})
        if set(params) <= {"alpha"}:
            self.alpha = fresh.alpha
            return self
        self.__dict__.clear()
        self.__dict__.update(fresh.__dict__)
        return self

    def explain(
        self,
        X,
        *,
        X_cal=None,
        y_cal=None,
        kind: str = "factual",
        groups=None,
        alpha: float | None = None,
        threshold: float | None = None,
        ensured: bool = False,
        **explainer_kwargs,
    ):
        """Opt-in Calibrated Explanations layer available on any estimator-backed
        ``pyconformal`` model (zero cost when unused).

        When called on an already-calibrated :class:`pyconformal.VennAbers` or
        :class:`pyconformal.ConformalPredictiveSystem`, reuses ``self`` directly
        as the calibrator. Pass ``X_cal`` and ``y_cal`` on the first call (the
        fitted explainer is cached until ``fit()`` resets calibration).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test instances to explain.
        X_cal, y_cal : array-like, optional
            Calibration features and targets used to fit the supervised
            discretizers (and calibrator if ``self`` is not already a
            ``VennAbers`` or ``ConformalPredictiveSystem``). Required on the
            first call unless previously cached.
        kind : {"factual", "alternative", "fast"}, default="factual"
            Explanation style to generate.
        groups : array-like or None, default=None
            Optional Mondrian subgroup labels.
        alpha : float or None, default=None
            Optional miscoverage level for regression intervals.
        threshold : float or None, default=None
            Optional threshold for probabilistic regression ``P(Y <= threshold | X)``.
        ensured : bool, default=False
            For ``kind="alternative"``, keep only ensured counterfactuals.
        **explainer_kwargs
            Forwarded to :class:`pyconformal.CalibratedExplainer` when building
            the explainer (e.g. ``feature_names``, ``categorical_features``,
            ``difficulty="knn"``).
        """
        from pyconformal.explanations import CalibratedExplainer
        from pyconformal.predictive import ConformalPredictiveSystem
        from pyconformal.venn_abers import VennAbers

        if kind not in ("factual", "alternative", "fast"):
            raise ValueError("kind must be 'factual', 'alternative', or 'fast'.")
        if self.estimator is None:
            raise TypeError(
                "explain() requires an underlying estimator to evaluate feature perturbations."
            )

        cached = getattr(self, "_explainer_", None)
        if cached is None or X_cal is not None or y_cal is not None or explainer_kwargs:
            if X_cal is None or y_cal is None:
                raise TypeError("Pass X_cal= and y_cal= on the first call to explain().")
            reuse_cal = None
            if isinstance(self, VennAbers) and getattr(self, "calibrator_", None) is not None:
                reuse_cal = self
            elif isinstance(self, ConformalPredictiveSystem) and getattr(self, "_groups", None) is not None and threshold is None:
                reuse_cal = self
            eff_alpha = getattr(self, "alpha", 0.1) if alpha is None else alpha
            if not np.isscalar(eff_alpha):
                eff_alpha = float(np.asarray(eff_alpha).ravel()[0])
            exp = CalibratedExplainer(
                self.estimator,
                alpha=eff_alpha,
                threshold=threshold,
                **explainer_kwargs,
            ).calibrate(X_cal, y_cal, groups=groups, calibrator=reuse_cal)
            self._explainer_ = exp
            cached = exp

        if kind == "factual":
            return cached.explain_factual(X, alpha=alpha, threshold=threshold, groups=groups)
        if kind == "alternative":
            return cached.explore_alternatives(
                X, alpha=alpha, threshold=threshold, groups=groups, ensured=ensured
            )
        return cached.explain_fast(X, alpha=alpha, groups=groups)
