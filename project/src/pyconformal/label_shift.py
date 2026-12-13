"""Conformal classification under label shift (Podkopaev and Ramdas, UAI 2021).

When the class prior distribution ``P_test(Y)`` shifts at deployment while
``P(X | Y)`` stays unchanged, standard split conformal classification loses
coverage. ``LabelShiftConformalClassifier`` reweights calibration scores by
class likelihood ratios ``w_k = P_test(Y = k) / P_cal(Y = k)`` — either
supplied directly or estimated from unlabeled test probabilities via Maximum
Likelihood Label Shift (MLLS, Alexandari et al. 2020) — and applies the exact
weighted conformal quantile per candidate class.
"""

from __future__ import annotations

import math

import numpy as np

from pyconformal._base import _Conformal
from pyconformal._quantile import _check_alpha, conformal_quantile
from pyconformal.scores import get_score

__all__ = ["LabelShiftConformalClassifier", "estimate_label_shift_weights"]


def estimate_label_shift_weights(
    proba_test: np.ndarray,
    prior_cal: np.ndarray,
    *,
    max_iter: int = 200,
    tol: float = 1e-7,
) -> np.ndarray:
    """Estimate class importance weights ``w_k = P_test(Y=k) / P_cal(Y=k)``
    from unlabeled test probabilities via the EM Maximum Likelihood Label
    Shift (MLLS) algorithm (Saerens et al., 2002; Alexandari et al., 2020).

    Parameters
    ----------
    proba_test : array-like of shape (m, K)
        Classifier posterior probabilities on unlabeled test data.
    prior_cal : array-like of shape (K,)
        Empirical class prior probabilities on the calibration/source set.
    max_iter : int, default=200
    tol : float, default=1e-7

    Returns
    -------
    weights : ndarray of shape (K,)
        Non-negative importance ratios ``q_k / p_k`` (with ``0`` for classes
        absent in calibration).
    """
    P = np.asarray(proba_test, dtype=float)
    p_src = np.asarray(prior_cal, dtype=float).ravel()
    if P.ndim != 2 or P.shape[0] == 0 or P.shape[1] != p_src.size:
        raise ValueError("proba_test must have shape (m, K) matching prior_cal length K.")
    if not (np.all(np.isfinite(P)) and np.all(np.isfinite(p_src))):
        raise ValueError("proba_test and prior_cal must be finite.")
    p_safe = np.maximum(p_src, 1e-12)
    q = p_safe / p_safe.sum()
    P_clip = np.ascontiguousarray(np.clip(P, 1e-12, 1.0))
    inv_m = 1.0 / float(P_clip.shape[0])
    for _ in range(int(max_iter)):
        ratios = q / p_safe
        denom = P_clip @ ratios
        inv_denom = 1.0 / np.maximum(denom, 1e-15)
        q_new = (ratios * inv_m) * (P_clip.T @ inv_denom)
        if float(np.max(np.abs(q_new - q))) < tol:
            q = q_new
            break
        q = q_new
    w = np.where(p_src > 0.0, q / p_safe, 0.0)
    return w


class LabelShiftConformalClassifier(_Conformal):
    """Weighted split conformal classification under label shift
    (Podkopaev and Ramdas, UAI 2021).

    Under label shift (``P_test(X | Y) = P_cal(X | Y)`` while ``P_test(Y) != P_cal(Y)``),
    each calibration example ``(X_i, Y_i)`` carries importance weight
    ``w(Y_i) = P_test(Y_i) / P_cal(Y_i)``. For a test input ``x``, a candidate
    class ``y`` enters the prediction set if its score ``s(x, y)`` is at most
    the weighted conformal quantile of the calibration scores augmented with
    weight ``w(y)`` at ``+inf``.

    When ``class_weights`` are exact, this guarantees exact finite-sample
    coverage ``>= 1 - alpha`` on the shifted test distribution. When test
    priors are unknown, ``class_weights="mlls"`` (the default) estimates them
    directly from the unlabeled test probabilities via Maximum Likelihood
    Label Shift (EM).

    Parameters
    ----------
    estimator : object or None, default=None
        Optional classifier with ``predict_proba`` and ``classes_``.
    alpha : float, default=0.1
        Default miscoverage level; 0.1 gives 90% prediction sets.
    score : {"lac", "aps", "raps", "saps"} or score object, default="lac"
        Classification nonconformity score.
    class_weights : array-like of shape (K,) or "mlls", default="mlls"
        Either explicit importance ratios ``P_test(Y=k) / P_cal(Y=k)``, or
        ``"mlls"`` to estimate them from unlabeled test probabilities at
        prediction time.
    random_state : int, np.random.Generator or None, default=None
        Seed for randomized classification scores.
    classes : array-like or None, default=None
        Explicit class labels for probability columns when ``estimator=None``.

    Reference
    ---------
    Podkopaev and Ramdas (2021). Distribution-free uncertainty quantification
    for classification under label shift. UAI 2021. arXiv:2103.03323.
    """

    _model_method = "predict_proba"
    _given = "proba"
    _calibration_attrs = ("calibration_scores_", "_cal_y", "_prior_cal", "_n_classes", "estimated_weights_")

    def __init__(
        self,
        estimator=None,
        alpha: float = 0.1,
        score="lac",
        class_weights="mlls",
        random_state=None,
        classes=None,
    ):
        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        self.score = score
        self._score = get_score(score)
        if isinstance(class_weights, str):
            if class_weights != "mlls":
                raise ValueError("class_weights must be 'mlls' or a non-negative 1-D array.")
            self.class_weights = "mlls"
            self._fixed_weights = None
        else:
            w = np.asarray(class_weights, dtype=float).ravel()
            if w.size == 0 or not np.all(np.isfinite(w)) or np.any(w < 0.0) or not np.any(w > 0.0):
                raise ValueError("class_weights must be finite, non-negative, and not all zero.")
            self.class_weights = class_weights
            self._fixed_weights = w
        self.random_state = random_state
        self.classes = classes
        self._rng = (
            random_state
            if isinstance(random_state, np.random.Generator)
            else np.random.default_rng(random_state)
        )
        self._n_classes = None
        self.calibration_scores_ = None
        self._cal_y = None
        self._prior_cal = None
        self.estimated_weights_ = None

    @property
    def classes_(self):
        if self.classes is not None:
            return np.asarray(self.classes)
        if self.estimator is not None:
            return np.asarray(self.estimator.classes_)
        if self._n_classes is None:
            raise RuntimeError("Call calibrate() first.")
        return np.arange(self._n_classes)

    def _proba(self, X, proba) -> np.ndarray:
        P = self._output(X, proba)
        if P.ndim != 2 or P.shape[0] == 0 or P.shape[1] < 2:
            raise ValueError("Probabilities must have shape (n_samples, n_classes) with n_classes >= 2.")
        if self._n_classes is not None and P.shape[1] != self._n_classes:
            raise ValueError(f"Expected {self._n_classes} probability columns; got {P.shape[1]}.")
        if not np.all(np.isfinite(P)) or P.min() < -1e-12 or P.max() > 1.0 + 1e-12:
            raise ValueError("Probabilities must be finite and between 0 and 1.")
        if np.max(np.abs(P.sum(axis=1) - 1.0)) > 1e-4:
            raise ValueError("Each row of probabilities must sum to 1 (within 1e-4).")
        return P

    def _encode(self, y, K: int) -> np.ndarray:
        yv = np.asarray(y).ravel()
        labels = (
            np.asarray(self.classes)
            if self.classes is not None
            else (np.asarray(self.estimator.classes_) if self.estimator is not None else np.arange(K))
        )
        if labels.shape[0] != K:
            raise ValueError("Number of classes does not match probability columns.")
        idx_map = {lbl: j for j, lbl in enumerate(labels.tolist())}
        out = np.empty(yv.shape[0], dtype=np.int64)
        for i, v in enumerate(yv.tolist()):
            if v not in idx_map:
                raise ValueError(f"Label {v!r} not in classes {labels.tolist()}.")
            out[i] = idx_map[v]
        return out

    def calibrate(self, X=None, y=None, *, proba=None):
        """Compute calibration nonconformity scores and empirical source class priors."""
        if y is None:
            raise TypeError("calibrate() needs the true labels y.")
        P = self._proba(X, proba)
        n, K = P.shape
        y_idx = self._encode(y, K)
        if y_idx.shape[0] != n:
            raise ValueError("Predictions and y have different lengths.")
        if self._fixed_weights is not None and self._fixed_weights.size != K:
            raise ValueError(f"class_weights has length {self._fixed_weights.size}, expected {K}.")

        rng = (
            self.random_state
            if isinstance(self.random_state, np.random.Generator)
            else np.random.default_rng(self.random_state)
        )
        u = rng.random(n) if self._score.randomized else None
        scores = self._score.label_scores(P, y_idx, u)
        order = np.argsort(scores, kind="mergesort")
        counts = np.bincount(y_idx, minlength=K).astype(float)

        self._n_classes = K
        self._rng = rng
        self.calibration_scores_ = scores[order]
        self._cal_y = y_idx[order]
        self._prior_cal = counts / float(n)
        return self

    def _class_thresholds(self, w: np.ndarray, alpha: float) -> np.ndarray:
        """Scale-invariant weighted conformal threshold for each candidate class ``k in 0..K-1``."""
        K = self._n_classes
        w_arr = np.asarray(w, dtype=float)
        w_max = float(np.max(w_arr))
        if w_max <= 0.0:
            return np.full(K, math.inf, dtype=float)
        # Dispatch equal-weight case directly to the exact unweighted split rank primitive
        if np.all(w_arr == w_arr[0]):
            q_eq = conformal_quantile(self.calibration_scores_, alpha)
            return np.full(K, q_eq, dtype=float)

        w_scaled = w_arr / w_max
        cal_w = w_scaled[self._cal_y]
        total_cal = float(cal_w.sum())
        if total_cal <= 0.0:
            return np.full(K, math.inf, dtype=float)
        cum = np.cumsum(cal_w / total_cal)
        out = np.empty(K, dtype=float)
        for k in range(K):
            wk_norm = float(w_scaled[k]) / total_cal
            rhs = (1.0 - alpha) * (1.0 + wk_norm) - 1e-15
            if rhs > 1.0:
                out[k] = math.inf
                continue
            pos = int(np.searchsorted(cum, rhs, side="left"))
            out[k] = math.inf if pos >= self.calibration_scores_.size else float(self.calibration_scores_[pos])
        return out

    def predict_set(self, X=None, *, proba=None, alpha=None, class_weights=None) -> np.ndarray:
        """Label-shift-adjusted prediction sets of shape ``(n, K)`` (or
        ``(n, K, A)`` for multiple alphas)."""
        if self.calibration_scores_ is None:
            raise RuntimeError("Call calibrate() before predict_set().")
        P = self._proba(X, proba)
        n, K = P.shape
        if class_weights is not None:
            w = np.asarray(class_weights, dtype=float).ravel()
            if w.size != K or not np.all(np.isfinite(w)) or np.any(w < 0.0) or not np.any(w > 0.0):
                raise ValueError(f"class_weights must be a non-negative finite array of length {K}.")
        elif self._fixed_weights is not None:
            w = self._fixed_weights
        else:
            w = estimate_label_shift_weights(P, self._prior_cal)
        self.estimated_weights_ = w.copy()

        u = self._rng.random(n) if self._score.randomized else None
        S = self._score.scores(P, u)
        alphas, single = self._alphas(alpha)
        outs = [S <= self._class_thresholds(w, a)[None, :] for a in alphas]
        if single:
            return outs[0]
        return np.stack(outs, axis=-1)

    def predict(self, X=None, *, proba=None) -> np.ndarray:
        """Top-1 predicted class label."""
        P = self._proba(X, proba)
        return self.classes_[np.argmax(P, axis=1)]
