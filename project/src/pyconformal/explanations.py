"""Calibrated Explanations: uncertainty-aware factual, alternative (counterfactual),
conjunctive, and fast local explanations built on Venn-Abers predictors and
Conformal Predictive Systems.

Implements the Calibrated Explanations framework (Löfström et al., *Expert
Systems with Applications* 2024; *Machine Learning* 2025; *Fast Calibrated
Explanations* 2025) with **NumPy as the only required dependency** (optional
Numba kernels for supervised discretization and perturbation aggregation),
reusing :class:`pyconformal.VennAbers`, :class:`pyconformal.ConformalPredictiveSystem`,
and :class:`pyconformal.point_models.KNeighbors` directly.

Key capabilities:

* **Classification (binary & multiclass):** calibrated probability intervals
  ``[p0, p1]`` from :class:`pyconformal.VennAbers`.
* **Regression:** calibrated median and prediction intervals from
  :class:`pyconformal.ConformalPredictiveSystem` (standard, normalized via
  k-NN difficulty, or Mondrian via ``groups=``).
* **Probabilistic threshold regression:** calibrated probability intervals for
  ``P(Y <= threshold | X)`` via Venn-Abers on threshold indicators.
* **Factual explanations (``explain_factual``):** depth-1 supervised split
  rules with signed feature weights **and** calibrated uncertainty intervals
  ``[weight_low, weight_high]``.
* **Alternative / counterfactual explanations (``explore_alternatives``):**
  multi-bin what-if rules with calibrated ``(prediction, low, high)`` and
  **ensured** filtering (rejecting out-of-distribution alternatives whose
  uncertainty interval is wider than the factual prediction).
* **Fast Calibrated Explanations (``explain_fast``):** shifts perturbations to
  a one-time calibration pass so test-time explanations require **zero** model
  perturbations.
* **Conjunctive rules (``add_conjunctions``):** pairwise feature interaction
  rules evaluated in a single batched model + calibrator pass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from pyconformal._base import _Conformal
from pyconformal._quantile import _check_alpha
from pyconformal.predictive import ConformalPredictiveSystem
from pyconformal.venn_abers import VennAbers, _merge

__all__ = [
    "CalibratedExplainer",
    "CalibratedExplanation",
    "BinaryEntropyDiscretizer",
    "EntropyDiscretizer",
    "BinaryRegressorDiscretizer",
    "RegressorDiscretizer",
]


# ------------------------------------------------------------------ Numba kernels


try:  # pragma: no cover - exercised when numba is installed
    from numba import njit

    @njit(cache=True)
    def _best_entropy_split_nb(x_sorted, y_sorted, n_classes, min_leaf):
        n = x_sorted.shape[0]
        if n < 2 * min_leaf:
            return math.nan, -1.0
        tot = np.zeros(n_classes, dtype=np.int64)
        for i in range(n):
            tot[y_sorted[i]] += 1
        # Base entropy * n
        base_ent = 0.0
        inv_n = 1.0 / float(n)
        for c in range(n_classes):
            if tot[c] > 0:
                p = tot[c] * inv_n
                base_ent -= p * math.log(p)

        left = np.zeros(n_classes, dtype=np.int64)
        best_gain = -1.0
        best_thr = math.nan
        for i in range(n - 1):
            c_i = y_sorted[i]
            left[c_i] += 1
            n_l = i + 1
            n_r = n - n_l
            if n_l < min_leaf:
                continue
            if n_r < min_leaf:
                break
            if x_sorted[i] == x_sorted[i + 1]:
                continue
            ent_l = 0.0
            ent_r = 0.0
            inv_l = 1.0 / float(n_l)
            inv_r = 1.0 / float(n_r)
            for c in range(n_classes):
                lc = left[c]
                rc = tot[c] - lc
                if lc > 0:
                    p = lc * inv_l
                    ent_l -= p * math.log(p)
                if rc > 0:
                    p = rc * inv_r
                    ent_r -= p * math.log(p)
            weighted = (n_l * ent_l + n_r * ent_r) * inv_n
            gain = base_ent - weighted
            if gain > best_gain:
                best_gain = gain
                best_thr = 0.5 * (x_sorted[i] + x_sorted[i + 1])
        return best_thr, best_gain

    @njit(cache=True)
    def _best_variance_split_nb(x_sorted, y_sorted, min_leaf):
        n = x_sorted.shape[0]
        if n < 2 * min_leaf:
            return math.nan, -1.0
        mean_y = 0.0
        for i in range(n):
            mean_y += y_sorted[i]
        mean_y /= float(n)
        tot_s = 0.0
        for i in range(n):
            tot_s += y_sorted[i] - mean_y

        left_s = 0.0
        best_score = -1.0
        best_thr = math.nan
        for i in range(n - 1):
            left_s += y_sorted[i] - mean_y
            n_l = i + 1
            n_r = n - n_l
            if n_l < min_leaf:
                continue
            if n_r < min_leaf:
                break
            if x_sorted[i] == x_sorted[i + 1]:
                continue
            right_s = tot_s - left_s
            # Variance reduction proportional to left_s^2 / n_l + right_s^2 / n_r
            score = (left_s * left_s) / float(n_l) + (right_s * right_s) / float(n_r)
            if score > best_score:
                best_score = score
                best_thr = 0.5 * (x_sorted[i] + x_sorted[i + 1])
        return best_thr, best_score

    _HAVE_NUMBA = True
except Exception:  # pragma: no cover - numpy-only fallback
    _HAVE_NUMBA = False


# --------------------------------------------------------- Supervised discretizers


def _best_entropy_split_np(x_sorted: np.ndarray, y_sorted: np.ndarray, n_classes: int, min_leaf: int) -> tuple[float, float]:
    n = x_sorted.shape[0]
    if n < 2 * min_leaf:
        return math.nan, -1.0
    valid = np.flatnonzero(x_sorted[:-1] != x_sorted[1:])
    valid = valid[(valid + 1 >= min_leaf) & (n - (valid + 1) >= min_leaf)]
    if valid.size == 0:
        return math.nan, -1.0
    one_hot = np.zeros((n, n_classes), dtype=np.float64)
    one_hot[np.arange(n), y_sorted] = 1.0
    cum = np.cumsum(one_hot, axis=0)
    tot = cum[-1]
    p_tot = tot / float(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        base_ent = -float(np.sum(np.where(p_tot > 0, p_tot * np.log(p_tot), 0.0)))
        left = cum[valid]
        right = tot[None, :] - left
        n_l = (valid + 1).astype(np.float64)[:, None]
        n_r = (n - (valid + 1)).astype(np.float64)[:, None]
        p_l = left / n_l
        p_r = right / n_r
        ent_l = -np.sum(np.where(p_l > 0, p_l * np.log(p_l), 0.0), axis=1)
        ent_r = -np.sum(np.where(p_r > 0, p_r * np.log(p_r), 0.0), axis=1)
    gain = base_ent - (n_l[:, 0] * ent_l + n_r[:, 0] * ent_r) / float(n)
    j = int(np.argmax(gain))
    idx = int(valid[j])
    return 0.5 * float(x_sorted[idx] + x_sorted[idx + 1]), float(gain[j])


def _best_variance_split_np(x_sorted: np.ndarray, y_sorted: np.ndarray, min_leaf: int) -> tuple[float, float]:
    n = x_sorted.shape[0]
    if n < 2 * min_leaf:
        return math.nan, -1.0
    valid = np.flatnonzero(x_sorted[:-1] != x_sorted[1:])
    valid = valid[(valid + 1 >= min_leaf) & (n - (valid + 1) >= min_leaf)]
    if valid.size == 0:
        return math.nan, -1.0
    yc = y_sorted - float(np.mean(y_sorted))
    cum = np.cumsum(yc)
    tot = float(cum[-1])
    left_s = cum[valid]
    right_s = tot - left_s
    n_l = (valid + 1).astype(np.float64)
    n_r = (n - (valid + 1)).astype(np.float64)
    score = (left_s * left_s) / n_l + (right_s * right_s) / n_r
    j = int(np.argmax(score))
    idx = int(valid[j])
    return 0.5 * float(x_sorted[idx] + x_sorted[idx + 1]), float(score[j])


def _recursive_splits(x: np.ndarray, y: np.ndarray, *, task: str, n_classes: int, max_depth: int, min_leaf: int) -> np.ndarray:
    """Find up to ``2**max_depth - 1`` optimal supervised split edges on 1-D ``x``."""
    order = np.argsort(x, kind="mergesort")
    xs = np.ascontiguousarray(x[order], dtype=np.float64)
    ys = np.ascontiguousarray(y[order], dtype=np.int64 if task == "classification" else np.float64)
    edges: list[float] = []

    def _recurse(lo: int, hi: int, depth: int):
        if depth >= max_depth or (hi - lo) < 2 * min_leaf:
            return
        sub_x = xs[lo:hi]
        sub_y = ys[lo:hi]
        if task == "classification":
            if _HAVE_NUMBA:
                thr, gain = _best_entropy_split_nb(sub_x, sub_y, n_classes, min_leaf)
            else:
                thr, gain = _best_entropy_split_np(sub_x, sub_y, n_classes, min_leaf)
            if not math.isfinite(thr) or gain <= 1e-12:
                return
        else:
            if _HAVE_NUMBA:
                thr, score = _best_variance_split_nb(sub_x, sub_y, min_leaf)
            else:
                thr, score = _best_variance_split_np(sub_x, sub_y, min_leaf)
            if not math.isfinite(thr) or score <= 1e-12:
                return
        edges.append(float(thr))
        mid = lo + int(np.searchsorted(sub_x, thr, side="right"))
        if mid > lo and mid < hi:
            _recurse(lo, mid, depth + 1)
            _recurse(mid, hi, depth + 1)

    _recurse(0, xs.shape[0], 0)
    if not edges:
        # Fallback to median if the feature is non-constant
        if xs[-1] > xs[0]:
            med = float(np.median(xs))
            if med > xs[0] and med < xs[-1]:
                edges.append(med)
            else:
                edges.append(0.5 * float(xs[0] + xs[-1]))
    return np.unique(np.asarray(edges, dtype=np.float64))


class _BaseDiscretizer:
    """Pure-NumPy/Numba supervised feature discretizer."""

    _task = "classification"
    _default_max_depth = 1

    def __init__(self, max_depth: int | None = None, min_samples_leaf: int = 5):
        self.max_depth = self._default_max_depth if max_depth is None else int(max_depth)
        self.min_samples_leaf = max(1, int(min_samples_leaf))
        self.edges_: dict[int, np.ndarray] = {}
        self.bin_values_: dict[int, np.ndarray] = {}
        self.bin_probs_: dict[int, np.ndarray] = {}
        self._rule_labels: dict[int, list[str]] = {}
        self.categorical_features_: set[int] = set()
        self.feature_names_: list[str] = []

    def fit(self, X: np.ndarray, y: np.ndarray, *, categorical_features=None, feature_names=None):
        """Learn per-feature supervised bin edges and calibration bin statistics."""
        Xa = np.asarray(X, dtype=np.float64)
        n, d = Xa.shape
        cat = set() if categorical_features is None else {int(c) for c in categorical_features}
        self.categorical_features_ = cat
        self.feature_names_ = (
            [f"x{j}" for j in range(d)] if feature_names is None else [str(nm) for nm in feature_names]
        )

        if self._task == "classification":
            _, y_enc = np.unique(y, return_inverse=True)
            y_arr = y_enc.astype(np.int64)
            n_classes = int(y_arr.max()) + 1 if y_arr.size else 1
        else:
            y_arr = np.asarray(y, dtype=np.float64).ravel()
            n_classes = 0

        min_leaf = min(self.min_samples_leaf, max(1, n // 4))
        self.edges_ = {}
        self.bin_values_ = {}
        self.bin_probs_ = {}
        for j in range(d):
            col = Xa[:, j]
            if j in cat:
                vals, cnts = np.unique(col, return_counts=True)
                self.edges_[j] = vals
                self.bin_values_[j] = vals.astype(np.float64)
                self.bin_probs_[j] = cnts.astype(np.float64) / float(n)
            else:
                edges = _recursive_splits(
                    col,
                    y_arr,
                    task=self._task,
                    n_classes=n_classes,
                    max_depth=self.max_depth,
                    min_leaf=min_leaf,
                )
                self.edges_[j] = edges
                b = np.searchsorted(edges, col, side="right")
                n_bins = edges.size + 1
                bvals = np.empty(n_bins, dtype=np.float64)
                bprobs = np.empty(n_bins, dtype=np.float64)
                for bi in range(n_bins):
                    mask = b == bi
                    cnt = int(np.sum(mask))
                    bprobs[bi] = cnt / float(n)
                    if cnt > 0:
                        bvals[bi] = float(np.median(col[mask]))
                    else:
                        bvals[bi] = float(edges[min(bi, edges.size - 1)]) if edges.size else float(np.median(col))
                self.bin_values_[j] = bvals
                self.bin_probs_[j] = bprobs
        self._rule_labels = {
            j: [self._format_rule_label(j, b) for b in range(self.bin_values_[j].size)]
            for j in range(d)
        }
        return self

    def bin_index(self, X: np.ndarray, j: int) -> np.ndarray:
        """Bin index (0 .. n_bins-1) for every row on feature ``j``."""
        col = np.asarray(X[:, j], dtype=np.float64)
        edges = self.edges_[j]
        if j in self.categorical_features_:
            idx = np.searchsorted(edges, col)
            return np.clip(idx, 0, max(0, edges.size - 1))
        return np.searchsorted(edges, col, side="right")

    def _format_rule_label(self, j: int, b: int) -> str:
        name = self.feature_names_[j]
        edges = self.edges_[j]
        if j in self.categorical_features_:
            val = edges[min(b, edges.size - 1)]
            if abs(val - round(val)) < 1e-9:
                return f"{name} == {int(round(val))}"
            return f"{name} == {val:.3g}"
        if edges.size == 0:
            return f"{name} (constant)"
        if b == 0:
            return f"{name} <= {edges[0]:.3g}"
        if b >= edges.size:
            return f"{name} > {edges[-1]:.3g}"
        return f"{edges[b - 1]:.3g} < {name} <= {edges[b]:.3g}"

    def rule_label(self, j: int, b: int) -> str:
        """Human-readable condition string for feature ``j`` in bin ``b``."""
        cached = self._rule_labels.get(j)
        if cached is not None and 0 <= b < len(cached):
            return cached[b]
        return self._format_rule_label(j, b)


class BinaryEntropyDiscretizer(_BaseDiscretizer):
    """Depth-1 entropy discretizer for factual classification explanations."""

    _task = "classification"
    _default_max_depth = 1


class EntropyDiscretizer(_BaseDiscretizer):
    """Multi-bin entropy discretizer for alternative classification explanations."""

    _task = "classification"
    _default_max_depth = 3


class BinaryRegressorDiscretizer(_BaseDiscretizer):
    """Depth-1 variance-reduction discretizer for factual regression explanations."""

    _task = "regression"
    _default_max_depth = 1


class RegressorDiscretizer(_BaseDiscretizer):
    """Multi-bin variance-reduction discretizer for alternative regression explanations."""

    _task = "regression"
    _default_max_depth = 3


# --------------------------------------------------------- Explanation result object


@dataclass
class CalibratedExplanation:
    """Output of :meth:`CalibratedExplainer.explain_factual`,
    :meth:`CalibratedExplainer.explore_alternatives`, or
    :meth:`CalibratedExplainer.explain_fast`.

    Attributes
    ----------
    kind : {"factual", "alternative", "fast"}
    mode : {"classification", "regression", "probabilistic"}
    prediction : ndarray of shape (n_samples,)
        Calibrated base prediction for each instance (probability for
        classification/probabilistic, median for regression).
    low : ndarray of shape (n_samples,)
        Lower bound of the calibrated uncertainty interval for each instance.
    high : ndarray of shape (n_samples,)
        Upper bound of the calibrated uncertainty interval for each instance.
    predicted_class : ndarray of shape (n_samples,) or None
        Explained class index for classification mode (``None`` for regression).
    feature_names : list of str
    weights : ndarray of shape (n_samples, n_features) or None
        Signed feature contribution weights (for ``factual`` and ``fast``).
    weights_low : ndarray of shape (n_samples, n_features) or None
        Lower uncertainty bound on each feature weight.
    weights_high : ndarray of shape (n_samples, n_features) or None
        Upper uncertainty bound on each feature weight.
    rules : list of list of dict
        Per-instance rule dictionaries containing ``rule``, ``feature`` (or
        ``features`` for conjunctions), ``weight``, ``weight_low``,
        ``weight_high`` (for factual/fast), or ``prediction``, ``low``,
        ``high``, ``is_ensured`` (for alternatives).
    conjunctions : list of list of dict
        Optional pairwise conjunctive rules added by
        :meth:`CalibratedExplainer.add_conjunctions`.
    """

    kind: str
    mode: str
    prediction: np.ndarray
    low: np.ndarray
    high: np.ndarray
    predicted_class: np.ndarray | None
    feature_names: list[str]
    weights: np.ndarray | None = None
    weights_low: np.ndarray | None = None
    weights_high: np.ndarray | None = None
    rules: list[list[dict]] = field(default_factory=list)
    conjunctions: list[list[dict]] = field(default_factory=list)

    def __len__(self) -> int:
        return int(self.prediction.shape[0])

    def top_features(self, index: int = 0, k: int = 5) -> list[dict]:
        """Top-``k`` rules for instance ``index`` sorted by absolute impact."""
        inst_rules = self.rules[index]
        if self.kind in ("factual", "fast"):
            return sorted(inst_rules, key=lambda r: abs(r["weight"]), reverse=True)[:k]
        base = float(self.prediction[index])
        return sorted(inst_rules, key=lambda r: abs(r["prediction"] - base), reverse=True)[:k]

    def to_dict(self, index: int = 0) -> dict:
        """Plain dictionary representation for instance ``index``."""
        d = {
            "kind": self.kind,
            "mode": self.mode,
            "prediction": float(self.prediction[index]),
            "low": float(self.low[index]),
            "high": float(self.high[index]),
            "rules": list(self.rules[index]),
        }
        if self.predicted_class is not None:
            d["predicted_class"] = int(self.predicted_class[index])
        if self.conjunctions:
            d["conjunctions"] = list(self.conjunctions[index])
        return d

    def summary(self, index: int = 0, k: int = 5) -> str:
        """Human-readable summary table for instance ``index``."""
        lines = [
            f"Calibrated {self.kind} explanation ({self.mode}) — "
            f"prediction={self.prediction[index]:.4f} [{self.low[index]:.4f}, {self.high[index]:.4f}]"
        ]
        for r in self.top_features(index, k=k):
            if self.kind in ("factual", "fast"):
                lines.append(
                    f"  {r['rule']:28s}  weight={r['weight']:+.4f} "
                    f"[{r['weight_low']:+.4f}, {r['weight_high']:+.4f}]"
                )
            else:
                tag = " [ensured]" if r.get("is_ensured") else ""
                lines.append(
                    f"  {r['rule']:28s}  pred={r['prediction']:.4f} "
                    f"[{r['low']:.4f}, {r['high']:.4f}]{tag}"
                )
        return "\n".join(lines)


# --------------------------------------------------------- CalibratedExplainer


class CalibratedExplainer(_Conformal):
    """Uncertainty-aware Calibrated Explanations for any classifier or regressor.

    Combines supervised feature discretization with :class:`pyconformal.VennAbers`
    (for classification and probabilistic threshold regression) and
    :class:`pyconformal.ConformalPredictiveSystem` (for regression) to produce:

    * **Factual explanations** (``explain_factual``): feature rules with signed
      weights and calibrated uncertainty intervals ``[weight_low, weight_high]``.
    * **Alternative / counterfactual explanations** (``explore_alternatives``):
      what-if rules showing calibrated ``(prediction, low, high)`` under
      feature changes, with optional ``ensured=True`` filtering.
    * **Fast explanations** (``explain_fast``): precomputes calibration-set
      perturbations once so test-time explanations need zero model perturbations.
    * **Conjunctive explanations** (``add_conjunctions``): pairwise interaction
      rules on the top features.

    All perturbations are executed in contiguous vectorized batches so a single
    model forward pass and a single Numba-accelerated calibration call explain
    hundreds of test instances in milliseconds.

    Parameters
    ----------
    estimator : fitted model
        Any classifier with ``predict_proba`` or regressor with ``predict``.
    mode : {"auto", "classification", "regression", "probabilistic"}, default="auto"
        ``"auto"`` chooses ``"classification"`` when ``estimator`` defines
        ``predict_proba`` (and ``threshold is None``), ``"probabilistic"`` when
        ``threshold`` is given for a regressor, else ``"regression"``.
    alpha : float, default=0.1
        Miscoverage level for regression intervals (``0.1`` gives 90% intervals).
    threshold : float or None, default=None
        When set on a regressor, explains the calibrated probability
        ``P(Y <= threshold | X)`` via Venn-Abers (probabilistic regression).
    categorical_features : sequence of int or None, default=None
        Column indices treated as categorical (not discretized).
    feature_names : sequence of str or None, default=None
        Optional human-readable feature names.
    difficulty : {"none", "knn"}, default="none"
        Optional k-NN local residual difficulty estimator (using
        :class:`pyconformal.point_models.KNeighbors`) for normalized CPS in
        regression mode.
    k_neighbors : int, default=10
        Number of neighbors when ``difficulty="knn"``.
    min_samples_leaf : int, default=5
        Minimum calibration samples per discretizer bin.
    batch_size : int, default=32768
        Maximum perturbed rows sent to ``estimator`` in a single forward call.
    random_state : int, np.random.Generator or None, default=0
        Random seed used for fast calibration-set sampling.

    References
    ----------
    Löfström, Löfström, Johansson and Sönströd (2024). Calibrated explanations:
    with uncertainty information and counterfactuals. *Expert Systems with
    Applications* 246, 123154.

    Löfström, Löfström, Johansson, Sönströd and Matela (2025). Calibrated
    explanations for regression. *Machine Learning* 114.

    Löfström, Löfström and Johansson (2025). Fast calibrated explanations:
    efficient and uncertainty-aware explanations for machine learning models.
    """

    _calibration_attrs = (
        "calibrator_",
        "factual_discretizer_",
        "alternative_discretizer_",
        "_X_cal",
        "_y_cal",
        "_mode_",
        "_fast_cache",
    )

    def __init__(
        self,
        estimator=None,
        mode: str = "auto",
        *,
        alpha: float = 0.1,
        threshold: float | None = None,
        categorical_features=None,
        feature_names=None,
        difficulty: str = "none",
        k_neighbors: int = 10,
        min_samples_leaf: int = 5,
        batch_size: int = 32768,
        random_state=0,
    ):
        if mode not in ("auto", "classification", "regression", "probabilistic"):
            raise ValueError("mode must be 'auto', 'classification', 'regression', or 'probabilistic'.")
        if difficulty not in ("none", "knn"):
            raise ValueError("difficulty must be 'none' or 'knn'.")
        self.estimator = estimator
        self.mode = mode
        self.alpha = _check_alpha(alpha)
        self.threshold = None if threshold is None else float(threshold)
        self.categorical_features = categorical_features
        self.feature_names = feature_names
        self.difficulty = difficulty
        self.k_neighbors = max(1, int(k_neighbors))
        self.min_samples_leaf = max(1, int(min_samples_leaf))
        self.batch_size = max(64, int(batch_size))
        self.random_state = random_state

        self.calibrator_ = None
        self.factual_discretizer_ = None
        self.alternative_discretizer_ = None
        self._X_cal = None
        self._y_cal = None
        self._mode_ = None
        self._fast_cache = None
        self._diff_knn = None
        self._diff_mu = None
        self._diff_sd = None
        self._groups_cal = None

    def _resolve_mode(self, threshold_override=None) -> str:
        thr = self.threshold if threshold_override is None else threshold_override
        if self.mode != "auto":
            return self.mode
        if thr is not None:
            return "probabilistic"
        if self.estimator is not None and hasattr(self.estimator, "predict_proba"):
            return "classification"
        return "regression"

    def _raw_predict(self, X: np.ndarray, mode: str) -> np.ndarray:
        n = X.shape[0]
        if n <= self.batch_size:
            if mode == "classification":
                return np.asarray(self.estimator.predict_proba(X), dtype=np.float64)
            return np.asarray(self.estimator.predict(X), dtype=np.float64).ravel()
        parts = []
        for s0 in range(0, n, self.batch_size):
            Xb = X[s0 : min(n, s0 + self.batch_size)]
            if mode == "classification":
                parts.append(np.asarray(self.estimator.predict_proba(Xb), dtype=np.float64))
            else:
                parts.append(np.asarray(self.estimator.predict(Xb), dtype=np.float64).ravel())
        return np.concatenate(parts, axis=0)

    def _estimate_sigma(self, X: np.ndarray) -> np.ndarray | None:
        if self._diff_knn is None:
            return None
        Xs = (X - self._diff_mu) / self._diff_sd
        return np.maximum(self._diff_knn.predict(Xs), 1e-6)

    def calibrate(
        self,
        X_cal,
        y_cal,
        *,
        groups=None,
        sigma=None,
        calibrator=None,
        precompute_fast: bool = False,
    ):
        """Calibrate the underlying Venn-Abers or CPS calibrator and supervised
        discretizers on held-out calibration data ``(X_cal, y_cal)``."""
        if self.estimator is None:
            raise TypeError("CalibratedExplainer requires a fitted estimator.")
        Xa = np.asarray(X_cal, dtype=np.float64)
        if Xa.ndim == 1:
            Xa = Xa[:, None]
        if Xa.ndim != 2 or Xa.shape[0] < 4 or not np.all(np.isfinite(Xa)):
            raise ValueError("X_cal must be a finite 2-D array with at least 4 rows.")
        ya = np.asarray(y_cal).ravel()
        if ya.shape[0] != Xa.shape[0]:
            raise ValueError("X_cal and y_cal must have the same number of rows.")

        mode = self._resolve_mode()
        self._mode_ = mode
        self._X_cal = np.ascontiguousarray(Xa, dtype=np.float64)
        self._y_cal = ya.copy()
        self._groups_cal = None if groups is None else np.asarray(groups).ravel()
        self._diff_knn = None
        self._fast_cache = None

        raw_cal = self._raw_predict(self._X_cal, mode)

        if calibrator is not None:
            self.calibrator_ = calibrator
        elif mode == "classification":
            self.calibrator_ = VennAbers().calibrate(proba=raw_cal, y=ya)
        elif mode == "probabilistic":
            if self.threshold is None:
                raise ValueError("mode='probabilistic' requires threshold= to be set.")
            y_bin = (ya.astype(np.float64) <= self.threshold).astype(np.int64)
            # Negative score because higher model prediction means lower P(Y <= threshold)
            self.calibrator_ = VennAbers().calibrate(scores=-raw_cal, y=y_bin)
        else:
            sig = sigma
            if sig is None and self.difficulty == "knn":
                from pyconformal.point_models import KNeighbors

                mu = self._X_cal.mean(axis=0)
                sd = self._X_cal.std(axis=0)
                sd = np.where(sd > 1e-12, sd, 1.0)
                Xs = (self._X_cal - mu) / sd
                abs_res = np.abs(ya.astype(np.float64) - raw_cal)
                k = min(self.k_neighbors, max(1, Xa.shape[0] - 1))
                knn = KNeighbors(n_neighbors=k).fit(Xs, abs_res)
                self._diff_knn = knn
                self._diff_mu = mu
                self._diff_sd = sd
                sig = np.maximum(knn.predict(Xs), 1e-6)
            self.calibrator_ = ConformalPredictiveSystem(alpha=self.alpha).calibrate(
                y_pred=raw_cal,
                y=ya.astype(np.float64),
                sigma=sig,
                groups=self._groups_cal,
            )

        self._mc_ivaps = None
        if mode == "classification" and raw_cal.ndim == 2 and raw_cal.shape[1] > 2:
            classes = getattr(self.calibrator_, "classes_", None)
            if classes is None:
                classes = np.unique(ya)
            # Per-class OvR Venn-Abers gives exact [p0, p1] intervals for multiclass CE (COPA 2024)
            self._mc_ivaps = [
                VennAbers().calibrate(scores=raw_cal[:, c], y=(ya == cls).astype(np.int64))
                for c, cls in enumerate(classes)
            ]

        # Fit supervised factual (binary) and alternative (multi-bin) discretizers
        if mode == "classification":
            y_disc = ya
            f_disc = BinaryEntropyDiscretizer(min_samples_leaf=self.min_samples_leaf)
            a_disc = EntropyDiscretizer(min_samples_leaf=self.min_samples_leaf)
        elif mode == "probabilistic":
            y_disc = (ya.astype(np.float64) <= self.threshold).astype(np.int64)
            f_disc = BinaryEntropyDiscretizer(min_samples_leaf=self.min_samples_leaf)
            a_disc = EntropyDiscretizer(min_samples_leaf=self.min_samples_leaf)
        else:
            y_disc = ya.astype(np.float64)
            f_disc = BinaryRegressorDiscretizer(min_samples_leaf=self.min_samples_leaf)
            a_disc = RegressorDiscretizer(min_samples_leaf=self.min_samples_leaf)

        self.factual_discretizer_ = f_disc.fit(
            self._X_cal,
            y_disc,
            categorical_features=self.categorical_features,
            feature_names=self.feature_names,
        )
        self.alternative_discretizer_ = a_disc.fit(
            self._X_cal,
            y_disc,
            categorical_features=self.categorical_features,
            feature_names=self.feature_names,
        )
        if precompute_fast:
            self._ensure_fast_cache()
        return self

    def _calibrate_batch(
        self,
        X: np.ndarray,
        *,
        mode: str,
        target_classes: np.ndarray | None = None,
        alpha: float | None = None,
        groups=None,
        calibrator=None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Return calibrated ``(pred, low, high, pred_class)`` for every row of ``X``."""
        cal = self.calibrator_ if calibrator is None else calibrator
        raw = self._raw_predict(X, mode)
        if mode == "classification":
            if raw.ndim == 2 and raw.shape[1] == 2:
                pair = cal.predict_p0_p1(proba=raw)
                p0, p1 = pair[:, 0], pair[:, 1]
                p = _merge(p0, p1, getattr(cal, "merge", "log"))
                pred_cls = np.ones(X.shape[0], dtype=np.int64)
                return p, p0, p1, pred_cls
            # Multiclass: explain each instance's predicted class (or supplied target_classes)
            if target_classes is None:
                proba = cal.predict_proba(proba=raw)
                pred_cls = np.argmax(proba, axis=1).astype(np.int64)
            else:
                pred_cls = np.asarray(target_classes, dtype=np.int64)
            n_rows = X.shape[0]
            p_out = np.empty(n_rows, dtype=np.float64)
            lo_out = np.empty(n_rows, dtype=np.float64)
            hi_out = np.empty(n_rows, dtype=np.float64)
            for c, va_c in enumerate(self._mc_ivaps):
                mask = pred_cls == c
                if np.any(mask):
                    sc_c = raw[mask, c]
                    pair_c = va_c.predict_p0_p1(scores=sc_c)
                    lo_out[mask] = pair_c[:, 0]
                    hi_out[mask] = pair_c[:, 1]
                    p_out[mask] = _merge(pair_c[:, 0], pair_c[:, 1], va_c.merge)
            return p_out, lo_out, hi_out, pred_cls
        if mode == "probabilistic":
            pair = cal.predict_p0_p1(scores=-raw)
            p0, p1 = pair[:, 0], pair[:, 1]
            p = _merge(p0, p1, getattr(cal, "merge", "log"))
            return p, p0, p1, None
        # Regression via ConformalPredictiveSystem
        a = self.alpha if alpha is None else _check_alpha(alpha)
        sig = self._estimate_sigma(X)
        iv = cal.predict_interval(y_pred=raw, alpha=a, sigma=sig, groups=groups)
        med = cal.predict_quantile(y_pred=raw, q=0.5, sigma=sig, groups=groups)
        return med, iv[:, 0], iv[:, 1], None

    def _check_calibrated(self):
        if self.calibrator_ is None or self.factual_discretizer_ is None:
            raise RuntimeError("Call calibrate(X_cal, y_cal) first.")

    def _resolve_threshold_calibrator(self, threshold):
        if threshold is None:
            return self._mode_, self.calibrator_
        thr = float(threshold)
        if self._mode_ == "probabilistic" and self.threshold is not None and abs(thr - self.threshold) <= 1e-12:
            return "probabilistic", self.calibrator_
        if self._mode_ == "classification":
            raise ValueError("threshold= is only valid for regression / probabilistic mode.")
        raw_cal = self._raw_predict(self._X_cal, "regression")
        y_bin = (self._y_cal.astype(np.float64) <= thr).astype(np.int64)
        return "probabilistic", VennAbers().calibrate(scores=-raw_cal, y=y_bin)

    def explain_factual(
        self,
        X,
        *,
        alpha: float | None = None,
        threshold: float | None = None,
        groups=None,
    ) -> CalibratedExplanation:
        """Generate uncertainty-aware factual explanations for every row of ``X``.

        Each feature receives a depth-1 factual rule, a signed contribution
        ``weight``, and a calibrated weight uncertainty interval
        ``[weight_low, weight_high]``.
        """
        self._check_calibrated()
        Xa = np.asarray(X, dtype=np.float64)
        if Xa.ndim == 1:
            Xa = Xa[None, :]
        n, d = Xa.shape
        if d != self._X_cal.shape[1]:
            raise ValueError(f"Expected {self._X_cal.shape[1]} features, got {d}.")

        mode, cal = self._resolve_threshold_calibrator(threshold)
        grp = None if groups is None else np.asarray(groups).ravel()
        pred, low, high, pred_cls = self._calibrate_batch(Xa, mode=mode, alpha=alpha, groups=grp, calibrator=cal)

        disc = self.factual_discretizer_
        # Build one flat batch of all perturbed rows across all instances & features
        pert_rows = []
        pert_meta = []  # (inst_idx, feat_idx, bin_weight)
        inst_bins = np.empty((n, d), dtype=np.int64)
        for j in range(d):
            bins_j = disc.bin_index(Xa, j)
            inst_bins[:, j] = bins_j
            bvals = disc.bin_values_[j]
            bprobs = disc.bin_probs_[j]
            n_bins = bvals.size
            if n_bins < 2:
                continue
            for b_alt in range(n_bins):
                if bprobs[b_alt] <= 0.0:
                    continue
                idx_need = np.flatnonzero(bins_j != b_alt)
                if idx_need.size == 0:
                    continue
                Xp = Xa[idx_need].copy()
                Xp[:, j] = bvals[b_alt]
                pert_rows.append(Xp)
                pert_meta.append((idx_need, j, float(bprobs[b_alt])))

        weights = np.zeros((n, d), dtype=np.float64)
        weights_low = np.zeros((n, d), dtype=np.float64)
        weights_high = np.zeros((n, d), dtype=np.float64)

        if pert_rows:
            X_all = np.vstack(pert_rows)
            cls_all = None
            if pred_cls is not None:
                cls_all = np.concatenate([pred_cls[idx_need] for idx_need, _, _ in pert_meta])
            grp_all = None
            if grp is not None:
                grp_all = np.concatenate([grp[idx_need] for idx_need, _, _ in pert_meta])

            p_pert, lo_pert, hi_pert, _ = self._calibrate_batch(
                X_all,
                mode=mode,
                target_classes=cls_all,
                alpha=alpha,
                groups=grp_all,
                calibrator=cal,
            )

            # Weighted average across alternative bins per (instance, feature)
            w_sum = np.zeros((n, d), dtype=np.float64)
            p_acc = np.zeros((n, d), dtype=np.float64)
            lo_acc = np.zeros((n, d), dtype=np.float64)
            hi_acc = np.zeros((n, d), dtype=np.float64)
            pos = 0
            for idx_need, j, bw in pert_meta:
                cnt = idx_need.size
                sl = slice(pos, pos + cnt)
                pos += cnt
                w_sum[idx_need, j] += bw
                p_acc[idx_need, j] += bw * p_pert[sl]
                lo_acc[idx_need, j] += bw * lo_pert[sl]
                hi_acc[idx_need, j] += bw * hi_pert[sl]

            valid = w_sum > 0.0
            with np.errstate(divide="ignore", invalid="ignore"):
                p_avg = np.where(valid, p_acc / w_sum, pred[:, None])
                lo_avg = np.where(valid, lo_acc / w_sum, low[:, None])
                hi_avg = np.where(valid, hi_acc / w_sum, high[:, None])
            # Exact Calibrated Explanations weight & uncertainty bounds (Löfström et al., 2024)
            weights = pred[:, None] - p_avg
            weights_low = pred[:, None] - hi_avg
            weights_high = pred[:, None] - lo_avg

        rules: list[list[dict]] = []
        for i in range(n):
            inst_r = []
            for j in range(d):
                inst_r.append(
                    {
                        "feature": j,
                        "feature_name": disc.feature_names_[j],
                        "rule": disc.rule_label(j, int(inst_bins[i, j])),
                        "value": float(Xa[i, j]),
                        "weight": float(weights[i, j]),
                        "weight_low": float(weights_low[i, j]),
                        "weight_high": float(weights_high[i, j]),
                    }
                )
            rules.append(inst_r)

        return CalibratedExplanation(
            kind="factual",
            mode=mode,
            prediction=pred,
            low=low,
            high=high,
            predicted_class=pred_cls,
            feature_names=list(disc.feature_names_),
            weights=weights,
            weights_low=weights_low,
            weights_high=weights_high,
            rules=rules,
        )

    def explore_alternatives(
        self,
        X,
        *,
        alpha: float | None = None,
        threshold: float | None = None,
        groups=None,
        ensured: bool = False,
    ) -> CalibratedExplanation:
        """Explore calibrated alternative (counterfactual) feature rules for ``X``.

        When ``ensured=True``, keeps only alternatives whose calibrated
        uncertainty interval ``high - low`` is no wider than the factual
        prediction's uncertainty interval (Löfström et al., 2024).
        """
        self._check_calibrated()
        Xa = np.asarray(X, dtype=np.float64)
        if Xa.ndim == 1:
            Xa = Xa[None, :]
        n, d = Xa.shape
        if d != self._X_cal.shape[1]:
            raise ValueError(f"Expected {self._X_cal.shape[1]} features, got {d}.")

        mode, cal = self._resolve_threshold_calibrator(threshold)
        grp = None if groups is None else np.asarray(groups).ravel()
        pred, low, high, pred_cls = self._calibrate_batch(Xa, mode=mode, alpha=alpha, groups=grp, calibrator=cal)
        base_width = high - low

        disc = self.alternative_discretizer_
        pert_rows = []
        pert_meta = []  # (idx_need, j, b_alt)
        for j in range(d):
            bins_j = disc.bin_index(Xa, j)
            bvals = disc.bin_values_[j]
            bprobs = disc.bin_probs_[j]
            for b_alt in range(bvals.size):
                if bprobs[b_alt] <= 0.0:
                    continue
                idx_need = np.flatnonzero(bins_j != b_alt)
                if idx_need.size == 0:
                    continue
                Xp = Xa[idx_need].copy()
                Xp[:, j] = bvals[b_alt]
                pert_rows.append(Xp)
                pert_meta.append((idx_need, j, b_alt))

        rules: list[list[dict]] = [[] for _ in range(n)]
        if pert_rows:
            X_all = np.vstack(pert_rows)
            cls_all = None
            if pred_cls is not None:
                cls_all = np.concatenate([pred_cls[idx_need] for idx_need, _, _ in pert_meta])
            grp_all = None
            if grp is not None:
                grp_all = np.concatenate([grp[idx_need] for idx_need, _, _ in pert_meta])

            p_alt, lo_alt, hi_alt, _ = self._calibrate_batch(
                X_all,
                mode=mode,
                target_classes=cls_all,
                alpha=alpha,
                groups=grp_all,
                calibrator=cal,
            )
            pos = 0
            for idx_need, j, b_alt in pert_meta:
                lbl = disc.rule_label(j, b_alt)
                fname = disc.feature_names_[j]
                for offset, i in enumerate(idx_need):
                    k = pos + offset
                    w_alt = float(hi_alt[k] - lo_alt[k])
                    is_ens = w_alt <= float(base_width[i]) + 1e-12
                    if ensured and not is_ens:
                        continue
                    rules[int(i)].append(
                        {
                            "feature": j,
                            "feature_name": fname,
                            "rule": lbl,
                            "prediction": float(p_alt[k]),
                            "low": float(lo_alt[k]),
                            "high": float(hi_alt[k]),
                            "is_ensured": is_ens,
                        }
                    )
                pos += idx_need.size

        return CalibratedExplanation(
            kind="alternative",
            mode=mode,
            prediction=pred,
            low=low,
            high=high,
            predicted_class=pred_cls,
            feature_names=list(disc.feature_names_),
            rules=rules,
        )

    def _ensure_fast_cache(self):
        if self._fast_cache is not None:
            return self._fast_cache
        # Fast Calibrated Explanations (Löfström et al., 2025): precompute per-(feature, bin)
        # calibration-set perturbation impacts ONCE at calibration time so test-time explanations
        # need zero model perturbations.
        rng = (
            self.random_state
            if isinstance(self.random_state, np.random.Generator)
            else np.random.default_rng(self.random_state)
        )
        n_cal, d = self._X_cal.shape
        # Subsample up to 256 calibration rows for O(1)-time fast cache construction
        m = min(n_cal, 256)
        idx = rng.choice(n_cal, size=m, replace=False) if m < n_cal else np.arange(n_cal)
        X_sub = self._X_cal[idx]
        grp_sub = None if self._groups_cal is None else self._groups_cal[idx]
        base_p, base_lo, base_hi, base_cls = self._calibrate_batch(
            X_sub, mode=self._mode_, groups=grp_sub
        )

        disc = self.factual_discretizer_
        max_bins = max(disc.bin_values_[j].size for j in range(d))
        w_table = np.zeros((d, max_bins), dtype=np.float64)
        wlo_table = np.zeros((d, max_bins), dtype=np.float64)
        whi_table = np.zeros((d, max_bins), dtype=np.float64)

        pert_rows = []
        pert_meta = []  # (j, b_cur, sub_idx, bw)
        for j in range(d):
            bins_sub = disc.bin_index(X_sub, j)
            bvals = disc.bin_values_[j]
            bprobs = disc.bin_probs_[j]
            n_bins = bvals.size
            if n_bins < 2:
                continue
            for b_cur in range(n_bins):
                sub_idx = np.flatnonzero(bins_sub == b_cur)
                if sub_idx.size == 0:
                    continue
                for b_alt in range(n_bins):
                    if b_alt == b_cur or bprobs[b_alt] <= 0.0:
                        continue
                    Xp = X_sub[sub_idx].copy()
                    Xp[:, j] = bvals[b_alt]
                    pert_rows.append(Xp)
                    pert_meta.append((j, b_cur, sub_idx, float(bprobs[b_alt])))

        if pert_rows:
            X_all = np.vstack(pert_rows)
            cls_all = None
            if base_cls is not None:
                cls_all = np.concatenate([base_cls[sub_idx] for _, _, sub_idx, _ in pert_meta])
            grp_all = None
            if grp_sub is not None:
                grp_all = np.concatenate([grp_sub[sub_idx] for _, _, sub_idx, _ in pert_meta])
            p_p, lo_p, hi_p, _ = self._calibrate_batch(
                X_all, mode=self._mode_, target_classes=cls_all, groups=grp_all
            )
            wt_sum = np.zeros((d, max_bins), dtype=np.float64)
            pos = 0
            for j, b_cur, sub_idx, bw in pert_meta:
                cnt = sub_idx.size
                sl = slice(pos, pos + cnt)
                pos += cnt
                w_table[j, b_cur] += bw * float(np.mean(base_p[sub_idx] - p_p[sl]))
                wlo_table[j, b_cur] += bw * float(np.mean(base_p[sub_idx] - hi_p[sl]))
                whi_table[j, b_cur] += bw * float(np.mean(base_p[sub_idx] - lo_p[sl]))
                wt_sum[j, b_cur] += bw
            nz = wt_sum > 0.0
            w_table = np.where(nz, w_table / np.where(nz, wt_sum, 1.0), 0.0)
            wlo_table = np.where(nz, wlo_table / np.where(nz, wt_sum, 1.0), 0.0)
            whi_table = np.where(nz, whi_table / np.where(nz, wt_sum, 1.0), 0.0)

        self._fast_cache = (w_table, wlo_table, whi_table)
        return self._fast_cache

    def explain_fast(self, X, *, alpha: float | None = None, groups=None) -> CalibratedExplanation:
        """Fast Calibrated Explanations (Löfström et al., 2025).

        Requires **zero** test-time model perturbations: evaluates the calibrated
        base prediction once and maps each feature value through the precomputed
        calibration-set perturbation table in ``O(n_test * n_features)``.
        """
        self._check_calibrated()
        Xa = np.asarray(X, dtype=np.float64)
        if Xa.ndim == 1:
            Xa = Xa[None, :]
        n, d = Xa.shape
        if d != self._X_cal.shape[1]:
            raise ValueError(f"Expected {self._X_cal.shape[1]} features, got {d}.")

        w_table, wlo_table, whi_table = self._ensure_fast_cache()
        grp = None if groups is None else np.asarray(groups).ravel()
        pred, low, high, pred_cls = self._calibrate_batch(Xa, mode=self._mode_, alpha=alpha, groups=grp)

        disc = self.factual_discretizer_
        weights = np.empty((n, d), dtype=np.float64)
        weights_low = np.empty((n, d), dtype=np.float64)
        weights_high = np.empty((n, d), dtype=np.float64)
        inst_bins = np.empty((n, d), dtype=np.int64)
        for j in range(d):
            b = disc.bin_index(Xa, j)
            inst_bins[:, j] = b
            weights[:, j] = w_table[j, b]
            weights_low[:, j] = wlo_table[j, b]
            weights_high[:, j] = whi_table[j, b]

        rules: list[list[dict]] = []
        for i in range(n):
            rules.append(
                [
                    {
                        "feature": j,
                        "feature_name": disc.feature_names_[j],
                        "rule": disc.rule_label(j, int(inst_bins[i, j])),
                        "value": float(Xa[i, j]),
                        "weight": float(weights[i, j]),
                        "weight_low": float(weights_low[i, j]),
                        "weight_high": float(weights_high[i, j]),
                    }
                    for j in range(d)
                ]
            )

        return CalibratedExplanation(
            kind="fast",
            mode=self._mode_,
            prediction=pred,
            low=low,
            high=high,
            predicted_class=pred_cls,
            feature_names=list(disc.feature_names_),
            weights=weights,
            weights_low=weights_low,
            weights_high=weights_high,
            rules=rules,
        )

    def add_conjunctions(
        self,
        explanation: CalibratedExplanation,
        X,
        *,
        n_top_features: int = 5,
        alpha: float | None = None,
        groups=None,
    ) -> CalibratedExplanation:
        """Add pairwise conjunctive rules (``rule_a AND rule_b``) among the top
        ``n_top_features`` features of ``explanation`` in one batched pass."""
        self._check_calibrated()
        Xa = np.asarray(X, dtype=np.float64)
        if Xa.ndim == 1:
            Xa = Xa[None, :]
        n, d = Xa.shape
        if n != len(explanation):
            raise ValueError("X must have the same number of rows as explanation.")
        disc = self.factual_discretizer_
        grp = None if groups is None else np.asarray(groups).ravel()

        pert_rows = []
        pert_meta = []  # (i, f1, f2, rule_str)
        for i in range(n):
            top = explanation.top_features(i, k=min(int(n_top_features), d))
            feats = [r["feature"] for r in top]
            rule_map = {r["feature"]: r["rule"] for r in top}
            for a_idx in range(len(feats)):
                for b_idx in range(a_idx + 1, len(feats)):
                    f1, f2 = feats[a_idx], feats[b_idx]
                    b1 = int(disc.bin_index(Xa[i : i + 1], f1)[0])
                    b2 = int(disc.bin_index(Xa[i : i + 1], f2)[0])
                    v1, p1 = disc.bin_values_[f1], disc.bin_probs_[f1]
                    v2, p2 = disc.bin_values_[f2], disc.bin_probs_[f2]
                    alt1 = [k for k in range(v1.size) if k != b1 and p1[k] > 0.0]
                    alt2 = [k for k in range(v2.size) if k != b2 and p2[k] > 0.0]
                    if not alt1 or not alt2:
                        continue
                    # Pick most probable alternative bin on each feature
                    k1 = max(alt1, key=lambda k: p1[k])
                    k2 = max(alt2, key=lambda k: p2[k])
                    xp = Xa[i].copy()
                    xp[f1] = v1[k1]
                    xp[f2] = v2[k2]
                    pert_rows.append(xp)
                    pert_meta.append((i, f1, f2, f"{rule_map[f1]} AND {rule_map[f2]}"))

        conj: list[list[dict]] = [[] for _ in range(n)]
        if pert_rows:
            X_all = np.vstack(pert_rows)
            cls_all = (
                None
                if explanation.predicted_class is None
                else np.array([explanation.predicted_class[i] for i, _, _, _ in pert_meta], dtype=np.int64)
            )
            grp_all = None if grp is None else np.array([grp[i] for i, _, _, _ in pert_meta])
            p_p, lo_p, hi_p, _ = self._calibrate_batch(
                X_all, mode=explanation.mode, target_classes=cls_all, alpha=alpha, groups=grp_all
            )
            for idx_m, (i, f1, f2, rstr) in enumerate(pert_meta):
                conj[i].append(
                    {
                        "features": (f1, f2),
                        "rule": rstr,
                        "weight": float(explanation.prediction[i] - p_p[idx_m]),
                        "weight_low": float(explanation.prediction[i] - hi_p[idx_m]),
                        "weight_high": float(explanation.prediction[i] - lo_p[idx_m]),
                    }
                )
        explanation.conjunctions = conj
        return explanation
