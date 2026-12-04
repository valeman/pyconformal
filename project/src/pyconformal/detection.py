"""Conformal prediction for object detection bounding boxes.

Zero-dependency pure-NumPy conformal bounding-box calibration operating on
``(N, 4)`` arrays in ``[x1, y1, x2, y2]`` format (Pascal VOC / PyTorch /
YOLO / MMDetection convention), with exact finite-sample containment
guarantees::

    P( true_box is contained in conformal_box ) >= 1 - alpha

Supports box-wise additive and size-normalized multiplicative scores as well
as Bonferroni coordinate-wise margins, optional class/group-conditional
(Mondrian) calibration, and safe handling of degenerate or zero-width boxes.
"""

from __future__ import annotations

import math

import numpy as np

from pyconformal._base import _Conformal
from pyconformal._quantile import _check_alpha, conformal_quantile

__all__ = ["ConformalObjectDetector"]

_METHODS = ("additive", "multiplicative", "additive_coordinate", "multiplicative_coordinate")


def _as_boxes(boxes, name: str) -> np.ndarray:
    b = np.asarray(boxes, dtype=float)
    if b.ndim != 2 or b.shape[1] != 4:
        raise ValueError(f"{name} must have shape (n, 4) in [x1, y1, x2, y2] format.")
    if b.shape[0] == 0:
        raise ValueError(f"{name} must be non-empty.")
    if not np.all(np.isfinite(b)):
        raise ValueError(f"{name} must be finite.")
    if np.any(b[:, 2] < b[:, 0]) or np.any(b[:, 3] < b[:, 1]):
        raise ValueError(f"{name} must satisfy x1 <= x2 and y1 <= y2 for every box.")
    return b


def _box_scales(boxes: np.ndarray, min_size: float) -> np.ndarray:
    """Return (n, 4) side-normalizing scales ``[w, h, w, h]`` clamped at ``min_size``."""
    w = np.maximum(boxes[:, 2] - boxes[:, 0], min_size)
    h = np.maximum(boxes[:, 3] - boxes[:, 1], min_size)
    return np.column_stack([w, h, w, h])


class ConformalObjectDetector(_Conformal):
    """Split conformal bounding-box prediction for object detection.

    Given matched predicted and ground-truth boxes of shape ``(N, 4)`` in
    ``[x1, y1, x2, y2]`` format, calibrates outward box margins so that a new
    ground-truth box is completely contained inside the conformalized
    predicted box with probability at least ``1 - alpha`` under
    exchangeability::

        x1_conf <= x1_true <= x2_true <= x2_conf
        y1_conf <= y1_true <= y2_true <= y2_conf

    Four exact finite-sample score types are supported via ``method``:

    * ``"additive"``: one scalar score per box (the maximum outward margin
      needed across the four sides). Expands every side by ``q`` pixels.
    * ``"multiplicative"``: side margins divided by predicted width/height
      (clamped below at ``min_size`` so degenerate or tiny boxes never divide
      by zero). Expands left/right by ``q * width`` and top/bottom by
      ``q * height``.
    * ``"additive_coordinate"``: four independent side margins calibrated at
      level ``alpha / 4`` (Bonferroni union bound), allowing asymmetric
      left/top/right/bottom expansions while keeping exact ``1 - alpha``
      joint containment.
    * ``"multiplicative_coordinate"``: size-normalized Bonferroni
      coordinate-wise margins at level ``alpha / 4`` per side.

    Passing ``groups=`` (for example object class labels such as
    ``"pedestrian"`` vs ``"car"``) gives Mondrian (class-conditional)
    containment guarantees within every category.

    Parameters
    ----------
    estimator : object or None, default=None
        Optional detector whose ``predict(X)`` returns ``(n, 4)`` boxes.
        None when working directly from predicted boxes ``boxes_pred=``.
    alpha : float, default=0.1
        Default miscoverage level; 0.1 gives 90% containment.
    method : {"additive", "multiplicative", "additive_coordinate", "multiplicative_coordinate"}, default="additive"
        Box nonconformity score formulation.
    min_size : float, default=1.0
        Lower clamp on box width and height in multiplicative modes, preventing
        division by zero on tiny or degenerate boxes.
    allow_shrink : bool, default=False
        If False (default), scores are floored at 0 so predicted boxes are
        never shrunk or inverted. If True, signed margins are used and
        oversized predicted boxes may shrink (still preserving exact
        containment when the resulting box is non-empty).
    clip_bounds : tuple of 4 floats or None, default=None
        Optional ``(x_min, y_min, x_max, y_max)`` frame to clip output boxes
        (for example ``(0, 0, image_width, image_height)``). Note: clipping to
        a frame preserves coverage whenever ground-truth boxes lie inside the
        frame.

    References
    ----------
    Andeol, Fel, de Grancey and Herbin (2023). Confident object detection via
    conformal prediction and conformal risk control: an application to railway
    signaling. COPA 2023.

    De Grancey, Adam, Alecu, Gerchinovitz, Mamalet and Vigouroux (2022).
    Object detection with probabilistic guarantees: a conformal prediction
    approach. SAFECOMP 2022.
    """

    _given = "boxes_pred"
    _calibration_attrs = ("calibration_scores_", "_group_scores")

    def __init__(
        self,
        estimator=None,
        alpha: float = 0.1,
        method: str = "additive",
        min_size: float = 1.0,
        allow_shrink: bool = False,
        clip_bounds: tuple[float, float, float, float] | None = None,
    ):
        self.estimator = estimator
        self.alpha = _check_alpha(alpha)
        if method not in _METHODS:
            raise ValueError(f"method must be one of {_METHODS}, got {method!r}.")
        self.method = method
        min_size = float(min_size)
        if not (math.isfinite(min_size) and min_size > 0.0):
            raise ValueError("min_size must be a positive finite number.")
        self.min_size = min_size
        self.allow_shrink = bool(allow_shrink)
        if clip_bounds is not None:
            cb = tuple(float(v) for v in clip_bounds)
            if len(cb) != 4 or not all(math.isfinite(v) for v in cb) or cb[2] < cb[0] or cb[3] < cb[1]:
                raise ValueError("clip_bounds must be (x_min, y_min, x_max, y_max) with x_min <= x_max and y_min <= y_max.")
            self.clip_bounds = clip_bounds
            self._clip = cb
        else:
            self.clip_bounds = None
            self._clip = None
        self.calibration_scores_ = None
        self._group_scores = None
        self._cache: dict = {}

    def _compute_scores(self, pred: np.ndarray, true: np.ndarray) -> np.ndarray:
        """Per-side signed outward violations ``[x1_p - x1_t, y1_p - y1_t, x2_t - x2_p, y2_t - y2_p]``."""
        side = np.column_stack([
            pred[:, 0] - true[:, 0],
            pred[:, 1] - true[:, 1],
            true[:, 2] - pred[:, 2],
            true[:, 3] - pred[:, 3],
        ])
        if self.method in ("multiplicative", "multiplicative_coordinate"):
            side = side / _box_scales(pred, self.min_size)
        if not self.allow_shrink:
            side = np.maximum(side, 0.0)
        if self.method in ("additive", "multiplicative"):
            return np.max(side, axis=1)
        return side

    def calibrate(self, X=None, boxes_true=None, *, boxes_pred=None, groups=None):
        """Compute box nonconformity scores on a held-out calibration set."""
        if boxes_true is None:
            raise TypeError("calibrate() needs ground-truth boxes_true.")
        true = _as_boxes(boxes_true, "boxes_true")
        pred = _as_boxes(self._output(X, boxes_pred), "boxes_pred")
        if pred.shape[0] != true.shape[0]:
            raise ValueError("boxes_pred and boxes_true must have the same number of boxes.")
        n = true.shape[0]
        scores = self._compute_scores(pred, true)
        group_scores = None
        if groups is not None:
            g = np.asarray(groups).ravel()
            if g.shape[0] != n:
                raise ValueError("groups has the wrong length.")
            keys, codes = np.unique(g, return_inverse=True)
            order = np.argsort(codes, kind="stable")
            bounds = np.concatenate([[0], np.cumsum(np.bincount(codes, minlength=keys.shape[0]))])
            group_scores = {
                k: scores[order[bounds[j] : bounds[j + 1]]] for j, k in enumerate(keys.tolist())
            }
        self._group_scores = group_scores
        self.calibration_scores_ = scores
        self._cache = {}
        return self

    def _margins_for(self, scores: np.ndarray, alpha: float) -> np.ndarray:
        """Return (4,) margin vector ``[left, top, right, bottom]`` for ``scores``."""
        if scores.ndim == 1:
            q = conformal_quantile(scores, alpha)
            return np.full(4, q, dtype=float)
        a_side = alpha / 4.0
        return np.array([conformal_quantile(scores[:, j], a_side) for j in range(4)], dtype=float)

    def _apply_margins(self, pred: np.ndarray, margins: np.ndarray) -> np.ndarray:
        """Apply (n, 4) margins ``[left, top, right, bottom]`` to ``pred`` boxes."""
        m = margins
        if self.method in ("multiplicative", "multiplicative_coordinate"):
            m = m * _box_scales(pred, self.min_size)
        out = np.empty_like(pred, dtype=float)
        out[:, 0] = pred[:, 0] - m[:, 0]
        out[:, 1] = pred[:, 1] - m[:, 1]
        out[:, 2] = pred[:, 2] + m[:, 2]
        out[:, 3] = pred[:, 3] + m[:, 3]
        if self._clip is not None:
            xmin, ymin, xmax, ymax = self._clip
            out[:, 0] = np.clip(out[:, 0], xmin, xmax)
            out[:, 1] = np.clip(out[:, 1], ymin, ymax)
            out[:, 2] = np.clip(out[:, 2], xmin, xmax)
            out[:, 3] = np.clip(out[:, 3], ymin, ymax)
        return out

    def predict_boxes(self, X=None, *, boxes_pred=None, alpha=None, groups=None) -> np.ndarray:
        """Return conformalized boxes of shape ``(n, 4)`` (or ``(n, 4, k)`` if
        ``alpha`` is a sequence)."""
        if self.calibration_scores_ is None:
            raise RuntimeError("Call calibrate() before predict_boxes().")
        pred = _as_boxes(self._output(X, boxes_pred), "boxes_pred")
        n = pred.shape[0]
        if self._group_scores is not None:
            if groups is None:
                raise ValueError("This detector was calibrated with groups=; pass groups= here too.")
            g = np.asarray(groups).ravel()
            if g.shape[0] != n:
                raise ValueError("groups has the wrong length.")
        elif groups is not None:
            raise ValueError("groups= was passed, but calibrate() was called without groups=.")

        alphas, single = self._alphas(alpha)
        outs = []
        for a in alphas:
            if self._group_scores is None:
                vec = self._cache.get(a)
                if vec is None:
                    vec = self._margins_for(self.calibration_scores_, a)
                    self._cache[a] = vec
                margins = np.broadcast_to(vec, (n, 4))
            else:
                margins = np.full((n, 4), math.inf, dtype=float)
                for k, sc in self._group_scores.items():
                    key = (a, k)
                    vec = self._cache.get(key)
                    if vec is None:
                        vec = self._margins_for(sc, a)
                        self._cache[key] = vec
                    margins[g == k] = vec
            outs.append(self._apply_margins(pred, margins))
        if single:
            return outs[0]
        return np.stack(outs, axis=-1)

    @staticmethod
    def contains(outer_boxes, inner_boxes) -> np.ndarray:
        """Boolean array of shape ``(n,)``: whether each ``outer_boxes[i]``
        completely contains ``inner_boxes[i]``."""
        o = np.asarray(outer_boxes, dtype=float)
        t = np.asarray(inner_boxes, dtype=float)
        if o.shape != t.shape or o.ndim != 2 or o.shape[1] != 4:
            raise ValueError("outer_boxes and inner_boxes must both have shape (n, 4).")
        return (
            (o[:, 0] <= t[:, 0])
            & (o[:, 1] <= t[:, 1])
            & (o[:, 2] >= t[:, 2])
            & (o[:, 3] >= t[:, 3])
        )

    @staticmethod
    def box_area(boxes) -> np.ndarray:
        """Area of each box in ``[x1, y1, x2, y2]`` format, shape ``(n,)``."""
        b = np.asarray(boxes, dtype=float)
        if b.ndim != 2 or b.shape[1] != 4:
            raise ValueError("boxes must have shape (n, 4).")
        return np.maximum(b[:, 2] - b[:, 0], 0.0) * np.maximum(b[:, 3] - b[:, 1], 0.0)

    @staticmethod
    def box_iou(boxes_a, boxes_b) -> np.ndarray:
        """Pairwise intersection-over-union (IoU) between matched box arrays,
        shape ``(n,)``."""
        a = np.asarray(boxes_a, dtype=float)
        b = np.asarray(boxes_b, dtype=float)
        if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 4:
            raise ValueError("boxes_a and boxes_b must both have shape (n, 4).")
        ix1 = np.maximum(a[:, 0], b[:, 0])
        iy1 = np.maximum(a[:, 1], b[:, 1])
        ix2 = np.minimum(a[:, 2], b[:, 2])
        iy2 = np.minimum(a[:, 3], b[:, 3])
        inter = np.maximum(ix2 - ix1, 0.0) * np.maximum(iy2 - iy1, 0.0)
        area_a = np.maximum(a[:, 2] - a[:, 0], 0.0) * np.maximum(a[:, 3] - a[:, 1], 0.0)
        area_b = np.maximum(b[:, 2] - b[:, 0], 0.0) * np.maximum(b[:, 3] - b[:, 1], 0.0)
        union = area_a + area_b - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(union > 0.0, inter / union, 0.0)
