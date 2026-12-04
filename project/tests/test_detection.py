"""Tests for ConformalObjectDetector (detection.py)."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import pyconformal as pc


def _synth_boxes(rng, n: int, noise: float = 4.0):
    x1 = rng.uniform(20.0, 200.0, size=n)
    y1 = rng.uniform(20.0, 200.0, size=n)
    w = rng.uniform(15.0, 100.0, size=n)
    h = rng.uniform(15.0, 100.0, size=n)
    true = np.column_stack([x1, y1, x1 + w, y1 + h])
    # Heteroscedastic noise proportional to box size
    dx = rng.normal(0.0, noise, size=(n, 2)) * (w[:, None] / 50.0)
    dy = rng.normal(0.0, noise, size=(n, 2)) * (h[:, None] / 50.0)
    px1 = x1 + dx[:, 0]
    py1 = y1 + dy[:, 0]
    px2 = np.maximum(px1 + 1.0, x1 + w + dx[:, 1])
    py2 = np.maximum(py1 + 1.0, y1 + h + dy[:, 1])
    pred = np.column_stack([px1, py1, px2, py2])
    return pred, true


@pytest.mark.parametrize(
    "method",
    ["additive", "multiplicative", "additive_coordinate", "multiplicative_coordinate"],
)
def test_object_detector_finite_sample_coverage(method):
    rng = np.random.default_rng(11)
    pred, true = _synth_boxes(rng, 2500)
    alpha = 0.1
    det = pc.ConformalObjectDetector(alpha=alpha, method=method)
    det.calibrate(boxes_pred=pred[:1000], boxes_true=true[:1000])
    conf = det.predict_boxes(boxes_pred=pred[1000:])
    assert conf.shape == (1500, 4)
    cov = det.contains(conf, true[1000:]).mean()
    assert cov >= 1.0 - alpha - 0.025

    # Multiple alphas are nested (smaller alpha -> larger enclosing box)
    multi = det.predict_boxes(boxes_pred=pred[1000:1050], alpha=[0.2, 0.1, 0.05])
    assert multi.shape == (50, 4, 3)
    assert np.all(det.contains(multi[:, :, 2], multi[:, :, 1]))
    assert np.all(det.contains(multi[:, :, 1], multi[:, :, 0]))


def test_object_detector_safe_on_zero_width_boxes_and_small_n():
    # Degenerate zero-width/zero-height predicted boxes must not divide by zero
    pred = np.array([[10.0, 10.0, 10.0, 10.0]] * 20)
    true = np.array([[9.0, 9.0, 11.0, 11.0]] * 20)
    det = pc.ConformalObjectDetector(alpha=0.1, method="multiplicative", min_size=1.0)
    det.calibrate(boxes_pred=pred, boxes_true=true)
    out = det.predict_boxes(boxes_pred=pred[:3])
    assert np.all(np.isfinite(out))
    assert np.all(det.contains(out, true[:3]))

    # Too few calibration boxes for alpha=0.1 (n=5 -> k=6 > 5 -> infinite box)
    det_small = pc.ConformalObjectDetector(alpha=0.1, method="additive").calibrate(
        boxes_pred=pred[:5], boxes_true=true[:5]
    )
    inf_boxes = det_small.predict_boxes(boxes_pred=pred[:2])
    assert np.all(inf_boxes[:, 0] == -np.inf) and np.all(inf_boxes[:, 2] == np.inf)


def test_object_detector_mondrian_groups_and_clip_bounds():
    rng = np.random.default_rng(3)
    pred_small, true_small = _synth_boxes(rng, 600, noise=1.0)
    pred_large, true_large = _synth_boxes(rng, 600, noise=10.0)
    pred = np.vstack([pred_small[:300], pred_large[:300]])
    true = np.vstack([true_small[:300], true_large[:300]])
    groups = np.array(["pedestrian"] * 300 + ["car"] * 300)

    pred_te = np.vstack([pred_small[300:], pred_large[300:]])
    true_te = np.vstack([true_small[300:], true_large[300:]])
    g_te = np.array(["pedestrian"] * 300 + ["car"] * 300)

    det = pc.ConformalObjectDetector(alpha=0.1, method="additive")
    det.calibrate(boxes_pred=pred, boxes_true=true, groups=groups)
    conf = det.predict_boxes(boxes_pred=pred_te, groups=g_te)

    # Both groups individually achieve ~90% containment, and pedestrians have much tighter margins
    cov_ped = det.contains(conf[:300], true_te[:300]).mean()
    cov_car = det.contains(conf[300:], true_te[300:]).mean()
    assert cov_ped >= 0.85 and cov_car >= 0.85
    assert det.box_area(conf[:300]).mean() < det.box_area(conf[300:]).mean()

    # Unknown group gets infinite boxes
    unk = det.predict_boxes(boxes_pred=pred_te[:2], groups=["cyclist", "cyclist"])
    assert np.all(np.isinf(unk))

    # Clipping to image frame
    det_clip = pc.ConformalObjectDetector(alpha=0.1, clip_bounds=(0.0, 0.0, 500.0, 500.0))
    det_clip.calibrate(boxes_pred=pred, boxes_true=true)
    clipped = det_clip.predict_boxes(boxes_pred=pred_te)
    assert np.all(clipped >= 0.0) and np.all(clipped <= 500.0)

    # Helpers: IoU and pickle
    iou = det.box_iou(true_te, true_te)
    np.testing.assert_allclose(iou, 1.0)
    rt = pickle.loads(pickle.dumps(det))
    np.testing.assert_array_equal(rt.predict_boxes(boxes_pred=pred_te, groups=g_te), conf)


def test_object_detector_validation_errors():
    bad_inv = np.array([[10.0, 10.0, 5.0, 20.0]])
    good = np.array([[0.0, 0.0, 10.0, 10.0]])
    with pytest.raises(ValueError, match="x1 <= x2"):
        pc.ConformalObjectDetector().calibrate(boxes_pred=bad_inv, boxes_true=good)
    with pytest.raises(ValueError, match="method"):
        pc.ConformalObjectDetector(method="unknown")
    with pytest.raises(RuntimeError, match="calibrate"):
        pc.ConformalObjectDetector().predict_boxes(boxes_pred=good)
