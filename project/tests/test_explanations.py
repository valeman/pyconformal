"""Tests for CalibratedExplainer (factual, alternative, conjunctive, fast,
probabilistic regression, Mondrian groups, and opt-in _Conformal.explain)."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import pyconformal as pc
import pyconformal.explanations as exp_mod
from pyconformal.point_models import ExtraTrees, Ridge


class _LogisticSurrogate:
    """Minimal pure-NumPy binary or multiclass probability model for tests."""

    def __init__(self, weights, bias=0.0):
        self.w = np.asarray(weights, dtype=float)
        self.b = np.asarray(bias, dtype=float)
        self.classes_ = np.arange(2 if self.w.ndim == 1 else self.w.shape[1])

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        if self.w.ndim == 1:
            z = np.clip(X @ self.w + self.b, -30.0, 30.0)
            p1 = 1.0 / (1.0 + np.exp(-z))
            return np.column_stack([1.0 - p1, p1])
        logits = X @ self.w + self.b
        logits = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)


def test_calibrated_explainer_binary_classification_all_modes():
    rng = np.random.default_rng(0)
    n, d = 900, 6
    X = rng.normal(size=(n, d))
    # Only features 0 and 1 drive the true label; features 2..5 are pure noise
    w = np.array([2.5, -2.0, 0.0, 0.0, 0.0, 0.0])
    p_true = 1.0 / (1.0 + np.exp(-(X @ w)))
    y = (rng.random(n) < p_true).astype(int)
    model = _LogisticSurrogate(w)

    exp = pc.CalibratedExplainer(
        model,
        mode="classification",
        feature_names=[f"f{j}" for j in range(d)],
        random_state=0,
    ).calibrate(X[:600], y[:600])

    # 1. Factual explanations
    fact = exp.explain_factual(X[600:650])
    assert len(fact) == 50
    assert fact.weights.shape == (50, d)
    assert np.all(fact.low <= fact.prediction + 1e-12)
    assert np.all(fact.prediction <= fact.high + 1e-12)
    assert np.all(fact.weights_low <= fact.weights + 1e-12)
    assert np.all(fact.weights <= fact.weights_high + 1e-12)
    # Signal features (0, 1) must have far larger mean |weight| than noise features (2..5)
    mean_abs = np.mean(np.abs(fact.weights), axis=0)
    assert mean_abs[0] > 0.15 and mean_abs[1] > 0.15
    assert np.max(mean_abs[2:]) < 0.02
    assert "Calibrated factual explanation" in fact.summary(0)

    # 2. Alternative / counterfactual explanations + ensured filtering
    alts = exp.explore_alternatives(X[600:620], ensured=False)
    ens = exp.explore_alternatives(X[600:620], ensured=True)
    assert len(alts) == 20 and len(ens) == 20
    assert all(len(r) > 0 for r in alts.rules)
    for i in range(20):
        base_w = float(ens.high[i] - ens.low[i])
        for r in ens.rules[i]:
            assert r["is_ensured"]
            assert (r["high"] - r["low"]) <= base_w + 1e-11

    # 3. Fast Calibrated Explanations (zero test-time perturbations)
    fast = exp.explain_fast(X[600:650])
    assert fast.weights.shape == (50, d)
    fast_abs = np.mean(np.abs(fast.weights), axis=0)
    assert fast_abs[0] > 0.10 and fast_abs[1] > 0.10
    assert np.max(fast_abs[2:]) < 0.02

    # 4. Conjunctive rules
    exp.add_conjunctions(fact, X[600:650], n_top_features=3)
    assert len(fact.conjunctions) == 50
    assert len(fact.conjunctions[0]) > 0
    assert " AND " in fact.conjunctions[0][0]["rule"]

    # 5. Pickle round-trip
    rt = pickle.loads(pickle.dumps(exp))
    fact_rt = rt.explain_factual(X[600:610])
    np.testing.assert_allclose(fact_rt.weights, fact.weights[:10], atol=1e-12)


def test_calibrated_explainer_multiclass_and_categorical():
    rng = np.random.default_rng(1)
    n, d = 600, 4
    X = rng.normal(size=(n, d))
    X[:, 3] = rng.integers(0, 3, size=n)  # categorical column
    W = np.array([[2.0, -1.0, 0.0], [-1.5, 2.0, 0.0], [0.0, 0.0, 0.0], [0.5, -0.5, 1.0]])
    model = _LogisticSurrogate(W)
    P = model.predict_proba(X)
    y = np.array([rng.choice(3, p=row) for row in P])

    exp = pc.CalibratedExplainer(model, categorical_features=[3]).calibrate(X[:450], y[:450])
    fact = exp.explain_factual(X[450:480])
    assert fact.predicted_class.shape == (30,)
    assert any("==" in r["rule"] for r in fact.rules[0])
    assert np.all(fact.low <= fact.high + 1e-12)


def test_calibrated_explainer_regression_probabilistic_and_knn_difficulty():
    rng = np.random.default_rng(2)
    n, d = 900, 5
    X = rng.normal(size=(n, d))
    y = 3.0 * X[:, 0] - 2.0 * X[:, 1] + (0.3 + 0.5 * np.abs(X[:, 0])) * rng.normal(size=n)
    reg = Ridge(alpha=0.1).fit(X[:300], y[:300])

    # Standard + normalized k-NN difficulty regression
    exp_reg = pc.CalibratedExplainer(reg, mode="regression", alpha=0.10, difficulty="knn").calibrate(
        X[300:650], y[300:650]
    )
    fact = exp_reg.explain_factual(X[650:])
    cov = ((y[650:] >= fact.low) & (y[650:] <= fact.high)).mean()
    assert cov >= 0.85
    mean_abs = np.mean(np.abs(fact.weights), axis=0)
    assert mean_abs[0] > mean_abs[2] * 5.0
    assert mean_abs[1] > mean_abs[2] * 3.0

    # Probabilistic threshold regression P(Y <= 0.0 | X)
    prob_fact = exp_reg.explain_factual(X[650:680], threshold=0.0)
    assert prob_fact.mode == "probabilistic"
    assert np.all((prob_fact.low >= 0.0) & (prob_fact.high <= 1.0))
    assert np.all(prob_fact.low <= prob_fact.prediction + 1e-12)
    assert np.all(prob_fact.prediction <= prob_fact.high + 1e-12)


def test_opt_in_explain_layer_on_existing_conformal_models():
    """Verify _Conformal.explain() works seamlessly on VennAbers,
    ConformalPredictiveSystem, and SplitConformalRegressor (reusing calibrators)."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(500, 4))
    y_reg = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.4 * rng.normal(size=500)
    y_bin = (y_reg > 0.0).astype(int)

    # 1. Opt-in on ConformalPredictiveSystem (reuses calibrated CPS!)
    cps = pc.ConformalPredictiveSystem(Ridge(), alpha=0.1).fit(X[:200], y_reg[:200]).calibrate(X[200:400], y_reg[200:400])
    e1 = cps.explain(X[400:420], X_cal=X[200:400], y_cal=y_reg[200:400], kind="factual")
    assert cps._explainer_.calibrator_ is cps
    assert e1.weights.shape == (20, 4)
    # Second call uses cached explainer without passing X_cal/y_cal again
    e2 = cps.explain(X[420:430], kind="fast")
    assert e2.weights.shape == (10, 4)

    # 2. Opt-in on VennAbers (reuses calibrated VennAbers!)
    clf = _LogisticSurrogate([2.0, -1.5, 0.0, 0.0])
    va = pc.VennAbers(clf).calibrate(X[200:400], y_bin[200:400])
    ev1 = va.explain(X[400:415], X_cal=X[200:400], y_cal=y_bin[200:400], kind="alternative", ensured=True)
    assert va._explainer_.calibrator_ is va
    assert len(ev1) == 15

    # 3. Opt-in on SplitConformalRegressor
    scr = pc.SplitConformalRegressor(ExtraTrees(n_estimators=20, random_state=0), alpha=0.1)
    scr.fit(X[:200], y_reg[:200]).calibrate(X[200:400], y_reg[200:400])
    es = scr.explain(X[400:410], X_cal=X[200:400], y_cal=y_reg[200:400], kind="factual")
    assert es.weights.shape == (10, 4)


def test_discretizers_numba_numpy_parity():
    rng = np.random.default_rng(9)
    X = rng.normal(size=(300, 5))
    y_cls = (X[:, 0] + 0.5 * X[:, 1] > 0.0).astype(int)
    y_reg = 2.0 * X[:, 0] - X[:, 1] + rng.normal(size=300)

    orig = exp_mod._HAVE_NUMBA
    try:
        d1_c = pc.EntropyDiscretizer().fit(X, y_cls)
        d1_r = pc.RegressorDiscretizer().fit(X, y_reg)
        exp_mod._HAVE_NUMBA = False
        d2_c = pc.EntropyDiscretizer().fit(X, y_cls)
        d2_r = pc.RegressorDiscretizer().fit(X, y_reg)
        for j in range(5):
            np.testing.assert_allclose(d1_c.edges_[j], d2_c.edges_[j], atol=1e-12)
            np.testing.assert_allclose(d1_r.edges_[j], d2_r.edges_[j], atol=1e-12)
    finally:
        exp_mod._HAVE_NUMBA = orig
