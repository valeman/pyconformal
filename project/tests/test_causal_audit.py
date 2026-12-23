"""Tests for Causal Conformal Forecasting certification suite (pyconformal)."""

from __future__ import annotations

import numpy as np

from pyconformal import (
    CausalConformalCertificate,
    ConformalAutoETS,
    ConformalSSA,
    audit_batch_counterfactual,
    audit_calibration_causality,
    audit_martingale_impossibility,
    audit_prefix_causality,
    certify_causal_conformal,
)


def test_prefix_causality_passes_clean_and_catches_global_scaler():
    def clean_predictor(y_full: np.ndarray, t: int) -> tuple[float, float, float]:
        hist = y_full[:t]
        mu = float(np.mean(hist[-12:]))
        sd = float(np.std(hist[-12:]) + 1e-6)
        return mu, mu - 1.96 * sd, mu + 1.96 * sd

    def leaky_global_scaler(y_full: np.ndarray, t: int) -> tuple[float, float, float]:
        # Classic bug: normalize full series BEFORE splitting at t
        mu = float(np.nanmean(y_full))
        sd = float(np.nanstd(y_full) + 1e-6)
        z = (y_full - mu) / sd
        pred_z = float(np.mean(z[:t][-12:]))
        pred = pred_z * sd + mu
        return pred, pred - 1.96 * sd, pred + 1.96 * sd

    chk_clean = audit_prefix_causality(clean_predictor)
    assert chk_clean.passed is True
    assert chk_clean.statistic == 0.0

    chk_leaky = audit_prefix_causality(leaky_global_scaler)
    assert chk_leaky.passed is False
    assert chk_leaky.statistic > 1.0


def test_batch_counterfactual_catches_cross_batch_attention():
    def causal_batch(batch: list[np.ndarray]) -> np.ndarray:
        return np.array([float(row[-1]) for row in batch], dtype=np.float64)

    def leaky_cross_batch(batch: list[np.ndarray]) -> np.ndarray:
        # Simulates bidirectional cross-batch mixing (e.g., cross_learning=True)
        last_vals = np.array([float(row[-1]) for row in batch], dtype=np.float64)
        batch_mean = float(np.mean(last_vals))
        return 0.6 * last_vals + 0.4 * batch_mean

    chk_clean = audit_batch_counterfactual(causal_batch)
    assert chk_clean.passed is True
    assert chk_clean.statistic == 0.0

    chk_leaky = audit_batch_counterfactual(leaky_cross_batch)
    assert chk_leaky.passed is False
    assert chk_leaky.statistic > 10.0


def test_martingale_impossibility_passes_causal_and_catches_peek():
    def causal_walk(origins: list[np.ndarray]) -> np.ndarray:
        return np.array([float(h[-1]) for h in origins], dtype=np.float64)

    def leaky_batch_peek(origins: list[np.ndarray]) -> np.ndarray:
        # Row i peeks at Row i+1's last value (y_t)
        out = np.empty(len(origins), dtype=np.float64)
        for i in range(len(origins)):
            if i + 1 < len(origins):
                out[i] = 0.5 * float(origins[i][-1]) + 0.5 * float(origins[i + 1][-1])
            else:
                out[i] = float(origins[i][-1])
        return out

    chk_clean, stats_clean = audit_martingale_impossibility(causal_walk)
    assert chk_clean.passed is True
    assert stats_clean["p_value"] >= 0.05

    chk_leaky, stats_leaky = audit_martingale_impossibility(leaky_batch_peek)
    assert chk_leaky.passed is False
    assert stats_leaky["corr"] > 0.7
    assert stats_leaky["p_value"] < 1e-6


def test_calibration_causality_online_aci_vs_retrospective_pool():
    def causal_online_aci(y_full: np.ndarray, t0: int) -> tuple[np.ndarray, np.ndarray]:
        n = len(y_full)
        lo = np.empty(n - t0, dtype=np.float64)
        hi = np.empty(n - t0, dtype=np.float64)
        res = list(np.abs(np.diff(y_full[:t0])))
        alpha_t = 0.05
        for i, t in enumerate(range(t0, n)):
            pred = y_full[t - 1]
            q_level = min(1.0, max(0.0, 1.0 - alpha_t))
            q = float(np.quantile(res[-60:], q_level))
            lo[i] = pred - q
            hi[i] = pred + q
            err = 1.0 if (y_full[t] < lo[i] or y_full[t] > hi[i]) else 0.0
            alpha_t = alpha_t + 0.01 * (0.05 - err)
            res.append(abs(y_full[t] - pred))
        return lo, hi

    def leaky_retrospective_pool(y_full: np.ndarray, t0: int) -> tuple[np.ndarray, np.ndarray]:
        # Classic calibration leak: compute quantile over ALL residuals including future
        all_res = np.abs(np.diff(y_full))
        q = float(np.quantile(all_res, 0.95))
        preds = y_full[t0 - 1 : -1]
        return preds - q, preds + q

    chk_clean, stats_clean = audit_calibration_causality(causal_online_aci)
    assert chk_clean.passed is True
    assert stats_clean["max_diff"] == 0.0
    assert stats_clean["crossing_rate"] == 0.0

    chk_leaky, stats_leaky = audit_calibration_causality(leaky_retrospective_pool)
    assert chk_leaky.passed is False
    assert stats_leaky["max_diff"] > 1.0


def test_certify_real_pyconformal_estimators():
    cert_ets = certify_causal_conformal(
        estimator_factory=lambda: ConformalAutoETS(seasonal_period=12),
        martingale_origins=40,
    )
    assert isinstance(cert_ets, CausalConformalCertificate)
    assert cert_ets.certified is True, cert_ets.summary()
    assert cert_ets.max_prefix_diff == 0.0
    d = cert_ets.to_dict()
    assert d["certified"] is True
    assert "prefix_poisoning" in d["checks"]

    cert_ssa = certify_causal_conformal(
        estimator_factory=lambda: ConformalSSA(L=12),
        martingale_origins=40,
    )
    assert cert_ssa.certified is True, cert_ssa.summary()
    assert cert_ssa.max_prefix_diff == 0.0
