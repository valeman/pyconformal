"""Part II Benchmark Study: ConformalizedMultiQuantileRegressor across
CatBoost MultiQuantile and QuantileForest vs raw uncalibrated multi-quantile
and manual single-level CQR loops.

Metrics: ACE (Average Calibration Error), Max Calibration Error, 90%/50%
empirical coverage, Mean Pinball Loss, Quantile CRPS, Weighted Interval Score
(WIS), Quantile Crossing Rate, and Runtime Speedup.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
from sklearn.datasets import load_diabetes, make_friedman1
from sklearn.model_selection import train_test_split

import pyconformal as pc

warnings.filterwarnings("ignore")

ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
QLEVELS = np.round(np.linspace(0.05, 0.95, 19), 6)  # 9 symmetric pairs + 0.50 median


def eval_multiquantile(y_true: np.ndarray, Q: np.ndarray, alphas=ALPHAS, qlevels=QLEVELS) -> dict:
    """Compute full suite of probabilistic forecasting metrics on (n, 19) quantiles."""
    y = np.asarray(y_true, dtype=float).ravel()
    # 1. Pinball loss & Quantile CRPS (exact proper scoring rules)
    diff = y[:, None] - Q
    pinball = np.mean(np.maximum(qlevels[None, :] * diff, (qlevels[None, :] - 1.0) * diff))
    crps = 2.0 * pinball

    # 2. Crossing rate (% of rows with any adjacent quantile inversion)
    crossing_rate = float(np.mean(np.any(np.diff(Q, axis=1) < -1e-12, axis=1)))

    # 3. Per-level empirical coverage, ACE, Max-CE, and Bracher et al. (2021) WIS
    med_idx = int(np.argmin(np.abs(qlevels - 0.5)))
    abs_err_med = np.abs(y - Q[:, med_idx])
    cov_errs = []
    cov_map = {}
    wis_num = 0.5 * abs_err_med
    for a in alphas:
        i_lo = int(np.argmin(np.abs(qlevels - a / 2.0)))
        i_hi = int(np.argmin(np.abs(qlevels - (1.0 - a / 2.0))))
        lo, hi = Q[:, i_lo], Q[:, i_hi]
        cov = float(np.mean((y >= lo) & (y <= hi)))
        cov_map[a] = cov
        cov_errs.append(abs(cov - (1.0 - a)))
        # Interval score at level a: (hi - lo) + (2/a)*(lo - y)_+ + (2/a)*(y - hi)_+
        is_a = (hi - lo) + (2.0 / a) * np.maximum(lo - y, 0.0) + (2.0 / a) * np.maximum(y - hi, 0.0)
        wis_num = wis_num + (a / 2.0) * is_a
    wis = float(np.mean(wis_num / (len(alphas) + 0.5)))
    return {
        "ace": float(np.mean(cov_errs)),
        "max_ce": float(np.max(cov_errs)),
        "cov90": cov_map[0.1],
        "cov50": cov_map[0.5],
        "pinball": float(pinball),
        "crps": float(crps),
        "wis": wis,
        "crossing": crossing_rate,
    }


def run_dataset(name: str, X: np.ndarray, y: np.ndarray):
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.50, random_state=42)
    X_cal, X_te, y_cal, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=42)

    models = {
        "CatBoost MultiQuantile": pc.QuantileBooster(
            "catboost", levels=QLEVELS, iterations=400, depth=6, learning_rate=0.06, random_seed=42
        ),
        "QuantileForest (Numba)": pc.QuantileForest(
            n_estimators=100, min_samples_leaf=5, random_state=42
        ),
    }

    print(f"\n==================== {name} (tr={len(X_tr)}, cal={len(X_cal)}, te={len(X_te)}, d={X.shape[1]}) ====================")
    for mname, model in models.items():
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        t_fit = (time.perf_counter() - t0) * 1000
        Q_cal = model.predict(X_cal, quantiles=list(QLEVELS))
        Q_te = model.predict(X_te, quantiles=list(QLEVELS))

        # 1. Raw uncalibrated multi-quantile
        r_raw = eval_multiquantile(y_te, Q_te)

        # 2. ConformalizedMultiQuantileRegressor (symmetric=True, enforce_monotonicity=True)
        mq_sym = pc.ConformalizedMultiQuantileRegressor(
            alpha=ALPHAS, quantile_levels=QLEVELS, symmetric=True, enforce_monotonicity=True
        ).calibrate(multiquantiles=Q_cal, y=y_cal)
        Q_sym = mq_sym.predict_quantiles(multiquantiles=Q_te)
        r_sym = eval_multiquantile(y_te, Q_sym)

        # 3. ConformalizedMultiQuantileRegressor (symmetric=False, balanced tails, enforce_monotonicity=True)
        mq_asym = pc.ConformalizedMultiQuantileRegressor(
            alpha=ALPHAS, quantile_levels=QLEVELS, symmetric=False, enforce_monotonicity=True
        ).calibrate(multiquantiles=Q_cal, y=y_cal)
        Q_asym = mq_asym.predict_quantiles(multiquantiles=Q_te)
        r_asym = eval_multiquantile(y_te, Q_asym)

        # 4. ConformalizedMultiQuantileRegressor WITHOUT monotonicity enforcement (to see crossing rate)
        mq_nomono = pc.ConformalizedMultiQuantileRegressor(
            alpha=ALPHAS, quantile_levels=QLEVELS, symmetric=True, enforce_monotonicity=False
        ).calibrate(multiquantiles=Q_cal, y=y_cal)
        r_nomono = eval_multiquantile(y_te, mq_nomono.predict_quantiles(multiquantiles=Q_te))

        print(f"\n  Base model: {mname} (fit={t_fit:.0f}ms)")
        print(f"  {'Method':34s} | {'ACE':>6s} | {'MaxCE':>6s} | {'Cov90':>6s} | {'Cov50':>6s} | {'CRPS':>7s} | {'WIS':>7s} | {'Cross%':>6s}")
        print(f"  {'-' * 96}")
        for label, r in [
            ("Raw MultiQuantile (uncalibrated)", r_raw),
            ("MQ-CQR (symmetric, mono=False)", r_nomono),
            ("MQ-CQR (symmetric, mono=True)", r_sym),
            ("MQ-CQR (asymmetric, mono=True)", r_asym),
        ]:
            print(
                f"  {label:34s} | {r['ace']:6.4f} | {r['max_ce']:6.4f} | {r['cov90']:6.3f} | "
                f"{r['cov50']:6.3f} | {r['crps']:7.4f} | {r['wis']:7.4f} | {100*r['crossing']:5.1f}%"
            )


def bench_speed():
    print("\n==================== RUNTIME BENCHMARK: Vectorized MQ-CQR vs Manual CQR Loop ====================")
    rng = np.random.default_rng(0)
    alphas_19 = [round(0.05 * k, 2) for k in range(1, 20)]  # 19 miscoverage levels -> 38 quantiles
    levels = np.array(sorted({round(a / 2, 12) for a in alphas_19} | {round(1 - a / 2, 12) for a in alphas_19}))
    for n in (5_000, 50_000):
        Q_cal = np.sort(rng.normal(size=(n, levels.size)), axis=1)
        y_cal = rng.normal(0, 1.5, size=n)
        Q_te = np.sort(rng.normal(size=(n, levels.size)), axis=1)

        # Warmup
        pc.ConformalizedMultiQuantileRegressor(alpha=alphas_19).calibrate(multiquantiles=Q_cal[:100], y=y_cal[:100]).predict_interval(multiquantiles=Q_te[:100])

        t0 = time.perf_counter()
        mq = pc.ConformalizedMultiQuantileRegressor(alpha=alphas_19).calibrate(multiquantiles=Q_cal, y=y_cal)
        _ = mq.predict_interval(multiquantiles=Q_te)
        t_mq = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        out = {}
        for a in alphas_19:
            i_lo = int(np.argmin(np.abs(levels - a / 2)))
            i_hi = int(np.argmin(np.abs(levels - (1 - a / 2))))
            c = pc.ConformalizedQuantileRegressor(alpha=a).calibrate(quantiles=Q_cal[:, [i_lo, i_hi]], y=y_cal)
            out[a] = c.predict_interval(quantiles=Q_te[:, [i_lo, i_hi]])
        t_loop = (time.perf_counter() - t0) * 1000

        print(f"  n={n:6d}, M=19 levels (38 quantiles): MQ-CQR={t_mq:7.2f} ms vs Manual CQR Loop={t_loop:7.2f} ms  ({t_loop / max(t_mq, 1e-6):.2f}x speedup)")


def main():
    # 1. Real dataset: Diabetes (small-n, classic overfitting of raw boosting quantiles!)
    diab = load_diabetes()
    run_dataset("Diabetes (real, small-n)", diab.data, diab.target)

    # 2. Friedman #1 with heteroscedastic noise (non-linear 10-D)
    rng = np.random.default_rng(42)
    X_f, y_f_clean = make_friedman1(n_samples=4000, n_features=10, noise=0.0, random_state=42)
    y_f = y_f_clean + (0.5 + 2.5 * X_f[:, 0]) * rng.normal(size=4000)
    run_dataset("Friedman #1 Heteroscedastic", X_f, y_f)

    # 3. Skewed & heavy-tailed (log-normal / Student-t shocks, realistic financial/weather forecasting)
    X_s = rng.uniform(-2.0, 2.0, size=(5000, 8))
    mu = 2.0 * np.sin(X_s[:, 0]) + X_s[:, 1] ** 2 - 0.8 * X_s[:, 2]
    scale = 0.4 + 0.9 * np.abs(X_s[:, 0])
    y_s = mu + scale * (rng.standard_t(df=3, size=5000) + 0.6 * rng.exponential(1.0, size=5000))
    run_dataset("Skewed Heavy-Tailed (t_3 + Exp)", X_s, y_s)

    bench_speed()


if __name__ == "__main__":
    main()
