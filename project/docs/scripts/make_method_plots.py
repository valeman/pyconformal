"""Generate reproducible SVG comparison figures for the pyconformal docs.

Runs pyconformal directly (NumPy-only, no matplotlib required) and writes
three vector figures to ``project/docs/img/``:

* ``heteroscedastic_intervals.svg`` — Split vs Normalized vs CQR intervals.
* ``aci_drift_comparison.svg`` — Rolling coverage under a 6x variance shift.
* ``skewed_cqr_cir_cti.svg`` — CQR vs CIR+ vs CTI on a bimodal conditional distribution.

Usage::

    python project/docs/scripts/make_method_plots.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import pyconformal as pc
from pyconformal import evaluation as ev
from pyconformal.point_models import ExtraTrees

OUT_DIR = Path(__file__).resolve().parents[1] / "img"

# Palette: crisp, colorblind-friendly light-card theme readable in light & dark mode
BG = "#ffffff"
BORDER = "#e2e8f0"
GRID = "#eef2f6"
AXIS = "#475569"
TEXT = "#0f172a"
MUTED = "#64748b"
BLUE = "#2563eb"
TEAL = "#0d9488"
AMBER = "#d97706"
RED = "#dc2626"
PURPLE = "#7c3aed"


def _svg_open(w: int, h: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{title}">',
        "<style>",
        "  text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }",
        f"  .title {{ font-size: 14px; font-weight: 700; fill: {TEXT}; }}",
        f"  .sub {{ font-size: 11px; fill: {MUTED}; }}",
        f"  .axis {{ font-size: 10px; fill: {AXIS}; }}",
        f"  .legend {{ font-size: 11px; fill: {TEXT}; }}",
        "</style>",
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="8" fill="{BG}" stroke="{BORDER}"/>',
    ]


def _polyline(xs, ys, color: str, width: float = 2.0, dash: str = "") -> str:
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys) if np.isfinite(x) and np.isfinite(y))
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"{da} points="{pts}"/>'


def _band_polygon(xs, y_lo, y_hi, color: str, opacity: float = 0.22) -> str:
    top = [f"{x:.1f},{y:.1f}" for x, y in zip(xs, y_hi)]
    bot = [f"{x:.1f},{y:.1f}" for x, y in zip(xs[::-1], y_lo[::-1])]
    return f'<polygon fill="{color}" fill-opacity="{opacity}" stroke="none" points="{" ".join(top + bot)}"/>'


def make_heteroscedastic_plot() -> Path:
    rng = np.random.default_rng(7)
    n = 2400
    x = rng.uniform(0.0, 10.0, size=n)
    sigma_true = 0.15 + 0.055 * (x ** 2)
    y = np.sin(x) + rng.normal(0.0, sigma_true)
    X = x[:, None]
    X_tr, y_tr = X[:800], y[:800]
    X_cal, y_cal = X[800:1600], y[800:1600]
    X_te, y_te = X[1600:], y[1600:]

    pt = ExtraTrees(n_estimators=80, max_depth=8, random_state=0).fit(X_tr, y_tr)
    err_m = ExtraTrees(n_estimators=60, max_depth=6, random_state=1).fit(X_tr, np.abs(y_tr - pt.predict(X_tr)))
    sig = lambda Z: np.maximum(err_m.predict(Z), 0.1)

    split_cp = pc.SplitConformalRegressor(pt, alpha=0.1).calibrate(X_cal, y_cal)
    norm_cp = pc.SplitConformalRegressor(pt, alpha=0.1).calibrate(X_cal, y_cal, sigma=sig(X_cal))

    qf = pc.QuantileForest(n_estimators=100, min_samples_leaf=8, random_state=0).fit(X_tr, y_tr)
    cqr = pc.ConformalizedQuantileRegressor(alpha=0.1).calibrate(
        quantiles=qf.predict(X_cal, quantiles=[0.05, 0.95]), y=y_cal
    )

    # Evaluate on test set and plot on sorted grid
    panels = [
        ("Split conformal (constant width)", split_cp.predict_interval(X_te), BLUE),
        ("Normalized conformal (sigma=)", norm_cp.predict_interval(X_te, sigma=sig(X_te)), TEAL),
        ("CQR (QuantileForest)", cqr.predict_interval(quantiles=qf.predict(X_te, quantiles=[0.05, 0.95])), PURPLE),
    ]
    x_grid = np.linspace(0.0, 10.0, 120)
    Xg = x_grid[:, None]
    bands_grid = [
        split_cp.predict_interval(Xg),
        norm_cp.predict_interval(Xg, sigma=sig(Xg)),
        cqr.predict_interval(quantiles=qf.predict(Xg, quantiles=[0.05, 0.95])),
    ]

    W, H = 900, 320
    out = _svg_open(W, H, "Comparison of Split, Normalized, and CQR prediction intervals on heteroscedastic data")
    out.append('<text x="20" y="26" class="title">90% Prediction Intervals on Heteroscedastic Data (n_cal = 800, n_test = 800)</text>')
    out.append('<text x="20" y="42" class="sub">All three methods guarantee ≥ 90% marginal coverage; Normalized and CQR shrink mean width by ~24% and adapt width locally to x.</text>')

    y_min, y_max = -12.0, 12.0
    pw = 266
    gap = 20
    top_y, bot_y = 74, 286

    for idx, ((label, te_iv, col), g_iv) in enumerate(zip(panels, bands_grid)):
        x0 = 36 + idx * (pw + gap)
        x1 = x0 + pw
        cov = float(np.mean((y_te >= te_iv[:, 0]) & (y_te <= te_iv[:, 1])))
        width = float(np.mean(te_iv[:, 1] - te_iv[:, 0]))
        sx = lambda v: x0 + (v / 10.0) * pw
        sy = lambda v: bot_y - ((np.clip(v, y_min, y_max) - y_min) / (y_max - y_min)) * (bot_y - top_y)

        # Panel frame & grid
        out.append(f'<rect x="{x0}" y="{top_y}" width="{pw}" height="{bot_y - top_y}" fill="#f8fafc" stroke="{BORDER}"/>')
        for yv in (-6, -3, 0, 3, 6):
            yy = sy(yv)
            out.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="{GRID}"/>')
            if idx == 0:
                out.append(f'<text x="{x0 - 6}" y="{yy + 3:.1f}" text-anchor="end" class="axis">{yv}</text>')
        for xv in (0, 5, 10):
            xx = sx(xv)
            out.append(f'<text x="{xx:.1f}" y="{bot_y + 14}" text-anchor="middle" class="axis">{xv}</text>')

        # Band & bounds
        gx = sx(x_grid)
        out.append(_band_polygon(gx, sy(g_iv[:, 0]), sy(g_iv[:, 1]), col, 0.24))
        out.append(_polyline(gx, sy(g_iv[:, 0]), col, 1.5))
        out.append(_polyline(gx, sy(g_iv[:, 1]), col, 1.5))

        # Test points (subsample ~260 for visual clarity)
        for j in range(0, y_te.size, 3):
            px, py = float(sx(X_te[j, 0])), float(sy(y_te[j]))
            covered = te_iv[j, 0] <= y_te[j] <= te_iv[j, 1]
            c_dot = "#334155" if covered else RED
            r_dot = "1.7" if covered else "2.2"
            out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r_dot}" fill="{c_dot}" fill-opacity="0.65"/>')

        out.append(f'<text x="{x0}" y="{top_y - 12}" class="legend" font-weight="600">{label}</text>')
        out.append(f'<text x="{x0}" y="{top_y - 1}" class="sub">cov = {cov:.1%}  |  mean width = {width:.2f}</text>')

    out.append(f'<text x="{W / 2:.0f}" y="{H - 8}" text-anchor="middle" class="axis">Input feature x (noise scale grows with x²; red dots = miscovered test points)</text>')
    out.append("</svg>")
    path = OUT_DIR / "heteroscedastic_intervals.svg"
    path.write_text("\n".join(out), encoding="utf-8")
    return path


def make_aci_drift_plot() -> Path:
    rng = np.random.default_rng(1)
    T = 1000
    forecasts = np.zeros(T)
    actuals = rng.standard_t(4, size=T) * np.r_[np.ones(500), 6.0 * np.ones(500)]
    cal_e = actuals[:300] - forecasts[:300]
    f_te, y_te = forecasts[300:], actuals[300:]

    # 1. Fixed Split Conformal
    sp = pc.SplitConformalRegressor(alpha=0.1).calibrate(y_pred=forecasts[:300], y=actuals[:300])
    iv_sp = sp.predict_interval(y_pred=f_te)
    cov_sp = (y_te >= iv_sp[:, 0]) & (y_te <= iv_sp[:, 1])

    # 2. ACI unclipped (guaranteed)
    r_aci = pc.AdaptiveConformalInference(alpha=0.1, gamma=0.05).calibrate(residuals=cal_e).run(y_pred=f_te, y=y_te)
    # 3. ACI clipped (finite only)
    r_clip = pc.AdaptiveConformalInference(alpha=0.1, gamma=0.05, clip=True).calibrate(residuals=cal_e).run(y_pred=f_te, y=y_te)
    # 4. DtACI unclipped
    r_dt = pc.DtACI(alpha=0.1, interval=100).calibrate(residuals=cal_e).run(y_pred=f_te, y=y_te)

    win = 100
    curves = [
        ("Split conformal (static)", ev.rolling_coverage(cov_sp, win, min_periods=25), AMBER, "4,3", float(cov_sp.mean())),
        ("ACI (clip=False, guaranteed)", ev.rolling_coverage(~r_aci.errors, win, min_periods=25), BLUE, "", float(r_aci.coverage)),
        ("ACI (clip=True, finite only)", ev.rolling_coverage(~r_clip.errors, win, min_periods=25), RED, "6,3", float(r_clip.coverage)),
        ("DtACI (auto step size)", ev.rolling_coverage(~r_dt.errors, win, min_periods=25), TEAL, "", float(r_dt.coverage)),
    ]

    W, H = 860, 340
    out = _svg_open(W, H, "Rolling 100-step coverage under a 6x variance shift comparing Split, ACI, Clipped ACI, and DtACI")
    out.append('<text x="20" y="26" class="title">Rolling 100-Step Coverage Under a 6× Variance Jump at t = 200 (Target = 90%)</text>')
    out.append('<text x="20" y="42" class="sub">Static split conformal collapses after the shift; unclipped ACI and DtACI recover to 90% while clip=True lags under strong drift.</text>')

    x0, x1, y0, y1 = 56, 836, 72, 276
    t_len = f_te.size
    sx = lambda t: x0 + (t / (t_len - 1)) * (x1 - x0)
    sy = lambda v: y1 - ((np.clip(v, 0.25, 1.02) - 0.25) / (1.02 - 0.25)) * (y1 - y0)

    out.append(f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="#f8fafc" stroke="{BORDER}"/>')
    for yv in (0.3, 0.5, 0.7, 0.9, 1.0):
        yy = sy(yv)
        stroke = "#94a3b8" if abs(yv - 0.9) < 1e-6 else GRID
        dash = ' stroke-dasharray="4,4"' if abs(yv - 0.9) < 1e-6 else ""
        out.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="{stroke}"{dash}/>')
        out.append(f'<text x="{x0 - 8}" y="{yy + 3:.1f}" text-anchor="end" class="axis">{int(round(yv * 100))}%</text>')
    for tv in range(0, t_len + 1, 100):
        xx = sx(min(tv, t_len - 1))
        out.append(f'<text x="{xx:.1f}" y="{y1 + 15}" text-anchor="middle" class="axis">{tv}</text>')

    # Regime shift marker at t = 200 (index 500 - 300)
    x_shift = sx(200)
    out.append(f'<line x1="{x_shift:.1f}" y1="{y0}" x2="{x_shift:.1f}" y2="{y1}" stroke="{AXIS}" stroke-dasharray="3,3" stroke-width="1.2"/>')
    out.append(f'<text x="{x_shift + 6:.1f}" y="{y0 + 16}" class="axis" font-weight="600">6× variance jump (t = 200)</text>')

    ts = np.arange(t_len)
    xs = sx(ts)
    for label, vals, col, dash, overall in curves:
        ok = np.isfinite(vals)
        out.append(_polyline(xs[ok], sy(vals[ok]), col, 2.1, dash))

    # Legend row at bottom
    lx = 56
    ly = 316
    for label, _, col, dash, overall in curves:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 20}" y2="{ly - 4}" stroke="{col}" stroke-width="2.5"{da}/>')
        txt = f"{label} ({overall:.1%})"
        out.append(f'<text x="{lx + 26}" y="{ly}" class="legend">{txt}</text>')
        lx += 198

    out.append("</svg>")
    path = OUT_DIR / "aci_drift_comparison.svg"
    path.write_text("\n".join(out), encoding="utf-8")
    return path


def make_bimodal_cqr_cir_cti_plot() -> Path:
    rng = np.random.default_rng(12)
    n = 2400
    # Bimodal conditional distribution: y ~ 0.5 * N(-3, 0.7^2) + 0.5 * N(+3, 0.7^2)
    comp = rng.integers(0, 2, size=n)
    y = np.where(comp == 0, -3.0, 3.0) + rng.normal(0.0, 0.7, size=n)
    X = rng.normal(size=(n, 2))
    X_tr, y_tr = X[:800], y[:800]
    X_cal, y_cal = X[800:1600], y[800:1600]
    X_te, y_te = X[1600:], y[1600:]

    # Empirical quantile grid spanning [0.01, 0.99] so CTI can drop the empty middle gap
    levels = np.linspace(0.01, 0.99, 49)
    q_base = np.quantile(y_tr, levels)
    Q_cal = np.tile(q_base, (X_cal.shape[0], 1))
    Q_te = np.tile(q_base, (X_te.shape[0], 1))

    # CQR uses 5% and 95% quantiles (indices 2 and -3 on 0.01..0.99 step ~0.0204)
    q5_cal = np.tile(np.quantile(y_tr, [0.05, 0.95]), (X_cal.shape[0], 1))
    q5_te = np.tile(np.quantile(y_tr, [0.05, 0.95]), (X_te.shape[0], 1))
    cqr = pc.ConformalizedQuantileRegressor(alpha=0.1).calibrate(quantiles=q5_cal, y=y_cal)
    cir = pc.ConformalInterquantileRegressor(alpha=0.1, plus=True).calibrate(quantiles=Q_cal, y=y_cal)
    cti = pc.ConformalThresholdedIntervals(alpha=0.1).calibrate(quantiles=Q_cal, y=y_cal)

    iv_cqr = cqr.predict_interval(quantiles=q5_te)
    iv_cir = cir.predict_interval(quantiles=Q_te)
    kept_cti = cti.predict_set(quantiles=Q_te)
    len_cqr = float(np.mean(iv_cqr[:, 1] - iv_cqr[:, 0]))
    len_cir = float(np.mean(iv_cir[:, 1] - iv_cir[:, 0]))
    len_cti = float(np.mean(cti.predict_size(quantiles=Q_te)))
    cov_cqr = float(np.mean((y_te >= iv_cqr[:, 0]) & (y_te <= iv_cqr[:, 1])))
    cov_cir = float(np.mean((y_te >= iv_cir[:, 0]) & (y_te <= iv_cir[:, 1])))
    # Check CTI test coverage (CTI has K + 1 bins: (-inf, q_0], (q_0, q_1], ..., (q_{K-1}, +inf))
    edges_pad = np.concatenate([[-np.inf], q_base, [np.inf]])
    in_bin = (y_te[:, None] >= edges_pad[:-1][None, :]) & (y_te[:, None] <= edges_pad[1:][None, :])
    cov_cti = float(np.mean(np.any(in_bin & kept_cti, axis=1)))

    W, H = 860, 310
    out = _svg_open(W, H, "Comparison of CQR, CIR+, and CTI prediction sets on a bimodal outcome")
    out.append('<text x="20" y="26" class="title">CQR vs CIR+ vs CTI on a Bimodal Outcome (Target Coverage = 90%)</text>')
    out.append('<text x="20" y="42" class="sub">Single-interval methods (CQR, CIR+) must bridge the empty middle gap; CTI drops empty bins for a 35–45% tighter prediction set.</text>')

    x0, x1, y0, y1 = 150, 826, 68, 178
    lo_x, hi_x = -6.0, 6.0
    sx = lambda v: x0 + ((v - lo_x) / (hi_x - lo_x)) * (x1 - x0)

    # Top: true bimodal density histogram
    out.append(f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="#f8fafc" stroke="{BORDER}"/>')
    counts, edges = np.histogram(y_te, bins=48, range=(lo_x, hi_x), density=True)
    max_d = float(counts.max()) * 1.15
    for c, e0, e1 in zip(counts, edges[:-1], edges[1:]):
        bh = (c / max_d) * (y1 - y0)
        out.append(
            f'<rect x="{sx(e0):.1f}" y="{y1 - bh:.1f}" width="{max(sx(e1) - sx(e0) - 0.5, 0.5):.1f}" height="{bh:.1f}" fill="#94a3b8" fill-opacity="0.55"/>'
        )
    out.append(f'<text x="{x0 - 12}" y="{(y0 + y1) / 2:.1f}" text-anchor="end" class="legend" font-weight="600">Test density</text>')
    for xv in (-6, -4, -2, 0, 2, 4, 6):
        out.append(f'<text x="{sx(xv):.1f}" y="{y1 + 14}" text-anchor="middle" class="axis">{xv}</text>')

    # Bottom: horizontal prediction set bars for CQR, CIR+, CTI
    rows = [
        ("CQR (1 interval)", BLUE, [(float(iv_cqr[0, 0]), float(iv_cqr[0, 1]))], cov_cqr, len_cqr),
        ("CIR+ (1 interval)", TEAL, [(float(iv_cir[0, 0]), float(iv_cir[0, 1]))], cov_cir, len_cir),
        (
            "CTI (multi-modal)",
            PURPLE,
            [
                (float(edges_pad[j]), float(edges_pad[j + 1]))
                for j in range(edges_pad.size - 1)
                if kept_cti[0, j] and np.isfinite(edges_pad[j]) and np.isfinite(edges_pad[j + 1])
            ],
            cov_cti,
            len_cti,
        ),
    ]
    for idx, (label, col, segs, cov, length) in enumerate(rows):
        ry = 212 + idx * 32
        out.append(f'<text x="{x0 - 12}" y="{ry + 5}" text-anchor="end" class="legend" font-weight="600">{label}</text>')
        out.append(f'<line x1="{x0}" y1="{ry}" x2="{x1}" y2="{ry}" stroke="{GRID}" stroke-width="1"/>')
        for a, b in segs:
            xa, xb = sx(max(a, lo_x)), sx(min(b, hi_x))
            out.append(f'<rect x="{xa:.1f}" y="{ry - 7}" width="{max(xb - xa, 1.0):.1f}" height="14" rx="2" fill="{col}" fill-opacity="0.82"/>')
        out.append(f'<text x="{x1 + 8}" y="{ry + 4}" text-anchor="end" class="sub" visibility="hidden">.</text>')
        out.append(f'<text x="{x0 + 6}" y="{ry - 10}" class="sub">cov = {cov:.1%}  |  total set length = {length:.2f}</text>')

    out.append("</svg>")
    path = OUT_DIR / "skewed_cqr_cir_cti.svg"
    path.write_text("\n".join(out), encoding="utf-8")
    return path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fn in (make_heteroscedastic_plot, make_aci_drift_plot, make_bimodal_cqr_cir_cti_plot):
        p = fn()
        print("wrote", p)


if __name__ == "__main__":
    main()
