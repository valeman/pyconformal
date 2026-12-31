<!-- requires: -->
# Multimodal & multiview conformal prediction

Distribution-free prediction intervals, prediction sets, Venn-Abers calibrated probabilities, and exchangeability/memorization shift diagnostics for **multimodal tabular ensembles** (tables combining numeric, categorical, text, and image embeddings across multiple fine-tuned and frozen encoder views).

| | |
|---|---|
| **Use it when** | You ensemble predictions across multiple representation views (e.g., fine-tuned LoRA views + frozen text/vision encoder layers with CatBoost, LightGBM, TabICLv2, or TabPFNv2) and want valid uncertainty intervals/sets plus shift auditing. |
| **Guarantee** | Exact finite-sample marginal coverage $\ge 1 - \alpha$ under exchangeability of calibration and test splits (calibrated strictly outside encoder fine-tuning). |
| **In the library** | `MultiviewConformalRegressor`, `MultiviewConformalClassifier`, `OnlineMultiviewConformalRegressor`, `OnlineMultiviewResult`, `embedding_shift_diagnostic` |
| **Example needs** | pyconformal |

!!! warning "Encoder memorization vs. marginal embedding shift"
    Fine-tuned multimodal encoders can memorize calibration labels without shifting the marginal embedding distribution $P(Z)$ — causing naive split conformal calibration inside the fine-tuned training split to undercover by 2–3 percentage points even when linear $P(Z)$ shift AUC sits near `0.50`. Pass both embeddings **and** calibration/test nonconformity scores (`scores_cal=`, `scores_test=`) to `embedding_shift_diagnostic` to detect both marginal $P(Z)$ covariate shift and conditional $P(Y \mid Z)$ memorization shift.

## Minimal example

Copy, paste, run.

```python
import numpy as np
from pyconformal import (
    MultiviewConformalRegressor,
    MultiviewConformalClassifier,
    embedding_shift_diagnostic,
)

rng = np.random.default_rng(42)

# 1. Multiview conformal regression (e.g., 4 tuned views + 4 frozen views)
n_cal, n_test, n_views = 400, 600, 8
tuned_mask = np.array([True] * 4 + [False] * 4)
noise = np.where(rng.random(n_cal + n_test) < 0.25, 2.5, 0.4)
y_true = rng.normal(0.0, 2.0, size=n_cal + n_test)
# Hard inputs exhibit higher cross-view disagreement
Y_views = y_true[:, None] + noise[:, None] * rng.normal(size=(n_cal + n_test, n_views))

reg = MultiviewConformalRegressor(alpha=0.10, sigma_mode="std")
reg.fit(Y_views[:n_cal], y_true[:n_cal], tuned_mask=tuned_mask)
ev_reg = reg.evaluate(Y_views[n_cal:], y_true[n_cal:])
print(f"MultiviewReg (std): cov90={ev_reg['coverage']:.3f}  wsc90={ev_reg['wsc']:.3f}  crps={ev_reg['crps']:.3f}")

# 2. Multiview conformal classification + Venn-Abers probability calibration
n_classes = 4
logits = rng.normal(0.0, 1.8, size=(n_cal + n_test, n_classes))
P_true = np.exp(logits - logits.max(1, keepdims=True))
P_true /= P_true.sum(1, keepdims=True)
y_cls = np.array([rng.choice(n_classes, p=p) for p in P_true])
P_views = np.empty((n_cal + n_test, n_views, n_classes))
for v in range(n_views):
    lv = logits + rng.normal(0.0, 0.35, size=logits.shape)
    ev = np.exp(lv - lv.max(1, keepdims=True))
    P_views[:, v, :] = ev / ev.sum(1, keepdims=True)

clf = MultiviewConformalClassifier(
    alpha=0.10, pooling="geometric", score="aps", calibrate_proba="venn_abers", random_state=42
)
clf.fit(P_views[:n_cal], y_cls[:n_cal])
ev_clf = clf.evaluate(P_views[n_cal:], y_cls[n_cal:])
print(f"MultiviewClf (VA):  cov90={ev_clf['coverage']:.3f}  avg_size={ev_clf['avg_set_size']:.2f}  log_loss={ev_clf['log_loss']:.3f}")

# 3. Marginal embedding + score-memorization shift diagnostic
X_cal_emb = rng.normal(size=(200, 64))
X_test_emb = rng.normal(size=(200, 64))
s_cal = rng.exponential(scale=0.6, size=200)   # memorized calibration residuals
s_test = rng.exponential(scale=1.1, size=200)  # held-out test residuals
diag = embedding_shift_diagnostic(
    X_cal_emb, X_test_emb, scores_cal=s_cal, scores_test=s_test, n_permutations=100, random_state=0
)
print(f"Shift audit: type={diag['shift_type']}  emb_auc={diag['auc']:.3f}  score_auc={diag['score_shift_auc']:.3f}  p={diag['score_shift_p_value']:.4f}")
```

## Online & multimodal time-series forecasting (`OnlineMultiviewConformalRegressor`)

For sequential forecasting across multiple model families or modalities (e.g., numerical lags + text reports + diverse statistical/ML/foundation forecasters), `OnlineMultiviewConformalRegressor` combines Huber-capped Fixed-Share Hedge (or `top_k_hedge` / `median`) with strictly causal epistemic + aleatoric scale normalization (`sigma_mode="epistemic_aleatoric"`) and delayed-feedback `horizon`-step online conformal tracking (`method="nexcp_aci"`):

```python
import numpy as np
from pyconformal import OnlineMultiviewConformalRegressor

rng = np.random.default_rng(7)
T, V = 200, 5
vol = 0.25 + 1.2 * (np.arange(T) % 50 >= 30)
y = np.cumsum(rng.normal(0.0, 0.2, size=T)) + rng.normal(0.0, vol)
Y_views = y[:, None] + rng.normal(0.0, 0.45 * vol[:, None], size=(T, V))
Y_views[80:, 0] = 1e6  # single rogue view diverges — Hedge/median stays bounded

forecaster = OnlineMultiviewConformalRegressor(
    alpha=0.10,
    horizon=1,
    agg="hedge",
    sigma_mode="epistemic_aleatoric",
    method="nexcp_aci",
    warmup=25,
)
res = forecaster.run(Y_views, y)
print(res.evaluate())
```

## More

- Full argument list: [API reference](../api.md)
- All methods: [what's inside](../whats-inside.md)
