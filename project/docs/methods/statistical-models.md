<!-- requires: -->
# Statistical models and prediction intervals

Use a single fit for classical coefficient inference, hypothesis and influence diagnostics, and held-out split-conformal prediction.
The design matrix includes any intercept. Add it once before splitting the rows.

```python
import numpy as np
import pyconformal.statsmodels.api as sm

rng = np.random.default_rng(42)
X = sm.add_constant(rng.normal(size=(500, 3)))
y = 1 + 2 * X[:, 1] + rng.standard_t(3, size=500)
fit = sm.OLS(y[:250], X[:250]).fit(cov_type="HC3")
coefficient_ci = fit.conf_int(alpha=0.05)
f_res = fit.f_test([0, 1, 0, 0])
infl = fit.get_influence()
cal = fit.calibrate(X[250:450], y[250:450])
intervals = cal.predict_interval(X[450:], alpha=0.1)
assert coefficient_ci.shape == (4, 2)
assert f_res.pvalue < 1e-3 and infl.hat_matrix_diag.shape == (250,)
assert intervals.shape == (50, 2)
```

## Which result answers the question?

| Question | Use | Condition |
|---|---|---|
| How precisely did I estimate a slope? | `fit.conf_int()`, `fit.f_test()`, `fit.wald_test()` | Classical model assumptions or `HC0`–`HC3`, `cluster`, `HAC` covariance |
| What range should cover a new outcome? | `cal.predict_interval()` | Calibration and test scores exchangeable given training |
| Which binary or multi-class labels should I retain? | `cal.predict_set()` (`Logit`, `Probit`, `MNLogit`) | Same split assumption; columns align with `0, 1` or `classes_` |
| How do I estimate panel fixed effects or staggered DiD? | `sm.PanelOLS`, `sm.EventStudyDiD` | Entity/time fixed effects with entity-clustered CR1 SEs & Sun–Abraham IW |
| How do I model clustered/hierarchical data? | `sm.MixedLM`, `sm.GEE` | Woodbury-profiled REML/ML + cluster-level conformal calibration; Liang–Zeger GEE |
| How do I fit ordinal, survival, or censored regression? | `sm.OrderedModel`, `sm.CoxPH`, `sm.Tobit` | Contiguous ordinal conformal sets; IPCW survival lower bounds; boundary-clipped intervals |
| How do I fit multivariate VAR, volatility GARCH, or unit-root tests? | `sm.VAR`, `sm.GARCH`, `sm.adfuller`, `sm.kpss` | Marginal & ellipsoidal VAR forecast bands; volatility-scaled GARCH conformal return intervals |
| How do I study regularized coefficients? | `ConformalRidge`, `ConformalLasso`, `ConformalElasticNet` | Estimator-specific assumptions, including pre-specified feature sets |

Split prediction gives marginal coverage. Freeze training and tuning before calibration.
An extreme coverage level can produce an infinite endpoint. Count intervals (`Poisson`,
`NegativeBinomial`, `ZeroInflatedPoisson`) respect the nonnegative integer support.
Binary and multi-class sets may be empty or contain multiple labels.
For positive or count responses, `score="pearson"` scales errors using the fitted variance
function. Specify the score before examining calibration residuals.

## Array API

- `OLS`, `WLS` and `GLS` fit full-column-rank linear designs with `nonrobust`, `HC0`–`HC3`,
  `cluster` (`cov_kwds={"groups": ...}`), and `HAC` (`cov_kwds={"maxlags": ...}`) covariance,
  plus `fvalue`, `f_pvalue`, `f_test`, `wald_test`, and `get_influence()`.
- `RLM` fits Huber regression. `QuantReg` fits linear quantile regression via Portnoy–Koenker
  Frisch–Newton interior-point with exact dual optimality certification.
- `GLM` supports Gaussian identity, Bernoulli logit or probit, Poisson log,
  Gamma inverse or log, and fixed-dispersion NB2 log, with `offset=` and `exposure=`.
- `Logit`, `Probit`, `Poisson`, `NegativeBinomial` (estimated-dispersion NB2 MLE),
  `ZeroInflatedPoisson`, and `MNLogit` provide discrete-outcome likelihood fits and
  support-respecting conformal intervals or LAC prediction sets.
- `PanelOLS` absorbs one-way or two-way fixed effects (balanced or unbalanced) with
  entity-clustered CR1 SEs and split-conformal prediction. `EventStudyDiD` implements
  Sun–Abraham interaction-weighted and TWFE dynamic event studies with joint pre-trend F-tests.
- `MixedLM` fits random-intercept and random-slope linear mixed models via Woodbury-profiled
  REML/ML with cluster-level (`level="cluster"|"cluster_simultaneous"`) conformal intervals;
  `GEE` provides Liang–Zeger sandwich inference with `Independence`, `Exchangeable`, and `Autoregressive` structures.
- `OrderedModel` fits cumulative-link ordinal logit/probit with contiguous conformal prediction sets;
  `CoxPH` (`PHReg`) fits Breslow/Efron partial likelihood with IPCW conformal survival lower bounds;
  `Tobit` fits left-, right-, or two-sided censored normal regression via Olsen's globally concave MLE.
- `VAR` provides lag IC selection, orthogonalized IRF/FEVD, Granger causality tests, and
  marginal/ellipsoidal conformal forecast bands; `GARCH` provides QML conditional volatility
  with volatility-scaled conformal return intervals; `adfuller` and `kpss` test stationarity.
- Use `sm.tsa` for `VAR`, `GARCH`, `adfuller`, `kpss`, and the native conformal forecasters.

```python
import numpy as np
import pyconformal.statsmodels.api as sm

rng = np.random.default_rng(42)
groups = np.repeat(np.arange(35), 6)
X = sm.add_constant(rng.normal(size=(210, 2)))
y = X @ [1.0, 2.0, -0.5] + rng.normal(scale=1.2, size=35)[groups] + rng.normal(scale=0.6, size=210)
m = sm.MixedLM(y[groups < 25], X[groups < 25], groups=groups[groups < 25]).fit(reml=True)
pi = m.calibrate(X[(groups >= 25) & (groups < 30)], y[(groups >= 25) & (groups < 30)],
                 groups=groups[(groups >= 25) & (groups < 30)], level="cluster").predict_interval(X[groups >= 30], alpha=0.1)
assert pi.shape == (30, 2) and np.all(pi[:, 0] <= pi[:, 1])
```

```python
import numpy as np
import pyconformal.statsmodels.api as sm

rng = np.random.default_rng(77)
n_u, t_max = 40, 6
entity = np.repeat(np.arange(n_u), t_max)
time = np.tile(np.arange(t_max), n_u)
first_treat = np.repeat(np.array([3.0] * 15 + [4.0] * 15 + [np.inf] * 10), t_max)
eff = np.where((first_treat == 3.0) & (time >= 3), 2.0,
      np.where((first_treat == 4.0) & (time >= 4), 4.0, 0.0))
y = rng.normal(size=n_u)[entity] + 0.2 * time + eff + rng.normal(scale=0.5, size=n_u * t_max)
es = sm.EventStudyDiD(y, entity, time, first_treat, estimator="sun_abraham").fit()
assert es.att > 1.5 and es.pretrend_test().pvalue > 0.01
```

Separate `ConformalOLS` and regularized estimators use `fit(X, y)` and provide their own
intercepts. For example, to estimate intervals for selected features in a high-dimensional model, choose the features in advance.

```python
import numpy as np
from pyconformal import ConformalElasticNet

rng = np.random.default_rng(12)
X = rng.normal(size=(80, 20))
y = X[:, 0] + rng.normal(size=80)
result = ConformalElasticNet(random_state=1).fit(X, y, features=[0])
point, low, high = result.predict_interval(rng.normal(size=(3, 20)))
assert point.shape == low.shape == high.shape == (3,)
```

Named columns also work via `sm.formula.ols("y ~ x + z", data=columns)` (as well as `wls`, `gls`, `glm`, `logit`, `probit`, `poisson`, `negativebinomial`, `mnlogit`, `rlm`, and `quantreg`).
These estimators do not give a universal finite-sample confidence guarantee for regression coefficients.
