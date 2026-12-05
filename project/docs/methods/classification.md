<!-- requires: -->
# Split conformal classification (LAC, APS, RAPS, SAPS)

Prediction sets that contain the true class with the chosen probability.

| | |
|---|---|
| **Use it when** | You have a classifier with probabilities and a calibration set. |
| **Guarantee** | At least 1 - alpha coverage on average. |
| **In the library** | `SplitConformalClassifier`, `LAC`, `APS`, `RAPS`, `SAPS`, `SOCOP` |
| **Source** | Sadinle et al. (2019); Romano et al. (2020); Angelopoulos et al. (2021); Huang et al. (2024); Wang, Sun and Dobriban (ICLR 2026) |
| **Example needs** | pyconformal |

!!! success "Finite-sample guarantee"
    For every score (`LAC`, `APS`, `RAPS`, `SAPS`), `SplitConformalClassifier` guarantees $\mathbb{P}(Y_{n+1} \in \hat{C}(X_{n+1})) \ge 1 - \alpha$ in finite samples under exchangeability (and within every category or class when using `groups=` or `class_conditional=True`).

## Minimal example

Copy, paste, run.

```python
import numpy as np


class GaussianClassifier:
    """Gaussian classes with a shared diagonal variance. Any model with fit, predict_proba and classes_ works."""

    def fit(self, X, y):
        self.classes_, idx = np.unique(y, return_inverse=True)
        self.mu_ = np.array([X[idx == k].mean(axis=0) for k in range(len(self.classes_))])
        self.var_ = ((X - self.mu_[idx]) ** 2).mean(axis=0)
        self.logprior_ = np.log(np.bincount(idx) / len(y))
        return self

    def predict_proba(self, X):
        s = self.logprior_ - 0.5 * (((X[:, None, :] - self.mu_) ** 2) / self.var_).sum(axis=2)
        p = np.exp(s - s.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True)


rng = np.random.default_rng(0)
y = rng.integers(0, 4, 3000)
X = rng.standard_normal((3000, 10)) + 0.5 * rng.standard_normal((4, 10))[y]
X_train, y_train = X[:1000], y[:1000]
X_cal, y_cal = X[1000:2000], y[1000:2000]
X_test, y_test = X[2000:], y[2000:]
model = GaussianClassifier().fit(X_train, y_train)

from pyconformal import SplitConformalClassifier, RAPS

cp = SplitConformalClassifier(model, alpha=0.1, score="aps", random_state=0)   # "lac", "aps", "raps", "saps"
cp.calibrate(X_cal, y_cal)
sets = cp.predict_set(X_test)                      # boolean, shape (n, n_classes)
print("coverage:", sets[np.arange(len(y_test)), y_test].mean(), "mean size:", sets.sum(axis=1).mean())

# A score with its own settings, and from probabilities only:
cp = SplitConformalClassifier(alpha=0.1, score=RAPS(penalty=0.1, k_reg=1), random_state=0)
cp.calibrate(proba=model.predict_proba(X_cal), y=y_cal)
sets = cp.predict_set(proba=model.predict_proba(X_test))
```

## More

- Full argument list: [API reference](../api.md)
- Longer walk-through and results on real data: [user guide](../guide.md)
- All methods: [what's inside](../whats-inside.md)
