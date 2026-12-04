<!-- requires: -->
# Venn-Abers calibration

Calibrated probabilities from any classifier's scores, binary or multi-class.

| | |
|---|---|
| **Use it when** | A model's probabilities are over- or under-confident. |
| **Guarantee** | The pair (p0, p1) contains a perfectly calibrated probability (inductive version). |
| **In the library** | `VennAbers`, `CrossVennAbers` |
| **Source** | Vovk and Petej (2014); Manokhin (2017) |
| **Example needs** | pyconformal |

!!! success "Finite-sample calibration guarantee"
    For binary inductive `VennAbers`, one of the two multiprobabilistic predictions $(p_0, p_1)$ is guaranteed to be perfectly calibrated under exchangeability, with no parametric distributional assumptions.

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
y = rng.integers(0, 2, 3000)
X = rng.standard_normal((3000, 10)) + 0.5 * rng.standard_normal((2, 10))[y]
X_train, y_train = X[:1000], y[:1000]
X_cal, y_cal = X[1000:2000], y[1000:2000]
X_test, y_test = X[2000:], y[2000:]

from pyconformal import VennAbers, CrossVennAbers

va = VennAbers(GaussianClassifier()).fit(X_train, y_train).calibrate(X_cal, y_cal)
proba = va.predict_proba(X_test)                   # calibrated, shape (n, 2)

cva = CrossVennAbers(GaussianClassifier(), cv=5, random_state=0).fit(X[:2000], y[:2000])   # no separate calibration set
proba = cva.predict_proba(X_test)
```

## More

- Full argument list: [API reference](../api.md)
- Longer walk-through and results on real data: [user guide](../guide.md)
- All methods: [what's inside](../whats-inside.md)
