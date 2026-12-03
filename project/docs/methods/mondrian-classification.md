<!-- requires: -->
# Mondrian classification: by category or by class

Prediction sets with one threshold per category (`groups=`) or per class (`class_conditional=True`).

| | |
|---|---|
| **Use it when** | Coverage must hold inside each category, or for each true class (for example a rare disease class). |
| **Guarantee** | At least 1 - alpha coverage within every category, or within every class. |
| **In the library** | `SplitConformalClassifier` |
| **Source** | Vovk, Gammerman and Shafer (2005) |
| **Example needs** | pyconformal |

!!! note
    `groups=` on the classifier needs pyconformal 0.1.4 or later. `class_conditional=True` works in earlier versions too.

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

from pyconformal import SplitConformalClassifier

groups = np.where(X[:, 0] > 0, "north", "south")   # any category per sample
g_cal, g_test = groups[1000:2000], groups[2000:]

cp = SplitConformalClassifier(model, alpha=0.1, score="aps")
cp.calibrate(X_cal, y_cal, groups=g_cal)
sets = cp.predict_set(X_test, groups=g_test)       # boolean, shape (n, n_classes)
print(cp.group_thresholds())

# One threshold per class instead (label-conditional):
cc = SplitConformalClassifier(model, alpha=0.1, class_conditional=True).calibrate(X_cal, y_cal)
sets = cc.predict_set(X_test)
```

## More

- Full argument list: [API reference](../api.md)
- Longer walk-through and results on real data: [user guide](../guide.md)
- All methods: [what's inside](../whats-inside.md)
