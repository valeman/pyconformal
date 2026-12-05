<!-- requires: -->
# Conformal factuality filtering for LLMs

Zero-dependency claim-level factuality filtering for language model outputs — calibrating a confidence cutoff that controls hallucination risk in finite samples.

| | |
|---|---|
| **Use it when** | You decompose LLM responses into atomic claims with confidence/entailment scores and want to filter out unsupported claims with finite-sample guarantees. |
| **Guarantee** | `guarantee="all_factual"`: probability $\ge 1 - \alpha$ that every retained claim is factual; `guarantee="fdr"`: expected false-claim rate $\le \alpha$ via monotone upper-envelope CRC. |
| **In the library** | `ConformalLanguageFilter` |
| **Source** | Mohri and Hashimoto (ICML 2024); Quach et al. (ICLR 2024) |
| **Example needs** | pyconformal |

!!! success "Finite-sample factuality guarantee"
    Operating directly on ragged lists of per-claim confidence scores (no LLM SDK required), `ConformalLanguageFilter(guarantee="all_factual")` guarantees
    $$\mathbb{P}\!\left(\text{every retained claim in a new response is factual}\right) \ge 1 - \alpha$$
    under exchangeability of calibration and test prompts.

## Minimal example

Copy, paste, run.

```python
import numpy as np
from pyconformal import ConformalLanguageFilter

rng = np.random.default_rng(0)
scores, factual = [], []
for _ in range(600):
    k = int(rng.integers(3, 9))
    s = rng.uniform(0.0, 1.0, size=k)
    f = rng.random(k) < (1.0 / (1.0 + np.exp(-6.0 * (s - 0.45))))
    scores.append(s)
    factual.append(f)

flt = ConformalLanguageFilter(alpha=0.15, guarantee="all_factual").calibrate(scores[:300], factual[:300])
kept = flt.filter_claims(scores[300:])
all_ok = np.mean([bool(np.all(f[m])) for f, m in zip(factual[300:], kept)])
print(f"tau_hat={flt.threshold():.3f}  zero-hallucination response rate={all_ok:.3f}")
```

## More

- Full argument list: [API reference](../api.md)
- All methods: [what's inside](../whats-inside.md)
