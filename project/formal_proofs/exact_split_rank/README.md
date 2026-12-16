# Formal Proof: Split-Conformal Exact Rational Rank (`_quantile.py`)

- **Lane:** `breeze` (Meta [`code-proof`](https://github.com/facebookresearch/code-proof) / Leanified Hoare Logic on `leanprover/lean4:v4.35.0`)
- **Target:** `src/pyconformal/_quantile.py` (`_exact_split_rank` and `conformal_quantile`, lines 32–77)
- **Theorem:** `Empire.Breeze.PyConformalExactRank.pyconformal_exact_rank_ok` (`Holds exactRankSpec prog`)
- **Axioms verified (`#print axioms`):** `[propext, Classical.choice, Quot.sound]` (`0` `sorryAx`, `0` errors)

## What Is Proved

For **every** integer calibration size $n \ge 1$ and **every** rational miscoverage level $\alpha = p/q$ with $0 < p < q$ ($0 < \alpha < 1$), the exact split-conformal rank $k = \lceil (n + 1)(1 - p/q) \rceil$ computed by `_exact_split_rank` satisfies:

1. **Rank bounds:** $1 \le k \le n + 1$.
2. **In-bounds indexing:** Whenever $k \le n$ (`returned_inf = 0`), the 0-based order-statistic index `idx = k - 1` strictly satisfies $0 \le \text{idx} < n$ (rules out `IndexError` in `np.partition(scores, k - 1)[k - 1]`).
3. **Exact finite-sample refusal boundary:** `conformal_quantile` returns $+\infty$ (`k > n`) **if and only if** $(n + 1)\alpha < 1$, i.e. $(n + 1)p < q$.
4. **Exact minimal ceiling (Vovk finite-sample guarantee):** $k q \ge (n + 1)(q - p)$ and $(k - 1) q < (n + 1)(q - p)$, establishing that $k$ is the smallest integer with $k / (n + 1) \ge 1 - \alpha$.

## Approximation Ledger & Scope Limits

- **Exact encoding:** Over positive integers $n \ge 1$ and $0 < p < q$, `math.ceil((n + 1) * (1 - Fraction(p, q)))` is algebraically identical to integer division `((n + 1) * (q - p) + q - 1) / q`.
- **Differential check (`replay.py`):** Verified 100% agreement across `4,160` `(n, alpha)` pairs against untouched `pyconformal._quantile._exact_split_rank` and `conformal_quantile`, including IEEE-754 boundary cases such as `(n=49, alpha=0.58) -> k=21`.
- **Unchecked (outside theorem scope):** `Fraction(repr(alpha))` decimal string parsing for binary floats, `np.partition` C implementation, `allow_inf=True` input validation, and exchangeability assumptions on user data.

## Reproducing

```bash
# 1. Differential Python check against live pyconformal
python3 formal_proofs/exact_split_rank/replay.py

# 2. Lean 4.35 kernel check (requires Meta code-proof LHL built at $LHL_DIR)
cd "$LHL_DIR" && lake env lean /path/to/formal_proofs/exact_split_rank/Verify.lean
```
