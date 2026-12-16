#!/usr/bin/env python3
"""Differential verification of `pyconformal._quantile._exact_split_rank` against `Verify.lean`."""
from __future__ import annotations

import math
import pathlib
import sys
from fractions import Fraction

import numpy as np

# Allow running directly from a source checkout without installing
SRC = pathlib.Path(__file__).resolve().parents[2] / "src"
if SRC.is_dir() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pyconformal._quantile import _exact_split_rank, conformal_quantile  # noqa: E402


def lean_model_rank(n: int, p: int, q: int) -> int:
    """Exact integer ceiling division modeled in `Verify.lean`."""
    num = (n + 1) * (q - p)
    return (num + q - 1) // q


def main() -> None:
    alphas = [
        0.001, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3,
        0.33, 0.42, 0.5, 0.58, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999,
    ]
    ns = list(range(1, 201)) + [249, 250, 336, 499, 500, 999, 1000, 10000]

    checked = 0
    for n in ns:
        scores = np.arange(1, n + 1, dtype=float)
        for alpha in alphas:
            f = Fraction(repr(alpha))
            p, q = f.numerator, f.denominator
            k_py = _exact_split_rank(n, alpha)
            k_lean = lean_model_rank(n, p, q)
            assert k_py == k_lean, f"Mismatch at n={n}, alpha={alpha}: py={k_py} vs lean={k_lean}"
            assert 1 <= k_py <= n + 1
            assert (k_py > n) == ((n + 1) * p < q)
            assert k_py * q >= (n + 1) * (q - p)
            assert (k_py - 1) * q < (n + 1) * (q - p)
            if n <= 60:
                q_val = conformal_quantile(scores, alpha)
                if k_py > n:
                    assert math.isinf(q_val)
                else:
                    assert q_val == float(k_py)
            checked += 1

    print(f"OK: {checked:,} (n, alpha) cases match Lean 4 theorem 100% (n=49, alpha=0.58 -> k={_exact_split_rank(49, 0.58)}).")


if __name__ == "__main__":
    main()
