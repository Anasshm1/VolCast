"""Run: python tests/check_evaluation.py. No download needed."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import diebold_mariano_test  # noqa: E402
from src.models import fit_garch_fixed_on_full_series  # noqa: E402

rng = np.random.default_rng(0)

# 1. No leak: rewriting the test period must not change GARCH on the training period.
variance, simulated = 1e-4, []
for shock in rng.normal(0, 1, 1500):  # simulated GARCH: volatile days come in groups
    simulated.append(shock * np.sqrt(variance))
    variance = 5e-6 + 0.10 * simulated[-1] ** 2 + 0.85 * variance
returns = pd.Series(simulated)
train, other_future = returns[:1000], returns.copy()
other_future[1000:] *= 3
vol_a = np.asarray(fit_garch_fixed_on_full_series(train, returns).conditional_volatility)
vol_b = np.asarray(fit_garch_fixed_on_full_series(train, other_future).conditional_volatility)
assert np.allclose(vol_a[:1001], vol_b[:1001])
assert not np.allclose(vol_a[1100:], vol_b[1100:])

# 2. Overlapping 5-day targets: ignoring the overlap makes the test overconfident.
overlapping = np.convolve(rng.normal(0.1, 1, 2000), np.ones(5) / 5, mode="valid")
zeros = np.zeros_like(overlapping)
errors = 10 + overlapping  # |errors| - 10 keeps the overlap
naive_stat, _ = diebold_mariano_test(errors, zeros + 10, h=1)
fair_stat, _ = diebold_mariano_test(errors, zeros + 10, h=5)
assert abs(fair_stat) < abs(naive_stat) / 1.5

print("OK")
