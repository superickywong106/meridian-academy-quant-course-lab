"""A3.2 demo: IC weights under estimation noise, the shrink function, and the scheme table.   (numpy + pandas; about 1 s)

    python3 course_lab/demos/a3_2_ic_weights.py

Part A  [MATH + seeded Monte Carlo] how often does one year of trailing IC rank two signals the wrong way round?
Part B  the weighting functions (equal, IC, shrunk) in 12 lines, with the checks
Part C  [SIM] the scheme table and the shrink factor in purged CPCV, read from course_lab/outputs/L3/a3/ (experiments/a3_2_combine.py)
Simulated data. Not investment advice.
"""
import json
import os

import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "L3", "a3")
ic = pd.read_csv(os.path.join(OUT, "comb_ic.csv")).set_index("signal")

print("PART A  one year of trailing IC")
sd = float(ic.loc["mom", "mean_ic_5d"] / ic.loc["mom", "ic_ir_daily"])          # daily IC standard deviation implied by the measured IC and IC-IR
print(f"  momentum: mean daily IC {ic.loc['mom', 'mean_ic_5d']:.4f}, IC-IR {ic.loc['mom', 'ic_ir_daily']:.3f} -> daily sd {sd:.3f} -> standard error of a 252-day mean {sd / np.sqrt(252):.4f}")
rng = np.random.default_rng(11)
true_a, true_b = 0.006, 0.002                                                     # two signals; a really is 3x better (ILLUSTRATIVE true ICs)
est_a = rng.normal(true_a, sd / np.sqrt(252), 100_000)
est_b = rng.normal(true_b, sd / np.sqrt(252), 100_000)
print(f"  true ICs {true_a} and {true_b}: the worse signal looks better in {np.mean(est_b > est_a) * 100:.1f}% of years;  the better one looks negative in {np.mean(est_a < 0) * 100:.1f}% of years")
print("  the 5-day forward windows overlap, so a naive t-statistic of daily ICs is inflated by about sqrt(5) =", round(np.sqrt(5), 2))


def weights(ic_now, lam=0.5):
    """lam = 0: equal weights; lam = 1: IC weights (negative IC gets zero). Returns weights that sum to 1."""
    k = len(ic_now)
    eq = np.full(k, 1 / k)
    pos = np.clip(np.nan_to_num(ic_now), 0, None)
    icw = pos / pos.sum() if pos.sum() > 0 else eq
    return (1 - lam) * eq + lam * icw


print("\nPART B  the function")
x = ic["mean_ic_5d"].to_numpy()
for lam in (0.0, 0.5, 1.0):
    w = weights(x, lam)
    print(f"  lam={lam:.1f}: " + "  ".join(f"{n} {v:.2f}" for n, v in zip(ic.index, w)) + f"   (sum {w.sum():.2f})")
assert abs(weights(x, 0.3).sum() - 1) < 1e-12 and np.allclose(weights(x, 0.0), 1 / len(x))

print("\nPART C  [SIM]")
sc = pd.read_csv(os.path.join(OUT, "comb_schemes.csv"))
print(sc[["scheme", "net_sharpe", "net_sharpe_2x_costs", "turnover_x_per_year", "weight_turnover_per_year", "avg_weight_rev"]].round(2).to_string(index=False))
own = pd.read_csv(os.path.join(OUT, "comb_own_books.csv"))
print(own.round(2).to_string(index=False))
cp = pd.read_csv(os.path.join(OUT, "comb_shrink_cpcv.csv"))
print(cp.round(3).to_string(index=False))
