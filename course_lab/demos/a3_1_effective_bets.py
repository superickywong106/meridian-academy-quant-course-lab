"""A3.1 demo: count the bets before you trust the ensemble.   (numpy + pandas; about 2 s)

    python3 course_lab/demos/a3_1_effective_bets.py

Part A  the desk trick: effective bets = (sum lambda)^2 / sum lambda^2 on the eigenvalues of the correlation matrix, and the two checks that keep it honest
Part B  the arithmetic of lesson A3.1: n signals at average correlation rho lift the combined IC by sqrt(n / (1 + (n-1) rho)), not sqrt(n)    [MATH]
Part C  the 13-member zoo, read from course_lab/outputs/L3/a3/ (made by experiments/a3_1_ensemble_bets.py)                                  [SIM]
Simulated data. Not investment advice.
"""
import json
import os

import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "L3", "a3")


def effective_bets(R) -> float:
    """Participation ratio of the correlation matrix. Identical streams: 1. n uncorrelated streams: about n."""
    lam = np.clip(np.linalg.eigvalsh(np.corrcoef(np.asarray(R, dtype=float), rowvar=False)), 0, None)
    return float(lam.sum() ** 2 / (lam ** 2).sum())


print("PART A  the function and its two checks")
rng = np.random.default_rng(7)
x = rng.normal(0, 0.01, 3024)
identical = np.column_stack([x, x, x, x])
uncorrelated = rng.normal(0, 0.01, (3024, 4))
cosplay = np.column_stack([x + rng.normal(0, 0.002, 3024) for _ in range(4)])
print(f"  4 identical streams        : {effective_bets(identical):.2f}   (must be 1.00)")
print(f"  4 uncorrelated streams     : {effective_bets(uncorrelated):.2f}   (must be close to 4)")
print(f"  4 streams, noise 20% of vol: {effective_bets(cosplay):.2f}   (a model zoo that 'looks different')")
assert abs(effective_bets(identical) - 1) < 1e-9 and effective_bets(uncorrelated) > 3.9

print("\nPART B  combined IC gain for 10 signals")
for rho in (0.0, 0.3, 0.5, 0.8):
    print(f"  average correlation {rho:.1f}: gain {np.sqrt(10 / (1 + 9 * rho)):.2f}x   (the naive sqrt(10) is {np.sqrt(10):.2f}x)")

print("\nPART C  the zoo (13 members: 5 momentum variants, 5 long-only books, 3 noise members)")
s = json.load(open(os.path.join(OUT, "ens_summary.json")))
print(f"  effective bets of all 13: raw {s['enb_raw_all']:.2f}, market removed {s['enb_resid_all']:.2f}")
for grp in ("momentum", "long_only", "noise"):
    print(f"  {grp:10s}: average correlation raw {s['avg_corr_raw_' + grp]:.2f}, market removed {s['avg_corr_resid_' + grp]:.2f}; effective bets raw {s['enb_raw_' + grp]:.2f}, market removed {s['enb_resid_' + grp]:.2f}")
print("  stage                                                    members  bets(raw)  bets(resid)  ensemble Sharpe")
for r in s["stages"]:
    print(f"  {r['stage']:58s} {r['members']:5d}   {r['enb_raw']:7.2f}   {r['enb_resid']:9.2f}   {r['ensemble_net_sharpe']:12.2f}")
g5 = s["greedy_5_left"]
print(f"  correlation-only pruning down to 5 members keeps: {g5['members']} -> bets {g5['enb_raw']:.2f}, Sharpe {g5['net_sharpe']:.2f}")
print(f"  bets in the first 4 years vs the rest (all 13, market removed): {s['enb_resid_zoo_first4y']:.2f} vs {s['enb_resid_zoo_after4y']:.2f}")
