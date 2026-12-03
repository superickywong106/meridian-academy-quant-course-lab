"""I2.3 demo: the deflated Sharpe ratio of the best coin flip, step by step, and the units bug.

Run (numpy + pandas; Python 3.12; about 5 seconds):
    python3 course_lab/demos/i2_3_dsr_by_hand.py

Course 1 ran 1,000 zero-skill timing strategies for 5 years (outputs/L1/random_strategies.json) and the best scored a Sharpe of 1.69.
Here we ask what that is worth, using evalkit.sharpe_stats (the formula is in the lesson and in the docstrings).
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
import i2_common as C  # noqa: E402
from evalkit import deflated_sharpe, expected_max_sharpe, moments, null_sharpe_std, probabilistic_sharpe, sharpe_ratio  # noqa: E402

g, _ = C.load_gtm()
flips = C.coin_flip_returns(g)                         # (1259 days, 1000 strategies); asserts it reproduces Course 1's 1.69 / 16 / 155
N, T = flips.shape[1], flips.shape[0]
sr_pp = np.array([sharpe_ratio(flips[:, j]) for j in range(N)])          # PER-PERIOD (daily) Sharpe of every trial
best = int(sr_pp.argmax())
skew, kurt = moments(flips[:, best])
sd_pp = float(sr_pp.std(ddof=1))
ann = math.sqrt(252)

print(f"trials N = {N}, days T = {T} ({T / 252:.1f} years)")
print(f"best trial: annualised Sharpe {sr_pp[best] * ann:.2f}, t-stat {sr_pp[best] * ann * math.sqrt(T / 252):.2f}, skew {skew:.2f}, kurtosis {kurt:.2f} (normal = 3)")
print(f"spread of Sharpe across the 1,000 trials (annualised): {sd_pp * ann:.3f}")
sr0 = expected_max_sharpe(N, sd_pp)
print(f"expected best of {N} skill-free trials, SR0 = {sr0 * ann:.2f} annualised")
print(f"PSR vs zero (ignores the search) = {probabilistic_sharpe(sr_pp[best], 0.0, T, skew, kurt):.3f}")
print(f"DSR (knows about the {N} tries)  = {deflated_sharpe(sr_pp[best], T, N, sd_pp, skew, kurt):.3f}   <- the bar is 0.95")

print("\nthe units bug: plug ANNUALISED numbers into the per-period formula")
wrong = deflated_sharpe(sr_pp[best] * ann, T, N, sd_pp * ann, skew, kurt)
print(f"DSR with annualised inputs = {wrong:.3f}   (the code runs, prints a probability, and is wrong)")

print("\nthe N bug: report only the shortlist you kept")
for n in (1, 10, 100, 1000):
    print(f"  N = {n:4d}: SR0 {expected_max_sharpe(n, sd_pp) * ann:5.2f}   DSR {deflated_sharpe(sr_pp[best], T, n, sd_pp, skew, kurt):.3f}")

print("\ncross-check 1: the published 7-configuration example (two-year backtests, true Sharpe 0)")
two_years = null_sharpe_std(504, 252)
print(f"  expected best annualised Sharpe of 7 skill-free two-year backtests = {expected_max_sharpe(7, two_years):.2f}   (the paper's point: 'over 1')")

print("\ncross-check 2: the whole thing again with the standard library only (about 10 lines)")
from statistics import NormalDist
Z, GAMMA = NormalDist(), 0.5772156649015329


def dsr_stdlib(sr, T, n, sd, skew=0.0, kurt=3.0):                   # sr, sd are PER-PERIOD; kurt is NOT excess
    sr0 = 0.0 if n == 1 else sd * ((1 - GAMMA) * Z.inv_cdf(1 - 1 / n) + GAMMA * Z.inv_cdf(1 - 1 / (n * math.e)))
    return Z.cdf((sr - sr0) * math.sqrt(T - 1) / math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr * sr))


print(f"  stdlib DSR = {dsr_stdlib(sr_pp[best], T, N, sd_pp, skew, kurt):.3f}   evalkit DSR = {deflated_sharpe(sr_pp[best], T, N, sd_pp, skew, kurt):.3f}")
