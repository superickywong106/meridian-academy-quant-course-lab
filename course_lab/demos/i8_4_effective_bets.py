"""I8.4 demo: put the effective number of bets on every allocation slide, next to the capital shares and the risk shares.

Run (numpy + pandas + scipy + scikit-learn; about 5 s; run course_lab/experiments/i8_streams.py first):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scipy --with scikit-learn python course_lab/demos/i8_4_effective_bets.py

The five strategies of lesson I8.4 (daily net returns, Y01-Y12): breakout 20/10, trend 50/200 and trend 60d (three long-only trend books), momentum 120/5 and event drift.
Part A  The slide line: capital share, risk share, effective bets, for five allocations. Two definitions of 'effective bets':
          set-level  (sum of eigenvalues of the correlation matrix)^2 / (sum of squared eigenvalues): ignores weights, answers 'how many independent bets are in the CANDIDATE SET'
          weighted   the squared diversification ratio, (sum |w_i| sigma_i)^2 / (w' S w): answers 'how many independent bets does THIS ALLOCATION hold'.
                     For n equal-weight, equal-volatility streams it is n / (1 + (n - 1) rho), the pairwise formula of lesson E8.2.
Part B  The check an assistant must write: n identical streams give 1; n uncorrelated streams give n; the weighted number never exceeds n.
Simulated data. Not investment advice.
"""
import os
import sys

import numpy as np

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [LAB, os.path.join(LAB, "experiments"), os.path.join(LAB, "toolkit")]
import i8_common as C  # noqa: E402

names = ["breakout", "ma_cross_50_200", "ts_momentum_60", "momentum", "event_drift"]
short = ["breakout", "trend 50/200", "trend 60d", "momentum", "event drift"]
X = C.streams(names).to_numpy()
S = np.cov(X, rowvar=False)
fam = [[0, 1, 2], [3], [4]]
alloc = {"equal capital": C.w_equal(5), "equal risk (ERC)": C.w_erc(S), "HRP": C.w_hrp(S), "hierarchical budget": C.w_hier(S, fam)}
print(f"Part A. five strategies, 12 years. Set-level effective bets of the candidate set: {C.enb_set(X):.2f} (of 5)\n")
print(f"  {'allocation':20s} {'capital: ' + ' / '.join(s[:5] for s in short):38s} {'risk shares %':30s} {'trend capital':>13s} {'trend risk':>10s} {'effective bets':>15s}")
for k, w in alloc.items():
    rs = C.risk_shares(w, S)
    print(f"  {k:20s} {' / '.join(f'{100 * v:3.0f}' for v in w):38s} {' / '.join(f'{100 * v:3.0f}' for v in rs):30s} {100 * w[:3].sum():12.0f}% {100 * rs[:3].sum():9.0f}% {C.enb_weighted(w, S):15.2f}")
print("\n  slide line:  'Equal capital: 5 strategies, 1.6 effective bets, 96% of the risk in one family.'")

print("\nPart B. the checks")
rng = np.random.default_rng(1)
base = rng.standard_normal(2000) * 0.01
clones = np.column_stack([base] * 4)
indep = rng.standard_normal((20000, 4)) * 0.01
w4 = np.ones(4) / 4
print(f"  4 identical streams: weighted bets {C.enb_weighted(w4, np.cov(clones, rowvar=False)):.2f} (should be 1.00)")
print(f"  4 uncorrelated streams of equal volatility, equal weights: weighted bets {C.enb_weighted(w4, np.cov(indep, rowvar=False)):.2f} (should be about 4)")
print(f"  4 uncorrelated streams, weights 85/5/5/5: {C.enb_weighted(np.array([0.85, 0.05, 0.05, 0.05]), np.cov(indep, rowvar=False)):.2f} (should be about 1.4)")
assert abs(C.enb_weighted(w4, np.cov(clones, rowvar=False)) - 1.0) < 1e-6 and abs(C.enb_weighted(w4, np.cov(indep, rowvar=False)) - 4.0) < 0.15
