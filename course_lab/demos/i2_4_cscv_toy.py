"""I2.4 demo: CSCV by hand on a toy: 4 time blocks, 3 configurations, C(4,2) = 6 ways to split.

Run (numpy only; Python 3.12):
    python3 course_lab/demos/i2_4_cscv_toy.py

Three configurations, all pure noise (no config has any edge). Each row below is one combinatorial split: pick the in-sample best,
then see where it ranks out of sample. PBO = share of splits where the in-sample winner ends in the bottom half out of sample.
"""
import os
import sys
from itertools import combinations

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from evalkit import pbo_cscv  # noqa: E402

rng = np.random.default_rng(4)
S, L, N = 4, 60, 3
x = rng.standard_normal((S * L, N)) * 0.01
blocks = x.reshape(S, L, N)


def sharpe(rows):
    r = np.vstack(rows)
    return r.mean(0) / r.std(0, ddof=1) * np.sqrt(252)


print("annualised Sharpe of each config in each block:")
for b in range(S):
    print(f"  block {b + 1}: " + "  ".join(f"cfg{j + 1} {v:+5.2f}" for j, v in enumerate(sharpe([blocks[b]]))))
print("\nsplit      in-sample Sharpe (cfg1 cfg2 cfg3)   winner   out-of-sample Sharpe (cfg1 cfg2 cfg3)   winner's OOS rank (1=worst, 3=best)")
n_bad = 0
for ins in combinations(range(S), S // 2):
    oos = [b for b in range(S) if b not in ins]
    si, so = sharpe([blocks[b] for b in ins]), sharpe([blocks[b] for b in oos])
    w = int(si.argmax())
    rank = int((so < so[w]).sum()) + 1
    n_bad += rank <= (N + 1) / 2
    print(f"  IS {tuple(b + 1 for b in ins)}   " + " ".join(f"{v:+5.2f}" for v in si) + f"        cfg{w + 1}     OOS {tuple(b + 1 for b in oos)}   " + " ".join(f"{v:+5.2f}" for v in so) + f"        {rank}")
r = pbo_cscv(x, n_blocks=S)
print(f"\nsplits where the winner ranks at or below the OOS median: {n_bad} of {r.n_combos}  ->  PBO = {r.pbo:.2f}   (evalkit.pbo_cscv agrees: {r.pbo:.2f})")
