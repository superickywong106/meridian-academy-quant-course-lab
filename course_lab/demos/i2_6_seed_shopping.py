"""I2.6 demo: a gate that flips on a random seed is not a gate. Why the policy file fixes the bootstrap seed.

Run (numpy + pandas; Python 3.12; about 40 seconds because it rebuilds the Course 1 momentum book):
    python3 course_lab/demos/i2_6_seed_shopping.py

The policy gate is '95% CI lower bound > 0' on the momentum 120/5 net Sharpe. The point estimate is 0.54 and the lower bound sits within
a few hundredths of zero, so re-running the bootstrap with a different seed can flip the gate. We run 30 seeds (5,000 resamples each).
An assistant or a human who may choose the seed can choose the verdict. policy-v1 fixes seed 20261026.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
import i2_common as C  # noqa: E402
from evalkit import sharpe_ci  # noqa: E402

g, pit = C.load_gtm()
x = C.build_grids(g, pit)["momentum"]["mom120_skip5"].to_numpy()
policy = C.parse_flat_yaml(os.path.join(HERE, "i2_6_policy_v1.yaml"))
fixed = policy["bootstrap"]["seed"]
lows = {s: sharpe_ci(x, n_boot=5000, seed=s)["lo"] for s in [fixed] + list(range(1, 30))}
vals = np.array(list(lows.values()))
print(f"momentum 120/5 net Sharpe {x.mean() / x.std(ddof=1) * np.sqrt(252):.2f}; lower end of the 95% interval over {len(vals)} bootstrap seeds")
print(f"  policy-v1 seed {fixed}: {lows[fixed]:+.3f}")
print(f"  min {vals.min():+.3f}   median {np.median(vals):+.3f}   max {vals.max():+.3f}")
print(f"  seeds where the gate 'lower bound > 0' would PASS: {int((vals > 0).sum())} of {len(vals)}")
