"""I5.2 demo: the importance sanity test. Add pure-noise columns; any importance method that ranks one of them high is not telling you about the market.

Run (Python 3.12; about 45 s):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scikit-learn --with lightgbm --with scipy python course_lab/demos/i5_2_noise_probe.py
Ten columns: E9's mom, rev, vol, size and six columns of N(0,1) noise (seeded). LightGBM fits on stock-weeks whose 5-day label finished by day 1512; importance is read two ways:
gain (inside the training data) and permutation (on the ~48,000 later stock-weeks the model never saw). The question is the rank of the best noise column. Simulated data. Not investment advice.
"""
import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "experiments")]
import lightgbm as lgb  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import make_scorer  # noqa: E402
from i5_common import LGB_BASE, SEED, load_world  # noqa: E402

W, _ = load_world()
y = W.label("dm5")
names = ["mom", "rev", "vol", "size"] + [f"noise_{j}" for j in range(1, 7)]
noise = np.column_stack([np.random.default_rng([SEED, 900 + j]).standard_normal(W.n_rows) for j in range(6)])
X = np.column_stack([W.X(("mom", "rev", "vol", "size")), noise])                             # <- the whole trick: columns that cannot predict anything
fit = (W.rt + 10 <= 1512) & np.isfinite(y)
val = np.flatnonzero((W.rt >= 1512) & (W.rt + 10 <= 2016) & np.isfinite(y))
prm = dict(LGB_BASE) | {"num_leaves": 15, "min_child_samples": 1000, "learning_rate": 0.05, "colsample_bytree": 0.5}
mdl = lgb.LGBMRegressor(n_estimators=200, **{k: v for k, v in prm.items() if k != "objective"}).fit(X[fit], y[fit])
gain = mdl.booster_.feature_importance("gain")
gain = gain / gain.sum()
corr = make_scorer(lambda a, b: float(np.corrcoef(a, b)[0, 1]))
perm = permutation_importance(mdl, X[val], y[val], scoring=corr, n_repeats=3, random_state=SEED, n_jobs=1).importances_mean
for label, score in (("gain share", gain), ("permutation drop in corr", perm)):
    order = np.argsort(-score)
    rank = {names[j]: r + 1 for r, j in enumerate(order)}
    best_noise = min(rank[n] for n in names if n.startswith("noise"))
    print(f"\n{label}: " + "  ".join(f"{names[j]} {score[j]:.4f}" for j in order[:6]))
    print(f"  best noise column ranks #{best_noise} of {len(names)}   ->  {'BROKEN: noise in the top half' if best_noise <= len(names) // 2 else 'ok: noise stays in the bottom half'}")
