"""I2.5 demo: when the block length matters, and a cross-check against the `arch` package.

Run (numpy + pandas; Python 3.12):
    python3 course_lab/demos/i2_5_block_bootstrap.py
  with the optional cross-check:
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with arch python course_lab/demos/i2_5_block_bootstrap.py

Part A  SYNTHETIC returns (labelled: simulated, seeded): a strategy whose daily returns are positively autocorrelated (AR(1), phi = 0.35,
        like a book marked on stale or smoothed prices). 3,024 days. We bootstrap its Sharpe with block length 1 (the naive iid bootstrap)
        and block length 14, and check which interval covers the TRUE Sharpe in 300 repeated worlds.
Part B  The Ground-Truth Market's momentum book (Course 1: net Sharpe 0.54). Its daily returns are almost uncorrelated, so the block length
        barely changes the interval. Always check; don't assume.
Part C  If `arch` is installed, the same stationary bootstrap from arch (StationaryBootstrap) gives a matching interval.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
from evalkit import sharpe_ci, sharpe_ratio  # noqa: E402

PHI, MU, SD, T = 0.35, 0.0004, 0.01, 3024


def ar1(rng, n=T):
    e = rng.normal(0, SD, n)
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = PHI * x[t - 1] + e[t]
    return x + MU


# the TRUE annualised Sharpe of this process, from one very long simulation (2 million days)
big = ar1(np.random.default_rng(99), 2_000_000)
true_sr = big.mean() / big.std() * np.sqrt(252)
print(f"A. synthetic AR(1) returns, phi = {PHI}: true annualised Sharpe = {true_sr:.2f}")
rng = np.random.default_rng(1)
x = ar1(rng)
for bl in (1, 14, 40):
    ci = sharpe_ci(x, block_len=bl, n_boot=3000, seed=7)
    print(f"   block length {bl:2d}: point {ci['point']:.2f}  95% CI [{ci['lo']:.2f}, {ci['hi']:.2f}]  width {ci['hi'] - ci['lo']:.2f}")
cover = {1: 0, 14: 0, 40: 0}
reps = 300
for i in range(reps):
    xi = ar1(np.random.default_rng(1000 + i), 1008)          # 4 years per world keeps the demo fast
    for bl in cover:
        ci = sharpe_ci(xi, block_len=bl, n_boot=400, seed=i)
        cover[bl] += ci["lo"] <= true_sr <= ci["hi"]
print("   coverage of the true Sharpe by the 95% interval over 300 four-year worlds: " + ", ".join(f"block {b}: {100 * c / reps:.0f}%" for b, c in cover.items()))

import i2_common as C  # noqa: E402
g, pit = C.load_gtm()
grids = C.build_grids(g, pit)
mom = grids["momentum"]["mom120_skip5"].to_numpy()
print(f"\nB. Course 1 momentum book 120/5, net: Sharpe {sharpe_ratio(mom, 252):.2f}, lag-1 autocorrelation of daily returns {np.corrcoef(mom[:-1], mom[1:])[0, 1]:.3f}")
ci_b = {}
for bl in (1, 14, 40):
    ci_b[bl] = sharpe_ci(mom, block_len=bl, n_boot=5000, seed=20261026)          # same settings as experiments/i2_bootstrap.py
    print(f"   block length {bl:2d}: 95% CI [{ci_b[bl]['lo']:.2f}, {ci_b[bl]['hi']:.2f}]  width {ci_b[bl]['hi'] - ci_b[bl]['lo']:.2f}")

try:
    from arch.bootstrap import StationaryBootstrap
except ImportError:
    print("\nC. arch not installed: skipped (run with `uv run ... --with arch`)")
else:
    import arch
    bs = StationaryBootstrap(14, mom, seed=np.random.RandomState(5))
    ci = bs.conf_int(lambda r: r.mean() / r.std(ddof=1) * np.sqrt(252), reps=3000, method="percentile", size=0.95)
    print(f"\nC. same book, block 14: evalkit [{ci_b[14]['lo']:.2f}, {ci_b[14]['hi']:.2f}]  vs  arch {arch.__version__} StationaryBootstrap [{ci[0, 0]:.2f}, {ci[1, 0]:.2f}]  (different random streams, same method)")
