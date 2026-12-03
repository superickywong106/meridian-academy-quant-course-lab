"""I4.3 demo: how many 'cointegrated' pairs does pure noise give you? And does our fast test agree with statsmodels?

Run (needs numpy, pandas, statsmodels; Python 3.12, about 20 s):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with statsmodels python course_lab/demos/i4_3_pairs_false_positives.py

Part 1  Engle-Granger on 3 pairs of the Ground-Truth Market: our vectorised t-statistic (i4_stat_arb.eg_stats) against statsmodels.tsa.stattools.coint with no lags.
        They differ in the third decimal: statsmodels fits the residual regression without a constant, ours with one.
Part 2  1,000 pairs of INDEPENDENT random walks, 252 days, tested at statsmodels' own 5% p-value. Count the 'cointegrated' ones: that is the false-positive rate you pay for
        searching. The Ground-Truth Market has no cointegrated pairs at all, so every pass in the real run is one of these.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
import warnings
warnings.filterwarnings("ignore")
import i4_stat_arb as SA  # noqa: E402
from factory import FactoryConfig  # noqa: E402
from factory.data import GTMData  # noqa: E402
from statsmodels.tsa.stattools import coint  # noqa: E402

panel = GTMData().load(FactoryConfig(cost_mult=1.0))
g = panel.g
lw = np.log(panel.adj_index)
d = 1000
cols = np.flatnonzero((g.sid[d - 251:d + 1] == g.sid[d]).all(axis=0) & (g.sector[d] == 3) & (g.age[d] >= 252))[:8]
L = lw[d - 251:d + 1][:, cols]
I, J, B, T = SA.eg_stats(L)
print("Part 1: our t-statistic vs statsmodels (same pairs, 252 days, no augmentation lags)")
for q in (0, 5, 11):
    t_sm = coint(L[:, I[q]], L[:, J[q]], trend="c", maxlag=0, autolag=None)[0]
    print(f"  pair slots ({cols[I[q]]}, {cols[J[q]]}): ours {T[q]:7.3f}   statsmodels {t_sm:7.3f}   |diff| {abs(T[q] - t_sm):.1e}")

rng = np.random.default_rng(2026)
n_pairs, n_pass, ts = 1000, 0, []
for _ in range(n_pairs):
    x = np.cumsum(rng.standard_normal((252, 2)), axis=0)
    t, p, _ = coint(x[:, 0], x[:, 1], trend="c", maxlag=0, autolag=None)
    n_pass += p < 0.05
    ts.append(t)
print(f"\nPart 2: {n_pairs} pairs of independent random walks -> {n_pass} 'cointegrated' at p < 0.05 ({100 * n_pass / n_pairs:.1f}%). Truth: zero.")
print(f"  Search {n_pairs * 12:,} pairs and you expect about {int(0.05 * n_pairs * 12)} false positives to trade. (The real run tests about 11,000 sector pairs per formation date.)")
