"""I8.2 demo: hierarchical risk parity in 35 lines, run on the five-stream bench, and a cross-check against a library.

Run (numpy + pandas + scipy; add skfolio for Part C; about 5 s):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scipy --with scikit-learn --with skfolio \
        python course_lab/demos/i8_2_hrp.py
(run course_lab/experiments/i8_streams.py first: it writes outputs/L2/i8/streams_daily.csv)

Part A  HRP step by step on the bench (momentum, event drift, short variance, trend, market; full 12 years): the correlation distance, the order the tree puts the streams in, the
        recursive bisection, the weights. No matrix is inverted anywhere.
Part B  Equal risk contribution (the E8.5 solver) next to it, with each stream's share of the book's variance, and the share carried by the clone pair (trend + market).
Part C  The same data through skfolio's HierarchicalRiskParity with its default settings: the shape agrees, the third decimal does not. Two implementations, two answers: say which you used.
Part D  The clone test an assistant must pass: add an exact copy of the market stream. Equal risk contribution treats the copy as a new asset and hands the clone group more risk; HRP's clusters absorb it.
Simulated data. Not investment advice.
"""
import math
import os
import sys

import numpy as np
import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [LAB, os.path.join(LAB, "toolkit")]
from scipy.cluster.hierarchy import leaves_list, linkage  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402


def hrp(cov: np.ndarray):
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    dist = np.sqrt(0.5 * (1.0 - corr))                                   # 0 = identical, 1 = uncorrelated, 1.41 = mirror images
    np.fill_diagonal(dist, 0.0)
    order = [int(i) for i in leaves_list(linkage(squareform(dist, checks=False), method="single"))]   # similar streams end up next to each other
    w = np.ones(len(sd))
    groups = [order]
    while groups:                                                        # recursive bisection, top-down
        groups = [g[j:k] for g in groups for j, k in ((0, len(g) // 2), (len(g) // 2, len(g))) if len(g) > 1]
        for i in range(0, len(groups), 2):
            left, right = groups[i], groups[i + 1]
            v0, v1 = cluster_var(cov, left), cluster_var(cov, right)
            a = 1.0 - v0 / (v0 + v1)                                     # the calmer half gets the larger share
            w[left] *= a
            w[right] *= 1.0 - a
    return w / w.sum(), order


def cluster_var(cov, items):
    sub = cov[np.ix_(items, items)]
    ivp = 1.0 / np.diag(sub)
    ivp /= ivp.sum()
    return float(ivp @ sub @ ivp)                                        # variance of the inverse-variance portfolio of the cluster


def erc(cov, iters=2000):
    n = len(cov)
    w = np.ones(n) / n
    for _ in range(iters):
        old = w.copy()
        for i in range(n):
            c = cov[i] @ w - cov[i, i] * w[i]
            w[i] = (-c + math.sqrt(c * c + 4.0 * cov[i, i] / n)) / (2.0 * cov[i, i])
        if np.abs(w - old).max() < 1e-13:
            break
    return w / w.sum()


names = ["momentum", "event_drift", "short_variance", "ma_cross_50_200", "market"]
X = pd.read_csv(os.path.join(LAB, "outputs", "L2", "i8", "streams_daily.csv"), usecols=names)[names]
S = np.cov(X.to_numpy(), rowvar=False)
corr = np.corrcoef(X.to_numpy(), rowvar=False)
print("Part A. HRP on the five-stream bench")
print("  volatility, % a year:", {n_: float(v) for n_, v in zip(names, np.round(np.sqrt(np.diag(S) * 252) * 100, 1))})
print("  correlation trend / market:", round(corr[3, 4], 2), "| momentum / event drift:", round(corr[0, 1], 2))
w_h, order = hrp(S)
print("  tree order (similar streams adjacent):", [names[i] for i in order])
print("  HRP weights:", {names[i]: round(float(w_h[i]), 3) for i in range(5)})

print("\nPart B. equal risk contribution beside it: weight and share of the book's variance")
w_e = erc(S)
for label, w in (("ERC", w_e), ("HRP", w_h)):
    rs = w * (S @ w) / (w @ S @ w)
    print(f"  {label}: weights {np.round(w, 3)} | risk shares {np.round(rs, 3)} | clone pair (trend + market) carries {100 * (rs[3] + rs[4]):.1f}% of the risk")

print("\nPart C. the library, default settings")
try:
    from skfolio.optimization import HierarchicalRiskParity
    import skfolio
    m = HierarchicalRiskParity()
    m.fit(X)
    print(f"  skfolio {skfolio.__version__} weights:", np.round(m.weights_, 3), "| mine:", np.round(w_h, 3), "| largest difference:", round(float(np.abs(m.weights_ - w_h).max()), 3))
except ImportError:
    print("  skfolio is not installed here: add --with skfolio to the uv command")

print("\nPart D. the clone test: add a copy of the market stream (six streams, three of them one bet)")
S6 = np.cov(np.column_stack([X.to_numpy(), X["market"].to_numpy()]), rowvar=False)
w_e6, (w_h6, _) = erc(S6), hrp(S6)
clone_idx = [3, 4, 5]
rs6 = w_e6 * (S6 @ w_e6) / (w_e6 @ S6 @ w_e6)
print(f"  ERC: risk carried by trend + market + copy {100 * rs6[clone_idx].sum():.1f}% (was {100 * (w_e * (S @ w_e) / (w_e @ S @ w_e))[[3, 4]].sum():.1f}% for the pair); weight on the group {100 * w_e6[clone_idx].sum():.1f}% (was {100 * w_e[[3, 4]].sum():.1f}%)")
print(f"  HRP: weight on the group {100 * w_h6[clone_idx].sum():.1f}% (was {100 * w_h[[3, 4]].sum():.1f}%): it barely moves, because the copy joins the cluster instead of starting a new one")
