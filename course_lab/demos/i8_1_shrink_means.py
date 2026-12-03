"""I8.1 demo: what an optimiser reports, what it delivers, and the one-line fix (shrink the means before you optimise).

Run (numpy + pandas only; about 20 s):
    python3 course_lab/demos/i8_1_shrink_means.py

Part A  The promise. 30 SIMULATED independent assets, each with true annual Sharpe 0.3 (mean 6%, volatility 20%), so equal weight is the best possible portfolio by construction.
        Estimate mean and covariance from 60 monthly observations, hold the mean-variance weights, 2,000 trials (seed 8101). Reported = the optimiser's own in-sample Sharpe;
        delivered = the true Sharpe of what it holds. Same random draws as course_lab/experiments/i8_mean_variance.py Part A (T = 60 rows), so the numbers match course_lab/outputs/L2/i8/mv_toy.csv.
Part B  The desk trick as a function: shrink_means(mu, lam) pulls each estimated mean towards the cross-sectional average. Ten lines, and the test that makes an assistant keep it.
Part C  The guardrail on the course's own market: ten sector baskets, nothing planted between sectors. Fit on Y01-Y06, score on Y07-Y12 (never on the fit data), next to 1/N.
Simulated data. Not investment advice.
"""
import os
import sys

import numpy as np

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [LAB, os.path.join(LAB, "experiments"), os.path.join(LAB, "toolkit")]


def shrink_means(mu: np.ndarray, lam: float) -> np.ndarray:
    """lam = 0: raw estimates. lam = 1: every mean replaced by the cross-sectional average (the optimiser then sees no return differences)."""
    return (1.0 - lam) * mu + lam * mu.mean()


def mv_weights(mu: np.ndarray, cov: np.ndarray, lam: float = 0.0) -> np.ndarray:
    return np.linalg.solve(cov, shrink_means(mu, lam))                      # maximum-Sharpe direction; scale does not change a Sharpe ratio


N, T, TRIALS, SR, VOL = 30, 60, 2000, 0.3, 0.20
mu_true = np.full(N, SR * VOL)
Sigma = np.eye(N) * VOL ** 2
ew = np.ones(N) / N
ew_true = (ew @ mu_true) / np.sqrt(ew @ Sigma @ ew)
rng = np.random.default_rng(8101)
acc = {lam: ([], []) for lam in (0.0, 0.5, 1.0)}
first = None
for k in range(TRIALS):
    X = mu_true / 12 + VOL / np.sqrt(12) * rng.standard_normal((T, N))
    mu_hat, S = X.mean(0) * 12, np.cov(X, rowvar=False) * 12
    for lam, (rep, true) in acc.items():
        w = mv_weights(mu_hat, S, lam)
        rep.append((w @ mu_hat) / np.sqrt(w @ S @ w))                     # what the optimiser reports about itself
        true.append((w @ mu_true) / np.sqrt(w @ Sigma @ w))               # what the weights really earn
        if k == 0 and lam in (0.0, 1.0):
            wn = w / w.sum()
            first = first or {}
            first[lam] = (wn.max(), wn.min(), np.abs(wn).sum())
print("Part A. 30 independent assets, true Sharpe 0.3 each, 60 monthly observations, 2,000 trials")
print(f"  {'recipe':22s} {'reported':>9s} {'delivered':>10s} {'equal weight':>13s}")
for lam, name in ((0.0, "raw means"), (0.5, "means shrunk 50%"), (1.0, "means shrunk 100%")):
    print(f"  {name:22s} {np.mean(acc[lam][0]):9.2f} {np.mean(acc[lam][1]):10.2f} {ew_true:13.2f}")
print(f"  trial 0, weights scaled to net 100%: raw largest long {first[0.0][0] * 100:.0f}% / largest short {first[0.0][1] * 100:.0f}% / gross {first[0.0][2]:.1f}x;"
      f" shrunk 100%: {first[1.0][0] * 100:.0f}% / {first[1.0][1] * 100:.0f}% / {first[1.0][2]:.1f}x")

print("\nPart B. the test that keeps the trick in your code: shrinking must pull every estimated mean towards the average, never push it away")
mu = np.array([0.02, 0.10, -0.04, 0.06])
for lam in (0.0, 0.5, 1.0):
    s = shrink_means(mu, lam)
    assert abs(s.mean() - mu.mean()) < 1e-12 and (np.abs(s - mu.mean()) <= np.abs(mu - mu.mean()) + 1e-12).all()
print("  mean preserved and spread never widened for lam = 0, 0.5, 1: ok")

print("\nPart C. ten sector baskets of the Ground-Truth Market, fit on Y01-Y06, score on Y07-Y12 (close-to-close, no costs, weights scaled to 10% predicted volatility)")
import gtm  # noqa: E402
from i8_mean_variance import sector_baskets  # noqa: E402
import i8_common as C  # noqa: E402
g = gtm.generate()
on, idr, _ = sector_baskets(g)
close = ((1 + on) * (1 + idr) - 1)[252:]
half = len(close) // 2
a, b = close[:half], close[half:]
mu1, S1 = a.mean(0) * 252, np.cov(a, rowvar=False) * 252
print(f"  {'recipe':22s} {'in-sample Y01-Y06':>18s} {'out-of-sample Y07-Y12':>22s}")
for lam, name in ((0.0, "raw mean-variance"), (1.0, "means shrunk 100%")):
    w = mv_weights(mu1, S1, lam)
    w = w * (0.10 / np.sqrt(w @ S1 @ w))
    print(f"  {name:22s} {C.sharpe(a @ w):18.2f} {C.sharpe(b @ w):22.2f}   gross exposure {np.abs(w).sum():.1f}x")
print(f"  {'1/N':22s} {C.sharpe(a.mean(1)):18.2f} {C.sharpe(b.mean(1)):22.2f}")
