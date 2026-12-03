"""A7.1 demo: the same IC gives four different 'breadth' answers, and the four-term IR decomposition on one page.

Run (numpy only; Python 3.12):
    python3 course_lab/demos/a7_1_decompose_ir.py
Part 1 [MATH, ILLUSTRATIVE inputs, R3 section 1.2]: IC 0.05, 1,000 stocks. What an assistant that counts rows reports, against the one-decision-per-stock-per-year answer.
Part 2: effective breadth as the participation ratio of a correlation matrix, with its two checks (identical streams give 1; independent streams give n).
Part 3: the decomposition IR = TC x IC x sqrt(breadth) / (realised / model risk), with the R3 inputs.
Simulated / illustrative data. Not investment advice.
"""
import numpy as np


def effective_breadth(R) -> float:
    """(sum of eigenvalues)^2 / sum of squared eigenvalues of the correlation matrix of the forecast (or return) streams."""
    lam = np.clip(np.linalg.eigvalsh(np.corrcoef(np.asarray(R, dtype=float), rowvar=False)), 0, None)
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def decompose(ic, breadth, tc=1.0, risk_ratio=1.0):
    return tc * ic * breadth ** 0.5 / risk_ratio


print("Part 1  IC = 0.05, 1,000 stocks")
ic = 0.05
for label, n in (("tickers x trading days (252,000 'bets')", 1000 * 252), ("tickers x 12 monthly decisions", 1000 * 12),
                 ("tickers x 1 decision a year (R3 1.2)", 1000)):
    print(f"  breadth = {n:>7,}  ->  IR = {ic * n ** 0.5:5.2f}   {label}")

print("Part 2  effective breadth (seeded)")
rng = np.random.default_rng(3)
base = rng.standard_normal((2000, 1))
ident = np.hstack([base] * 4)
indep = rng.standard_normal((2000, 4))
clones = np.hstack([base + 0.2 * rng.standard_normal((2000, 1)) for _ in range(4)])
print(f"  4 identical streams        : {effective_breadth(ident):.2f}   (must be 1.00)")
print(f"  4 independent streams      : {effective_breadth(indep):.2f}   (must be close to 4)")
print(f"  4 'different' signals, 20% noise on one idea: {effective_breadth(clones):.2f}")

print("Part 3  decomposition, R3 inputs: IC 0.05, breadth 1,000, realised/model risk 1.5")
for tc in (1.0, 0.7, 0.3):
    print(f"  TC {tc:.1f}  ->  IR = {decompose(0.05, 1000, tc, 1.5):.2f}")
