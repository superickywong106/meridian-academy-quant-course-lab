"""A7.3 demo: 'will I touch the limit?' is a running-peak question, not an end-of-year question; and '5% of what?' as a one-line ratio.

Run (numpy only; Python 3.12):
    python3 course_lab/demos/a7_3_dd_touch.py
ILLUSTRATIVE normal returns on ALLOCATED capital, Sharpe 1.0, 5% annual vol, 252 daily steps, 20,000 paths, seed 3. The 5% limit is a placeholder; the firms publish no such rule.
"""
import numpy as np

N, DAYS = 20000, 252
rng = np.random.default_rng(3)
z = rng.standard_normal((N, 3 * DAYS))


def paths(sharpe, vol, years):
    n = years * DAYS
    return np.cumsum(sharpe * vol / DAYS + vol / np.sqrt(DAYS) * z[:, :n], axis=1)


def p_touch(sharpe, vol, years, limit):
    c = paths(sharpe, vol, years)
    peak = np.maximum.accumulate(np.maximum(c, 0), axis=1)
    return float(((peak - c).max(axis=1) >= limit).mean())


c1 = paths(1.0, 0.05, 1)
print("Part 1  Sharpe 1.0, vol 5%, one year, limit 5%")
print(f"  P(year ends 5% or more below the start) : {float((c1[:, -1] <= -0.05).mean()):.1%}   <- what a final-value check measures")
print(f"  P(drawdown from the running peak >= 5%) : {p_touch(1.0, 0.05, 1, 0.05):.1%}   <- what the risk system measures")

print("Part 2  5% of what?  Same Sharpe 1.0, three years: only limit / vol matters")
for vol, limit in ((0.03, 0.05), (0.05, 0.05), (0.08, 0.05), (0.05, 0.10), (0.10, 0.10)):
    print(f"  vol {vol:4.0%}  limit {limit:4.0%}  limit/vol {limit / vol:4.2f}  ->  P(touch) = {p_touch(1.0, vol, 3, limit):6.1%}")
