"""A3.4 demo: the four guards as one function, their unit checks, a noise-only toy, and the results table.   (numpy + pandas; about 2 s)

    python3 course_lab/demos/a3_4_guard_rules.py

Part A  guard(): shrink toward static, cap the move, respect a minimum dwell, act only outside a hysteresis band - and the checks
Part B  [MATH + seeded toy] three sleeves with IDENTICAL true Sharpe 0.5: any reallocation is chasing noise. Round trips and capital moved, raw vs guarded, 100 seeded 12-year worlds
Part C  [SIM] the lesson's table, read from course_lab/outputs/L3/a3/ (experiments/a3_4_guards.py)
Simulated data. Not investment advice.
"""
import os

import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "L3", "a3")
STATIC = np.array([0.5, 0.25, 0.25])
P = dict(shrink=0.5, cap=0.10, dwell=63, band=0.15)      # fixed in advance


def guard(cur, raw_target, t, last_change, p=P):
    """One decision. Returns (new shares, day of last change). Order: shrink -> dwell -> band -> cap."""
    tgt = p["shrink"] * STATIC + (1 - p["shrink"]) * raw_target
    if t - last_change < p["dwell"]:
        return cur, last_change
    if np.abs(tgt - cur).max() <= p["band"]:
        return cur, last_change
    step = tgt - cur
    new = cur + step * min(1.0, p["cap"] / np.abs(step).max())      # scale the whole move: shares still add to 1, none moves more than the cap
    return new, t


print("PART A  checks")
cur = STATIC.copy()
new, lc = guard(cur, np.array([0.0, 0.5, 0.5]), t=100, last_change=-999)
print(f"  big signal (alpha target 0%): share moves {cur[0]:.2f} -> {new[0]:.2f}  (cap 0.10: ok {abs(new[0] - cur[0]) <= 0.10 + 1e-9})")
same, lc2 = guard(new, np.array([1.0, 0.0, 0.0]), t=120, last_change=lc)
print(f"  20 days later, opposite signal: unchanged {np.allclose(same, new)} (dwell 63)")
small, _ = guard(STATIC, np.array([0.58, 0.21, 0.21]), t=500, last_change=-999)
print(f"  small signal (8 points): unchanged {np.allclose(small, STATIC)} (band 0.15, after 50% shrink the gap is only 4 points)")
assert abs(new.sum() - 1) < 1e-12 and np.allclose(same, new) and np.allclose(small, STATIC)


def churn(path):
    ch = np.diff(path, axis=0)
    trips = 0
    for j in range(3):
        d = ch[:, j]
        for i in range(len(d)):
            if abs(d[i]) > 0.05:
                for k in range(i + 1, min(i + 4, len(d))):
                    if d[k] * d[i] < 0 and abs(d[k]) > 0.05:
                        trips += 1
                        break
    return trips, np.abs(ch).sum() / 2 / (len(path) * 21 / 252)


print("\nPART B  100 worlds, three sleeves with the same true Sharpe 0.5, decisions every 21 days, trailing 126-day Sharpe")
rng = np.random.default_rng(3)
res = {"raw": [], "guarded": []}
for s in range(100):
    R = rng.normal(0.5 * 0.01 / np.sqrt(252), 0.01, (3024, 3))
    cur_r, cur_g, lc = STATIC.copy(), STATIC.copy(), -999
    pr, pg = [cur_r.copy()], [cur_g.copy()]
    for t in range(126, 3024, 21):
        seg = R[t - 126:t]
        sr = np.clip(seg.mean(axis=0) / seg.std(axis=0, ddof=1) * np.sqrt(252), 0, None)
        raw = sr / sr.sum() if sr.sum() > 0 else STATIC
        cur_r = raw
        cur_g, lc = guard(cur_g, raw, t, lc)
        pr.append(cur_r.copy()); pg.append(cur_g.copy())
    for k, path in (("raw", pr), ("guarded", pg)):
        res[k].append(churn(np.array(path)))
for k in res:
    a = np.array(res[k])
    print(f"  {k:8s}: round trips per 12 years median {np.median(a[:, 0]):.0f} (5th-95th {np.percentile(a[:, 0], 5):.0f}-{np.percentile(a[:, 0], 95):.0f}); capital moved per year median {np.median(a[:, 1]):.2f} of NAV")

print("\nPART C  [SIM]")
df = pd.read_csv(os.path.join(OUT, "grd_results.csv"))
print(df[["world", "rule", "net_sharpe", "net_sharpe_2x_costs", "max_dd_pct", "capital_moved_per_year_nav", "round_trips", "avg_21d_return_pct_after_raise", "avg_21d_return_pct_after_cut"]].round(2).to_string(index=False))
