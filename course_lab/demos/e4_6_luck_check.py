"""E4.6 demo: the luck check, a random-baseline block for any tear sheet.

Run (numpy only; about 3 s):
    python3 course_lab/demos/e4_6_luck_check.py

What it prints: the luck check for three records from the Ground-Truth Market (seed 3).
  A  "Alex's winner"       strategy #1 of the 1,000 zero-skill coin-flip timing strategies (best of the first 20)
  B  "the analyst's winner" the best of all 1,000 coin-flip strategies (Sharpe 1.69, lesson E1.6 and E4.2)
  C  "the real edge"       the planted 120/5 momentum book, net of costs, 12 years (outputs/L1/real_edge_momentum.json)
A and B have zero skill by construction. C has a real edge by construction. The luck check cannot tell them apart yet,
and that is the lesson.

The function luck_check() is the code shown on screen in lesson E4.6. Simulated baselines assume bell-curve returns and
independent days, so every verdict here is a floor: lesson E4.1 showed real tails are fatter.
"""
from __future__ import annotations

import math
import os
import sys
from statistics import NormalDist

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "toolkit"))

ND = NormalDist()


# ----------------------------------------------------------------------------------------------
# the code on screen
# ----------------------------------------------------------------------------------------------
def luck_check(r, n_tries=1, periods=252, sims=4000, seed=0):
    """Random-baseline block for a tear sheet. r = daily simple returns, n_tries = ideas tried to find it."""
    r = np.asarray(r, dtype=float)
    years = len(r) / periods
    sr = r.mean() / r.std(ddof=1) * math.sqrt(periods)
    se = math.sqrt((1 + sr * sr / 2) / years)                          # error bar on the Sharpe
    t = sr * math.sqrt(years)
    need_t = ND.inv_cdf(1 - 0.025 / n_tries)                            # hurdle for n_tries (two-sided 5%)
    rng = np.random.default_rng(seed)
    luck = rng.standard_normal((sims, n_tries)).max(axis=1) / math.sqrt(years)   # best of n zero-skill Sharpes
    return {"sharpe": sr, "years": years, "ci95": (sr - 1.96 * se, sr + 1.96 * se), "t": t, "n_tries": n_tries,
            "t_needed": need_t, "sharpe_needed": need_t / math.sqrt(years),
            "years_to_prove": (need_t / sr) ** 2 if sr > 0 else float("inf"),
            "luck_best_of_n": (float(np.percentile(luck, 5)), float(np.median(luck)), float(np.percentile(luck, 95))),
            "verdict": "clears the bar" if t >= need_t else "UNPROVEN"}


def show(label, res):
    lo, hi = res["ci95"]
    b5, b50, b95 = res["luck_best_of_n"]
    print(f"{label}")
    print(f"  Sharpe {res['sharpe']:.2f} over {res['years']:.1f} years   95% interval {lo:.2f} to {hi:.2f}")
    print(f"  t = {res['t']:.2f}   tries N = {res['n_tries']}   t needed = {res['t_needed']:.2f}   (Sharpe needed {res['sharpe_needed']:.2f})")
    print(f"  luck alone, best of {res['n_tries']}: median {b50:.2f}, 90% range {b5:.2f} to {b95:.2f}")
    print(f"  years to prove at this Sharpe: {res['years_to_prove']:.1f}   -> {res['verdict']}")


# ----------------------------------------------------------------------------------------------
# setup (not shown on screen): rebuild the three records
# ----------------------------------------------------------------------------------------------
def coin_flip_records(g):
    """Exactly the construction of l1_experiments.exp_random (seed 11, last 5 years of the market)."""
    rng = np.random.default_rng(11)
    T = len(g.mkt)
    m = g.mkt[T - 5 * 252:T]
    out = []
    for _ in range(1000):
        flips = rng.random(len(m)) < 1 / 20
        side = np.where(np.cumsum(flips) % 2 == 0, 1.0, -1.0) * (1 if rng.random() < 0.5 else -1)
        out.append(side[:-1] * m[1:])
    return out


def momentum_net(g, START=252):
    import gtm
    import strategies as S
    pit = (g.sid >= 0) & (g.age >= 1)
    elig = pit & (g.age >= 130)
    idx = g.adjusted_index()
    past = np.vstack([np.full((125, idx.shape[1]), np.nan), idx[:-125]])
    skip = np.vstack([np.full((5, idx.shape[1]), np.nan), idx[:-5]])
    mom = np.where(elig, skip / past - 1, np.nan)
    w = S.decile_long_short(mom, elig, 0.1, 5)
    return gtm.pnl_from_weights(g, w, "t+1_open")["net"][START:]


def main():
    import gtm
    g = gtm.generate()
    recs = coin_flip_records(g)
    sh = np.array([x.mean() / x.std() * math.sqrt(252) for x in recs])
    a_idx, b_idx = int(np.argmax(sh[:20])), int(np.argmax(sh))
    show("A  Alex's winner: best of 20 coin-flip strategies (strategy #%d)" % (a_idx + 1), luck_check(recs[a_idx], n_tries=20))
    show("B  The analyst's winner: best of 1,000 coin-flip strategies (strategy #%d)" % (b_idx + 1), luck_check(recs[b_idx], n_tries=1000))
    show("C  The real edge: planted momentum book, net of costs, one idea (N = 1)", luck_check(momentum_net(g), n_tries=1))


if __name__ == "__main__":
    main()
