"""I8.6 demo: the one-page book summary (risk budget, constraint table, capacity band, effective bets, verdict) and the first rows of the predicted-versus-realised risk log, with the check
that keeps the log honest.

Run (pandas only; about 1 s; run course_lab/experiments/i8_book.py first):
    python3 course_lab/demos/i8_6_book_summary.py

Everything printed is read from course_lab/outputs/L2/i8/ (book_summary.json, book_sizing.json, book_risk_log.csv, book_policies.csv). Nothing is typed in by hand except the review date and
the line 'what would change my mind', which are house choices (a policy decision, not a measurement).
Part A  the page.   Part B  the risk-log rows and the log check: every quarter must have a prediction made BEFORE the quarter, and a flag when the ratio leaves 0.8-1.25.
Part C  the limit checker on FINAL weights, run on a seeded toy (100 names, 5 sectors) to show what 'clip the names, then rescale to the gross target' leaves broken. Parts A and B read the lab's outputs; Part C is a [MATH] toy.
Simulated data. Not investment advice.
"""
import json
import os

import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "L2", "i8")
s = json.load(open(os.path.join(OUT, "book_summary.json")))
z = json.load(open(os.path.join(OUT, "book_sizing.json")))
rl = pd.read_csv(os.path.join(OUT, "book_risk_log.csv"))
pol = pd.read_csv(os.path.join(OUT, "book_policies.csv"))
bk, nv, cap, pl = s["book"], s["naive"], s["capacity"], s["policy_lines"]
ev = z["momentum_evidence"]

print("=" * 100)
print("BOOK SUMMARY  |  winners-only paper book  |  verdict: HOLD (paper, no capital)  |  synthetic dollars  |  review 2027-01-26 (house choice)")
print("=" * 100)
print("1. RISK BUDGET (variance shares, chosen by minimum regret over four worlds)")
print(f"   momentum 120/5 {s['sleeve_risk_shares_pct']['momentum']:.0f}%  (scale {s['scale_factors']['momentum']:.2f} of its unit book)   event drift {s['sleeve_risk_shares_pct']['event']:.0f}%  (scale {s['scale_factors']['event']:.2f})"
      f"   | effective bets {s['effective_bets']:.2f} of 2")
print(f"   why momentum is small: {ev['share_of_gross_pnl_from_151_delisting_days_pct']:.1f}% of its gross profit is 151 delisting days; net Sharpe {ev['net_sharpe_delisting_0pct']:.2f} with the delisting return at 0%;"
      f" fresh-market medians {ev['fresh_median_seeds_201_210']:.2f} (seeds 201-210) and {ev['fresh_median_seeds_101_110_policy']:.2f} (policy seeds 101-110)")
print("   regret table (Sharpe by world):")
print("   " + pol.round(2).to_string(index=False).replace("\n", "\n   "))
print("2. CONSTRAINT TABLE (the six limits of lesson I8.3; share of days the limit is used up in the final book | share of days broken by the naive sum of the two sleeves)")
lim, used, br = s["limits"], s["share_of_days_limit_used_up"], s["breaches_pct_days"]["combined_naive"]
for k in ("gross", "net", "beta", "sector", "name", "turnover"):
    print(f"   {k:9s} bound {lim[k]:6.3f}   used up {100 * used[k]:5.1f}% | naive sum broken {br[k]:5.1f}%")
print(f"3. RESULT   net Sharpe {bk['net_sharpe']:.2f} (95% interval {pl['ci_95'][0]:.2f} to {pl['ci_95'][1]:.2f}), at 2x costs {bk['net_sharpe_2x']:.2f}; volatility {bk['tear']['vol_pct']:.1f}%, worst drawdown {bk['tear']['max_dd_pct']:.1f}%,"
      f" turnover {bk['turnover_x']:.1f}x a year, cost drag {bk['cost_drag_pct']:.1f}% a year. Naive sum of the sleeves: {nv['net_sharpe']:.2f} (breaks five of six limits). Market: {s['market_sharpe_same_days']:.2f}")
print(f"4. CAPACITY (I7.6 method) break-even US${cap['break_even_base_y05_musd']:.1f}m | dollar-maximising US${cap['dollar_max_base_y05_musd']:.1f}m | tell the allocator US${cap['tell_the_allocator_musd']:.2f}m"
      f" (binding: {cap['binding']}) | band US${cap['band_musd'][0]:.2f}m to US${cap['band_musd'][1]:.2f}m")
print(f"5. EVIDENCE  t-statistic {pl['t_stat']:.2f}; N = {pl['n_book']} (236 strategy trials + {pl['n_book'] - 236} portfolio-construction rows); deflated Sharpe {pl['dsr_event_family_dispersion']:.2f} with the event family's"
      f" dispersion, {pl['dsr_momentum_family_dispersion']:.2f} with the momentum family's. No fresh-market confirmation of the BOOK has been run, so the verdict is HOLD.")
print("6. WHAT WOULD CHANGE MY MIND  ten fresh markets for the book itself with a median net Sharpe above 0 and 7 of 10 positive; momentum's net Sharpe above 0 with delisting returns at 0%; real announcement timestamps for the event sleeve.")

print("\nPart B. the risk log (first rows) and its check")
print(rl.head(6).round(2).to_string(index=False))


def check_log(df: pd.DataFrame) -> list:
    problems = []
    if not df.quarter_start_day.is_monotonic_increasing:
        problems.append("rows out of order")
    if (df.predicted_vol_diagonal_pct <= 0).any() or df.isna().any().any():
        problems.append("missing or non-positive prediction")
    inside = df.ratio_realised_over_diagonal.between(0.8, 1.25)
    if ((~inside) != (df.flag != "ok")).any():
        problems.append("flag disagrees with the 0.8-1.25 rule")
    return problems


print("\nlog check:", check_log(rl) or "ok")
r = s["risk_log"]
print(f"{r['quarters']} quarters: mean realised/predicted {r['mean_ratio_diagonal']:.2f} (median {r['median_ratio_diagonal']:.2f}) against the diagonal model, {r['mean_ratio_history']:.2f} against trailing history;"
      f" {r['share_outside_band_pct']:.0f}% of quarters outside 0.8-1.25; worst {r['worst_ratio']:.2f}")


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# Part C. the limit checker on FINAL weights, and the 'clip and rescale' habit it catches. A toy: 100 names, 5 sectors, seeded. [MATH] A test of the check, not a performance claim.
# ---------------------------------------------------------------------------------------------------------------------------------------------------
def check_limits(w, sector, beta, gross=2.0, net=0.02, bet=0.05, sec=0.03, name=0.015):
    """Return the list of limits the FINAL weights break. Run it on what you would trade, never on an intermediate step."""
    out = []
    if np.abs(w).sum() > gross + 1e-9:
        out.append(f"gross {np.abs(w).sum():.2f} > {gross}")
    if abs(w.sum()) > net + 1e-9:
        out.append(f"net {w.sum():+.3f}, limit {net}")
    if abs(w @ beta) > bet + 1e-9:
        out.append(f"beta {w @ beta:+.3f}, limit {bet}")
    sn = np.array([w[sector == k].sum() for k in range(sector.max() + 1)])
    if np.abs(sn).max() > sec + 1e-9:
        out.append(f"sector net {sn[np.abs(sn).argmax()]:+.3f}, limit {sec}")
    if (np.abs(w) > name + 1e-9).any():
        out.append(f"{int((np.abs(w) > name + 1e-9).sum())} names over {name}")
    return out


print("\nPart C. the limit checker on final weights (toy: 100 names, 5 sectors, 1.2x gross target, seed 86)")
rng = np.random.default_rng(86)
n = 100
sector = np.arange(n) % 5
beta = rng.normal(1.0, 0.3, n)
raw = rng.standard_t(3, n) + 0.4 * (sector == 0)               # a few very large signals, one sector leaning long
target = 1.2 * raw / np.abs(raw).sum()
print("  raw target             :", check_limits(target, sector, beta) or "ok")
clipped = np.clip(target, -0.015, 0.015)
rescaled = clipped * 1.2 / np.abs(clipped).sum()                  # the common habit: clip, then scale back to the gross target
print("  clip, then rescale     :", check_limits(rescaled, sector, beta) or "ok")
print("  clip, no rescale       :", check_limits(clipped, sector, beta) or "ok")
print(f"  gross after clip alone {np.abs(clipped).sum():.2f} against a 1.2 target: the clip took {100 * (1 - np.abs(clipped).sum() / 1.2):.0f}% of the book away, and net, beta and sector were never looked at")
