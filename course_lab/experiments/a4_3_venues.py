"""A4.3: venue choice and smart order routing, as a measurement problem. What a "price improvement" claim leaves out, and how many fills it takes to tell.

Run:   python3 course_lab/experiments/a4_3_venues.py        (numpy + pandas, about 15 s)

THE VENUES ARE SIMULATED AND ILLUSTRATIVE. The Ground-Truth Market has one price per stock and no venues. Nothing below is a measurement of a real
exchange, dark pool or router, and every venue parameter is a stated assumption chosen before the run. What comes from the GTM: the typical daily
volatility and the typical half-spread (median over tradable names, Y01-Y12). What comes from the A1.3 ladder runs: how many child orders a book sends.

The model (one child order to BUY, priced against the arrival mid m0; delta = the mid's move over the next 5 minutes, a Normal with sd = sigma_day / sqrt(78)):
  A  "lit, take"      fills 100% at the ask:             cost = hs + fee_take
  B  "lit, post"      posts at the bid. Fills with probability  p = logistic(a_B - b_B * delta/sd)  (it fills more often when the price is falling to it).
                      Filled: cost = -hs - rebate. Not filled: we chase 5 minutes later at the ask: cost = delta + hs + fee_take.
  C  "dark midpoint"  rests at the mid. Fills with p = logistic(a_C - b_C * delta/sd), tuned so the AVERAGE fill rate is 20%. Filled: cost = fee_dark.
                      Not filled: chase as in B.
  hs = the GTM's median half-spread. fee_take 0.30 bps, rebate 0.20 bps, fee_dark 0.10 bps are ILLUSTRATIVE (exchange fee schedules are not in R1-R6).
  Every execution also carries a venue-independent noise of 6 bps (sd), ILLUSTRATIVE. b_B = 0.5 and b_C = 1.0 (a more informed counterparty in the dark) are ILLUSTRATIVE; average fill rates are targeted at 45% (B) and 20% (C).
Scorecard columns per venue: fill rate; "price improvement" the way a vendor reports it (the touch you would have paid - the price you got, on FILLED orders only);
5-minute mark-out on filled orders (delta, a buyer wants it positive); all-in cost per INTENDED share (what the whole child cost once the unfilled part is chased).

The identity that makes the scorecard work [MATH]: against venue A, all-in(V) - all-in(A) = p x (|markout| - PI_net), where PI_net is the saving per fill net of fees.
A venue wins only if its mark-out on fills is smaller than its price improvement.

Part 2: how many children to tell two venues apart (a two-sample comparison of mean all-in cost): analytic power plus a bootstrap check.

What each output means (course_lab/outputs/L3/a4/)
  venue_scorecard.csv     the three venues: claim metrics against all-in cost, with their ranks
  venue_power.csv         children per venue -> power to detect a TRUE 1 bp edge of C over A at 5% two-sided (analytic and bootstrap)
  venue_n_needed.csv      true edge (bps) -> children per venue for 80% power
  venue_summary.json      headline numbers, children per year for Alex's book and the pilot sleeve
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import pandas as pd

from a4_common import FIXED_CLOCK, LAB, save_csv, save_json
from i7_common import START, setup, trailing_vol

SEED = 3
N = 400_000
FEE_TAKE, REBATE, FEE_DARK = 0.30, 0.20, 0.10
B_B, B_C = 0.5, 1.0
EXEC_NOISE = 6.0           # bps, ILLUSTRATIVE: fills differ from the quote by this much (sd), on every venue
FILL_B, FILL_C = 0.45, 0.20


def logistic(z):
    return 1.0 / (1.0 + np.exp(-z))


def tune_intercept(target: float, b: float, z: np.ndarray) -> float:
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if logistic(mid - b * z).mean() < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def simulate(hs: float, sd5: float, rng: np.random.Generator, n: int = N) -> dict:
    out = {}
    for name in ("A", "B", "C"):
        z = rng.normal(0.0, 1.0, n)
        delta = z * sd5                                   # bps
        chase = delta + hs + FEE_TAKE
        eps = rng.normal(0.0, EXEC_NOISE, n)
        if name == "A":
            fill = np.ones(n, bool)
            cost = np.full(n, hs + FEE_TAKE) + eps
            filled_cost = np.full(n, hs + FEE_TAKE)
        else:
            b, tgt = (B_B, FILL_B) if name == "B" else (B_C, FILL_C)
            a = tune_intercept(tgt, b, z)
            fill = rng.random(n) < logistic(a - b * z)
            fc = np.full(n, -hs - REBATE) if name == "B" else np.full(n, FEE_DARK)
            cost = np.where(fill, fc, chase) + eps
            filled_cost = fc
        out[name] = {"fill": fill, "cost": cost, "delta": delta, "pi_net": (hs + FEE_TAKE) - float(filled_cost[0]), "z": z}
    return out


def power_normal(d: float, s1: float, s2: float, n: np.ndarray) -> np.ndarray:
    se = np.sqrt((s1 ** 2 + s2 ** 2) / n)
    z = abs(d) / se
    # two-sided 5% test: P(|Z + z| > 1.96)
    from math import erf, sqrt
    cdf = lambda x: 0.5 * (1 + np.vectorize(erf)(x / sqrt(2)))  # noqa: E731
    return 1 - cdf(1.96 - z) + cdf(-1.96 - z)


def main():
    g, panel = setup()
    sig = trailing_vol(g)[START:]
    tr = (g.sid[START:] >= 0) & (g.age[START:] >= 1)
    sigma_day = float(np.median(sig[tr]))
    hs = float(np.nanmedian(np.where(tr, g.half_spread_bps[START:], np.nan)))
    sd5 = sigma_day / math.sqrt(78) * 1e4
    rng = np.random.default_rng(SEED)
    v = simulate(hs, sd5, rng)
    rows = []
    names = {"A": "A  lit, take", "B": "B  lit, post then chase", "C": "C  dark midpoint then chase"}
    for k in ("A", "B", "C"):
        d = v[k]
        f = d["fill"]
        rows.append({"venue": names[k], "fill_rate_pct": 100 * float(f.mean()), "price_improvement_bps_per_fill": 0.0 if k == "A" else float(d["pi_net"]),
                     "markout_5min_bps_on_fills": float(d["delta"][f].mean()), "all_in_cost_bps_per_intended_share": float(d["cost"].mean()),
                     "sd_all_in_bps": float(d["cost"].std(ddof=1)), "se_all_in_bps": float(d["cost"].std(ddof=1) / math.sqrt(len(f)))})
    sc = pd.DataFrame(rows)
    # the vendor claim for A is 0 by construction (it is the touch); for B and C the saving is measured against the touch you would have paid
    sc["rank_by_price_improvement"] = sc.price_improvement_bps_per_fill.rank(ascending=False).astype(int)
    sc["rank_by_all_in_cost"] = sc.all_in_cost_bps_per_intended_share.rank(ascending=True).astype(int)
    a_cost = float(sc.loc[0, "all_in_cost_bps_per_intended_share"])
    sc["all_in_vs_take_bps"] = sc.all_in_cost_bps_per_intended_share - a_cost
    pnet = sc.fill_rate_pct / 100
    sc["identity_check_bps"] = pnet * (-sc.markout_5min_bps_on_fills - sc.price_improvement_bps_per_fill)   # p x (|markout| - PI): should equal all_in_vs_take (B, C)
    save_csv("venue_scorecard", sc)

    # ---- power: A vs C, for a DESIGN difference (the edge a vendor might really have), not the one this run happens to produce
    dC = float(v["C"]["cost"].mean() - v["A"]["cost"].mean())
    sA, sC = float(v["A"]["cost"].std(ddof=1)), float(v["C"]["cost"].std(ddof=1))
    s2 = (sA ** 2 + sC ** 2) / 2
    need = lambda d: int(math.ceil(2 * ((1.96 + 0.8416) ** 2) * s2 / d ** 2))  # noqa: E731
    designs = pd.DataFrame({"true_edge_bps": [0.25, 0.5, 1.0, 2.0, 5.0, 10.0]})
    designs["children_per_venue_for_80pct_power"] = designs.true_edge_bps.map(need)
    save_csv("venue_n_needed", designs)
    ns = np.array([300, 600, 1200, 5000, 20000, 100000, 400000])
    pw = power_normal(1.0, sA, sC, ns)                                   # power to detect a TRUE 1 bp edge
    brng = np.random.default_rng(SEED + 1)
    boot = {}
    for n in (1200, 20000, 100000):
        hits, T = 0, 400
        for _ in range(T):
            xa = v["A"]["cost"][brng.integers(0, N, n)]
            xc = v["C"]["cost"][brng.integers(0, N, n)] - dC - 1.0        # shift venue C to a true edge of exactly 1 bp against A
            t = (xc.mean() - xa.mean()) / math.sqrt(xa.var(ddof=1) / n + xc.var(ddof=1) / n)
            hits += abs(t) > 1.96
        boot[n] = hits / T
    pdf = pd.DataFrame({"children_per_venue": ns, "power_to_detect_1bp_analytic_pct": 100 * pw})
    pdf["power_bootstrap_pct"] = [100 * boot[n] if n in boot else np.nan for n in ns]
    save_csv("venue_power", pdf)
    n80 = need(1.0)

    lg = json.load(open(os.path.join(LAB, "outputs", "L3", "a1", "ladder_gap.json")))
    per_year = {k: lg["gap_band"][k]["orders_total"] / 20 / 12 for k in ("alex_50k", "sleeve_5m")}
    summ = {"inputs": {"sigma_day_pct": sigma_day * 100, "half_spread_bps": hs, "sd_5min_bps": sd5, "fee_take_bps": FEE_TAKE, "rebate_bps": REBATE, "fee_dark_bps": FEE_DARK,
                       "b_B": B_B, "b_C": B_C, "target_fill_B": FILL_B, "target_fill_C": FILL_C, "children_per_venue_in_sim": N, "seed": SEED},
            "scorecard": sc.to_dict("records"), "A_vs_C_difference_bps": dC, "sd_A": sA, "sd_C": sC, "children_per_arm_for_80pct_power_1bp": n80,
            "n_needed": designs.to_dict("records"), "power_1bp": pdf.to_dict("records"), "children_per_year": per_year, "years_for_alex_to_reach_n80_per_arm_if_split_in_two": n80 / (per_year["alex_50k"] / 2),
            "as_of": FIXED_CLOCK()}
    save_json("venue_summary", summ)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(summ["inputs"])
    print(sc.round(3).to_string(index=False))
    print(pdf.round(1).to_string(index=False)); print(designs.to_string(index=False))
    print({k: summ[k] for k in ("A_vs_C_difference_bps", "sd_A", "sd_C", "children_per_arm_for_80pct_power_1bp", "children_per_year", "years_for_alex_to_reach_n80_per_arm_if_split_in_two")})


if __name__ == "__main__":
    main()
