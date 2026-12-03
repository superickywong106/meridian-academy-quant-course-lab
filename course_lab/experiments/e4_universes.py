"""E4.6 experiment: 40 parallel universes, the same market 40 times.

Run (numpy + pandas only, about 4 to 6 minutes because it generates 40 markets):
    python3 course_lab/experiments/e4_universes.py

Each universe is gtm.generate(GTMConfig(seed=s)) for s = 1..40: the SAME market rules (same drift, volatility, fat
tails, the same planted crash year and the same two planted edges), different random draws. This is how
outputs/L1/parallel_universes.json was made; here the realised Sharpe values are asserted to match that file.
Writes to course_lab/outputs/L1/e4/ :
  universes_curves_monthly.csv   month-end wealth of the market in each of the 40 universes (columns u01..u40)
  universes_summary.csv          one row per universe: market Sharpe, final wealth, max drawdown, worst day,
                                 momentum-book net Sharpe, coin-flip-rule Sharpe
  universes_summary.json         aggregates used in the lesson (windows, coverage test, re-seeded strategy tests,
                                 years of data needed, the three luck checks)

What is measured
  market        buy-and-hold of g.mkt, evaluation years Y01-Y12 (3,024 days), Sharpe = mean/std(ddof=1)*sqrt(252)
  windows       non-overlapping 1-year and 3-year windows inside each universe (480 and 160 windows)
  coverage      does Sharpe_hat +- 1.96*sqrt((1 + Sharpe_hat^2/2)/12) contain 0.50 (the 40-universe mean, a slightly
                circular stand-in for "true") in each universe?
  momentum      the planted 120/5 momentum long-short book, net of costs, trade next open (same code as
                l1_experiments.exp_real_edge), Sharpe per universe
  coin-flip     one zero-skill timing rule per universe: long or short the market, flipping about every 20 days
  luck checks   course_lab/demos/e4_6_luck_check.py applied to records A, B, C of that demo
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "toolkit"))
sys.path.insert(0, os.path.join(HERE, "..", "demos"))
import gtm  # noqa: E402
import quantkit as qk  # noqa: E402
import e4_6_luck_check as lc  # noqa: E402

OUT = os.path.join(HERE, "..", "outputs", "L1", "e4")
L1 = os.path.join(HERE, "..", "outputs", "L1")
START = 252


def sharpe(x: np.ndarray) -> float:
    return float(x.mean() / x.std(ddof=1) * math.sqrt(252))


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    ref = json.load(open(os.path.join(L1, "parallel_universes.json")))
    rows, curves, markets = [], {}, {}
    t0 = time.time()
    for s in range(1, 41):
        g = gtm.generate(gtm.GTMConfig(seed=s))
        x = g.mkt[START:]
        sd = float(x.std())
        w = np.cumprod(1 + x)
        curves[f"u{s:02d}"] = w[np.arange(20, len(x), 21)]
        markets[s] = x
        # momentum book, net
        mom_net = lc.momentum_net(g)
        # one zero-skill coin-flip timing rule on the 12-year market
        rng = np.random.default_rng(1000 + s)
        flips = rng.random(len(x)) < 1 / 20
        side = np.where(np.cumsum(flips) % 2 == 0, 1.0, -1.0) * (1 if rng.random() < 0.5 else -1)
        cf = side[:-1] * x[1:]
        rows.append({"seed": s, "market_sharpe": round(qk.sharpe(x), 2), "final_wealth": round(float(w[-1]), 2),
                     "max_dd_pct": round(qk.max_drawdown(x) * 100, 1), "worst_day_pct": round(float(x.min() * 100), 2),
                     "worst_day_sigma": round(float(x.min() / sd), 1),
                     "momentum_net_sharpe": round(qk.sharpe(mom_net), 2), "coin_flip_sharpe": round(qk.sharpe(cf), 2)})
        print(f"seed {s:2d}  market {rows[-1]['market_sharpe']:5.2f}  momentum net {rows[-1]['momentum_net_sharpe']:5.2f}  coin-flip {rows[-1]['coin_flip_sharpe']:5.2f}  ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "universes_summary.csv"), index=False)
    cdf = pd.DataFrame(curves)
    cdf.index = [f"Y{(i // 12) + 1:02d}-M{(i % 12) + 1:02d}" for i in range(len(cdf))]
    cdf.index.name = "month"
    cdf.round(4).to_csv(os.path.join(OUT, "universes_curves_monthly.csv"))

    # ---- check against the existing file ------------------------------------------------------------
    assert df["market_sharpe"].round(2).tolist() == ref["values"], "universe Sharpes do not match parallel_universes.json"
    sh = df["market_sharpe"].to_numpy()
    assert round(float(sh.mean()), 2) == ref["realized_sharpe_mean"] and round(float(sh.min()), 2) == ref["min"] and round(float(sh.max()), 2) == ref["max"]

    # ---- windows: how often does a plain market look like a star (or a fool)? ---------------------------
    win = {}
    for yrs in (1, 3):
        vals = []
        for x in markets.values():
            for k in range(len(x) // (252 * yrs)):
                vals.append(sharpe(x[k * 252 * yrs:(k + 1) * 252 * yrs]))
        v = np.array(vals)
        win[f"{yrs}y"] = {"windows": len(v), "share_sharpe_at_least_1_pct": round(100 * float((v >= 1).mean()), 1),
                          "share_sharpe_at_least_1p5_pct": round(100 * float((v >= 1.5).mean()), 1),
                          "share_negative_pct": round(100 * float((v < 0).mean()), 1),
                          "median": round(float(np.median(v)), 2), "p5": round(float(np.percentile(v, 5)), 2), "p95": round(float(np.percentile(v, 95)), 2)}

    # ---- coverage test of the formula interval --------------------------------------------------------
    truth = float(sh.mean())
    cover = 0
    for s_hat in sh:
        se = math.sqrt((1 + s_hat * s_hat / 2) / 12)
        cover += (s_hat - 1.96 * se <= truth <= s_hat + 1.96 * se)
    naive_cover = sum((s_hat - 1.96 / math.sqrt(12) <= truth <= s_hat + 1.96 / math.sqrt(12)) for s_hat in sh)

    # ---- re-seeded strategy tests ---------------------------------------------------------------------
    mom, cf = df["momentum_net_sharpe"].to_numpy(), df["coin_flip_sharpe"].to_numpy()
    t_mom = mom * math.sqrt(12)
    reseed = {
        "momentum_net": {"mean": round(float(mom.mean()), 2), "sd": round(float(mom.std()), 2), "min": round(float(mom.min()), 2), "max": round(float(mom.max()), 2),
                         "universes_with_net_sharpe_below_0_2": int((mom < 0.2).sum()), "universes_with_net_sharpe_negative": int((mom < 0).sum()),
                         "universes_with_t_at_least_1p96": int((t_mom >= 1.96).sum()), "universes_with_t_at_least_1p96_or_more_pct": round(100 * float((t_mom >= 1.96).mean()), 0)},
        "coin_flip_zero_skill": {"mean": round(float(cf.mean()), 2), "sd": round(float(cf.std()), 2), "min": round(float(cf.min()), 2), "max": round(float(cf.max()), 2),
                                 "universes_with_sharpe_at_least_0_5": int((cf >= 0.5).sum()), "universes_with_sharpe_at_least_0_3": int((cf >= 0.3).sum()),
                                 "universes_with_t_at_least_1p96": int((cf * math.sqrt(12) >= 1.96).sum())},
    }

    # ---- years of data needed [MATH, existing file] -----------------------------------------------------
    sm = json.load(open(os.path.join(L1, "sharpe_math.json")))
    need_by_years = {str(y): round(2 / math.sqrt(y), 2) for y in (1, 2, 3, 4, 5, 10, 16)}

    # ---- the three luck checks (canonical seed) ----------------------------------------------------------
    g = gtm.generate()
    recs = lc.coin_flip_records(g)
    shp = np.array([r.mean() / r.std() * math.sqrt(252) for r in recs])
    a, b = int(np.argmax(shp[:20])), int(np.argmax(shp))
    checks = {}
    for label, r, n in [("A_alex_best_of_20", recs[a], 20), ("B_analyst_best_of_1000", recs[b], 1000), ("C_planted_momentum_net", lc.momentum_net(g), 1)]:
        res = lc.luck_check(r, n_tries=n)
        checks[label] = {k: (round(v, 2) if isinstance(v, float) else ([round(z, 2) for z in v] if isinstance(v, tuple) else v)) for k, v in res.items()}

    best_i, worst_i = int(df["market_sharpe"].idxmax()), int(df["market_sharpe"].idxmin())
    wd = df["worst_day_pct"].to_numpy()
    summary = {
        "n_universes": 40, "realised_sharpe_mean": round(float(sh.mean()), 2), "realised_sharpe_sd": round(float(sh.std()), 2),
        "min": round(float(sh.min()), 2), "max": round(float(sh.max()), 2),
        "formula_standard_error_12y_at_sharpe_0p5": round(math.sqrt((1 + 0.25 / 2 * 1.0) / 12), 3),
        "best_universe": {"seed": int(df.seed[best_i]), "sharpe": float(df.market_sharpe[best_i]), "final_wealth": float(df.final_wealth[best_i])},
        "worst_universe": {"seed": int(df.seed[worst_i]), "sharpe": float(df.market_sharpe[worst_i]), "final_wealth": float(df.final_wealth[worst_i])},
        "final_wealth_range": [float(df.final_wealth.min()), float(df.final_wealth.max())],
        "universes_with_final_wealth_below_1": int((df.final_wealth < 1).sum()),
        "canonical_seed_3": {"sharpe": float(df.market_sharpe[2]), "final_wealth": float(df.final_wealth[2])},
        "windows": win,
        "ci_coverage": {"truth_used": round(truth, 3), "formula_interval_covers": int(cover), "of": 40, "naive_1_over_sqrt_years_covers": int(naive_cover)},
        "worst_day_across_universes_pct": {"median": round(float(np.median(wd)), 2), "min": round(float(wd.min()), 2), "max": round(float(wd.max()), 2),
                                           "universes_with_a_day_worse_than_minus_8pct": int((wd <= -8).sum())},
        "reseeded_strategies": reseed,
        "years_for_t2": sm["years_of_data_for_t_stat_2"],
        "sharpe_needed_for_t2_by_years": need_by_years,
        "luck_checks": checks,
        "note": "Truth for the coverage test is the 40-universe mean, a slightly circular stand-in. Planted crash is in Y05 of every universe.",
    }
    with open(os.path.join(OUT, "universes_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(summary, indent=1, default=float))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
