"""A1.3: the live-vs-vectorised gap of the Course 2 momentum book, through an execution layer, across 20 seeds.

Run:   python3 course_lab/experiments/a1_ladder_gap.py        (numpy + pandas, about 5 minutes on 4 CPUs)

The question: if we put the pre-registered book (momentum 120/5, rebalance every 21 days, exit buffer 1.0) under a simulated
broker with random latency, partial fills, a desk job that runs late some days, whole-share rounding and a participation
cap, how far does the live result sit from the vectorised one, and which parts of the gap are execution, and which are the
model? (course_lab/desk/ is the execution layer; its parity with an independent numpy reference is a test.)

Design (written before the runs):
  * Two account sizes, 20 execution seeds each (seeds 0-19; the MARKET is the same, seed 3): Alex US$50,000 and a US$5m pilot
    sleeve (Morgan's small-live size; the validated range of the I7.5 pick tops out near US$6m synthetic dollars).
  * Ablation chain on the same market: vectorised factory -> desk with ideal fills at US$1bn (no rounding, no caps) -> desk
    ideal at US$50k (whole shares) -> desk with realistic execution at US$50k and at US$5m.
  * The gap band is the 5th-95th percentile across the 20 execution seeds. It covers EXECUTION noise on this market. It does not
    cover a different market, which is why the fresh-market numbers live in Course 2.
  * Window noise: how often does the vectorised net series show a 5-day, 21-day or 63-day window that would have misled a
    promotion decision?

What each output means (course_lab/outputs/L3/a1/)
  ladder_gap.json            headline numbers, the gap band, the window-noise table, the model-vs-execution decomposition
  ladder_gap_seeds.csv       one row per (size, seed): net Sharpe, CAGR, gap vs vectorised, fill rate, slippage, turnover, rejects, breaks
  ladder_gap_decomp.csv      the ablation chain: net Sharpe, CAGR and final wealth at each step
ILLUSTRATIVE execution assumptions: see a1_common.py. Splits are out of scope; prices are the split-adjusted series.
"""
from __future__ import annotations

import multiprocessing as mp
import time

import numpy as np
import pandas as pd

from a1_common import FIRST, START, DeskRunner, RunConfig, SimConfig, aggregate, desk_returns, late_job, qk, save_csv, save_json, setup
from desk import live_strategy
from factory import FactoryConfig, GTMData, evaluate

SIZES = {"alex_50k": 50_000.0, "sleeve_5m": 5_000_000.0}
SEEDS = range(20)
IDEAL = SimConfig(latency_ms=0, fill_lo=1.0, pov_cap=1e9, max_gross=1e9)
G = MARKET = DM = BOOK = None


def one(args):
    label, equity, seed, ideal = args
    runner = DeskRunner(MARKET, DM, BOOK.fresh(), RunConfig(equity=equity, seed=seed, delay_minutes=None if ideal else late_job),
                        IDEAL if ideal else SimConfig())
    T = G.r.shape[0]
    logs = runner.run(dates=[DM.session(d).date for d in range(FIRST, T)])
    ret = desk_returns(runner, FIRST, T)[START - FIRST - 1:]          # returns of days START..T-1
    agg = aggregate(logs, START)
    nav = np.mean([runner.nav[d] for d in range(START, T)])
    years = len(ret) / 252
    return {"label": label, "equity": equity, "seed": seed, "ret": ret, "agg": agg, "turnover_x": agg["fill_notional"] / nav / years}


def main():
    global G, MARKET, DM, BOOK
    t0 = time.time()
    G, MARKET, DM, BOOK = setup()
    cfg = FactoryConfig(cost_mult=1.0)
    ts = evaluate(live_strategy(), cfg, data=GTMData().load(cfg))
    vec = ts.net_returns
    vec_sheet = qk.tear_sheet(vec)
    assert (ts.gross["sharpe"], ts.net["sharpe"], ts.turnover_x) == (1.39, 1.23, 7.5), "I7.5 parity"

    jobs = [("ideal_1bn", 1e9, 0, True), ("ideal_50k", 50_000.0, 0, True)]
    jobs += [(lbl, eq, s, False) for lbl, eq in SIZES.items() for s in SEEDS]
    with mp.get_context("fork").Pool(4) as pool:
        res = pool.map(one, jobs, chunksize=1)

    rows, ablation = [], [{"step": "1 vectorised factory (constant weights, free daily rebalance)", **vec_sheet, "n": 1}]
    by = {}
    for r in res:
        sheet = qk.tear_sheet(r["ret"])
        a = r["agg"]
        diff = r["ret"] - vec
        row = {"size": r["label"], "seed": r["seed"], "net_sharpe": sheet["sharpe"], "cagr_pct": sheet["cagr_pct"], "max_dd_pct": sheet["max_dd_pct"],
               "final_wealth": sheet["final_wealth"], "sharpe_gap": round(sheet["sharpe"] - vec_sheet["sharpe"], 3),
               "cagr_gap_pct": round(sheet["cagr_pct"] - vec_sheet["cagr_pct"], 2),
               "tracking_error_bps_yr": round(float(diff.std(ddof=1) * np.sqrt(252) * 1e4), 1),
               "fill_rate_vs_intended": round(a["fill_shares"] / a["intended_shares"], 4) if a["intended_shares"] else float("nan"),
               "fill_rate_vs_accepted": round(a["fill_shares"] / a["accepted_shares"], 4) if a["accepted_shares"] else float("nan"),
               "realised_cost_bps": round(a["realised_cost_bps"], 2), "model_cost_bps": round(a["model_cost_bps"], 2),
               "slippage_vs_model_bps": round(a["realised_cost_bps"] - a["model_cost_bps"], 2), "turnover_x": round(r["turnover_x"], 2),
               "orders": a["children"], "fill_before_ack": a["fill_before_ack"], "rejects": a["rejects"], "refused": a["refused"],
               "break_days": a["break_days"]}
        if r["label"].startswith("ideal"):
            ablation.append({"step": {"ideal_1bn": "2 desk, ideal fills, US$1bn (share counts drift; no rounding)",
                                      "ideal_50k": "3 desk, ideal fills, US$50k (whole shares)"}[r["label"]], **sheet, "n": 1})
        else:
            rows.append(row)
            by.setdefault(r["label"], []).append(row)
    df = pd.DataFrame(rows)
    save_csv("ladder_gap_seeds", df)
    for lbl, title in (("alex_50k", "4 desk, realistic execution, Alex US$50k"), ("sleeve_5m", "5 desk, realistic execution, pilot sleeve US$5m")):
        d = df[df["size"] == lbl]
        ablation.append({"step": title, "sharpe": round(float(d.net_sharpe.mean()), 2), "cagr_pct": round(float(d.cagr_pct.mean()), 1),
                         "final_wealth": round(float(d.final_wealth.mean()), 3), "max_dd_pct": round(float(d.max_dd_pct.mean()), 1), "n": len(d)})
    save_csv("ladder_gap_decomp", pd.DataFrame(ablation))

    band = {}
    for lbl in SIZES:
        d = df[df["size"] == lbl]
        band[lbl] = {k: {"mean": round(float(d[k].mean()), 3), "sd": round(float(d[k].std(ddof=1)), 3),
                         "p05": round(float(d[k].quantile(0.05)), 3), "p95": round(float(d[k].quantile(0.95)), 3),
                         "min": round(float(d[k].min()), 3), "max": round(float(d[k].max()), 3)}
                     for k in ("net_sharpe", "cagr_gap_pct", "sharpe_gap", "fill_rate_vs_intended", "fill_rate_vs_accepted", "slippage_vs_model_bps",
                               "turnover_x", "tracking_error_bps_yr", "rejects")}
        band[lbl]["break_days_total"] = int(d.break_days.sum())
        band[lbl]["orders_total"] = int(d.orders.sum())
        band[lbl]["fill_before_ack_share"] = round(float(d.fill_before_ack.sum() / d.orders.sum()), 4)

    # window noise on the vectorised net series: what a short window can and cannot tell you
    s = pd.Series(vec)
    noise = {}
    for w in (5, 21, 63):
        r = (1 + s).rolling(w).apply(np.prod, raw=True).dropna() - 1
        noise[f"{w}d"] = {"windows": int(len(r)), "share_negative": round(float((r < 0).mean()), 3), "median_pct": round(float(r.median() * 100), 2),
                          "p05_pct": round(float(r.quantile(0.05) * 100), 2), "p95_pct": round(float(r.quantile(0.95) * 100), 2)}
    wk = (1 + s).rolling(5).apply(np.prod, raw=True) - 1
    nxt = (1 + s).rolling(21).apply(np.prod, raw=True).shift(-21) - 1
    great = wk >= wk.quantile(0.90)
    noise["best_decile_weeks"] = {"threshold_pct": round(float(wk.quantile(0.90) * 100), 2), "n": int(great.sum()),
                                  "next_21d_negative_share": round(float((nxt[great].dropna() < 0).mean()), 3),
                                  "next_21d_negative_share_all_weeks": round(float((nxt.dropna() < 0).mean()), 3)}
    save_json("ladder_gap", {"vectorised": {"gross_sharpe": ts.gross["sharpe"], "net_sharpe": vec_sheet["sharpe"], "cagr_pct": vec_sheet["cagr_pct"],
                                           "max_dd_pct": vec_sheet["max_dd_pct"], "turnover_x": ts.turnover_x, "final_wealth": vec_sheet["final_wealth"]},
                             "ablation": ablation, "gap_band": band, "window_noise": noise, "seeds": list(SEEDS),
                             "assumptions": "ILLUSTRATIVE: latency lognormal median 40 ms; slice fills 50-100% of the remainder; 10% POV cap; job late on 30% of days; margin 2.5x; no borrow fee; no splits"})
    pd.set_option("display.width", 220)
    print(pd.DataFrame(ablation).to_string(index=False))
    for lbl in SIZES:
        print(lbl, {k: (v["mean"], v["p05"], v["p95"]) for k, v in band[lbl].items() if isinstance(v, dict)}, "break days", band[lbl]["break_days_total"],
              "fill-before-ack share", band[lbl]["fill_before_ack_share"])
    print("window noise:", noise)
    print("elapsed", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
