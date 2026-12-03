"""E7.3 experiment: one cost number, picked once, never stressed. What it does to a ranking.

Run:  python3 course_lab/experiments/e7_costs.py        (numpy + pandas only; about 15 seconds)
Writes (under course_lab/outputs/L1/e7/):
  cost_rerank.json          net Sharpe of the three course strategies at 0x / 1x / 2x / 3x the model's costs, the RANK at each
                            multiple (rechecked against outputs/L1/cost_sensitivity.json), and the break-even multiples
  flat_cost_sensitivity.json  the same three books when someone types ONE flat cost per unit traded (0, 2, 5, 10, 20 bps)
                            instead of the Ground-Truth Market's market-cap-driven half-spread
  cost_by_cap_tercile.json  where the spread bill is paid: share of units traded and of spread cost, by market-cap third
  stamp_duty_illustration.json  [MATH] a separate fee line added to the same books: turnover x rate. The Ground-Truth Market
                            charges spread only (no fees, no market impact), so its costs are a floor, not a ceiling.

Definitions (same as outputs/L1/edge_per_trade.json): a "unit traded" is buying or selling 100% of capital once; cost per
unit traded = half-spread in bps on the traded name; trade at the next open; point-in-time universe; Y01-Y12.
The stamp-duty rates are INPUTS taken from research/quant/R6 section 1.6 (0.1% on every bought and every sold note since
17 Nov 2023; 0.13% from 1 Aug 2021 to 16 Nov 2023). The experiment adds them as a separate line; it does not blend them
into an all-in fee.
Deterministic: no randomness anywhere.
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
import gtm  # noqa: E402
import strategies as S  # noqa: E402

START = 252
OUT = LAB / "outputs" / "L1" / "e7"
OUT.mkdir(parents=True, exist_ok=True)
NAMES = {"strategy_zero_breakout": "Strategy Zero (breakout 20/10)", "momentum_120_5_weekly": "Slow momentum 120/5",
         "reversal_5d_daily": "5-day reversal"}


def save_json(name, obj):
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=2, default=float) + "\n")


def books(g):
    pit = (g.sid >= 0) & (g.age >= 1)
    idx = g.adjusted_index()
    N = idx.shape[1]
    elig = pit & (g.age >= 130)
    past = np.vstack([np.full((125, N), np.nan), idx[:-125]])
    skip5 = np.vstack([np.full((5, N), np.nan), idx[:-5]])
    mom = S.decile_long_short(np.where(elig, skip5 / past - 1, np.nan), elig, 0.1, 5)
    rev_ok = pit & (g.age >= 6)
    rev = S.decile_long_short(np.where(rev_ok, -(idx / skip5 - 1), np.nan), rev_ok, 0.1, 1)
    return {"strategy_zero_breakout": S.breakout(g, 20, 10, pit), "momentum_120_5_weekly": mom, "reversal_5d_daily": rev}, pit


def sharpe(x):
    return gtm.stats(x, start=START)["sharpe"]


def main():
    g = gtm.generate()
    bk, pit = books(g)
    published = json.loads((LAB / "outputs" / "L1" / "cost_sensitivity.json").read_text())["rows"]
    edge = json.loads((LAB / "outputs" / "L1" / "edge_per_trade.json").read_text())["rows"]

    # ---- 1. re-rank at 0x..3x ------------------------------------------------------------------------------------
    base = {n: gtm.pnl_from_weights(g, w, "t+1_open") for n, w in bk.items()}
    sharpes = {n: {} for n in bk}
    for n, p in base.items():
        for m in [0, 1, 2, 3]:
            sharpes[n][f"{m}x"] = sharpe(p["gross"] - m * p["cost"])
            assert sharpes[n][f"{m}x"] == published[n][f"{m}x"]["sharpe"], (n, m)
    ranks = {}
    for m in [0, 1, 2, 3]:
        order = sorted(bk, key=lambda n: -sharpes[n][f"{m}x"])
        ranks[f"{m}x"] = [{"rank": i + 1, "strategy": NAMES[n], "net_sharpe": sharpes[n][f"{m}x"]} for i, n in enumerate(order)]
    save_json("cost_rerank", {
        "net_sharpe": {NAMES[n]: v for n, v in sharpes.items()},
        "ranking_by_cost_multiple": ranks,
        "break_even_cost_multiple": {NAMES[n]: edge[n]["break_even_cost_multiple"] for n in bk},
        "cost_bps_per_unit_traded_at_1x": {NAMES[n]: edge[n]["cost_bps_per_unit_traded"] for n in bk},
        "gross_edge_bps_per_unit_traded": {NAMES[n]: edge[n]["gross_edge_bps_per_unit_traded"] for n in bk},
        "annual_turnover_x": {NAMES[n]: edge[n]["annual_turnover_x"] for n in bk},
        "note": "net Sharpe = gross - m x modelled cost; checked against outputs/L1/cost_sensitivity.json"})

    # ---- 2. what a single typed constant does ---------------------------------------------------------------------
    flat = {}
    for bps in [0, 2, 5, 10, 20]:
        gg = dataclasses.replace(g, half_spread_bps=np.full_like(g.half_spread_bps, float(bps)))
        flat[f"{bps}_bps"] = {NAMES[n]: sharpe(gtm.pnl_from_weights(gg, w, "t+1_open")["net"]) for n, w in bk.items()}
    save_json("flat_cost_sensitivity", {
        "what": "net Sharpe when every trade is charged one flat cost per unit traded, for any stock on any day",
        "model_for_comparison_net_sharpe_at_1x": {NAMES[n]: sharpes[n]["1x"] for n in bk},
        "model_average_cost_bps_per_unit_traded": {NAMES[n]: edge[n]["cost_bps_per_unit_traded"] for n in bk},
        "flat": flat,
        "reading": "The model's cap-driven spreads average about 19 bps per unit traded for all three books. A flat constant near that level "
                   "reproduces the model; a flat 5 or 10 bps flatters every book."})

    # ---- 3. where the toll is paid: market-cap thirds -----------------------------------------------------------------
    cap = np.nan_to_num(g.cap_bn)
    q = np.nanquantile(np.where(pit, g.cap_bn, np.nan)[START:], [1 / 3, 2 / 3])
    bucket = np.where(cap < q[0], 0, np.where(cap < q[1], 1, 2))
    hs = np.nan_to_num(g.half_spread_bps)
    by_cap = {}
    for n, p in base.items():
        ex = p["exec_w"]
        traded = np.abs(ex - np.vstack([np.zeros((1, ex.shape[1])), ex[:-1]]))[START:]
        cell = traded * hs[START:] / 1e4
        row = {}
        for k, label in enumerate(["smallest_third", "middle_third", "largest_third"]):
            m = bucket[START:] == k
            row[label] = {"share_of_units_traded_pct": round(100 * float(traded[m].sum() / traded.sum()), 1),
                          "share_of_spread_cost_pct": round(100 * float(cell[m].sum() / cell.sum()), 1),
                          "cost_bps_per_unit_traded": round(1e4 * float(cell[m].sum() / traded[m].sum()), 1)}
        by_cap[NAMES[n]] = row
    save_json("cost_by_cap_tercile", {"market_cap_tercile_cutoffs_bn": [round(float(x), 2) for x in q],
                                      "note": "Terciles of market cap over all stock-days in the evaluation window. The planted edges do not depend on size, so the books trade all three thirds about equally.",
                                      "results": by_cap})

    # ---- 4. [MATH] a separate fee line: stamp duty ----------------------------------------------------------------------
    rates = {"0.10% (since 17 Nov 2023)": 10.0, "0.13% (1 Aug 2021 to 16 Nov 2023)": 13.0}
    ill = {}
    for n, p in base.items():
        turn = p["exec_w"]
        traded_day = np.abs(turn - np.vstack([np.zeros((1, turn.shape[1])), turn[:-1]])).sum(1)
        row = {"annual_turnover_x": round(float(traded_day[START:].mean() * 252), 1),
               "net_sharpe_spread_only_1x": sharpes[n]["1x"]}
        for label, bps in rates.items():
            drag = float(traded_day[START:].mean() * 252 * bps / 1e4 * 100)
            row[f"stamp_drag_pct_per_year_at_{label}"] = round(drag, 2)
        # one exact re-run: stamp duty at 10 bps charged on every unit traded, on top of the spread cost
        net_stamp = p["net"] - traded_day * 10.0 / 1e4
        row["net_sharpe_with_stamp_duty_0.10pct"] = sharpe(net_stamp)
        ill[NAMES[n]] = row
    save_json("stamp_duty_illustration", {
        "what": "ILLUSTRATION. The simulation charges spread only. This adds ONE real-world line (stamp duty on every bought and every sold note) "
                "to show how large a dated fee table entry can be. Other HK lines (exchange fee, SFC and AFRC levies, settlement fee) and broker commission are NOT added; no blended fee is claimed.",
        "inputs": {"stamp_duty_rates_bps_per_unit_traded": rates, "source": "research/quant/R6_market_structure_venues.md section 1.6 (tag [V])"},
        "formula": "annual drag = annual turnover (units traded per year) x rate per unit traded",
        "results": ill})

    print(json.dumps({"net_sharpe": sharpes, "ranks": ranks}, indent=1))
    print(json.dumps(flat, indent=1))
    print(json.dumps(by_cap, indent=1))
    print(json.dumps(ill, indent=1))


if __name__ == "__main__":
    main()
