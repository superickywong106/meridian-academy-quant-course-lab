"""I7.2: a slippage model you can defend. Cost budget, delay, partial fills, and the combined reviewer stress.

Run:   python3 course_lab/experiments/i7_slippage.py      (numpy + pandas, about 1 minute)

What it does
  A. The cost budget as a turnover budget ([MATH] on [SIM] inputs from edge_per_trade.json): allowed turnover =
     budget share x gross return / cost per unit traded. The one-third share is the rule of thumb attributed to Carver
     ([FACT-TBC]; R5 section 12 has no verified row), so the script also prints the answer for one half and one quarter.
  B. Delay x fill-rate grid, net Sharpe at 1x costs, for two books: the 120/5 weekly momentum book (planted, real) and
     Strategy Zero (breakout 20/10, point-in-time universe; no real edge). Delay = extra days between decision and trade beyond
     the T+1 open (0, 1, 2). Fill rate f = share of the remaining gap to target that fills each day; the unfilled part
     is re-sent the next day (a working order). A name that leaves the universe is closed at once. Parity checks: delay 0 /
     fill 100% is the factory's book; delay 1 / fill 100% is the factory's t+2_open book.
  C. The cancel variant for momentum: each rebalance order fills only f of the gap and the rest is CANCELLED (a day order).
     Sharpe barely moves; how much of the book is not the book you designed (tracking gap) is what changes.
  D. The combined reviewer stress: costs 2x, one extra day of delay and a 70% fill rate, all at once (with and without a 5 bps
     markout on the passive units), for four books (weekly momentum, the 21-day momentum book, Strategy Zero, and the I7.5 pick).

Outputs (course_lab/outputs/L2/i7/)
  slippage_budget.csv        the cost-budget turnover table (A)
  slippage_grid.csv          delay x fill grid (B)
  slippage_cancel.csv        cancel-the-remainder variant (C)
  slippage_stress.csv        combined stress (D)
  slippage_summary.json      headline numbers and parity checks
Nothing here is random: fills are deterministic fractions, so reruns are identical. Adverse selection (the fills you miss are the
winners) is NOT modelled here; the E3.2 toy shows its direction, and your own fills measure its size.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from i7_common import L1, START, decile_weights, mean_annual_pct, momentum_scores, run_fills, save_csv, save_json, setup, sharpe
import gtm  # noqa: E402  (i7_common puts course_lab/ on sys.path)
import strategies as legacy  # noqa: E402
from factory import Context, FactoryConfig  # noqa: E402
from i7_turnover import BufferedDecile  # noqa: E402

DELAYS, FILLS = (0, 1, 2), (1.0, 0.7, 0.4)
MARKOUT_BPS = 5.0


def execute(g, panel, target: np.ndarray, delay: int, fill: float, cost_mult: float = 1.0, retry: bool = True, every: int | None = None):
    """Book held after each day's open trades, given target weights decided at each close.

    target[t] trades at the open of t + 1 + delay. Each trade day fills `fill` of the gap between the book and the target.
    retry=True: the gap is re-sent every day (a working order). retry=False: only on rebalance arrival days (`every`), the rest is cancelled.
    Returns net, gross, cost, turnover per day and the executed book."""
    T, N = target.shape
    h = np.zeros((T, N))
    cur = np.zeros(N)
    for t in range(T):
        d = t - 1 - delay                                       # decision day whose order arrives at the open of day t
        tgt = target[d] if d >= 0 else np.zeros(N)
        arrival = retry or (d >= 0 and every is not None and d % every == 0)
        if arrival:
            cur = cur + fill * (tgt - cur) if fill < 1.0 else tgt.copy()
        if fill < 1.0:                                          # at fill 100% the book is the factory's, phantom weights and all
            same = np.ones(N, bool) if t == 0 else (g.sid[t] == g.sid[t - 1])
            cur = np.where(panel.pit[t] & same, cur, 0.0)       # a part-filled stock that left the universe is closed at once
        h[t] = cur
    w_for_engine = np.vstack([h[1:], np.zeros((1, N))])        # gtm.pnl_from_weights puts w[t-1] on day t
    p = gtm.pnl_from_weights(g, w_for_engine, "t+1_open", cost_mult=cost_mult)
    assert np.allclose(p["exec_w"], h)
    return p["net"], p["gross"], p["cost"], p["turnover"], h


def main():
    g, panel = setup()
    pit = panel.pit
    scores = momentum_scores(panel)
    w_mom5 = decile_weights(panel, scores, every=5)
    w_mom21 = decile_weights(panel, scores, every=21)
    w_zero = legacy.breakout(g, 20, 10, pit)
    cfg = FactoryConfig(cost_mult=1.0)
    w_pick = BufferedDecile(0.1, 21, 1.0, 1.0).weights(Context(panel, cfg, cfg.rng()), scores)
    ept = json.load(open(f"{L1}/edge_per_trade.json"))["rows"]

    # ---------- A. cost budget as a turnover budget ----------
    rows = []
    for name, key in (("Slow momentum, weekly", "momentum_120_5_weekly"), ("Strategy Zero", "strategy_zero_breakout"), ("5-day reversal, daily", "reversal_5d_daily")):
        r = ept[key]
        for share in (1 / 4, 1 / 3, 1 / 2):
            allowed = share * r["gross_mean_return_pct_per_year"] / 100 / (r["cost_bps_per_unit_traded"] / 1e4)
            rows.append({"book": name, "budget_share": round(share, 3), "gross_pct_per_yr": r["gross_mean_return_pct_per_year"], "cost_bps_per_unit": r["cost_bps_per_unit_traded"],
                         "allowed_turnover_x": round(allowed, 1), "actual_turnover_x": r["annual_turnover_x"], "over_budget_by": round(r["annual_turnover_x"] / allowed, 2)})
    budget = pd.DataFrame(rows)
    save_csv("slippage_budget", budget)

    # ---------- B. delay x fill grid ----------
    books = {"momentum_weekly": w_mom5, "strategy_zero": w_zero}
    grid = []
    for bname, W in books.items():
        base_mean = mean_annual_pct(execute(g, panel, W, 0, 1.0)[0])
        for d in DELAYS:
            for f in FILLS:
                net, gross, cost, tov, h = execute(g, panel, W, d, f)
                turn = float(tov[START:].mean() * 252)
                taxed = net - MARKOUT_BPS / 1e4 * tov * (1.0 if f < 1.0 else 0.0)
                grid.append({"book": bname, "delay_days": d, "fill_rate": f, "net_sharpe": sharpe(net), "gross_sharpe": sharpe(gross),
                             "net_mean_pct": mean_annual_pct(net), "turnover_x": turn,
                             "breakeven_markout_bps": (mean_annual_pct(net) - base_mean) / 100 / turn * 1e4 if (f < 1.0 or d > 0) else 0.0,
                             "net_sharpe_with_5bps_markout": sharpe(taxed)})
    gdf = pd.DataFrame(grid)
    save_csv("slippage_grid", gdf)
    # parity: delay 0 / fill 1 is the factory book; delay 1 / fill 1 is t+2_open
    f1 = run_fills(panel, w_mom5, 1.0)
    f2 = run_fills(panel, w_mom5, 1.0, "t+2_open")
    a0 = gdf[(gdf.book == "momentum_weekly") & (gdf.delay_days == 0) & (gdf.fill_rate == 1.0)].iloc[0]
    a1 = gdf[(gdf.book == "momentum_weekly") & (gdf.delay_days == 1) & (gdf.fill_rate == 1.0)].iloc[0]
    assert abs(a0.net_sharpe - sharpe(f1.net)) < 1e-9 and abs(a1.net_sharpe - sharpe(f2.net)) < 1e-9, "parity with the factory"
    assert round(a0.net_sharpe, 2) == 0.54
    fz = run_fills(panel, w_zero, 1.0)
    z0 = gdf[(gdf.book == "strategy_zero") & (gdf.delay_days == 0) & (gdf.fill_rate == 1.0)].iloc[0]
    assert abs(z0.net_sharpe - sharpe(fz.net)) < 1e-9 and round(sharpe(fz.net), 2) == 0.01

    # ---------- C. cancel variant (momentum) ----------
    crow = []
    h_full = execute(g, panel, w_mom5, 0, 1.0)[4]
    for f in FILLS:
        net, gross, cost, tov, h = execute(g, panel, w_mom5, 0, f, retry=False, every=5)
        gap = float(np.abs(h[START:] - h_full[START:]).sum(axis=1).mean() / np.abs(h_full[START:]).sum(axis=1).mean())
        crow.append({"fill_rate": f, "net_sharpe": sharpe(net), "gross_sharpe": sharpe(gross), "net_mean_pct": mean_annual_pct(net),
                     "turnover_x": float(tov[START:].mean() * 252), "gross_exposure_held": float(np.abs(h[START:]).sum(axis=1).mean()),
                     "tracking_gap_vs_paper_book": gap})
    cdf = pd.DataFrame(crow)
    save_csv("slippage_cancel", cdf)

    # ---------- D. combined reviewer stress ----------
    srow = []
    for bname, W in (("momentum_weekly_5d", w_mom5), ("momentum_21d", w_mom21), ("strategy_zero", w_zero), ("i7_5_pick_21d_buffer1.0", w_pick)):
        base_net = execute(g, panel, W, 0, 1.0, 1.0)[0]
        s2 = execute(g, panel, W, 0, 1.0, 2.0)[0]
        s_delay = execute(g, panel, W, 1, 1.0, 1.0)[0]
        s_fill = execute(g, panel, W, 0, 0.7, 1.0)[0]
        s_all, _, _, tov_all, _ = execute(g, panel, W, 1, 0.7, 2.0)
        srow.append({"book": bname, "net_1x": sharpe(base_net), "net_2x_costs": sharpe(s2), "net_delay_1d": sharpe(s_delay), "net_fill_70pct": sharpe(s_fill),
                     "net_all_three": sharpe(s_all), "net_all_three_with_5bps_markout": sharpe(s_all - MARKOUT_BPS / 1e4 * tov_all)})
    sdf = pd.DataFrame(srow)
    save_csv("slippage_stress", sdf)

    summary = {"parity": {"mom_delay0_fill1_equals_factory": True, "mom_delay1_fill1_equals_t2_open": True, "zero_equals_factory": True},
               "budget_one_third": budget[budget.budget_share == 0.333].to_dict("records"), "grid": gdf.to_dict("records"),
               "cancel": cdf.to_dict("records"), "stress": sdf.to_dict("records"),
               "se_of_one_12y_sharpe": 0.29}
    save_json("slippage_summary", summary)

    pd.set_option("display.width", 220)
    print(budget.to_string(index=False))
    print(gdf.round(3).to_string(index=False))
    print(cdf.round(3).to_string(index=False))
    print(sdf.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
