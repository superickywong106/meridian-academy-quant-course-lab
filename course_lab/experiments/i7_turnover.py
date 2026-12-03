"""I7.5: turnover control on the momentum book, from a PRE-REGISTERED grid, with every variant counted.

Run:   python3 course_lab/experiments/i7_turnover.py      (numpy + pandas, about 1 minute)

PRE-REGISTRATION (written before the grid was run; the grid, the rule and the pass line were not changed after)
  The question: the Course 1 book (120/5 momentum, decile long-short, rebalanced every 5 days) has net Sharpe 0.54 at
  1x costs and -0.23 at 2x. Can turnover control rescue it at 2x without paying for the rescue in gross edge?
  Grid (18 cells, every cell is a factory run and a registry row):
      rebalance interval  {5, 10, 21} days                          (slower trading; the 3 cells with buffer 0 and speed 1
                                                                      repeat I3.1's rows for 5, 10 and 21 days)
      exit buffer b       {0, 0.5, 1.0} cross-sectional std of the score   (hysteresis / no-trade zone: keep a holding
                                                                      until its score falls b std below the entry line)
      adjustment speed    {1.0, 0.5}                                (trade this fraction of the way to the target)
  Selection rule: among cells whose GROSS Sharpe is at least the baseline's gross Sharpe minus 0.29 (one standard error of
  a 12-year Sharpe), pick the one with the LOWEST TURNOVER (tie: higher gross Sharpe). We do not select on net Sharpe.
  Pass line for the rescue: the picked cell's net Sharpe at 2x costs is above 0.
  N accounting (all printed, none hidden): grid cells 18; I3.1's seven intervals; the idea-level count carried from the
  I4.6 ledger (I3 lineage 32 + I4.1 momentum 60, an upper bound because a re-run counts again) plus this grid = 110.

  Added after the grid ran (labelled as such in the lesson): the baseline and the pick, both fixed, run once each on ten fresh
  markets (seeds 301-310, used nowhere else in the course) as a paired check. They are not grid cells and add no selection.

What each output means (course_lab/outputs/L2/i7/)
  turnover_grid.csv        one row per cell: gross/net Sharpe at 0x/1x/2x/3x, turnover, cost drag, break-even multiple
  turnover_summary.json    baseline vs the pre-registered pick, N accounting, DSR at each N, capacity before and after
  turnover_trials.jsonl    the factory's TrialRegistry for the 18 runs, written with a FIXED clock so reruns are byte-identical
  turnover_capacity.csv    capacity curve of baseline and pick (Y = 0.5, 1.0), the I7.3 engine on the new book
  turnover_confirmation.csv baseline and pick on ten fresh markets (seeds 301-310): net Sharpe at 1x and 2x, turnover
The script deletes and rewrites the registry every run, so the file always holds exactly the 18 rows of this run.
"""
from __future__ import annotations

import itertools
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from i7_common import (FIXED_CLOCK, OUT, START, CostEngine, decile_weights, mean_annual_pct, momentum_scores, order_stats,
                       run_fills, save_csv, save_json, setup, sharpe)
from evalkit import deflated_sharpe_report
from factory import Context, FactoryConfig, Strategy, TrialRegistry, evaluate
from factory.parts import Momentum, PassThrough

INTERVALS, BUFFERS, SPEEDS = (5, 10, 21), (0.0, 0.5, 1.0), (1.0, 0.5)
SE_12Y = 0.29                                                  # standard error of one 12-year Sharpe (E3.6, I3.6)
N_I31, N_I3_LINEAGE, N_I41 = 7, 32, 60                         # I3.1 intervals; I3.6 lineage (21 + 11); I4.1 registry rows
YS = (0.5, 1.0)
AUMS = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500]


@dataclass(frozen=True)
class BufferedDecile:
    """Decile long-short with three turnover controls. buffer=0, speed=1 is exactly the factory's DecileLongShort."""
    frac: float = 0.1
    every: int = 5
    buffer: float = 0.0
    speed: float = 1.0
    gross: float = 2.0
    leak: bool = False        # SEEDED BUG for the I7.5 demo only: take the buffer's std over the WHOLE history (never used in the grid)

    @property
    def gross_cap(self) -> float:
        return self.gross

    def weights(self, ctx, scores: np.ndarray) -> np.ndarray:
        uni = ctx.universe & np.isfinite(scores)
        T, N = scores.shape
        w = np.zeros((T, N))
        cur = np.zeros(N)
        sd_all = float(np.nanstd(np.where(uni, scores, np.nan))) if self.leak else None
        for t in range(T):
            cur = np.where(uni[t], cur, 0.0)                              # names that left the universe are dropped
            if t % self.every == 0:
                ok = uni[t] & (scores[t] != 0)
                n = int(ok.sum())
                tgt = np.zeros(N)
                if n >= 20:
                    k = max(int(n * self.frac), 1)
                    s = np.where(ok, scores[t], np.nan)
                    order = np.argsort(s)[:n]                              # ascending, valid names only
                    longs, shorts = order[-k:], order[:k]
                    if self.buffer > 0:
                        sd = sd_all if self.leak else float(np.nanstd(s))
                        longs = self._keep(order[::-1], cur > 0, s, s[order[-k]] - self.buffer * sd, k, up=True)
                        shorts = self._keep(order, cur < 0, s, s[order[k - 1]] + self.buffer * sd, k, up=False)
                        assert not set(longs) & set(shorts)
                    tgt[longs] = (self.gross / 2) / k
                    tgt[shorts] = -(self.gross / 2) / k
                cur = tgt if self.speed == 1.0 else cur + self.speed * (tgt - cur)
            w[t] = cur
        return w

    @staticmethod
    def _keep(best_first: np.ndarray, incumbent: np.ndarray, s: np.ndarray, line: float, k: int, up: bool) -> np.ndarray:
        """Buffered selection: incumbents still on the right side of `line` first (best score first), then fill from the top."""
        inc = [i for i in best_first if incumbent[i] and ((s[i] >= line) if up else (s[i] <= line))][:k]
        chosen = list(inc)
        have = set(chosen)
        for i in best_first:
            if len(chosen) >= k:
                break
            if i not in have:
                chosen.append(i)
        return np.array(chosen, dtype=int)


def make_strategy(every, buffer, speed) -> Strategy:
    feat = Momentum(120, 5)
    return Strategy(name=f"mom120_5_every{every}_buf{buffer:g}_speed{speed:g}", family="momentum_turnover_control", features=(feat,),
                    signal=PassThrough(feat.name), portfolio=BufferedDecile(0.1, every, buffer, speed))


def capacity_rows(g, fills, label):
    eng = CostEngine(g, fills.exec_w)
    out, kk = [], {}
    for y in YS:
        for a in AUMS:
            s, i, _ = eng.total(a, y)
            net = fills.gross - s - i
            out.append({"book": label, "y": y, "aum_musd": a, "net_sharpe": round(sharpe(net), 3), "net_mean_pct_per_yr": mean_annual_pct(net)})
        kk[y] = float(eng.impact_cost(1.0, y)[START:].mean() * 252 * 100)
    gross_mean = mean_annual_pct(fills.gross)
    spread = float(fills.cost[START:].mean() * 252 * 100)
    res = {}
    for y in YS:
        a_be = ((gross_mean - spread) / kk[y]) ** 2
        res[y] = {"break_even_aum_musd": a_be, "dollar_max_aum_musd": 4 / 9 * a_be, "impact_drag_pct_at_1m": kk[y]}
    return out, res


def main():
    g, panel = setup()
    cfg = FactoryConfig(cost_mult=1.0)
    path = os.path.join(OUT, "turnover_trials.jsonl")
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(path):
        os.remove(path)
    reg = TrialRegistry(path, clock=FIXED_CLOCK)

    rows, sheets = [], {}
    for every, buf, speed in itertools.product(INTERVALS, BUFFERS, SPEEDS):
        strat = make_strategy(every, buf, speed)
        ts = evaluate(strat, cfg, data=panel, registry=reg)
        gm = float(ts.gross_returns.mean() * 252 * 100)
        sheets[(every, buf, speed)] = ts
        rows.append({"every_days": every, "buffer_std": buf, "speed": speed, "trial": ts.n_trials,
                     "gross_sharpe": ts.gross["sharpe"], "net_sharpe_0x": ts.cost_net_sharpe["0x"], "net_sharpe_1x": ts.cost_net_sharpe["1x"],
                     "net_sharpe_2x": ts.cost_net_sharpe["2x"], "net_sharpe_3x": ts.cost_net_sharpe["3x"], "turnover_x": ts.turnover_x,
                     "cost_drag_pct": ts.cost_drag_pct, "gross_mean_pct": round(gm, 2), "break_even_multiple": round(gm / ts.cost_drag_pct, 2),
                     "cost_to_gross": round(ts.cost_drag_pct / gm, 3), "net_cagr_pct": ts.net["cagr_pct"], "net_max_dd_pct": ts.net["max_dd_pct"],
                     "lag_t2_open_gross": ts.lag_gross_sharpe["t+2_open"]})
    grid = pd.DataFrame(rows)
    save_csv("turnover_grid", grid)
    ok, msg = reg.verify(expected_n=len(grid))
    assert ok, msg

    # --- parity with Course 1 and I3.1 (cells with buffer 0, speed 1) ---
    par = grid[(grid.buffer_std == 0) & (grid.speed == 1.0)].set_index("every_days")
    assert (par.loc[5, "net_sharpe_1x"], par.loc[5, "turnover_x"], par.loc[5, "net_sharpe_2x"]) == (0.54, 38.7, -0.23), "Course 1 parity"
    assert (par.loc[10, "net_sharpe_1x"], par.loc[10, "turnover_x"]) == (0.83, 27.1), "I3.1 parity (10 days)"
    assert (par.loc[21, "net_sharpe_1x"], par.loc[21, "turnover_x"], par.loc[21, "net_sharpe_2x"]) == (0.98, 18.8, 0.59), "I3.1 parity (21 days)"

    base = par.loc[5]
    floor = round(base.gross_sharpe - SE_12Y, 2)
    elig = grid[grid.gross_sharpe >= floor].sort_values(["turnover_x", "gross_sharpe"], ascending=[True, False])
    pick = elig.iloc[0]
    key = (int(pick.every_days), float(pick.buffer_std), float(pick.speed))
    ts_pick, ts_base = sheets[key], sheets[(5, 0.0, 1.0)]
    best_net_1x = grid.sort_values("net_sharpe_1x", ascending=False).iloc[0]

    # --- N accounting and the deflated Sharpe at each N ---
    n_grid = int(reg.n)
    n_interval_lineage = N_I31 + int(len(grid) - 3)                      # I3.1's seven + the 15 cells that are new
    n_idea = N_I3_LINEAGE + N_I41 + n_grid
    trial_sharpes = grid.net_sharpe_1x.to_numpy(dtype=float)
    dsr = {}
    for label, n in (("grid_only", n_grid), ("interval_lineage", n_interval_lineage), ("idea_level_upper_bound", n_idea)):
        d = deflated_sharpe_report(ts_pick.net_returns, trial_sharpes, n_trials=n)
        dsr[label] = {"n_trials": n, "sr_annual": d["sr_annual"], "sr0_annual": d["sr0_annual"], "dsr": d["dsr"], "t_stat": d["t_stat"]}

    # --- capacity before and after the rescue ---
    w_pick = BufferedDecile(0.1, key[0], key[1], key[2]).weights(Context(panel, cfg, cfg.rng()), Momentum(120, 5).compute(panel))
    f_pick = run_fills(panel, w_pick, 1.0)
    f_base = run_fills(panel, decile_weights(panel, momentum_scores(panel), every=5), 1.0)
    assert abs(float(f_pick.net[START:].mean()) - float(ts_pick.net_returns.mean())) < 1e-12
    cap_b, res_b = capacity_rows(g, f_base, "baseline_5d")
    cap_p, res_p = capacity_rows(g, f_pick, "pick")
    save_csv("turnover_capacity", pd.DataFrame(cap_b + cap_p))
    eng_p = CostEngine(g, f_pick.exec_w)
    orders_p = order_stats(eng_p, 5.0)

    # --- paired check on ten fresh markets (fixed baseline and fixed pick; no selection) ---
    conf = []
    for sd in range(301, 311):
        cs = FactoryConfig(cost_mult=1.0, market_seed=sd, lags=(), cost_sweep=(1.0, 2.0))
        tb, tp = evaluate(make_strategy(5, 0.0, 1.0), cs), evaluate(make_strategy(*key), cs)
        conf.append({"seed": sd, "market_sharpe": tb.market["sharpe"], "base_net_1x": tb.cost_net_sharpe["1x"], "base_net_2x": tb.cost_net_sharpe["2x"],
                     "base_turnover": tb.turnover_x, "pick_net_1x": tp.cost_net_sharpe["1x"], "pick_net_2x": tp.cost_net_sharpe["2x"], "pick_turnover": tp.turnover_x})
    cdf = pd.DataFrame(conf)
    save_csv("turnover_confirmation", cdf)
    confirm = {"seeds": "301-310", "base_net_1x_median": float(cdf.base_net_1x.median()), "pick_net_1x_median": float(cdf.pick_net_1x.median()),
               "base_net_2x_median": float(cdf.base_net_2x.median()), "pick_net_2x_median": float(cdf.pick_net_2x.median()),
               "pick_beats_base_at_1x": int((cdf.pick_net_1x > cdf.base_net_1x).sum()), "pick_beats_base_at_2x": int((cdf.pick_net_2x > cdf.base_net_2x).sum()),
               "pick_positive_at_1x": int((cdf.pick_net_1x > 0).sum()), "pick_positive_at_2x": int((cdf.pick_net_2x > 0).sum()),
               "base_positive_at_1x": int((cdf.base_net_1x > 0).sum()), "base_positive_at_2x": int((cdf.base_net_2x > 0).sum()),
               "market_sharpe_median": float(cdf.market_sharpe.median()), "mean_paired_gain_1x": float((cdf.pick_net_1x - cdf.base_net_1x).mean()),
               "mean_paired_gain_2x": float((cdf.pick_net_2x - cdf.base_net_2x).mean()), "pick_turnover_median": float(cdf.pick_turnover.median())}

    capdf = pd.DataFrame(cap_b + cap_p)
    at = {lbl: {str(a): float(capdf[(capdf.book == lbl) & (capdf.y == 0.5) & (capdf.aum_musd == a)].net_sharpe.iloc[0]) for a in (5, 20)} for lbl in ("baseline_5d", "pick")}
    orders_b = order_stats(CostEngine(g, f_base.exec_w), 5.0)
    validated = {"baseline_musd": 5.0 * 10.0 / orders_b["p95_order_pct_adv"], "pick_musd": 5.0 * 10.0 / orders_p["p95_order_pct_adv"],
                 "rule": "AUM at which the 95th-percentile order reaches 10% of ADV (the top of the square-root window)"}

    summary = {
        "confirmation_fresh_markets": confirm, "net_sharpe_by_aum_y05": at, "validated_aum": validated,
        "baseline": base.to_dict(), "pick": pick.to_dict(), "pick_rule": f"lowest turnover among cells with gross Sharpe >= {floor} (baseline gross {base.gross_sharpe} - 0.29)",
        "eligible_cells": int(len(elig)), "grid_cells": int(len(grid)), "best_net_1x_cell_not_selected": best_net_1x.to_dict(),
        "rescue_passes": bool(pick.net_sharpe_2x > 0), "turnover_cut_pct": round(100 * (1 - pick.turnover_x / base.turnover_x), 1),
        "n_accounting": {"grid_cells_registry_rows": n_grid, "registry_verify": msg, "i31_intervals": N_I31, "new_distinct_cells": int(len(grid) - 3),
                         "interval_lineage_n": n_interval_lineage, "i3_lineage": N_I3_LINEAGE, "i41_momentum_rows": N_I41, "idea_level_upper_bound": n_idea,
                         "note": "upper bound: a re-run of one configuration counts again (I4.6 ledger)"},
        "dsr_of_pick": dsr, "se_of_one_12y_sharpe": SE_12Y,
        "capacity_musd": {"baseline": {str(y): res_b[y] for y in YS}, "pick": {str(y): res_p[y] for y in YS}},
        "capacity_ratio_pick_over_baseline": {str(y): res_p[y]["break_even_aum_musd"] / res_b[y]["break_even_aum_musd"] for y in YS},
        "orders_of_pick_at_5m": orders_p,
    }
    save_json("turnover_summary", summary)

    pd.set_option("display.width", 250)
    print(grid.to_string(index=False))
    print("\nbaseline:", base[["gross_sharpe", "net_sharpe_1x", "net_sharpe_2x", "net_sharpe_3x", "turnover_x", "break_even_multiple"]].to_dict())
    print("pick:    ", key, pick[["gross_sharpe", "net_sharpe_1x", "net_sharpe_2x", "net_sharpe_3x", "turnover_x", "break_even_multiple", "cost_to_gross"]].to_dict())
    print("eligible cells:", len(elig), "| rescue passes (net 2x > 0):", summary["rescue_passes"], "| turnover cut %:", summary["turnover_cut_pct"])
    print("best net@1x cell (not selected):", best_net_1x[["every_days", "buffer_std", "speed", "net_sharpe_1x", "net_sharpe_2x", "turnover_x"]].to_dict())
    print("registry:", msg, "| N accounting:", summary["n_accounting"])
    for k, v in dsr.items():
        print(f"DSR at N={v['n_trials']:>3} ({k}): SR0 {v['sr0_annual']:.2f}  DSR {v['dsr']:.3f}  t {v['t_stat']:.2f}")
    for y in YS:
        print(f"capacity Y={y}: baseline break-even ${res_b[y]['break_even_aum_musd']:.1f}m -> pick ${res_p[y]['break_even_aum_musd']:.1f}m "
              f"(dollar-max ${res_p[y]['dollar_max_aum_musd']:.1f}m) | ratio {summary['capacity_ratio_pick_over_baseline'][str(y)]:.2f}")
    print("fresh markets:", confirm)
    print(cdf.to_string(index=False))
    print("net Sharpe at $5m / $20m (Y=0.5):", at, "| validated AUM:", {k: round(v, 2) for k, v in validated.items() if k != "rule"})
    print("pick orders at $5m:", {k: round(v, 3) for k, v in orders_p.items()})


if __name__ == "__main__":
    main()
