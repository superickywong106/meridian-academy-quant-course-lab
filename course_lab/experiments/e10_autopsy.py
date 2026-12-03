"""E10.5 autopsy: what in the Ground-Truth Market was real, and how much stress does it survive?

Run (numpy + pandas only, about 3 minutes, deterministic):
    python3 course_lab/experiments/e10_autopsy.py

Reads the Ground-Truth Market (gtm.py, strategies.py) read-only, seed 3, evaluation from index 252 (Y01-Y12).
Writes to course_lab/outputs/L1/e10/ :
  autopsy.json              headline numbers quoted in lessons E10.1, E10.3 and E10.5 (each block below says what it means)
  autopsy_cost_sweep.csv    net Sharpe and CAGR of the two books at 0x ... 3x the model's costs (chart series)
  autopsy_universes.csv     one row per re-seeded market (seeds 1-40): market, Strategy Zero and momentum results
  autopsy_drawdown_monthly.csv  worst drawdown reached inside each 21-day month: as built, honest Strategy Zero, market (chart series, lesson E10.3)

Blocks in autopsy.json
  reproduction     the two books rebuilt here match the published files (strategy_zero.json, real_edge_momentum.json)
  survivor         120/5 momentum long-short, weekly, next open: cost sweep, the cost multiple where net Sharpe hits zero,
                   one extra day of delay, first half vs second half, without the crash year, losing years, t-stat [MATH]
  strategy_zero    the same stress tests for the honest breakout book (point-in-time, T+1 open, with costs)
  forensics        what Strategy Zero held: its average planted-momentum score, and what it adds over owning everything
  drawdowns        the three deepest drawdown episodes of the honest book and of the market (peak, trough, recovery)
  capacity         [SIM] illustrative: book size at which a typical trade reaches 10% of that day's volume (ignores impact)
  universes        the same two books in 40 re-seeded markets (same true effects, different luck): how often does a
                   pre-registered pass mark reach the right verdict?
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

LAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [LAB]
import gtm  # noqa: E402
import strategies as S  # noqa: E402

OUT = os.path.join(LAB, "outputs", "L1", "e10")
PUB = os.path.join(LAB, "outputs", "L1")
START = 252                      # Y00 is warm-up; all statistics cover Y01-Y12 (3,024 days)
SPLIT = START + 6 * 252          # Y01-Y06 vs Y07-Y12 (same split as parameter_mining.json)
CRASH_YEAR = 5                   # the synthetic crash sits in evaluation year Y05
COST_GRID = [0.0, 0.5, 1.0, 1.25, 1.5, 1.7, 2.0, 3.0]


def momentum_weights(g: gtm.GTM, pit: np.ndarray) -> np.ndarray:
    """120/5 momentum long-short, exactly as exp_real_edge() in l1_experiments.py builds it."""
    elig = pit & (g.age >= 130)
    idx = g.adjusted_index()
    past = np.vstack([np.full((125, idx.shape[1]), np.nan), idx[:-125]])
    skip = np.vstack([np.full((5, idx.shape[1]), np.nan), idx[:-5]])
    mom = np.where(elig, skip / past - 1, np.nan)
    return S.decile_long_short(mom, elig, 0.1, 5)


def sharpe(x: np.ndarray) -> float:
    return float(gtm.stats(x)["sharpe"])


def yearly_net_pct(x: np.ndarray) -> list[float]:
    out = []
    for y in range(12):
        block = x[START + 252 * y: START + 252 * (y + 1)]
        out.append(round(float(np.prod(1 + block) - 1) * 100, 1))
    return out


def stress_block(g: gtm.GTM, w: np.ndarray) -> tuple[dict, list[dict]]:
    """Cost sweep + timing + sub-period + crash-year stress for one book."""
    base = gtm.pnl_from_weights(g, w, "t+1_open", cost_mult=1.0)
    sweep = []
    for cm in COST_GRID:
        p = gtm.pnl_from_weights(g, w, "t+1_open", cost_mult=cm)
        st = gtm.stats(p["net"], start=START)
        sweep.append({"cost_multiple": cm, "net_sharpe": st["sharpe"], "net_cagr_pct": st["cagr_pct"]})
    # cost multiple at which net Sharpe crosses zero (bisection on the exact accounting)
    lo, hi = 0.5, 6.0
    for _ in range(40):
        mid = (lo + hi) / 2
        s = gtm.stats(gtm.pnl_from_weights(g, w, "t+1_open", cost_mult=mid)["net"], start=START)["sharpe"]
        lo, hi = (mid, hi) if s > 0 else (lo, mid)
    net = base["net"]
    net_eval = net[START:]
    x2 = gtm.pnl_from_weights(g, w, "t+2_open", cost_mult=1.0)["net"]
    yrs = yearly_net_pct(net)
    ex_crash = np.concatenate([net[START: START + 252 * (CRASH_YEAR - 1)], net[START + 252 * CRASH_YEAR:]])
    st = gtm.stats(net, start=START)
    block = {
        "gross": gtm.stats(base["gross"], start=START),
        "net": st,
        "annual_turnover_x": round(float(base["turnover"][START:].mean() * 252), 1),
        "t_stat_net_12y": round(st["sharpe"] * math.sqrt(12), 2),                 # [MATH] t ~ Sharpe x sqrt(years)
        "sharpe_zero_cost_multiple": round((lo + hi) / 2, 2),
        "net_sharpe_with_one_extra_day_delay": gtm.stats(x2, start=START)["sharpe"],
        "net_sharpe_first_half_Y01_Y06": sharpe(net[START:SPLIT]),
        "net_sharpe_second_half_Y07_Y12": sharpe(net[SPLIT:]),
        "net_sharpe_without_crash_year_Y05": sharpe(ex_crash),
        "yearly_net_return_pct": yrs,
        "losing_years_of_12": int(sum(1 for v in yrs if v < 0)),
        "worst_year_net_pct": min(yrs),
        "best_year_net_pct": max(yrs),
    }
    return block, sweep


def label(day: int) -> str:
    """Evaluation-day index (0 = first day of Y01) -> 'Y05-M03' (21 trading days per synthetic month)."""
    return f"Y{day // 252 + 1:02d}-M{(day % 252) // 21 + 1:02d}"


def drawdown_episodes(x: np.ndarray, k: int = 3) -> list[dict]:
    """The k deepest peak-to-recovery episodes of a daily return series (evaluation window only)."""
    x = np.asarray(x)[START:]
    w = np.cumprod(1 + x)
    peak = np.maximum.accumulate(np.concatenate(([1.0], w)))
    dd = w / peak[1:] - 1
    eps, i, n = [], 0, len(w)
    while i < n:
        if dd[i] < 0:
            j = i
            while j < n and dd[j] < 0:
                j += 1
            trough = i + int(dd[i:j].argmin())
            peak_day = int(np.where(w[:i] >= peak[i])[0][-1]) if i > 0 and (w[:i] >= peak[i]).any() else -1
            eps.append({"depth_pct": round(float(dd[trough]) * 100, 1), "peak": label(max(peak_day, 0)), "trough": label(trough),
                        "recovered": label(j) if j < n else "not recovered by the end of Y12",
                        "trading_days_from_peak": int((j if j < n else n) - max(peak_day, 0))})
            i = j
        else:
            i += 1
    return sorted(eps, key=lambda e: e["depth_pct"])[:k]


def monthly_worst_drawdown(series: dict[str, np.ndarray]) -> pd.DataFrame:
    cols = {}
    for name, x in series.items():
        x = np.asarray(x)[START:]
        w = np.cumprod(1 + x)
        dd = w / np.maximum.accumulate(np.concatenate(([1.0], w)))[1:] - 1
        cols[name] = [round(float(dd[a:a + 21].min()) * 100, 1) for a in range(0, len(dd) - 20, 21)]
    df = pd.DataFrame(cols)
    df.insert(0, "month", [f"Y{i // 12 + 1:02d}-M{i % 12 + 1:02d}" for i in range(len(df))])
    return df


def capacity(g: gtm.GTM, w: np.ndarray, label: str) -> dict:
    """AUM at which a typical trade is 10% of that day's volume. [SIM], illustrative: ADV is the simulator's
    fixed share of market cap; impact beyond the spread is NOT modelled, and the square-root law is only
    supported between about 0.1% and 10% of daily volume (lesson E1.4)."""
    p = gtm.pnl_from_weights(g, w, "t+1_open")
    ew = p["exec_w"]
    prev = np.vstack([np.zeros((1, ew.shape[1])), ew[:-1]])
    traded = np.abs(ew - prev)[START:]
    adv = np.nan_to_num(g.adv_musd[START:], nan=0.0) * 1e6
    m = (traded > 1e-9) & (adv > 0)
    ratio = traded[m] / adv[m]                       # share of a day's volume per $1 of AUM
    q = {k: float(np.quantile(ratio, k / 100)) for k in (50, 90)}
    return {
        "book": label,
        "trades_counted": int(m.sum()),
        "median_trade_is_10pct_of_volume_at_aum_musd": round(0.10 / q[50] / 1e6, 1),
        "ninetieth_percentile_trade_is_10pct_of_volume_at_aum_musd": round(0.10 / q[90] / 1e6, 1),
        "median_adv_musd_of_traded_names": round(float(np.median(adv[m]) / 1e6), 1),
    }


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    g = gtm.generate()
    pit = (g.sid >= 0) & (g.age >= 1)
    surv = g.survivors_mask() & (g.age >= 1)
    w_mom = momentum_weights(g, pit)
    w_sz = S.breakout(g, 20, 10, pit)

    # ---- reproduction: our rebuild must equal the published files -------------------------------------------
    pub_sz = json.load(open(os.path.join(PUB, "strategy_zero.json")))["stages"]
    pub_mom = json.load(open(os.path.join(PUB, "real_edge_momentum.json")))
    A = gtm.pnl_from_weights(g, S.breakout(g, 20, 10, surv), "same_bar")["gross"]
    B = gtm.pnl_from_weights(g, S.breakout(g, 20, 10, surv), "t+1_open")["gross"]
    C = gtm.pnl_from_weights(g, w_sz, "t+1_open")
    rebuilt = {"A_as_built_by_AI": gtm.stats(A, start=START), "B_fix_lookahead_T+1": gtm.stats(B, start=START),
               "C_fix_survivorship_PIT": gtm.stats(C["gross"], start=START), "D_add_costs": gtm.stats(C["net"], start=START),
               "baseline_market_buy_hold": gtm.stats(g.mkt, start=START)}
    pm = gtm.pnl_from_weights(g, w_mom, "t+1_open")
    repro = {"strategy_zero_ledger_matches_published": all(rebuilt[k] == pub_sz[k] for k in rebuilt),
             "momentum_gross_matches_published": gtm.stats(pm["gross"], start=START) == pub_mom["gross"],
             "momentum_net_matches_published": gtm.stats(pm["net"], start=START) == pub_mom["net"]}
    assert all(repro.values()), repro

    # ---- the survivor and the defendant under the same stress tests --------------------------------------
    mom_block, mom_sweep = stress_block(g, w_mom)
    sz_block, sz_sweep = stress_block(g, w_sz)
    sweep_rows = [{"cost_multiple": a["cost_multiple"], "momentum_net_sharpe": a["net_sharpe"], "momentum_net_cagr_pct": a["net_cagr_pct"],
                   "strategy_zero_net_sharpe": b["net_sharpe"], "strategy_zero_net_cagr_pct": b["net_cagr_pct"]}
                  for a, b in zip(mom_sweep, sz_sweep)]
    pd.DataFrame(sweep_rows).to_csv(os.path.join(OUT, "autopsy_cost_sweep.csv"), index=False, float_format="%.2f")

    # ---- forensics on the defendant -------------------------------------------------------------------------
    ew = gtm.pnl_from_weights(g, S.equal_weight_hold(g, pit), "t+1_open")
    held = np.abs(w_sz) > 0
    valid = np.abs(g.true_mom) > 0                                       # planted momentum score exists for this name today
    days = np.arange(g.r.shape[0]) >= START
    sel = held & valid & days[:, None]
    wz = float((w_sz[sel] * g.true_mom[sel]).sum() / w_sz[sel].sum())
    forensics = {
        "strategy_zero_gross_sharpe_PIT_T1": gtm.stats(C["gross"], start=START)["sharpe"],
        "equal_weight_everything_gross_sharpe": gtm.stats(ew["gross"], start=START)["sharpe"],
        "equal_weight_everything_net_sharpe": gtm.stats(ew["net"], start=START)["sharpe"],
        "strategy_zero_avg_planted_momentum_z_of_holdings": round(wz, 2),
        "share_of_holding_weight_with_a_momentum_score_pct": round(100 * float(w_sz[held & days[:, None] & valid].sum() / w_sz[held & days[:, None]].sum()), 1),
        "correlation_daily_net_returns_strategy_zero_vs_momentum_book": round(float(np.corrcoef(C["net"][START:], pm["net"][START:])[0, 1]), 2),
        "note": "z = standardised planted slow-momentum score (gtm.true_mom, known at the close that decides the trade). 0 = average stock.",
    }

    # does the ORDER in which the lies are removed change the slices? (course order vs costs first)
    sv_net = gtm.pnl_from_weights(g, S.breakout(g, 20, 10, surv), "t+1_open")["net"]
    s_start, s_b, s_c, s_d = (rebuilt["A_as_built_by_AI"]["sharpe"], rebuilt["B_fix_lookahead_T+1"]["sharpe"],
                              rebuilt["C_fix_survivorship_PIT"]["sharpe"], rebuilt["D_add_costs"]["sharpe"])
    s_costs_first = gtm.stats(sv_net, start=START)["sharpe"]
    ledger = {
        "course_order_steps": {"lie1_T+1": round(s_b - s_start, 2), "lie2_survivorship": round(s_c - s_b, 2), "lie3_costs": round(s_d - s_c, 2)},
        "course_order_share_of_total_fall_pct": {"lie1_T+1": round(100 * (s_start - s_b) / (s_start - s_d), 1),
                                                 "lie2_survivorship": round(100 * (s_b - s_c) / (s_start - s_d), 1),
                                                 "lie3_costs": round(100 * (s_c - s_d) / (s_start - s_d), 1)},
        "total_fall": round(s_start - s_d, 2),
        "costs_before_universe": {"after_T+1": s_b, "after_costs": s_costs_first, "after_universe": s_d,
                                  "costs_step": round(s_costs_first - s_b, 2), "universe_step": round(s_d - s_costs_first, 2)},
        "market_sharpe": rebuilt["baseline_market_buy_hold"]["sharpe"],
        "final_wealth": {"as_built": rebuilt["A_as_built_by_AI"]["final_wealth"], "honest": rebuilt["D_add_costs"]["final_wealth"],
                         "market": rebuilt["baseline_market_buy_hold"]["final_wealth"]},
    }
    mom_block["correlation_of_daily_net_returns_with_market"] = round(float(np.corrcoef(pm["net"][START:], g.mkt[START:])[0, 1]), 2)
    sz_block["correlation_of_daily_net_returns_with_market"] = round(float(np.corrcoef(C["net"][START:], g.mkt[START:])[0, 1]), 2)

    dd_series = {"as_built_dd_pct": A, "honest_strategy_zero_dd_pct": C["net"], "market_dd_pct": g.mkt}
    monthly_worst_drawdown(dd_series).to_csv(os.path.join(OUT, "autopsy_drawdown_monthly.csv"), index=False, float_format="%.1f")
    drawdowns = {"honest_strategy_zero": drawdown_episodes(C["net"]), "market": drawdown_episodes(g.mkt), "as_built": drawdown_episodes(A),
                 "momentum_book_net": drawdown_episodes(pm["net"]),
                 "longest_underwater_days_honest_strategy_zero": rebuilt["D_add_costs"]["longest_underwater_days"],
                 "share_of_the_3024_days_spent_under_water_in_that_longest_episode_pct": round(100 * rebuilt["D_add_costs"]["longest_underwater_days"] / 3024, 1),
                 "note": "Episodes are measured on daily returns, Y01-Y12, with the peak including the starting $1. 21-day synthetic months."}

    cap = {"momentum_book": capacity(g, w_mom, "120/5 momentum long-short"),
           "strategy_zero": capacity(g, w_sz, "Strategy Zero (honest)"),
           "note": "Illustrative [SIM]: ADV is the simulator's fixed share of market cap. Impact is NOT modelled; the square-root law is supported only between ~0.1% and ~10% of daily volume."}

    # ---- 40 re-seeded universes ----------------------------------------------------------------------------
    rows = []
    for seed in range(1, 41):
        gg = gtm.generate(gtm.GTMConfig(seed=seed))
        pit_s = (gg.sid >= 0) & (gg.age >= 1)
        wm, wz_ = momentum_weights(gg, pit_s), S.breakout(gg, 20, 10, pit_s)
        pm1 = gtm.pnl_from_weights(gg, wm, "t+1_open", cost_mult=1.0)
        pm2 = gtm.pnl_from_weights(gg, wm, "t+1_open", cost_mult=2.0)
        pz = gtm.pnl_from_weights(gg, wz_, "t+1_open")
        rows.append({"seed": seed, "market_sharpe": gtm.stats(gg.mkt, start=START)["sharpe"],
                     "momentum_gross_sharpe": gtm.stats(pm1["gross"], start=START)["sharpe"],
                     "momentum_net_sharpe_1x": gtm.stats(pm1["net"], start=START)["sharpe"],
                     "momentum_net_sharpe_2x": gtm.stats(pm2["net"], start=START)["sharpe"],
                     "strategy_zero_net_sharpe_1x": gtm.stats(pz["net"], start=START)["sharpe"]})
        print(f"  universe {seed:2d}/40 done ({time.time() - t0:.0f}s)", flush=True)
    u = pd.DataFrame(rows)
    u.to_csv(os.path.join(OUT, "autopsy_universes.csv"), index=False, float_format="%.2f")
    mn, mk, sz = u.momentum_net_sharpe_1x, u.market_sharpe, u.strategy_zero_net_sharpe_1x
    universes = {
        "n_universes": 40, "seeds": "1-40 (seed 3 is the canonical course market)",
        "momentum_net_sharpe_1x": {"mean": round(float(mn.mean()), 2), "sd": round(float(mn.std(ddof=0)), 2),
                                   "min": float(mn.min()), "max": float(mn.max()),
                                   "count_at_least_0_5": int((mn >= 0.5).sum()), "count_above_zero": int((mn > 0).sum()),
                                   "count_below_zero": int((mn <= 0).sum()), "count_below_0_2": int((mn < 0.2).sum())},
        "momentum_net_sharpe_2x": {"mean": round(float(u.momentum_net_sharpe_2x.mean()), 2),
                                   "count_above_zero": int((u.momentum_net_sharpe_2x > 0).sum())},
        "charter_pass_counts": {
            "rule": "P1 net Sharpe(1x) >= 0.50 ; P2 net Sharpe(2x) > 0 ; P3 t >= 3 (net Sharpe >= 0.87 on 12 years)",
            "momentum_P1": int((mn >= 0.5).sum()), "momentum_P2": int((u.momentum_net_sharpe_2x > 0).sum()),
            "momentum_P3": int((mn >= 3 / math.sqrt(12)).sum()),
            "momentum_P1_and_P2": int(((mn >= 0.5) & (u.momentum_net_sharpe_2x > 0)).sum()),
            "momentum_all_three_promote": int(((mn >= 0.5) & (u.momentum_net_sharpe_2x > 0) & (mn >= 3 / math.sqrt(12))).sum()),
            "strategy_zero_P1": int((sz >= 0.5).sum()),
            "strategy_zero_all_three_promote": int(((sz >= 0.5) & (sz >= 3 / math.sqrt(12))).sum())},
        "momentum_gross_sharpe": {"mean": round(float(u.momentum_gross_sharpe.mean()), 2), "min": float(u.momentum_gross_sharpe.min()),
                                  "max": float(u.momentum_gross_sharpe.max())},
        "strategy_zero_net_sharpe_1x": {"mean": round(float(sz.mean()), 2), "sd": round(float(sz.std(ddof=0)), 2),
                                        "min": float(sz.min()), "max": float(sz.max()),
                                        "count_at_least_0_5": int((sz >= 0.5).sum()), "count_above_zero": int((sz > 0).sum()),
                                        "count_beating_that_universes_market": int((sz > mk).sum())},
        "market_sharpe": {"mean": round(float(mk.mean()), 2), "min": float(mk.min()), "max": float(mk.max())},
        "canonical_seed_3": u[u.seed == 3].iloc[0].to_dict(),
    }

    out = {"reproduction": repro, "ledger_order": ledger, "survivor": mom_block, "strategy_zero": sz_block, "forensics": forensics,
           "drawdowns": drawdowns, "capacity": cap, "universes": universes,
           "survivor_rule": "Rank on return from t-125 to t-5; long top 10%, short bottom 10%; weekly; trade next open; point-in-time universe.",
           "strategy_zero_rule": "Buy any stock closing at a new 20-day high; hold 10 days; equal weight; long-only; PIT universe; T+1 open; with costs.",
           "seed": 3, "evaluation_years": "Y01-Y12 (3,024 trading days)"}
    with open(os.path.join(OUT, "autopsy.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(json.dumps({k: out[k] for k in ("reproduction", "survivor", "forensics", "capacity")}, indent=1, default=float))
    print(json.dumps(universes, indent=1, default=float))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
