"""E6.4 experiment: the three opponents that need no intelligence (buy-and-hold, random, cash), and Lie Ledger line 4.

Run (system Python is enough: numpy + pandas only, about 40 seconds):
    python3 course_lab/experiments/e6_baselines.py

Ground-Truth Market, seed 3, evaluation from index 252 (Y01-Y12). Imports gtm / strategies / quantkit read-only.
Outputs go to course_lab/outputs/L1/e6/ :

  baselines_summary.json       Strategy Zero (honest: point-in-time, T+1 open, net of costs) against: buy-and-hold market, the same
                               universe equal-weighted, 200 random 20-stock monkeys, and cash. Alpha and beta against the market (gross and net),
                               the split of Strategy Zero's gross return into "market" and "skill", the same regression for the 120/5 momentum
                               book (a market-neutral strategy needs cash and beta as its baseline, not the index), the Lie Ledger line 4.
  baselines_monkeys.csv        the 200 monkeys: seed, net CAGR, net Sharpe, max drawdown. Reproduces random_strategies.json (best 7.3% / median 1.2% / worst -6.0%).
  baselines_monkey_hist.csv    histogram of the monkeys' CAGR (1-percentage-point bins).
  baselines_curves_monthly.csv growth of $1 at each 21-day month end: Strategy Zero (net), market, equal weight (net), cash, and the 5th / 50th / 95th
                               percentile of the monkeys' wealth.

Cash earns 0% in the Ground-Truth Market (no interest rate is simulated), so cash has a return (0%) but no Sharpe ratio (zero volatility).
In real data use a Treasury-bill series (FRED, lesson E5.1). The "market" is the simulator's market factor: a frictionless index with no fee.
Nothing here is a real-world number.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from e6_trend import trend_weights  # noqa: E402
from e6_common import (START, S, alpha_beta, gtm, hold_between_rebalances, load_l1, momentum_signal, month_end_flags, month_labels, qk,
                       save_csv, save_json, setup, tear)

N_MONKEYS = 200
N_PICKS = 20


def main():
    g, pit = setup()
    m = g.mkt
    T, N = g.r.shape
    sz_ref = load_l1("strategy_zero.json")
    rnd_ref = load_l1("random_strategies.json")["monkey_portfolios_12y"]

    # ---------- Strategy Zero, honest (point-in-time, next open, net) ----------
    sz = gtm.pnl_from_weights(g, S.breakout(g, 20, 10, pit), "t+1_open")
    sz_net, sz_gross = tear(sz["net"]), tear(sz["gross"])
    st = sz_ref["stages"]
    assert sz_net == st["D_add_costs"] and sz_gross == st["C_fix_survivorship_PIT"]
    mk = tear(m)
    assert mk == st["baseline_market_buy_hold"]
    ew = tear(gtm.pnl_from_weights(g, S.equal_weight_hold(g, pit), "t+1_open")["net"])
    assert ew == st["baseline_equal_weight_PIT_net"]

    # ---------- alpha and beta against the market ----------
    ab_g = alpha_beta(sz["gross"][START:], m[START:])
    ab_n = alpha_beta(sz["net"][START:], m[START:])
    turnover = float(sz["turnover"][START:].mean() * 252)
    gross_mean = float(sz["gross"][START:].mean() * 252)
    mkt_mean = float(m[START:].mean() * 252)
    market_part = ab_g["beta"] * mkt_mean
    ex = sz["net"][START:] - m[START:]
    split = {
        "gross_return_pct_per_year": round(100 * gross_mean, 2),
        "market_mean_return_pct_per_year": round(100 * mkt_mean, 2),
        "beta_times_market_pct_per_year": round(100 * market_part, 2),
        "alpha_pct_per_year_gross": ab_g["alpha_pct_per_year"],
        "annual_turnover_x": round(turnover, 1),
        "edge_bps_per_unit_traded_gross_total": load_l1("edge_per_trade.json")["rows"]["strategy_zero_breakout"]["gross_edge_bps_per_unit_traded"],
        "of_which_market_bps_per_unit_traded": round(1e4 * market_part / turnover, 1),
        "of_which_alpha_bps_per_unit_traded": round(1e4 * ab_g["alpha_pct_per_year"] / 100 / turnover, 1),
        "cost_bps_per_unit_traded": load_l1("edge_per_trade.json")["rows"]["strategy_zero_breakout"]["cost_bps_per_unit_traded"],
        "net_alpha_bps_per_unit_traded": round(1e4 * ab_n["alpha_pct_per_year"] / 100 / turnover, 1),
    }
    vs_market = {
        "strategy_zero_net": sz_net, "market": mk, "equal_weight_same_universe_net": ew,
        "excess_cagr_pct_points": round(sz_net["cagr_pct"] - mk["cagr_pct"], 1),
        "excess_sharpe": round(sz_net["sharpe"] - mk["sharpe"], 2),
        "alpha_beta_gross": ab_g, "alpha_beta_net": ab_n,
        "excess_return_vs_market_pct_per_year": round(100 * float(ex.mean() * 252), 2),
        "tracking_error_pct": round(100 * float(ex.std(ddof=1) * np.sqrt(252)), 1),
        "information_ratio": round(float(ex.mean() / ex.std(ddof=1) * np.sqrt(252)), 2),
        "growth_of_1": {"strategy_zero_net": sz_net["final_wealth"], "market": mk["final_wealth"], "equal_weight_net": ew["final_wealth"], "cash": 1.0},
    }

    # ---------- the monkeys: 200 random 20-stock portfolios, rebalanced at month ends, net of costs ----------
    me = month_end_flags(g)
    me_days = np.where(me)[0]
    rows, wealth = [], []
    for k in range(N_MONKEYS):
        r2 = np.random.default_rng(1000 + k)
        tgt = np.zeros((T, N))
        for t in me_days:
            ok = np.where(pit[t])[0]
            pick = r2.choice(ok, size=min(N_PICKS, len(ok)), replace=False)
            tgt[t, pick] = 1 / N_PICKS
        w = hold_between_rebalances(g, tgt, flags=me)
        net = gtm.pnl_from_weights(g, w, "t+1_open")["net"]
        t_ = tear(net)
        rows.append({"seed": 1000 + k, "net_cagr_pct": t_["cagr_pct"], "net_sharpe": t_["sharpe"], "max_dd_pct": t_["max_dd_pct"]})
        wealth.append(np.cumprod(1 + net[START:])[np.arange(20, T - START, 21)])
    mdf = pd.DataFrame(rows)
    mc, ms = mdf.net_cagr_pct.to_numpy(), mdf.net_sharpe.to_numpy()
    assert (mc.max(), round(float(np.median(mc)), 1), mc.min()) == (rnd_ref["best_cagr_pct"], rnd_ref["median_cagr_pct"], rnd_ref["worst_cagr_pct"])
    save_csv("baselines_monkeys", mdf, index=False)
    bins = np.arange(-7.0, 9.01, 1.0)
    counts, _ = np.histogram(mc, bins=bins)
    save_csv("baselines_monkey_hist", pd.DataFrame({"cagr_from_pct": bins[:-1], "cagr_to_pct": bins[1:], "n_monkeys": counts}), index=False)
    wq = np.percentile(np.array(wealth), [5, 50, 95], axis=0)
    base = pd.DataFrame({"strategy_zero_net": np.cumprod(1 + sz["net"][START:])[np.arange(20, T - START, 21)],
                         "market": np.cumprod(1 + m[START:])[np.arange(20, T - START, 21)],
                         "equal_weight_net": np.cumprod(1 + gtm.pnl_from_weights(g, S.equal_weight_hold(g, pit), "t+1_open")["net"][START:])[np.arange(20, T - START, 21)]})
    base["cash"] = 1.0
    base["monkeys_p05"], base["monkeys_p50"], base["monkeys_p95"] = wq
    base.index = month_labels(len(base))
    base.index.name = "month"
    save_csv("baselines_curves_monthly", base)

    monkeys = {
        "n": N_MONKEYS, "picks": N_PICKS,
        "net_cagr_pct": {"best": float(mc.max()), "p95": round(float(np.percentile(mc, 95)), 1), "median": round(float(np.median(mc)), 1),
                         "p05": round(float(np.percentile(mc, 5)), 1), "worst": float(mc.min())},
        "net_sharpe": {"best": float(ms.max()), "median": round(float(np.median(ms)), 2), "worst": float(ms.min())},
        "strategy_zero_net_cagr_pct": sz_net["cagr_pct"],
        "monkeys_below_strategy_zero_cagr": int((mc < sz_net["cagr_pct"]).sum()),
        "strategy_zero_percentile_of_cagr": round(100 * float((mc < sz_net["cagr_pct"]).mean()), 1),
        "monkeys_below_strategy_zero_sharpe": int((ms < sz_net["sharpe"]).sum()),
        "monkeys_beating_cash_cagr": int((mc > 0).sum()),
        "monkeys_beating_market_cagr": int((mc > mk["cagr_pct"]).sum()),
        "monkeys_beating_market_sharpe": int((ms > mk["sharpe"]).sum()),
        "best_monkey_vs_market": {"cagr": float(mc.max()), "market_cagr": mk["cagr_pct"], "sharpe": float(ms.max()), "market_sharpe": mk["sharpe"]},
        "matches": "random_strategies.json monkey_portfolios_12y (best / median / worst CAGR)",
    }

    # ---------- cash ----------
    cash = np.zeros(T - START)
    cash_block = {"cagr_pct": round(qk.cagr(cash) * 100, 1), "sharpe": None,
                  "why_no_sharpe": "zero volatility, so Sharpe is undefined; quantkit.sharpe returns NaN, not 1e16 (lesson E2.4 bug 4)",
                  "strategy_zero_net_cagr_vs_cash_pct_points": round(sz_net["cagr_pct"] - 0.0, 1)}
    assert np.isnan(qk.sharpe(cash))

    # ---------- the right baseline for the risk you take: the market-neutral momentum book ----------
    mom, elig = momentum_signal(g, pit)
    pm = gtm.pnl_from_weights(g, S.decile_long_short(mom, elig, 0.1, 5), "t+1_open")
    mom_net, mom_gross = tear(pm["net"]), tear(pm["gross"])
    years = (T - START) / 252
    momentum = {
        "net": mom_net, "gross": mom_gross,
        "alpha_beta_net": alpha_beta(pm["net"][START:], m[START:]), "alpha_beta_gross": alpha_beta(pm["gross"][START:], m[START:]),
        "net_sharpe_minus_market_sharpe": round(mom_net["sharpe"] - mk["sharpe"], 2),
        "approx_t_stat_from_sharpe": round(mom_net["sharpe"] * np.sqrt(years), 2),
        "years_needed_for_t_2_at_net_sharpe": round((2 / mom_net["sharpe"]) ** 2, 1),
        "formula": "[MATH] t = Sharpe x sqrt(years); years for t = 2 is (2 / Sharpe)^2 (R3 section 10.4)",
        "baseline_that_fits": "cash plus zero market beta (it is market-neutral): CAGR vs cash 0%, alpha vs the market regression",
    }
    # ---------- a fair fight for a half-invested rule: the same average exposure, held without skill ----------
    Wt, _ = trend_weights(g)
    pt = gtm.pnl_from_weights(g, Wt, "t+1_open")
    exposure = float(Wt[START:].sum(axis=1).mean())
    static_mix = exposure * m                                    # exposure in the market, the rest in cash, no trading cost charged
    same_exposure = {
        "trend_rule_net": tear(pt["net"]), "average_invested_share_pct": round(100 * exposure, 1),
        "static_mix_market_and_cash": tear(static_mix), "market": mk,
        "sharpe_edge": round(tear(pt["net"])["sharpe"] - tear(static_mix)["sharpe"], 2),
        "cagr_edge_pct_points": round(tear(pt["net"])["cagr_pct"] - tear(static_mix)["cagr_pct"], 1),
        "max_drawdown_edge_pct_points": round(tear(pt["net"])["max_dd_pct"] - tear(static_mix)["max_dd_pct"], 1),
        "note": "The static mix charges no rebalancing cost, which flatters the baseline slightly. The drawdown edge rests on one crash and one bad year (lesson E6.5).",
    }
    ledger = {
        "lines": [{"line": 1, "lie": "same-bar fill", "fix": "trade at the next open (T+1)", "sharpe_before": sz_ref["lie_ledger_sharpe"][0][1], "sharpe_after": sz_ref["lie_ledger_sharpe"][1][1]},
                  {"line": 2, "lie": "survivors-only universe", "fix": "point-in-time universe", "sharpe_before": sz_ref["lie_ledger_sharpe"][1][1], "sharpe_after": sz_ref["lie_ledger_sharpe"][2][1]},
                  {"line": 3, "lie": "free trading", "fix": "pay the half-spread", "sharpe_before": sz_ref["lie_ledger_sharpe"][2][1], "sharpe_after": sz_ref["lie_ledger_sharpe"][3][1]},
                  {"line": 4, "lie": "no benchmark", "fix": "compare with what buy-and-hold made", "strategy_zero_sharpe": sz_net["sharpe"], "buy_and_hold_sharpe": mk["sharpe"],
                   "gap": round(sz_net["sharpe"] - mk["sharpe"], 2)}],
        "line_5_trial_count": "N = ? (introduced in E4.2, dramatised in E6.5, full trial and verdict in E10.5)",
    }
    out = {"strategy_zero_vs_market": vs_market, "where_the_gross_return_came_from": split, "monkeys": monkeys, "cash": cash_block,
           "market_neutral_momentum_book": momentum, "same_exposure_baseline_for_the_trend_rule": same_exposure, "lie_ledger": ledger}
    save_json("baselines_summary", out)

    print(f"Strategy Zero (honest, net): Sharpe {sz_net['sharpe']}  CAGR {sz_net['cagr_pct']}%  max DD {sz_net['max_dd_pct']}%  $1 -> ${sz_net['final_wealth']}")
    print(f"Buy-and-hold market        : Sharpe {mk['sharpe']}  CAGR {mk['cagr_pct']}%  max DD {mk['max_dd_pct']}%  $1 -> ${mk['final_wealth']}")
    print(f"Equal weight, same universe: Sharpe {ew['sharpe']}  CAGR {ew['cagr_pct']}%  max DD {ew['max_dd_pct']}%  $1 -> ${ew['final_wealth']}")
    print(f"Cash                       : CAGR {cash_block['cagr_pct']}%  Sharpe undefined")
    print("alpha/beta gross:", ab_g, " net:", ab_n)
    print("split:", split)
    print("excess vs market:", vs_market["excess_return_vs_market_pct_per_year"], "% per year; tracking error", vs_market["tracking_error_pct"], "; IR", vs_market["information_ratio"])
    print("monkeys:", monkeys)
    print("momentum:", momentum)
    print("same exposure:", same_exposure)


if __name__ == "__main__":
    main()
