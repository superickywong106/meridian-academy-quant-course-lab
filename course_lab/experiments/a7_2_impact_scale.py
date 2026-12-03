"""A7.2 Market impact at scale: the square-root law, AUM/ADV screens, three capacities, co-impact.

Run (about 1 minute, deterministic, numpy + pandas only):
    python3 course_lab/experiments/a7_2_impact_scale.py

Builds on I7.3 / I7.6 and A5.3: course_lab/experiments/i7_common.py (CostEngine, order_stats; read-only). Impact per unit traded = Y x sigma x sqrt(order / ADV)
(Toth et al. 2011; R3 2.1 #1), on top of the factory's half-spread costs. Dollars are SYNTHETIC dollars (GTM ADV = 0.4% of market cap): the portable
unit is AUM / held-name ADV.

Part A  the live candidate (A1 book: Momentum(120,5), BufferedDecile every 21 days, exit buffer 1.0, gross 2.0) and the Course 1 weekly decile
        book, through the factory at 1x costs: gross, spread drag, impact coefficient k (cost = spread + k x sqrt(AUM)), the capacity curve on an AUM
        grid for Y in {0.5, 1.0}, and THREE capacities per (Y, scenario):
          break-even AUM      net return reaches zero:   ((gross - spread) / k)^2      [R3 2.5 B]
          dollar-max AUM      4/9 of break-even, keeps one third of the after-spread alpha
          window-edge AUM     the AUM at which the 95th-percentile order reaches 10% of ADV, the top of the square-root validity window [R3 2.1 #3]
        Scenarios: base, costs x2, participation x2, both. The number you quote is the smallest of the three (the "tell").
Part B  AUM / ADV screen on the live book: share of gross that needs more than 1 / 5 days to exit at 10% participation, by AUM multiple.
Part C  co-impact (ILLUSTRATIVE MODEL of Bucci et al. 2020, R3 2.1 #7): M funds of your size trade the same names with average pairwise sign correlation rho.
        The net flow in a name is Q x sqrt(M (1 + (M-1) rho)); you pay the displacement of the net flow. So participation is multiplied by
        m = sqrt(M (1 + (M-1) rho)) and capacity falls by 1 / m. Numeric check with the engine for one cell.
Part D  [MATH] three calibrations of the impact law on the same order sizes (sqrt law Y = 0.5 and 1.0; a 0.6 power law matched at 1% of ADV).

Outputs (course_lab/outputs/L3/a7/): imp_curve.csv imp_capacities.csv imp_aum_adv.csv imp_coimpact.csv imp_calibrations.csv imp_book_compare.csv imp_summary.json
"""
from __future__ import annotations

import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a7_common import *  # noqa: E402,F401,F403
from i7_common import CostEngine, assert_spread_parity, decile_weights, mean_annual_pct, momentum_scores, order_stats, setup  # noqa: E402
from factory import FactoryConfig, GTMExecution  # noqa: E402
from desk.book import BufferedDecile  # noqa: E402
from a5_common import _Ctx  # noqa: E402

warnings.filterwarnings("ignore")
AUMS = [1, 2, 5, 10, 20, 50, 100, 200, 500]
YS = [0.5, 1.0]
SCEN = {"base": (1.0, 1.0), "costs_x2": (2.0, 1.0), "participation_x2": (1.0, 2.0), "both_x2": (2.0, 2.0)}


def book_facts(g, panel, W, label):
    fills = GTMExecution().run(panel, W, FactoryConfig(cost_mult=1.0))
    eng = CostEngine(g, fills.exec_w)
    assert_spread_parity(eng, fills)
    gross = mean_annual_pct(fills.gross)
    spread = float(eng.spread_cost(1.0)[START:].mean() * PPY * 100)
    k = {}
    for y in YS:
        c1 = float(eng.impact_cost(1.0, y)[START:].mean() * PPY * 100)           # %/yr at AUM = 1 (synthetic $m)
        k[y] = c1                                                                 # cost(AUM) = k * sqrt(AUM) exactly
        c4 = float(eng.impact_cost(4.0, y)[START:].mean() * PPY * 100)
        assert abs(c4 / c1 - 2.0) < 1e-9, "square-root scaling broken"
    # held-name ADV: position-weighted
    wabs = np.abs(fills.exec_w[START:])
    adv = eng.adv[START:]
    held_adv = float((wabs * adv).sum() / wabs.sum())
    # order size per synthetic $m: p95 percent of ADV at AUM = 1
    st1 = order_stats(eng, 1.0)
    return {"label": label, "fills": fills, "eng": eng, "gross_pct": gross, "spread_pct": spread, "k": k, "held_adv": held_adv,
            "gross_sharpe": ann_sharpe(fills.gross), "net_sharpe_spread_only": ann_sharpe(fills.net), "turnover_x": float(fills.turnover[START:].mean() * PPY),
            "p95_pct_adv_per_musd": st1["p95_order_pct_adv"], "median_pct_adv_per_musd": st1["median_order_pct_adv"]}


def capacities(b, y, cm, pm):
    """Closed form with stress multipliers: cost = cm*spread + cm*k*sqrt(pm*AUM)."""
    alpha = b["gross_pct"] - cm * b["spread_pct"]
    k = cm * b["k"][y] * np.sqrt(pm)
    be = (alpha / k) ** 2 if alpha > 0 else 0.0
    window = (10.0 / (b["p95_pct_adv_per_musd"] * pm))                              # AUM at which p95 order = 10% of ADV
    return {"break_even": be, "dollar_max": be * 4 / 9, "window_edge": window, "tell": min(be, be * 4 / 9, window)}


def main():
    g, panel = setup()
    scores = momentum_scores(panel)
    live_w = BufferedDecile(0.1, 21, 1.0, 2.0).weights(_Ctx(panel.pit), scores)
    wk_w = decile_weights(panel, scores, every=5)
    live = book_facts(g, panel, live_w, "live candidate (21d, buffer 1.0)")
    wk = book_facts(g, panel, wk_w, "Course 1 weekly decile")

    # ---- Part A: curve
    curve = []
    for b in (live, wk):
        eng = b["eng"]
        for y in YS:
            for aum in AUMS:
                s, i, _ = eng.total(aum, y)
                net = b["fills"].gross - s - i
                mean = float(net[START:].mean() * PPY * 100)
                curve.append({"book": b["label"], "y": y, "aum_musd": aum, "aum_over_held_adv": aum / b["held_adv"], "net_mean_pct": mean,
                              "net_sharpe": ann_sharpe(net), "dollar_pnl_musd": aum * mean / 100,
                              "impact_drag_pct": float(i[START:].mean() * PPY * 100)})
    curve = pd.DataFrame(curve)
    save_csv("imp_curve", curve)
    # numeric check of the closed forms on the live book
    b = live
    chk = []
    for y in YS:
        grid = np.geomspace(1, 2000, 2000)
        net_mean = np.array([b["gross_pct"] - b["spread_pct"] - b["k"][y] * np.sqrt(a) for a in grid])
        dollar = grid * net_mean / 100
        chk.append({"y": y, "dollar_max_numeric": float(grid[np.argmax(dollar)]), "dollar_max_closed": capacities(b, y, 1, 1)["dollar_max"],
                    "break_even_numeric": float(grid[np.argmin(np.abs(net_mean))]), "break_even_closed": capacities(b, y, 1, 1)["break_even"]})
    # capacities table
    cap_rows = []
    for bb in (live, wk):
        for y in YS:
            for sc, (cm, pm) in SCEN.items():
                c = capacities(bb, y, cm, pm)
                cap_rows.append({"book": bb["label"], "y": y, "scenario": sc, "break_even_musd": c["break_even"], "dollar_max_musd": c["dollar_max"],
                                 "window_edge_musd": c["window_edge"], "quote_musd": c["tell"],
                                 "quote_over_held_adv": c["tell"] / bb["held_adv"], "break_even_over_held_adv": c["break_even"] / bb["held_adv"],
                                 "binding": ("window_edge" if c["window_edge"] <= c["dollar_max"] else "dollar_max")})
    caps = pd.DataFrame(cap_rows)
    save_csv("imp_capacities", caps)
    # book comparison
    comp = pd.DataFrame([{"book": bb["label"], "gross_sharpe": bb["gross_sharpe"], "net_sharpe_spread_only": bb["net_sharpe_spread_only"], "turnover_x": bb["turnover_x"],
                          "gross_pct": bb["gross_pct"], "spread_drag_pct": bb["spread_pct"], "impact_k_y05": bb["k"][0.5], "impact_k_y10": bb["k"][1.0],
                          "held_adv_musd": bb["held_adv"], "break_even_y05_musd": capacities(bb, 0.5, 1, 1)["break_even"],
                          "break_even_y05_over_held_adv": capacities(bb, 0.5, 1, 1)["break_even"] / bb["held_adv"]} for bb in (live, wk)])
    save_csv("imp_book_compare", comp)

    # ---- Part B: AUM / ADV screen on the live book
    eng, fills = live["eng"], live["fills"]
    wabs = np.abs(fills.exec_w[START:])
    adv = eng.adv[START:]
    rows = []
    for mult in (1, 3, 10, 30, 100):
        aum = mult * live["held_adv"]
        days = wabs * aum / adv / 0.10                                                # days to exit at 10% of ADV
        m = wabs > 1e-12
        d, wt = days[m], wabs[m]
        o = np.argsort(d)
        cum = np.cumsum(wt[o]) / wt.sum()
        rows.append({"aum_over_held_adv": mult, "aum_musd": aum, "gross_share_gt_1_day": float(wt[d > 1].sum() / wt.sum()),
                     "gross_share_gt_5_days": float(wt[d > 5].sum() / wt.sum()), "median_days_to_exit_gross_weighted": float(d[o][np.searchsorted(cum, 0.5)]),
                     "p95_days_to_exit_gross_weighted": float(d[o][np.searchsorted(cum, 0.95)])})
    save_csv("imp_aum_adv", pd.DataFrame(rows))

    # ---- Part C: co-impact
    co = []
    base_be = capacities(live, 0.5, 1, 1)["break_even"]
    for M in (1, 2, 5, 10):
        for rho in (0.0, 0.25, 0.5, 1.0):
            m = float(np.sqrt(M * (1 + (M - 1) * rho)))
            c = capacities(live, 0.5, 1, m)
            co.append({"funds_M": M, "sign_corr_rho": rho, "participation_multiplier": m, "break_even_musd": c["break_even"],
                       "fraction_of_solo_capacity": c["break_even"] / base_be, "window_edge_musd": c["window_edge"], "quote_musd": c["tell"]})
    co = pd.DataFrame(co)
    save_csv("imp_coimpact", co)
    # numeric check of one cell through the engine (M=5, rho=0.5)
    m55 = float(np.sqrt(5 * (1 + 4 * 0.5)))
    be55 = capacities(live, 0.5, 1, m55)["break_even"]
    s, i, _ = eng.total(be55, 0.5, 1.0, m55)
    net_at_be = float((live["fills"].gross - s - i)[START:].mean() * PPY * 100)

    # ---- Part D: calibrations [MATH]
    sigma = 0.02
    y3 = 0.5 * 0.01 ** (0.5 - 0.6)
    cal = []
    for q in (0.001, 0.01, 0.05, 0.10, 0.20, 0.50):
        cal.append({"order_pct_adv": q * 100, "sqrt_y05_bps": 0.5 * sigma * q**0.5 * 1e4, "sqrt_y10_bps": 1.0 * sigma * q**0.5 * 1e4,
                    "power06_matched_at_1pct_bps": y3 * sigma * q**0.6 * 1e4, "inside_validity_window": bool(0.001 <= q <= 0.10)})
    cal = pd.DataFrame(cal)
    save_csv("imp_calibrations", cal)

    summary = {"fixed_clock": FIXED_CLOCK(), "seed": 3,
               "live": {k: (v if not isinstance(v, dict) else {str(kk): vv for kk, vv in v.items()}) for k, v in live.items() if k not in ("fills", "eng")},
               "weekly": {k: (v if not isinstance(v, dict) else {str(kk): vv for kk, vv in v.items()}) for k, v in wk.items() if k not in ("fills", "eng")},
               "closed_form_checks": chk, "coimpact_check": {"M": 5, "rho": 0.5, "multiplier": m55, "break_even_musd": be55, "net_mean_pct_at_break_even": net_at_be},
               "y3_power06": y3}
    save_json("imp_summary", summary)
    pd.set_option("display.width", 220)
    print(comp.round(3).T.to_string())
    print(curve[curve.book.str.startswith("live") & (curve.y == 0.5)].round(3).to_string())
    print(caps.round(3).to_string())
    print(pd.DataFrame(rows).round(3).to_string())
    print(co.round(3).to_string())
    print(cal.round(1).to_string())
    print(chk, summary["coimpact_check"])


if __name__ == "__main__":
    main()
