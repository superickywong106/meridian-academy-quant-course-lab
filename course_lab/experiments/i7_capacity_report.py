"""I7.6 (lab): the capacity report for the top candidate.

Run:   python3 course_lab/experiments/i7_capacity_report.py      (numpy + pandas, about 30 s)

The candidate is the one the factory shipped in I3.6: lab_mom_21d_neutral_tradable (momentum 120/5, rank within sector, market cap
at least US$0.5bn, decile long-short, rebalanced every 21 days). Its policy-v1 verdict is HOLD (paper, not capital), N = 32.
The report itself adds NO variant: nothing is searched, so N stays 32. One lever is shown on purpose and COUNTED: the I7.5 exit buffer
(1.0 std, the value the I7.5 grid picked, applied unchanged) on the same pipeline. That is one new variant, so N = 33, and the
registry (report_trials.jsonl, fixed clock) holds exactly the two runs of this lab.

What it produces
  1. parity with lab_verdict.json (gross 0.88, net 0.53, turnover 20.2x);
  2. net Sharpe versus AUM at Y = 0.5 and Y = 1.0, under four lines: base, costs x2, participation x2, both;
     "participation x2" doubles every order as a share of ADV (half the liquidity, or twice the size);
  3. the three capacities in each scenario: break-even AUM, dollar-P&L-maximising AUM (4/9 of it), and the AUM where the 95th-percentile
     order reaches 10% of ADV (the top of the square-root law's validated window, R3 section 2.1 #3);
  4. participation, days to build at 10% and 5% POV at AUM scenarios;
  5. the number to tell the allocator, fixed in advance as the SMALLEST of three break points: (1) break-even AUM on the costs-x2 line at
     Y = 0.5; (2) break-even AUM on the participation-x2 line at Y = 1.0; (3) the validated-window edge with participation doubled
     (the AUM at which the 95th-percentile order, doubled, reaches 10% of ADV). Then a size band (half to full of that number) and a KPI sheet.
All dollars are SYNTHETIC dollars: the GTM's ADV is 0.4% of market cap per day (stylised, not measured).

Outputs (course_lab/outputs/L2/i7/)
  report_curve.csv, report_curve_wide.csv (Y=0.5, chart-ready), report_capacities.csv, report_participation.csv, report_kpis.csv, report_summary.json, report_trials.jsonl
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from i7_common import FIXED_CLOCK, L1, OUT, START, CostEngine, assert_spread_parity, mean_annual_pct, order_stats, run_fills, save_csv, save_json, setup, sharpe
from factory import Context, FactoryConfig, Strategy, TrialRegistry, evaluate  # noqa: E402
from i3_lab_ship import make_strategy, pipeline_weights  # noqa: E402
from i7_turnover import BufferedDecile  # noqa: E402

AUMS = [0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500]
YS = (0.5, 1.0)
SCEN = {"base": (1.0, 1.0), "costs_x2": (2.0, 1.0), "participation_x2": (1.0, 2.0), "both_x2": (2.0, 2.0)}       # (cost multiple, participation multiple)


def capacity_set(g, fills, label):
    """Closed-form capacities (cost = fixed spread + k * sqrt(AUM), so break-even is ((gross - spread)/k)^2 and the dollar maximum is 4/9 of it)."""
    eng = CostEngine(g, fills.exec_w)
    assert_spread_parity(eng, fills)
    gross_mean, spread = mean_annual_pct(fills.gross), float(fills.cost[START:].mean() * 252 * 100)
    k = {y: float(eng.impact_cost(1.0, y)[START:].mean() * 252 * 100) for y in YS}
    rows, curve = [], []
    for y in YS:
        for sname, (cm, pm) in SCEN.items():
            for a in AUMS:
                s, i, _ = eng.total(a, y, cost_mult=cm, part_mult=pm)
                curve.append({"book": label, "y": y, "scenario": sname, "aum_musd": a, "net_sharpe": round(sharpe(fills.gross - s - i), 3),
                              "net_mean_pct_per_yr": mean_annual_pct(fills.gross - s - i)})
            room = gross_mean - cm * spread
            a_be = (room / (cm * np.sqrt(pm) * k[y])) ** 2 if room > 0 else 0.0
            if a_be > 0:                                                                  # numerical check of the closed form
                s, i, _ = eng.total(a_be, y, cost_mult=cm, part_mult=pm)
                assert abs(mean_annual_pct(fills.gross - s - i)) < 1e-6
            rows.append({"book": label, "y": y, "scenario": sname, "break_even_aum_musd": a_be, "dollar_max_aum_musd": 4 / 9 * a_be})
    caps = pd.DataFrame(rows)
    st5 = order_stats(eng, 5.0)
    edge = 5.0 * 10.0 / st5["p95_order_pct_adv"]
    be = lambda y, sc: float(caps[(caps.y == y) & (caps.scenario == sc)].break_even_aum_musd.iloc[0])      # noqa: E731
    parts = {"costs_x2_y0.5_break_even": be(0.5, "costs_x2"), "participation_x2_y1.0_break_even": be(1.0, "participation_x2"), "window_edge_with_participation_x2": edge / 2}
    tell = min(parts.values())
    binding = min(parts, key=parts.get)
    return {"eng": eng, "gross_mean": gross_mean, "spread": spread, "k": k, "caps": caps, "curve": curve, "window_edge": edge, "parts": parts, "tell": tell, "binding": binding}


def main():
    g, panel = setup()
    cfg = FactoryConfig(cost_mult=1.0)
    strat = make_strategy(21, True, True)
    W = pipeline_weights(strat, panel, cfg)
    fills = run_fills(panel, W, 1.0)
    verdict = json.load(open(f"{os.path.dirname(OUT)}/i3/lab_verdict.json"))
    gross_sh, net_sh = sharpe(fills.gross), sharpe(fills.net)
    turnover = float(fills.turnover[START:].mean() * 252)
    assert round(net_sh, 2) == round(verdict["net"]["sharpe"], 2) == 0.53 and round(gross_sh, 2) == 0.88 and round(turnover, 1) == 20.2, "I3.6 parity"

    # the one counted lever: the I7.5 exit buffer on the same pipeline (buffer 0 must reproduce the shipped weights exactly)
    ctx = Context(panel, cfg, cfg.rng())
    scores = strat.signal.score(ctx, {f.name: np.asarray(f.compute(panel)) for f in strat.features})
    assert np.array_equal(BufferedDecile(0.1, 21, 0.0, 1.0).weights(ctx, scores), W), "buffer 0 must equal the shipped pipeline"
    lever = Strategy(name="lab_mom_21d_neutral_tradable_buffer1.0", family="momentum", features=strat.features, signal=strat.signal,
                     portfolio=BufferedDecile(0.1, 21, 1.0, 1.0))
    reg_path = os.path.join(OUT, "report_trials.jsonl")
    if os.path.exists(reg_path):
        os.remove(reg_path)
    reg = TrialRegistry(reg_path, clock=FIXED_CLOCK)
    ts0 = evaluate(strat, cfg, data=panel, registry=reg)
    ts1 = evaluate(lever, cfg, data=panel, registry=reg)
    ok, msg = reg.verify(expected_n=2)
    assert ok, msg
    n_total = verdict["trial_counter"]["n_total"] + 1
    W1 = lever.portfolio.weights(ctx, scores)
    fills1 = run_fills(panel, W1, 1.0)

    A = capacity_set(g, fills, "as_shipped")
    B = capacity_set(g, fills1, "with_buffer_1.0")
    curve = pd.DataFrame(A["curve"] + B["curve"])
    caps = pd.concat([A["caps"], B["caps"]], ignore_index=True)
    save_csv("report_curve", curve)
    w05 = curve[curve.y == 0.5].pivot_table(index="aum_musd", columns=["book", "scenario"], values="net_sharpe").round(3)
    w05.columns = [f"{b}_{sc}" for b, sc in w05.columns]
    save_csv("report_curve_wide", w05.reset_index())
    save_csv("report_capacities", caps)
    eng = A["eng"]

    prow = []
    for a in (0.2, 0.5, 1, 2, 5, 10, 25):
        st, st5 = order_stats(eng, a), order_stats(eng, a, pov=0.05)
        prow.append({"aum_musd": a, **st, "p95_days_to_complete_at_5pct_pov": st5["p95_days_to_complete_at_pov"]})
    part = pd.DataFrame(prow)
    save_csv("report_participation", part)

    tell = A["tell"]
    band = (tell / 2, tell)
    s_t, i_t, _ = eng.total(band[1], 0.5)
    mod_cost_bps = float((s_t + i_t)[START:].sum() / fills.turnover[START:].sum() * 1e4)
    mod_drag = float((s_t + i_t)[START:].mean() * 252 * 100)
    be_mult = A["gross_mean"] / mod_drag
    med_adv = float(np.median(eng.adv[START:][panel.pit[START:]]))
    st_top = order_stats(eng, band[1])
    kpis = pd.DataFrame([
        {"kpi": "AUM divided by median ADV of the universe", "definition": "AUM / median ADV (all tradable names, US$m)", "value_at_top_of_band": band[1] / med_adv,
         "green": "at or below the top of the band", "amber": "up to 1.5x it", "red": "above 1.5x it, or any rise with no review"},
        {"kpi": "Median order, % of ADV", "definition": "median over order name-days", "value_at_top_of_band": st_top["median_order_pct_adv"],
         "green": "<= 1%", "amber": "1% to 5%", "red": "> 5%"},
        {"kpi": "95th-percentile order, % of ADV", "definition": "95th percentile over order name-days", "value_at_top_of_band": st_top["p95_order_pct_adv"],
         "green": "<= 5%", "amber": "5% to 10%", "red": "> 10%: outside the validated window"},
        {"kpi": "Realised / modelled cost", "definition": "realised slippage per unit traded (vs arrival mid) / modelled cost per unit traded", "value_at_top_of_band": 1.0,
         "green": "<= 1.25", "amber": f"1.25 to {0.8 * be_mult:.1f}", "red": f">= {0.8 * be_mult:.1f} (80% of the break-even multiple, {be_mult:.1f})"},
        {"kpi": "Tracking gap vs paper book", "definition": "sum |live weight - paper weight| / sum |paper weight|", "value_at_top_of_band": 0.0,
         "green": "<= 5%", "amber": "5% to 15%", "red": "> 15%"},
    ])
    save_csv("report_kpis", kpis)

    def at(fills_, a, y=0.5, cm=1.0, pm=1.0):
        e = CostEngine(g, fills_.exec_w)
        s, i, _ = e.total(a, y, cost_mult=cm, part_mult=pm)
        return float(sharpe(fills_.gross - s - i))

    summary = {
        "candidate": "lab_mom_21d_neutral_tradable", "policy_v1_verdict": verdict["verdict"], "n_trials_carried": verdict["trial_counter"]["n_total"], "n_with_lever": n_total,
        "registry_verify": msg, "gross_sharpe": gross_sh, "net_sharpe_spread_only": net_sh, "turnover_x": turnover, "gross_mean_pct": A["gross_mean"], "spread_drag_pct": A["spread"],
        "impact_drag_pct_at_1m": A["k"], "capacities": caps.to_dict("records"), "window_edge_aum_musd": A["window_edge"],
        "tell_parts_musd": A["parts"], "binding_constraint": A["binding"], "tell_the_allocator_musd": tell, "band_musd": band,
        "break_even_base_y05_musd": float(caps[(caps.book == "as_shipped") & (caps.y == 0.5) & (caps.scenario == "base")].break_even_aum_musd.iloc[0]),
        "dollar_max_base_y05_musd": float(caps[(caps.book == "as_shipped") & (caps.y == 0.5) & (caps.scenario == "base")].dollar_max_aum_musd.iloc[0]),
        "modelled_cost_bps_per_unit_at_top_of_band": mod_cost_bps, "modelled_drag_pct_at_top_of_band": mod_drag, "break_even_multiple_at_top_of_band": be_mult,
        "net_sharpe_at_top_of_band": {"base_y05": at(fills, band[1]), "costs_x2": at(fills, band[1], cm=2.0), "participation_x2_y10": at(fills, band[1], y=1.0, pm=2.0),
                                     "both_x2_y10": at(fills, band[1], y=1.0, cm=2.0, pm=2.0)},
        "median_adv_musd": med_adv, "orders_at_top_of_band": st_top,
        "lever_buffer_1.0": {"gross_sharpe": ts1.gross["sharpe"], "net_sharpe": ts1.net["sharpe"], "net_sharpe_2x": ts1.cost_net_sharpe["2x"], "turnover_x": ts1.turnover_x,
                             "shipped_net_sharpe_2x": ts0.cost_net_sharpe["2x"], "tell_parts_musd": B["parts"], "binding_constraint": B["binding"], "tell_musd": B["tell"],
                             "ratio_tell_lever_over_shipped": B["tell"] / tell, "window_edge_aum_musd": B["window_edge"],
                             "break_even_base_y05_musd": float(caps[(caps.book == "with_buffer_1.0") & (caps.y == 0.5) & (caps.scenario == "base")].break_even_aum_musd.iloc[0])},
    }
    save_json("report_summary", summary)

    pd.set_option("display.width", 220)
    print("parity: gross", round(gross_sh, 2), "net", round(net_sh, 2), "turnover", round(turnover, 1), "| gross mean", round(A["gross_mean"], 2), "spread drag", round(A["spread"], 2),
          "| impact drag at $1m:", {y: round(v, 3) for y, v in A["k"].items()}, "| verdict", verdict["verdict"], "N", verdict["trial_counter"]["n_total"], "->", n_total, "|", msg)
    print(caps.round(2).to_string(index=False))
    print(curve[(curve.y == 0.5) & (curve.book == "as_shipped")].pivot(index="aum_musd", columns="scenario", values="net_sharpe").round(2).to_string())
    print(part.round(2).to_string(index=False))
    print("tell parts:", {k_: round(v, 3) for k_, v in A["parts"].items()}, "| binding:", A["binding"], "| window edge", round(A["window_edge"], 2))
    print(f"tell the allocator ${tell:.2f}m; band ${band[0]:.2f}m to ${band[1]:.2f}m | modelled cost at top {mod_cost_bps:.1f} bps/unit, drag {mod_drag:.2f}%/yr, break-even multiple {be_mult:.2f}")
    print("net Sharpe at top of band:", summary["net_sharpe_at_top_of_band"])
    print("lever:", summary["lever_buffer_1.0"])
    print(kpis.to_string(index=False))


if __name__ == "__main__":
    main()
