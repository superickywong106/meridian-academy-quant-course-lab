"""A2.3 experiment: the stress engine on two books (the live momentum book and Alex's three-sleeve book), historical and hypothetical.

Run (numpy + pandas only, about 10 s):
    python3 course_lab/experiments/a2_3_stress.py

One mechanism (riskdesk/stress.py): a scenario is factor shocks (market M, sector S, momentum-factor F) plus a liquidity leg (spread x, volume x) and a funding leg
(margin x). Historical scenarios MEASURE (M, S, F) from a window of the Ground-Truth Market by cross-sectional regression and apply them to TODAY's book.
Hypothetical scenarios write them down, in units of the market's own volatility (no news, no headline). The crowd unwind has no factor shock: other holders of the
same trade sell a fraction of their gross and the square-root law (I7.3, Y = 0.5) prices what that does to the names we hold.
Book date: the last 21-day rebalance of the sample (index 3255). NAV = US$50m of SYNTHETIC dollars. Stress-loss limit 20% of NAV (a policy number, chosen first).
Real-world events in the library are TEMPLATES, never replays: the GTM has no real prices, and no real magnitude is applied to synthetic stocks.

Outputs (course_lab/outputs/L3/a2/):
  stress_library.csv     the scenario library: name, kind, source tag, parameters
  stress_results.csv     scenario x book: P&L, exit cost, all-in, margin used, forced sale, days to exit, within the limit?, the action
  stress_crowd_grid.csv  crowd gross x share sold -> P&L of the momentum book (and how much of the book sits beyond 10% of ADV)
  stress_summary.json    sigmas, the replay validation (factor-mapped replay vs the book's realised P&L), headline numbers
"""
import numpy as np
import pandas as pd

import a2_common as C
from riskdesk.stress import Exposures, Scenario, StressEngine, build_exposures, factor_pnl, measure_window
from riskdesk.world import get_world

NAV = 50_000_000.0
T_NOW = 3255
LIMIT = 0.20


def factor_series(w):
    """Daily market return sigma and the daily cross-sectional slope of next-day returns on the momentum z-score, over the calm years."""
    g = w.g
    sig_m = float(np.std(g.mkt[C.CALIBRATION[0]:C.CALIBRATION[1]], ddof=1))
    slopes = []
    for t in range(C.CALIBRATION[0], C.CALIBRATION[1]):
        sc = np.where(w.universe[t - 1], w.scores[t - 1], np.nan)
        y = g.r[t]
        ok = np.isfinite(sc) & np.isfinite(y) & (g.sid[t] == g.sid[t - 1])
        if ok.sum() < 50:
            continue
        z = (sc[ok] - sc[ok].mean()) / sc[ok].std()
        slopes.append(float(np.cov(z, y[ok])[0, 1] / z.var(ddof=1)))
    return sig_m, float(np.std(slopes, ddof=1)), float(np.mean(slopes))


def main():
    w = get_world()
    tb = w.three_sleeve()
    books = {"momentum_book": w.mom_book()[T_NOW], "three_sleeve_book": tb["book"][T_NOW]}
    exp = {k: build_exposures(w, T_NOW, v) for k, v in books.items()}
    sig_m, sig_f, mean_f = factor_series(w)
    eng = StressEngine(w, NAV, stress_limit=LIMIT)
    sector_hold = np.zeros(10)
    for s in range(10):
        sector_hold[s] = exp["three_sleeve_book"].w[exp["three_sleeve_book"].sector == s].sum()
    big_sector = int(np.abs(sector_hold).argmax())
    scen = [
        Scenario("Y05 crash window, 45 days (Course 1 E8.3)", "replay", "course: E8.3 named stress", window=(1335, 1380)),
        Scenario("Worst 10 days of the sample (Course 1 E8.3)", "replay", "course: E8.3 named stress", window=(1337, 1347)),
        Scenario("Worst day of the sample (Course 1 E8.3)", "replay", "course: E8.3 named stress", window=(514, 515)),
        Scenario("Market gap -10%, correlations to one", "hypothetical", "hypothetical", M=-0.10),
        Scenario("Volatility x2 for 10 days, adverse 1.65 sigma (Course 1 E8.3)", "hypothetical", "course: E8.3 arithmetic", M=-1.645 * 2 * sig_m * np.sqrt(10), spread_mult=2.0),
        Scenario("Momentum snap-back, no news: -4 sigma factor move over 5 days", "hypothetical", "template: Mar-May 2009 shape [F050 FACT-TBC]", F=-4 * sig_f * np.sqrt(5)),
        Scenario(f"Your biggest sector (sector {big_sector}) -10%", "hypothetical", "hypothetical", S={big_sector: -0.10}),
        Scenario("Vol spike with thin markets: market -5%, spreads x3, volume x0.5", "hypothetical", "template: Feb 2018 shape [F024, F026]", M=-0.05, spread_mult=3.0, adv_mult=0.5),
        Scenario("Gap with a margin call: market -6%, margin x1.5, spreads x2", "hypothetical", "template: Aug 2024 shape [F041; BIS Bulletin 90 FACT-TBC]", M=-0.06, margin_mult=1.5, spread_mult=2.0),
        Scenario("Crowd unwind: holders of the same trade sell 10% of US$0.5bn gross, no news", "crowd", "template: Aug 2007 shape [F047 FACT-TBC]", crowd_usd=0.5e9, crowd_sells=0.10),
        Scenario("Crowd unwind, big: holders sell 10% of US$10bn gross, no news", "crowd", "template: Aug 2007 shape [F047 FACT-TBC]", crowd_usd=10e9, crowd_sells=0.10, margin_mult=1.5),
        Scenario("Costs x2 and participation x2, no price move (Course 2 I7.6)", "hypothetical", "course: I7.6 stress", spread_mult=2.0, adv_mult=0.5),
    ]
    rows, lib = [], []
    for sc in scen:
        lib.append({"scenario": sc.name, "kind": sc.kind, "source": sc.source, "market_shock": round(sc.M, 4), "momentum_factor_shock": round(sc.F, 4),
                    "window": "" if sc.window is None else f"{sc.window[0]}-{sc.window[1]}", "spread_x": sc.spread_mult, "volume_x": sc.adv_mult,
                    "margin_x": sc.margin_mult, "crowd_usd": sc.crowd_usd, "crowd_sells": sc.crowd_sells})
        for bk, ex in exp.items():
            r = eng.run(ex, sc)
            rows.append({"scenario": sc.name, "book": bk, "kind": sc.kind, "pnl_pct": round(r["pnl_pct"], 2), "exit_cost_pct_nav": round(r["exit_cost_pct_nav"], 2),
                         "all_in_pct": round(r["all_in_pct"], 2), "margin_used": round(r["margin_used"], 3), "forced_sale_x_nav": round(r["forced_sale_x_nav"], 3),
                         "max_days_to_exit": round(r["max_days_to_exit"], 1), "within_20pct_limit": r["within_stress_limit"], "action": eng.action(r)})
    res = pd.DataFrame(rows)
    C.save_csv("stress_library", pd.DataFrame(lib))
    C.save_csv("stress_results", res)
    # crowd grid on the momentum book
    grid = []
    for crowd in (0.5e9, 2e9, 10e9, 50e9):
        for sells in (0.05, 0.10, 0.20):
            from riskdesk.stress import crowd_pnl
            c = crowd_pnl(exp["momentum_book"], NAV, crowd, sells)
            grid.append({"crowd_gross_usd_bn": crowd / 1e9, "share_sold": sells, "pnl_pct_nav": round(c["pnl"] * 100, 2), "median_participation_pct_adv": round(c["median_participation"] * 100, 1),
                         "share_of_book_beyond_10pct_adv": round(c["share_gross_beyond_10pct_adv"], 3)})
    C.save_csv("stress_crowd_grid", pd.DataFrame(grid))
    # validation: factor-mapped replay of the crash window on the book as it stood at the window start vs the book's realised P&L
    t0 = 1334
    val = {}
    for bk, W in (("momentum_book", w.mom_book()), ("three_sleeve_book", tb["book"])):
        ex0 = build_exposures(w, t0, W[t0])
        m = measure_window(w, 1335, 1380)
        pred = factor_pnl(ex0, m["M"], m["S"], m["F"])["total"]
        net = w.daily_net_returns(W)
        realised = float(np.prod(1 + net[1335:1380]) - 1)
        val[bk] = {"predicted_pct": round(pred * 100, 2), "realised_pct": round(realised * 100, 2), "gap_pts": round((pred - realised) * 100, 2)}
    m = measure_window(w, 1335, 1380)
    summary = {
        "label": "SIMULATED; synthetic dollars; first-order (delta) P&L; templates, not replays",
        "book_date_index": T_NOW, "nav_usd": NAV, "stress_limit_pct_nav": LIMIT * 100,
        "market_daily_sigma_calm_years": sig_m, "momentum_factor_daily_sigma_per_unit_z": sig_f, "momentum_factor_daily_mean": mean_f,
        "crash_window_measured_shocks": {"market_beta_coefficient_M": round(m["M"], 4), "momentum_factor_F": round(m["F"], 4), "r2": round(m["r2"], 3),
                                          "market_window_return": round(m["market_window_return"], 4), "names_in_regression": m["n"]},
        "replay_validation_window_start_book": val,
        "book_gross": {k: round(v.gross, 3) for k, v in exp.items()}, "book_net": {k: round(float(v.w.sum()), 3) for k, v in exp.items()},
        "biggest_sector": big_sector,
        "worst_scenario": {bk: res[res.book == bk].sort_values("all_in_pct").iloc[0][["scenario", "all_in_pct"]].to_dict() for bk in exp},
        "historical_vs_hypothetical_worst_momentum_book": {
            "worst_replay_all_in_pct": float(res[(res.book == "momentum_book") & (res.kind == "replay")].all_in_pct.min()),
            "worst_non_replay_all_in_pct": float(res[(res.book == "momentum_book") & (res.kind != "replay")].all_in_pct.min())},
        "scenarios_over_limit": {bk: int((~res[res.book == bk].within_20pct_limit).sum()) for bk in exp},
    }
    C.save_json("stress_summary", summary)
    pd.set_option("display.width", 250, "display.max_colwidth", 70)
    print(res[["scenario", "book", "pnl_pct", "exit_cost_pct_nav", "all_in_pct", "margin_used", "forced_sale_x_nav", "max_days_to_exit", "within_20pct_limit"]].to_string(index=False))
    print(pd.DataFrame(grid).to_string(index=False))
    print(summary["replay_validation_window_start_book"], summary["crash_window_measured_shocks"])
    print("sigmas:", sig_m, sig_f, "book gross/net:", summary["book_gross"], summary["book_net"])


if __name__ == "__main__":
    main()
