"""A2.4 experiment: how long does it take to get out, and what does forced selling do?

Run (numpy + pandas only, about 5 s):
    python3 course_lab/experiments/a2_4_liquidity.py

Part 1  exit-time table for the live momentum book (index 3255, the book of lesson A2.3) at four sizes, under a CALM Tuesday (20% of volume, normal volume),
        a CAUTIOUS day (10% of volume) and a STRESSED day (10% of volume, volume halved): the share of the book liquidatable in 1, 5 and 20 days.
Part 2  the position cap rule  ADV x participation x days / fund size  (R3 section 2.3), applied to the book: how much of it breaks the cap.
Part 3  the deleveraging spiral of R3 section 3.3, reproduced exactly (asserted against the table printed in R3), then fed with the phi that the square-root law
        (I7.3) implies for the crowd of lesson A2.3.
Part 4  a forced sale of the fraction the margin call of A2.3 demands: cost against speed (spread + square-root impact on each day's slice) and the price risk of waiting.
Synthetic dollars. The square-root law is supported only between ~0.1% and 10% of daily volume (R3 section 2.1); the output reports how much of each sale is outside it.

Outputs (course_lab/outputs/L3/a2/):
  liquidity_exit_table.csv, liquidity_position_caps.csv, liquidity_spiral_r3.csv, liquidity_spiral_implied.csv, liquidity_forced_sale.csv, liquidity_summary.json
"""
import numpy as np
import pandas as pd

import a2_common as C
from riskdesk.liquidity import (days_to_exit, deleveraging_spiral, exit_cost, exit_table, implied_phi, loop_gain, position_cap, spiral_table)
from riskdesk.stress import build_exposures, crowd_pnl
from riskdesk.world import get_world

T_NOW = 3255
R3_TABLE = {4.0: [-8.0, -9.3, -11.2, -14.0], 6.0: [-12.0, -15.6, -22.4, -40.3], 8.0: [-16.0, -23.2, -43.8, None]}      # R3 section 3.3, as printed
CONDITIONS = {"calm Tuesday: 20% of volume, normal volume": (0.20, 1.0), "cautious: 10% of volume, normal volume": (0.10, 1.0), "stressed: 10% of volume, volume halved": (0.10, 0.5)}


def main():
    w = get_world()
    ex = build_exposures(w, T_NOW, w.mom_book()[T_NOW])
    # ---------------------------------------------------------------- part 1
    rows = []
    for aum in (5e6, 50e6, 250e6, 1000e6):
        pos = ex.w * aum
        for cond, (pov, vm) in CONDITIONS.items():
            t = exit_table(pos, ex.adv_usd, pov, vm)
            rows.append({"aum_musd": aum / 1e6, "condition": cond, "share_within_1d": round(t["share_within_1d"], 3), "share_within_5d": round(t["share_within_5d"], 3),
                         "share_within_20d": round(t["share_within_20d"], 3), "days_to_50pct": round(t["days_to_50pct"], 1), "days_to_90pct": round(t["days_to_90pct"], 1),
                         "days_to_100pct": round(t["days_to_100pct"], 1), "median_name_days": round(t["median_days"], 2), "names": t["names"]})
    ext = pd.DataFrame(rows)
    C.save_csv("liquidity_exit_table", ext)
    # ---------------------------------------------------------------- part 2
    pc = []
    for aum in (5e6, 50e6, 250e6):
        for pov, days in ((0.10, 5), (0.20, 5), (0.10, 1)):
            cap = position_cap(ex.adv_usd, pov, days, aum)                    # per-name cap as a fraction of the fund
            live = np.abs(ex.w) > 0
            over = live & (np.abs(ex.w) > cap)
            pc.append({"aum_musd": aum / 1e6, "participation": pov, "days": days, "names": int(live.sum()), "names_over_cap": int(over.sum()),
                       "share_of_gross_over_cap": round(float(np.abs(ex.w)[over].sum() / np.abs(ex.w).sum()), 3),
                       "median_cap_pct_nav": round(float(np.median(cap[live]) * 100), 2), "median_position_pct_nav": round(float(np.median(np.abs(ex.w)[live]) * 100), 2)})
    C.save_csv("liquidity_position_caps", pd.DataFrame(pc))
    r3_example = position_cap(25e6, 0.20, 5, 500e6)
    # ---------------------------------------------------------------- part 3
    tab = spiral_table()
    for row in tab:
        want = R3_TABLE[row["leverage"]]
        got = [row[f"phi_{p:.2f}"] for p in (0.0, 0.05, 0.10, 0.15)]
        assert got == want, (row["leverage"], got, want)                     # reproduces the R3 section 3.3 table exactly
    C.save_csv("liquidity_spiral_r3", pd.DataFrame(tab))
    imp = []
    for crowd, sells in ((0.5e9, 0.10), (2e9, 0.10), (10e9, 0.10), (10e9, 0.20)):
        c = crowd_pnl(ex, 50e6, crowd, sells)
        move = c["mean_move_bps"] / 1e4                                       # average adverse move across the book's names
        phi = implied_phi(move, sells)
        for L in (2.0, 4.0, 6.0):
            r = deleveraging_spiral(L=L, phi=phi)
            imp.append({"crowd_usd_bn": crowd / 1e9, "share_sold": sells, "median_participation_pct_adv": round(c["median_participation"] * 100, 1),
                        "mean_move_bps": round(c["mean_move_bps"], 1), "implied_phi": round(phi, 3), "leverage": L, "loop_gain": round(loop_gain(L, phi), 3),
                        "equity_change_pct_from_2pct_shock": None if r["wiped_out"] else round(r["equity_change_pct"], 1), "rounds": r["rounds"]})
    C.save_csv("liquidity_spiral_implied", pd.DataFrame(imp))
    # ---------------------------------------------------------------- part 4
    nav = 50e6
    fs = []
    g = w.g
    book_net = w.daily_net_returns(w.mom_book())
    book_sigma = float(np.std(book_net[C.CALIBRATION[0]:C.CALIBRATION[1]], ddof=1))
    for frac in (0.175,):                                                    # margin x1.5 on a gross-2.0 book forced 0.35x NAV of selling = 17.5% of gross (A2.3)
        for days in (1, 2, 5, 10, 20):
            for cond, (sm, vm) in {"calm": (1.0, 1.0), "stressed (spreads x2, volume x0.5)": (2.0, 0.5)}.items():
                ec = exit_cost(ex.w * nav * frac, ex.adv_usd, ex.sigma, ex.hs_bps, days, 0.5, sm, vm)
                fs.append({"fraction_of_gross_sold": frac, "days": days, "condition": cond, "cost_pct_nav": round(ec["cost_usd"] / nav * 100, 3),
                           "cost_bps_of_sold": round(ec["cost_bps_of_gross"], 1), "slowest_name_days": round(ec["max_days_needed"], 1),
                           "share_sold_beyond_10pct_adv": round(ec["share_gross_above_10pct"], 3),
                           "waiting_risk_1sigma_pct_nav": round(book_sigma * np.sqrt(days / 3.0) * 100, 2)})
    C.save_csv("liquidity_forced_sale", pd.DataFrame(fs))
    base = ext[(ext.aum_musd == 50) & ext.condition.str.startswith("calm")].iloc[0]
    strs = ext[(ext.aum_musd == 50) & ext.condition.str.startswith("stressed")].iloc[0]
    pos50 = np.abs(ex.w) * 50e6
    live50 = pos50 > 0
    pooled = {"pooled_days_all_names_at_100pct_of_volume": round(float(pos50.sum() / ex.adv_usd[live50].sum()), 4),
              "pooled_days_all_names_at_20pct_of_volume": round(float(pos50.sum() / (0.2 * ex.adv_usd[live50].sum())), 4)}
    summary = {
        **pooled,
        "label": "SIMULATED; synthetic dollars; square-root law with Y = 0.5 (I7.3); outside ~0.1%-10% of volume the law is an extrapolation",
        "book": "live momentum book, index 3255, gross 2.0", "position_cap_R3_example": round(r3_example, 4),
        "exit_50m_calm_share_1d": float(base.share_within_1d), "exit_50m_stressed_share_1d": float(strs.share_within_1d),
        "exit_50m_calm_share_5d": float(base.share_within_5d), "exit_50m_stressed_share_5d": float(strs.share_within_5d),
        "exit_50m_calm_days_to_100": float(base.days_to_100pct), "exit_50m_stressed_days_to_100": float(strs.days_to_100pct),
        "spiral_R3_reproduced_exactly": True, "book_daily_sigma_calm_years": book_sigma,
        "implied_phi_range": [min(r["implied_phi"] for r in imp), max(r["implied_phi"] for r in imp)],
    }
    C.save_json("liquidity_summary", summary)
    pd.set_option("display.width", 250)
    print(ext.to_string(index=False)); print(pd.DataFrame(pc).to_string(index=False)); print("R3 example cap:", r3_example)
    print(pd.DataFrame(tab).to_string(index=False)); print(pd.DataFrame(imp).to_string(index=False)); print(pd.DataFrame(fs).to_string(index=False)); print(summary)


if __name__ == "__main__":
    main()
