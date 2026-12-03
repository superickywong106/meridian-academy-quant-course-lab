"""E4.5 experiment: regimes as a RISK DIAL, not a fortune-teller.

Run (numpy + pandas only, about 30 s):
    python3 course_lab/experiments/e4_regimes.py

Reads gtm (read-only), seed 3, evaluation from index 252 (Y01-Y12, 3,024 days). Everything is applied to the
Ground-Truth Market's own daily return series g.mkt (close to close). Writes to course_lab/outputs/L1/e4/ :
  regimes_summary.json       headline numbers
  regimes_overlay_table.csv  buy-and-hold, flat null, the 2-state dial, the 2-state timer, no-hysteresis dial
  regimes_null_dist.csv      Sharpe / max drawdown of the dial under 2,000 circularly shifted regime labels
  regimes_grid.csv           the 9 dial settings we tried (N = 9): enter-quantile x stress exposure, each against a flat
                             null and 500 shifted-label nulls
  regimes_kstate.csv         "fortune-teller" test: K = 1..50 volatility states, labels fitted on ALL data
                             (peeking) vs fitted on past data only (walk-forward): Sharpe of the timing rule
  regimes_curves_monthly.csv month-end wealth: buy-and-hold, dial, timer, flat null

THE CAUSAL TWO-STATE DIAL (everything uses information through the close of day t only; the exposure it picks
is applied to day t+1, the T+1 rule of lesson E1.2):
  vol20_t   = 20-day realised volatility of daily market returns through t, annualised
  stress_t  = vol20_t above the 80th percentile of vol20 over ALL PAST DAYS (expanding window), and it stays on
              until vol20_t falls below the 60th percentile (hysteresis stops flip-flopping).
              THIS SETTING (80/60, stress exposure 0.5) WAS FIXED BEFORE ANY RESULT WAS LOOKED AT. The 3 x 3 grid in
              regimes_grid.csv is reported in full afterwards, so the number of tries (N = 9) is on the page.
  dial      : exposure 1.0 in calm, 0.5 in stress   (sizing)
  timer     : exposure 1.0 in calm, 0.0 in stress   (timing: out of the market)
NULLS (the point of the lesson):
  buy-and-hold          one regime, exposure 1.0 always
  flat null             constant exposure equal to the dial's average exposure (same average risk, no regimes)
  shifted labels        the dial's stress/calm label sequence rotated in time by a random offset of 252 days or
                        more: same share of stress days, same persistence, alignment with returns destroyed

THE FORTUNE-TELLER TEST: label each day by which of K volatility bins vol20 falls into; hold the market only in bins
whose average NEXT-day return is positive. "Peeking" computes bin edges and bin averages on the full 12 years (what
a regime model fitted on all the data does). "Walk-forward" recomputes both every day from past data only.

The Ground-Truth Market has a real volatility regime (volatility clusters; one 45-day crash in Y05) and NO
predictability of direction. Conclusions about real markets are not drawn from it.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "toolkit"))
import gtm  # noqa: E402
import quantkit as qk  # noqa: E402

OUT = os.path.join(HERE, "..", "outputs", "L1", "e4")
L1 = os.path.join(HERE, "..", "outputs", "L1")
START = 252


def vol20_series(full: np.ndarray) -> np.ndarray:
    return pd.Series(full).rolling(20).std().to_numpy() * math.sqrt(252)


def stress_states(vol: np.ndarray, enter_q: float = 0.80, exit_q: float = 0.60, min_hist: int = 120) -> np.ndarray:
    """Causal two-state label: True = stress. Thresholds use vol20 values from PAST days only."""
    T = len(vol)
    st = np.zeros(T, dtype=bool)
    valid = np.where(~np.isnan(vol))[0]
    first = valid[0]
    for t in range(first + min_hist, T):
        past = vol[first:t]                                  # days before t
        hi, lo = np.quantile(past, enter_q), np.quantile(past, exit_q)
        st[t] = (vol[t] > hi) or (st[t - 1] and vol[t] > lo)
    return st


def exposure_from_states(st: np.ndarray, stress_expo: float) -> np.ndarray:
    """State at the close of t sets the exposure for t+1 (T+1 rule)."""
    e = np.ones(len(st))
    e[1:] = np.where(st[:-1], stress_expo, 1.0)
    return e


def tear(x: np.ndarray) -> dict:
    return {"sharpe": round(qk.sharpe(x), 2), "cagr_pct": round(qk.cagr(x) * 100, 1), "vol_pct": round(qk.annualized_vol(x) * 100, 1),
            "max_dd_pct": round(qk.max_drawdown(x) * 100, 1), "longest_underwater_days": qk.longest_underwater_days(x)}


def flips_per_year(st: np.ndarray) -> float:
    s = st[START:]
    return float(np.abs(np.diff(s.astype(int))).sum() / (len(s) / 252))


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    g = gtm.generate()
    full = g.mkt
    T = len(full)
    x = full[START:]
    vol = vol20_series(full)

    # ---- 1. the dial, the timer and the nulls -------------------------------------------------------
    st = stress_states(vol)
    st_nohyst = stress_states(vol, enter_q=0.80, exit_q=0.80)
    e_dial, e_timer = exposure_from_states(st, 0.5), exposure_from_states(st, 0.0)
    e_dial_nh = exposure_from_states(st_nohyst, 0.5)
    r_bh, r_dial, r_timer = x, (e_dial * full)[START:], (e_timer * full)[START:]
    r_dial_nh = (e_dial_nh * full)[START:]
    avg_expo = float(e_dial[START:].mean())
    r_flat = avg_expo * x
    lev_eq = qk.annualized_vol(x) / qk.annualized_vol(r_dial)                 # re-lever the dial to the buy-and-hold volatility
    r_dial_eqvol = lev_eq * r_dial
    rows = [
        {"strategy": "Buy-and-hold (single-regime null)", **tear(r_bh), "avg_exposure": 1.0, "flips_per_year": 0.0},
        {"strategy": f"Flat null: constant {avg_expo:.2f} exposure", **tear(r_flat), "avg_exposure": round(avg_expo, 2), "flips_per_year": 0.0},
        {"strategy": "Two-state DIAL (100% calm / 50% stress)", **tear(r_dial), "avg_exposure": round(avg_expo, 2), "flips_per_year": round(flips_per_year(st), 1)},
        {"strategy": "Two-state TIMER (100% calm / 0% stress)", **tear(r_timer), "avg_exposure": round(float(e_timer[START:].mean()), 2), "flips_per_year": round(flips_per_year(st), 1)},
        {"strategy": "Dial without hysteresis", **tear(r_dial_nh), "avg_exposure": round(float(e_dial_nh[START:].mean()), 2), "flips_per_year": round(flips_per_year(st_nohyst), 1)},
        {"strategy": f"Dial re-levered x{lev_eq:.2f} to buy-and-hold volatility", **tear(r_dial_eqvol), "avg_exposure": round(avg_expo * lev_eq, 2), "flips_per_year": round(flips_per_year(st), 1)},
    ]
    def roll_vol_range(r: np.ndarray) -> list:
        v = pd.Series(r).rolling(60).std().dropna() * math.sqrt(252) * 100
        return [round(float(v.min()), 1), round(float(v.max()), 1)]
    roll_ranges = {"buy_and_hold": roll_vol_range(r_bh), "flat_null": roll_vol_range(r_flat), "dial": roll_vol_range(r_dial), "timer": roll_vol_range(r_timer)}
    sd_all = float(x.std())
    worst7 = np.where(x < -4 * sd_all)[0]                                  # the seven days of lesson E4.1
    dial_on_worst7 = [{"eval_year": f"Y{i // 252 + 1:02d}", "market_return_pct": round(float(x[i] * 100), 2),
                       "dial_exposure": float(e_dial[START + i]), "dial_return_pct": round(float(e_dial[START + i] * x[i] * 100), 2)} for i in worst7]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "regimes_overlay_table.csv"), index=False)
    bh_ref = json.load(open(os.path.join(L1, "strategy_zero.json")))["stages"]["baseline_market_buy_hold"]
    assert rows[0]["sharpe"] == bh_ref["sharpe"] and rows[0]["max_dd_pct"] == bh_ref["max_dd_pct"]

    stress_share = float(st[START:].mean())
    # units traded per year by the dial (|change in exposure|), and the value added over the flat null per unit traded
    turn_dial = float(np.abs(np.diff(e_dial[START:])).sum() / (len(x) / 252))
    value_over_flat = float((np.prod(1 + r_dial) ** (252 / len(x)) - np.prod(1 + r_flat) ** (252 / len(x))))
    bps_per_unit = value_over_flat * 1e4 / turn_dial if turn_dial > 0 else float("nan")

    # ---- 2. shifted-label null for the dial ---------------------------------------------------------
    rng = np.random.default_rng(31)
    shifts = rng.integers(252, T - 252, size=2000)
    sh_sharpe, sh_dd = [], []
    for k in shifts:
        stk = np.roll(st, int(k))
        ek = exposure_from_states(stk, 0.5)
        rk = (ek * full)[START:]
        sh_sharpe.append(qk.sharpe(rk))
        sh_dd.append(qk.max_drawdown(rk))
    sh_sharpe, sh_dd = np.array(sh_sharpe), np.array(sh_dd)
    pd.DataFrame({"sharpe": sh_sharpe.round(3), "max_dd": sh_dd.round(4)}).to_csv(os.path.join(OUT, "regimes_null_dist.csv"), index=False)
    real_sh, real_dd = qk.sharpe(r_dial), qk.max_drawdown(r_dial)
    null = {
        "n_shifts": 2000, "stress_share_pct": round(stress_share * 100, 1),
        "dial_sharpe": round(real_sh, 2), "null_sharpe_median": round(float(np.median(sh_sharpe)), 2),
        "null_sharpe_p5_p95": [round(float(np.percentile(sh_sharpe, 5)), 2), round(float(np.percentile(sh_sharpe, 95)), 2)],
        "share_of_null_with_sharpe_at_least_dial_pct": round(100 * float((sh_sharpe >= real_sh).mean()), 1),
        "dial_max_dd_pct": round(real_dd * 100, 1), "null_max_dd_median_pct": round(float(np.median(sh_dd)) * 100, 1),
        "null_max_dd_p5_p95_pct": [round(float(np.percentile(sh_dd, 5)) * 100, 1), round(float(np.percentile(sh_dd, 95)) * 100, 1)],
        "share_of_null_with_dd_at_least_as_shallow_pct": round(100 * float((sh_dd >= real_dd).mean()), 1),
    }

    # ---- 2b. the 9 dial settings (N = 9), each against a flat null and shifted labels ----------------
    shifts_g = rng.integers(252, T - 252, size=500)
    grid = []
    for eq in (0.67, 0.80, 0.90):
        stg = stress_states(vol, enter_q=eq, exit_q=eq - 0.20)
        for se in (0.5, 0.25, 0.0):
            eg = exposure_from_states(stg, se)
            rg = (eg * full)[START:]
            flat = float(eg[START:].mean()) * x
            nul_sh = []
            for k in shifts_g:
                rk = (exposure_from_states(np.roll(stg, int(k)), se) * full)[START:]
                nul_sh.append(qk.sharpe(rk))
            nul_sh = np.array(nul_sh)
            grid.append({"enter_quantile": eq, "stress_exposure": se, "stress_share_pct": round(float(stg[START:].mean()) * 100, 0),
                         "sharpe": round(qk.sharpe(rg), 2), "vol_pct": round(qk.annualized_vol(rg) * 100, 1), "max_dd_pct": round(qk.max_drawdown(rg) * 100, 1),
                         "flat_null_max_dd_pct": round(qk.max_drawdown(flat) * 100, 1),
                         "share_of_shifted_labels_with_sharpe_at_least_this_pct": round(100 * float((nul_sh >= qk.sharpe(rg)).mean()), 0)})
    pd.DataFrame(grid).to_csv(os.path.join(OUT, "regimes_grid.csv"), index=False)
    best_grid = max(grid, key=lambda r: r["sharpe"])
    grid_sharpes = [r["sharpe"] for r in grid]

    # ---- 3. fortune-teller test: K states, peeking vs walk-forward ----------------------------------
    nxt = np.full(T, np.nan)
    nxt[:-1] = full[1:]                                      # return of the day after the state is observed
    valid_v = ~np.isnan(vol)
    ks = []
    ev = np.arange(START, T - 1)                             # days t whose next-day return is known
    for K in (1, 2, 3, 5, 10, 15, 20, 30, 50):
        # (a) peeking: edges and bin means from the full evaluation sample
        qs = np.quantile(vol[START:T - 1], np.linspace(0, 1, K + 1)[1:-1]) if K > 1 else np.array([])
        b = np.searchsorted(qs, vol[ev], side="right")
        means = np.array([nxt[ev][b == k].mean() for k in range(K)])
        expo_peek = (means[b] > 0).astype(float)
        r_peek = expo_peek * nxt[ev]
        # (b) walk-forward: everything from days <= t (the next-day returns of earlier days are known by t)
        expo_wf = np.ones(len(ev))
        first = np.where(valid_v)[0][0]
        for i, t in enumerate(ev):
            past_idx = np.arange(first, t)                   # states observed at s < t have known next-day return nxt[s] (s+1 <= t)
            if len(past_idx) < 250 or K == 1:
                continue
            q = np.quantile(vol[past_idx], np.linspace(0, 1, K + 1)[1:-1])
            bp = np.searchsorted(q, vol[past_idx], side="right")
            bt = int(np.searchsorted(q, vol[t], side="right"))
            sel = bp == bt
            if sel.sum() >= 30:
                expo_wf[i] = 1.0 if nxt[past_idx][sel].mean() > 0 else 0.0
        r_wf = expo_wf * nxt[ev]
        ks.append({"states_K": K, "sharpe_peeking_full_sample": round(qk.sharpe(r_peek), 2), "sharpe_walk_forward": round(qk.sharpe(r_wf), 2),
                   "share_invested_peeking": round(float(expo_peek.mean()), 2), "share_invested_walk_forward": round(float(expo_wf.mean()), 2)})
    pd.DataFrame(ks).to_csv(os.path.join(OUT, "regimes_kstate.csv"), index=False)

    # ---- 4. are volatility regimes forecastable? are direction regimes? --------------------------------
    n_blocks = len(x) // 20
    blk = x[: n_blocks * 20].reshape(n_blocks, 20)
    bvol, bret = blk.std(axis=1, ddof=1), np.prod(1 + blk, axis=1) - 1
    corr_vol = float(np.corrcoef(bvol[:-1], bvol[1:])[0, 1])
    corr_ret = float(np.corrcoef(bret[:-1], bret[1:])[0, 1])
    r60 = json.load(open(os.path.join(L1, "sizing.json")))["vol_targeting"]["market_long_only"]["rolling_vol_range_raw_pct"]

    # ---- 5. curves --------------------------------------------------------------------------------------
    ends = np.arange(20, len(x), 21)
    cur = pd.DataFrame({"buy_and_hold": np.cumprod(1 + r_bh)[ends], "dial": np.cumprod(1 + r_dial)[ends],
                        "timer": np.cumprod(1 + r_timer)[ends], "flat_null": np.cumprod(1 + r_flat)[ends]})
    cur.index = [f"Y{(i // 12) + 1:02d}-M{(i % 12) + 1:02d}" for i in range(len(cur))]
    cur.index.name = "month"
    cur.round(4).to_csv(os.path.join(OUT, "regimes_curves_monthly.csv"))

    # crash window behaviour: how much of the Y05 crash does each avoid?
    c0, c1 = int(g.cfg.crash_start_year * 252) - START, int(g.cfg.crash_start_year * 252) - START + g.cfg.crash_days
    crash = {k: round(float(np.prod(1 + v[c0:c1]) - 1) * 100, 1) for k, v in [("buy_and_hold", r_bh), ("dial", r_dial), ("timer", r_timer)]}
    first_stress_in_crash = int(np.argmax(st[START + c0: START + c1])) if st[START + c0: START + c1].any() else None

    summary = {
        "rule": "stress when 20-day vol > expanding 80th percentile, off below the 60th; exposure applies the next day",
        "stress_share_of_days_pct": round(stress_share * 100, 1),
        "overlay_table": rows,
        "dial_vs_nulls": null,
        "rolling_60d_vol_range_annual_pct_by_strategy": roll_ranges,
        "grid_n_tries": len(grid), "grid_sharpe_range": [min(grid_sharpes), max(grid_sharpes)], "grid_best": best_grid, "grid": grid,
        "dial_turnover_units_per_year": round(turn_dial, 1),
        "dial_value_over_flat_null_cagr_pp": round(value_over_flat * 100, 2),
        "dial_edge_over_flat_null_bps_per_unit_traded": round(bps_per_unit, 0),
        "kstate_table": ks,
        "vol_regimes_forecastable": {"corr_next_20d_vol_vs_this_20d_vol": round(corr_vol, 2), "corr_next_20d_return_vs_this_20d_return": round(corr_ret, 2),
                                     "non_overlapping_20d_blocks": n_blocks, "approx_standard_error_of_each_corr": round(1 / math.sqrt(n_blocks - 1), 2)},
        "rolling_60d_vol_range_annual_pct": r60,
        "y05_crash_window_return_pct": crash,
        "dial_exposure_on_the_seven_days_beyond_minus_4_sigma": dial_on_worst7,
        "dial_reduced_on_how_many_of_the_seven": int(sum(d["dial_exposure"] < 1.0 for d in dial_on_worst7)),
        "crash_window_days_into_crash_when_dial_first_turned_on": first_stress_in_crash,
        "note": "Ground-Truth Market: vol regimes planted (clustering + one crash), no directional predictability. [SIM] only.",
    }
    with open(os.path.join(OUT, "regimes_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)

    print(pd.DataFrame(rows).to_string(index=False))
    print("stress share %.1f%%; dial turnover %.1f units/yr; value over flat null %.2f pp CAGR; %.0f bps per unit" % (stress_share * 100, turn_dial, value_over_flat * 100, bps_per_unit))
    print(json.dumps(null, indent=1))
    print(pd.DataFrame(grid).to_string(index=False))
    print("rolling 60d vol ranges", roll_ranges)
    print(pd.DataFrame(ks).to_string(index=False))
    print("vol forecastable corr", round(corr_vol, 2), "return corr", round(corr_ret, 2), "blocks", n_blocks)
    print("dial on the seven worst days:", dial_on_worst7)
    print("crash window", crash, "dial first on at crash day", first_stress_in_crash)


if __name__ == "__main__":
    main()
