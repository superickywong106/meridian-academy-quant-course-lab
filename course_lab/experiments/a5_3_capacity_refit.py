"""A5.3 Capacity re-estimation as AUM grows: refit the impact constant and exponent from your own fills, then redo the capacity memo.

Run (about 1 minute, deterministic):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scipy python course_lab/experiments/a5_3_capacity_refit.py

SIMULATED EXTENSION 3 (labelled): the course desk (course_lab/desk) charges spread only, so it has no impact to refit. We therefore build a
SIMULATED FILLS LOG for the A1 live candidate's real order sizes: AUM grows geometrically from US$5m (day 252) to US$15m (last day) ("AUM tripled").
Each name-day order q (fraction of AUM traded * AUM) has a "measured shortfall vs arrival" in bps drawn from
        shortfall = Y_TRUE * sigma * (q / ADV)^DELTA_TRUE * 1e4 + noise,   Y_TRUE = 0.8, DELTA_TRUE = 0.6, noise ~ N(0, (0.35 * sigma * 1e4)^2) bps
(sigma, ADV exactly as i7_common.CostEngine builds them). The research stage assumed Y = 0.5 and delta = 0.5. These "true" values are ILLUSTRATIVE
choices, not measurements of any market; the point is the PROCEDURE and how wide the answer is. At most 20,000 orders are sampled (seed 3).
Fits (scipy): (a) delta fixed at 0.5, Y free (closed form); (b) Y and delta free, orders inside the validity window 0.1%-10% of ADV (R3 2.1 #3);
(c) the same but on ALL orders, to show what orders above the window do. 300 seeded bootstrap resamples give intervals.
Capacity: break-even AUM (mean net return = 0) by bisection with the general impact  Y * sigma * (participation)^delta , scenarios base / costs x2 /
participation x2 / both x2, and the I7.6 "tell number" (the smaller of three break points; band = tell/2 .. tell).
Outputs (course_lab/outputs/L3/a5/): capacity_fills_sample.csv capacity_fit.json capacity_scenarios.csv capacity_memo.csv capacity_aum_path.csv
"""
from __future__ import annotations

import os
import sys

from scipy.optimize import curve_fit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a5_common import *  # noqa: E402,F401,F403
from a5_common import _Ctx  # noqa: E402
from i7_common import CostEngine, order_stats  # noqa: E402

Y_TRUE, D_TRUE, Y0, D0 = 0.8, 0.6, 0.5, 0.5
AUM0, AUM1 = 5.0, 15.0
WINDOW = (0.001, 0.10)


def impact_series(eng, aum, y, delta, cost_mult=1.0, part_mult=1.0):
    q = part_mult * eng.traded * aum / eng.adv
    bps = y * cost_mult * eng.sigma * np.power(np.maximum(q, 0), delta) * 1e4
    return (eng.traded * bps).sum(axis=1) / 1e4


def net_mean(fills, eng, aum, y, delta, cm=1.0, pm=1.0):
    net = fills.gross - eng.spread_cost(cm) - impact_series(eng, aum, y, delta, cm, pm)
    return float(net[START:].mean() * PPY * 100)


def break_even(fills, eng, y, delta, cm=1.0, pm=1.0):
    lo, hi = 0.01, 5000.0
    if net_mean(fills, eng, lo, y, delta, cm, pm) <= 0:
        return 0.0
    for _ in range(60):
        mid = (lo * hi) ** 0.5
        if net_mean(fills, eng, mid, y, delta, cm, pm) > 0:
            lo = mid
        else:
            hi = mid
    return lo


def dollar_max(fills, eng, y, delta, cm=1.0, pm=1.0):
    grid = np.geomspace(0.5, 2000, 80)
    pnl = [a * net_mean(fills, eng, a, y, delta, cm, pm) for a in grid]
    return float(grid[int(np.argmax(pnl))])


def main():
    g = gtm.generate()
    panel = panel_from_gtm(g)
    scores = Momentum(120, 5).compute(panel)
    w = BufferedDecile(0.1, 21, 1.0, 2.0).weights(_Ctx(panel.pit), scores)
    fills = GTMExecution().run(panel, w, FactoryConfig(cost_mult=1.0))
    eng = CostEngine(g, fills.exec_w)
    T = g.r.shape[0]
    aum_t = AUM0 * (AUM1 / AUM0) ** (np.clip(np.arange(T) - START, 0, None) / (T - 1 - START))
    q_frac = eng.traded * aum_t[:, None] / eng.adv                    # order / ADV
    rng = np.random.default_rng(3)
    day, slot = np.nonzero((eng.traded > 1e-9) & (q_frac > 5e-4) & (q_frac < 0.5) & (np.arange(T)[:, None] >= START))
    pick = rng.choice(len(day), size=min(20000, len(day)), replace=False)
    day, slot = day[pick], slot[pick]
    q = q_frac[day, slot]
    sg = eng.sigma[day, slot]
    y_obs = Y_TRUE * sg * q**D_TRUE * 1e4 + rng.normal(0, 0.35 * sg * 1e4)
    df = pd.DataFrame({"day": day, "year": day // 252, "aum_musd": aum_t[day], "order_pct_adv": q * 100, "sigma_pct": sg * 100, "shortfall_bps": y_obs})

    def fit_fixed(qq, ss, yy):
        x = ss * np.sqrt(qq) * 1e4
        return float((x * yy).sum() / (x * x).sum())

    def fit_free(qq, ss, yy):
        f = lambda X, Y_, d_: Y_ * X[1] * np.power(X[0], d_) * 1e4          # noqa: E731
        p, _ = curve_fit(f, (qq, ss), yy, p0=(0.5, 0.5), bounds=([0.0, 0.2], [5.0, 1.2]))
        return float(p[0]), float(p[1])

    inw = (q >= WINDOW[0]) & (q <= WINDOW[1])
    yA = fit_fixed(q[inw], sg[inw], y_obs[inw])
    yB, dB = fit_free(q[inw], sg[inw], y_obs[inw])
    yC, dC = fit_free(q, sg, y_obs)
    bs = rng.integers(0, inw.sum(), size=(300, inw.sum()))
    qi, si, yi = q[inw], sg[inw], y_obs[inw]
    bA = [fit_fixed(qi[b], si[b], yi[b]) for b in bs]
    bB = [fit_free(qi[b], si[b], yi[b]) for b in bs[:100]]
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]      # noqa: E731
    r2 = 1 - ((y_obs[inw] - yB * sg[inw] * q[inw]**dB * 1e4) ** 2).sum() / ((y_obs[inw] - y_obs[inw].mean()) ** 2).sum()
    fit = {"n_orders": int(len(q)), "n_in_window": int(inw.sum()), "share_orders_above_10pct_adv": float((q > 0.10).mean()),
           "fit_a_delta_0.5_Y": yA, "fit_a_ci95": ci(bA), "fit_b_free_Y": yB, "fit_b_free_delta": dB, "fit_b_ci95_Y": ci([b[0] for b in bB]), "fit_b_ci95_delta": ci([b[1] for b in bB]),
           "fit_c_all_orders_Y": yC, "fit_c_all_orders_delta": dC, "r2_in_window": float(r2), "true": {"Y": Y_TRUE, "delta": D_TRUE}, "assumed": {"Y": Y0, "delta": D0}}

    # --- capacity
    rows = []
    models = {"v1_assumed_Y0.5_d0.5": (Y0, D0), "v2_refit_fixed_d0.5": (yA, 0.5), "v2_refit_free": (yB, dB)}
    scen = {"base": (1.0, 1.0), "costs_x2": (2.0, 1.0), "participation_x2": (1.0, 2.0), "both_x2": (2.0, 2.0)}
    for mn, (y, d) in models.items():
        for sn, (cm, pm) in scen.items():
            rows.append({"model": mn, "Y": y, "delta": d, "scenario": sn, "break_even_aum_musd": break_even(fills, eng, y, d, cm, pm),
                         "dollar_max_aum_musd": dollar_max(fills, eng, y, d, cm, pm)})
    sc = pd.DataFrame(rows)
    save_csv("capacity_scenarios", sc)
    st5 = order_stats(eng, 5.0)
    edge5 = 5.0 * 10.0 / st5["p95_order_pct_adv"]                          # AUM at which the 95th-percentile order reaches 10% of ADV
    memo = []
    for mn, (y, d) in models.items():
        be = lambda s_, y=y, d=d, mn=mn: float(sc[(sc.model == mn) & (sc.scenario == s_)].break_even_aum_musd.iloc[0])    # noqa: E731
        parts = {"costs_x2_break_even": be("costs_x2"), "participation_x2_at_double_Y": break_even(fills, eng, 2 * y, d, 1.0, 2.0), "window_edge_with_participation_x2": edge5 / 2}
        tell = min(parts.values())
        memo.append({"model": mn, "Y": y, "delta": d, **parts, "tell_number_musd": tell, "band_low_musd": tell / 2, "binding": min(parts, key=parts.get)})
    memo = pd.DataFrame(memo)
    save_csv("capacity_memo", memo)

    # --- the capacity number is two years old and AUM has tripled
    ap = []
    for yr in range(1, 13):
        d0, d1 = yr * 252, min((yr + 1) * 252, T)
        a = float(aum_t[d1 - 1])
        st = order_stats(eng, a)
        ap.append({"year": yr, "aum_end_musd": a, "p95_order_pct_adv": st["p95_order_pct_adv"], "share_dollars_above_10pct_adv": st["share_dollars_above_10pct_adv"],
                   "share_dollars_inside_validity_window": st["share_dollars_inside_validity_window"], "assumed_Y_cost_drag_pct": float(impact_series(eng, a, Y0, D0)[d0:d1].mean() * PPY * 100),
                   "refit_Y_cost_drag_pct": float(impact_series(eng, a, yB, dB)[d0:d1].mean() * PPY * 100)})
    ap = pd.DataFrame(ap)
    save_csv("capacity_aum_path", ap)
    save_csv("capacity_fills_sample", df.sample(2000, random_state=3).sort_values("day"))
    fit["window_edge_aum_musd_p95_10pct"] = edge5
    fit["net_sharpe_at_15m"] = {"assumed": float(sharpe(fills.gross - eng.spread_cost(1.0) - impact_series(eng, 15.0, Y0, D0))),
                                "refit_free": float(sharpe(fills.gross - eng.spread_cost(1.0) - impact_series(eng, 15.0, yB, dB)))}
    fit["fixed_clock"] = FIXED_CLOCK()
    save_json("capacity_fit", fit)
    print(json.dumps(fit, indent=1)); print(sc.round(2).to_string(index=False)); print(memo.round(2).to_string(index=False)); print(ap.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
