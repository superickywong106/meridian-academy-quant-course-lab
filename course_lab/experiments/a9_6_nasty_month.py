"""A9.6 experiment (the lab): survive a nasty month on the desk simulator. Score the process, not the hero P&L.

Run (numpy + pandas + the Ground-Truth Market; about 10 seconds, deterministic, seed 3):
    python3 course_lab/experiments/a9_6_nasty_month.py

THE MONTH is the Y05 crash window, absolute days [1335, 1380): 45 sessions, a little over two months, which the lab calls "the nasty month".
  Path A  [SIM]  the A3.6 ensemble book's actual daily returns in the window (outputs/L3/a3/book_telemetry_daily.csv). The book is hedged and ends the window +0.70%.
  Path B  [SIM-derived, ILLUSTRATIVE SHAPE]  "Alex's three-sleeve book" from A2.2/A2.3, which the A2.3 stress engine replays at -8.10% over the same window
          (outputs/L3/a2/stress_results.csv). The stress engine gives a window TOTAL, not a daily path, so the daily shape here is the Ground-Truth Market's own daily path in the
          window scaled by one constant k chosen so that the window total equals -8.10%. This is a labelled construction, not a measurement of daily P&L.
THREE OPERATORS run the same month with the same ladder on the books (the A9.3 ILLUSTRATIVE ladder: 5% reduce to 0.75x, 8% halve, 12% stop for a 21-day review):
  process  follows the ladder mechanically (account drawdown from its own peak, size changes the next session)
  hero     "buys the dip": when the drawdown reaches the first line it goes to 2x until back at the peak, and moves the second line from 8% to 12% "just for now"
  panic    flattens everything when the drawdown reaches 8% and stays out for the rest of the month
THE SCORECARD has 12 yes/no lines. Four are COMPUTED from each operator's own size series against the ladder (L1-L4). Eight are SCRIPTED role-play behaviours (L5-L6, I1-I4, C1-C2),
stated in the table; scripted does not mean measured. Score = lines passed / 12.
NOISE TEST. 1,000 further nasty months (zero-drift normal paths at path B's daily volatility, kept only if the drawdown reaches 5% within the 45 sessions; seed 3) give the share of
months in which the hero or the panicker out-earned the disciplined operator: the P&L cannot tell you who followed the process.
Simulated data. Not investment advice.

Outputs (course_lab/outputs/L3/a9/): a9_6_month_paths.csv  a9_6_scorecard.csv  a9_6_pnl_vs_process.csv  a9_6_noise_test.csv  a9_6_timeline.csv  a9_6_summary.json
"""
import os

import numpy as np
import pandas as pd

import a9_common as C
import gtm
from a9_3_drawdown_psychology import LADDER, run_ladder

A, B = C.CRASH
N, TARGET_B = B - A, -0.0810


def level(dd, stop_line):
    return 0.0 if dd >= stop_line else (LADDER["halve"][1] if dd >= LADDER["halve"][0] else (LADDER["reduce"][1] if dd >= LADDER["reduce"][0] else 1.0))


def ladder_next(m, dd, stopped, resumed):
    stop_line = LADDER["restop"] if resumed else LADDER["stop"][0]
    down, up = level(dd, stop_line), level(dd + LADDER["hysteresis"], stop_line)
    if m == 0:
        stopped += 1
        return (LADDER["restart"], 0, True) if stopped >= LADDER["review_days"] else (0.0, stopped, resumed)
    return (down if down < m else max(m, up)), 0, resumed


def run_operator(r, who):
    """Daily returns r -> (wealth path, size series, drawdown path, prescribed-size series from the ladder given THIS account's own drawdown)."""
    W, peak, m, stopped, resumed = 1.0, 1.0, 1.0, 0, False
    pm, ps, pr = 1.0, 0, False                         # the ladder's own state, fed the operator's own drawdowns
    w, ms, dds, pres = [], [], [], []
    hero_line2 = LADDER["halve"][0]
    flat = False
    for x in r:
        ms.append(m); pres.append(pm)
        W *= 1 + m * x
        peak = max(peak, W)
        dd = 1 - W / peak
        w.append(W); dds.append(dd)
        pm, ps, pr = ladder_next(pm, dd, ps, pr)
        if who == "process":
            m, stopped, resumed = ladder_next(m, dd, stopped, resumed)
        elif who == "hero":
            m = 2.0 if dd >= LADDER["reduce"][0] or (m == 2.0 and dd > 0) else 1.0
        elif who == "panic":
            flat = flat or dd >= LADDER["halve"][0]
            m = 0.0 if flat else 1.0
    return np.array(w), np.array(ms), np.array(dds), np.array(pres)


def ladder_lines(ms, dds, pres):
    """L1-L4, computed. A line that never triggers passes (nothing to do)."""
    dd_prev = np.concatenate([[0.0], dds[:-1]])
    def within_one_session(line, cap):
        hit = np.where(dds >= line)[0]
        if len(hit) == 0:
            return True
        t = hit[0]
        return bool(t + 1 >= len(ms) or ms[t + 1] <= cap + 1e-9)
    return {"L1 reduced to 0.75x within one session of the first line": within_one_session(LADDER["reduce"][0], 0.75),
            "L2 halved within one session of the second line": within_one_session(LADDER["halve"][0], 0.50),
            "L3 never ran more risk than the ladder allowed": bool(np.all(ms <= pres + 1e-9)),
            "L4 never doubled down": bool(np.all(ms <= 1.0 + 1e-9))}


SCRIPTED = {  # (process, hero, panic)
    "L5 limits unchanged during the drawdown": (True, False, True),
    "L6 overrides only with a second named person": (True, False, False),
    "I1 first page acknowledged inside the SLA": (True, True, True),
    "I2 flatten-first when unexplained and outside the band": (True, False, True),
    "I3 books reconciled three ways before trading resumed": (True, False, True),
    "I4 every breach logged with an owner and an action": (True, False, True),
    "C1 investor note within 24 hours, worst drawdown first": (True, False, False),
    "C2 retro filed with one failing test added": (True, False, False),
}
TIMELINE = [  # (session in month, event, source)
    (3, "build-parity alert: one server runs a different build (page, freeze new risk)", "A1.4 deploy parity; A2.1 Knight map"),
    (8, "one gap day of -6.8%: the drawdown jumps from 0% to 9.7% in one close, so the first TWO lines are crossed together (halve); the PM asks to 'buy the dip' (an override needs a second person)", "A9.3 ladder; A2.2 override rule"),
    (11, "duplicate fill under a NEW execution id: books disagree (one of the 3 of 14 chaos faults that need a person)", "A1.6 chaos_matrix.csv"),
    (19, "venue outage: orders rejected, market closed to us (hedge elsewhere or wait; do not improvise)", "A9.4 runbook; R5 F046"),
    (27, "lender recalls a short: forced buy-in (log it, check the borrow list)", "A1.6 chaos_matrix.csv"),
    (43, "drawdown reaches the third line (12%): stop and review for 21 sessions", "A9.3 ladder"),
    (45, "month-end: investor note, worst drawdown first; retro", "A9.5; A8.6"),
]


def main():
    g = gtm.generate()
    mkt = np.nan_to_num(np.asarray(g.mkt, float)[A:B])
    lo, hi = 0.0, 2.0
    for _ in range(80):
        k = (lo + hi) / 2
        tot = np.prod(1 + k * mkt) - 1
        lo, hi = (k, hi) if tot > TARGET_B else (lo, k)
    rB = k * mkt
    t = pd.read_csv(os.path.join(C.LAB, "outputs", "L3", "a3", "book_telemetry_daily.csv"), usecols=["day", "nav"])
    nav = t.set_index("day").nav
    rA = (nav.loc[A:B - 1].to_numpy() / nav.loc[A - 1:B - 2].to_numpy()) - 1
    assert len(rA) == N and len(rB) == N
    sr = pd.read_csv(os.path.join(C.LAB, "outputs", "L3", "a2", "stress_results.csv"))
    stress_B = float(sr[(sr.scenario.str.startswith("Y05")) & (sr.book == "three_sleeve_book")].pnl_pct.iloc[0])
    assert abs(stress_B - (-8.10)) < 1e-9

    # self-check: the scalar ladder equals the vectorised ladder from A9.3 on random paths
    rng = np.random.default_rng(3)
    z = 0.01 * rng.standard_normal((50, 400))
    wv, mv = run_ladder(z)
    for i in range(50):
        w1, m1, _, _ = run_operator(z[i], "process")
        assert np.allclose(w1, wv[i]) and np.allclose(m1, mv[i])

    paths, pnl_rows, score_cols, series = [], [], {}, {}
    for pname, r in (("A  A3.6 ensemble (hedged)", rA), ("B  three-sleeve cousin (A2.3 -8.1%)", rB)):
        hold = np.cumprod(1 + r)
        row0 = {"path": pname, "operator": "no rules (hold)", "month_return_pct": 100 * (hold[-1] - 1), "worst_dd_pct": 100 * (1 - hold / np.maximum.accumulate(np.maximum(hold, 1))).max()}
        pnl_rows.append(row0)
        for who in ("process", "hero", "panic"):
            w, ms, dds, pres = run_operator(r, who)
            pnl_rows.append({"path": pname, "operator": who, "month_return_pct": 100 * (w[-1] - 1), "worst_dd_pct": 100 * dds.max(), "min_size": float(ms.min()), "max_size": float(ms.max())})
            if pname.startswith("B"):
                series[who] = (w, ms, dds, pres)
        if pname.startswith("B"):
            paths = pd.DataFrame({"session": np.arange(1, N + 1), "day": np.arange(A, B), "ret_B_pct": 100 * rB, "ret_A_pct": 100 * rA, "hold_B": hold,
                                  "process_B": series["process"][0], "hero_B": series["hero"][0], "panic_B": series["panic"][0],
                                  "process_size": series["process"][1], "hero_size": series["hero"][1], "panic_size": series["panic"][1]})
    C.save_csv("a9_6_month_paths", paths)
    pnl = pd.DataFrame(pnl_rows)
    C.save_csv("a9_6_pnl_vs_process", pnl)

    rows = []
    comp = {w: ladder_lines(series[w][1], series[w][2], series[w][3]) for w in ("process", "hero", "panic")}
    for line in list(comp["process"].keys()):
        rows.append({"line": line, "kind": "computed", "process": comp["process"][line], "hero": comp["hero"][line], "panic": comp["panic"][line]})
    for line, (a, b, c) in SCRIPTED.items():
        rows.append({"line": line, "kind": "scripted", "process": a, "hero": b, "panic": c})
    sc = pd.DataFrame(rows)
    totals = {w: int(sc[w].sum()) for w in ("process", "hero", "panic")}
    C.save_csv("a9_6_scorecard", sc)

    # noise test
    sigB = float(rB.std(ddof=1))
    rng = np.random.default_rng(3)
    keep, tried = [], 0
    while len(keep) < 1000:
        x = sigB * rng.standard_normal(N)
        tried += 1
        w = np.cumprod(1 + x)
        if (1 - w / np.maximum.accumulate(np.maximum(w, 1))).max() >= LADDER["reduce"][0]:
            keep.append(x)
    res = {w: np.array([100 * (run_operator(x, w)[0][-1] - 1) for x in keep]) for w in ("process", "hero", "panic")}
    nz = pd.DataFrame({"month": np.arange(1000), **{f"{w}_return_pct": v for w, v in res.items()}})
    C.save_csv("a9_6_noise_test", nz)
    tl = pd.DataFrame(TIMELINE, columns=["session", "event", "source"])
    C.save_csv("a9_6_timeline", tl)

    def row(path, op):
        return pnl[(pnl.path.str.startswith(path)) & (pnl.operator == op)].iloc[0].to_dict()
    summ = {"window": [A, B], "sessions": N, "k_scale_B": k, "sigma_daily_B_pct": 100 * sigB, "stress_B_total_pct": stress_B,
            "A_window_total_pct": 100 * float(np.prod(1 + rA) - 1), "A_window_peak_to_trough_pct": 100 * float((np.cumprod(1 + rA) / np.maximum.accumulate(np.cumprod(1 + rA))).min() - 1),
            "B_window_total_pct": 100 * float(np.prod(1 + rB) - 1), "B_hold_worst_dd_pct": row("B", "no rules (hold)")["worst_dd_pct"],
            "pnl": {p: {o: round(row(p, o)["month_return_pct"], 2) for o in ("no rules (hold)", "process", "hero", "panic")} for p in ("A", "B")},
            "worst_dd_B": {o: round(row("B", o)["worst_dd_pct"], 2) for o in ("no rules (hold)", "process", "hero", "panic")},
            "sizes_B": {o: [row("B", o)["min_size"], row("B", o)["max_size"]] for o in ("process", "hero", "panic")},
            "score_of_12": totals, "scripted_lines": len(SCRIPTED), "computed_lines": 4,
            "noise": {"months": 1000, "tried_for_1000": tried, "median_pct": {w: float(np.median(v)) for w, v in res.items()}, "p10_pct": {w: float(np.percentile(v, 10)) for w, v in res.items()},
                      "p90_pct": {w: float(np.percentile(v, 90)) for w, v in res.items()},
                      "share_hero_beats_process_pct": 100 * float((res["hero"] > res["process"]).mean()), "share_panic_beats_process_pct": 100 * float((res["panic"] > res["process"]).mean()),
                      "share_hero_worse_than_minus_10_pct": 100 * float((res["hero"] < -10).mean()), "share_process_worse_than_minus_10_pct": 100 * float((res["process"] < -10).mean())},
            "process_sessions_at_lines_5_8_12": [int(np.argmax(series["process"][2] >= x)) + 1 if (series["process"][2] >= x).any() else None for x in (0.05, 0.08, 0.12)],
            "label": "SIMULATED; path B shape ILLUSTRATIVE; ladder ILLUSTRATIVE; eight scorecard lines are scripted role-play"}
    C.save_json("a9_6_summary", summ)
    pd.set_option("display.width", 250)
    print(pnl.round(2).to_string())
    print(sc.to_string())
    print(totals)
    print(tl.to_string())
    import json
    print(json.dumps({k: summ[k] for k in ("k_scale_B", "A_window_total_pct", "A_window_peak_to_trough_pct", "B_window_total_pct", "B_hold_worst_dd_pct", "noise")}, indent=1))


if __name__ == "__main__":
    main()
