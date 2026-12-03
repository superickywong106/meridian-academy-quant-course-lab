"""A2.2 experiment: a limit book built by rule from the calm years, replayed through the Y05 crash, snapshot by snapshot.

Run (numpy + pandas + PyYAML, about 5 s):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with pyyaml python course_lab/experiments/a2_2_limits.py

The book: Alex's three-sleeve book (momentum / trend / market, equal capital, as in Course 1 E8.5). The momentum sleeve HOLDS SHARE COUNTS between its
21-day rebalances (the desk's LiveBook), so its weights drift; trend and market are re-based daily. Exposures are measured at 8 snapshots a day
(09:30, 10:30, 11:30, 12:30, 13:30, 14:07, 15:00, 16:00) on a straight-line open-to-close path: ILLUSTRATIVE, the same assumption as desk.SimBroker.
Limit levels are set by RULE from Y01-Y04 only (riskdesk.limits.build_limit_book): exposures 1.25x / 1.5x / 2x of their p99, losses -2 / -3 / -4 sigma of
their own daily return. Then Y05 is replayed twice: open loop (breaches are only logged) and closed loop (a strategy red flattens that sleeve at the
next open and it stays flat; a book red flattens the book).

Outputs (course_lab/outputs/L3/a2/):
  limit_book_v1.yaml            the limit book, signed and dated, as data
  limits_summary.json           calibration, breach counts by severity and metric, first trips, closed-loop vs open-loop, alert budget in calm years
  limits_breach_log.csv         every breach in the Y05 replay (closed loop): metric, subject, opened, cleared, peak, max severity
  limits_heatmap_sector_long.csv  sector net exposure as a share of its YELLOW line, worst snapshot of each day, 10 days before the crash to the crash end
  limits_events.csv             every severity change in the closed-loop replay, with the action it triggered
"""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import yaml

import a2_common as C
from riskdesk.limits import SNAPSHOTS, IntradayBook, LimitBook, LimitEngine, build_limit_book
from riskdesk.world import get_world

BASE = datetime(2030, 1, 1, tzinfo=timezone.utc)          # labels only: the GTM has no real dates
SECTORS = [f"sector_{s}" for s in range(10)]


def ts_of(d: int, k: int) -> datetime:
    h, m = SNAPSHOTS[k]
    return BASE + timedelta(days=d, hours=h, minutes=m)


def main():
    w = get_world()
    tb = w.three_sleeve()
    ib = IntradayBook(w, tb["sleeves"], tb["cap"], every={"momentum": 21})
    alive_all = {k: True for k in ib.names}
    snaps = {d: ib.snapshot(d, alive_all) for d in range(C.CALIBRATION[0], C.Y05[1])}
    cal = range(*C.CALIBRATION)
    p99 = {m: float(np.percentile(np.concatenate([snaps[d][m] for d in cal]), 99)) for m in ("gross", "net_abs", "sector_net_abs_max", "name_abs_max")}
    sig = {("book", ""): float(np.std([snaps[d]["book_ret"][-1] for d in cal], ddof=1))}
    for k in ib.names:
        sig[("strategy", k)] = float(np.std([snaps[d]["ret_" + k][-1] for d in cal], ddof=1))
    runaway = C.load_json("runaway_summary")
    healthy_rate = runaway["limits"]["healthy"]["peak_orders_per_s"]
    roster = {"risk_officer": "on-call risk officer (a named person each week)", "pm": "portfolio manager"}
    # loss lines are RISK APPETITE, written in NAV before anyone looks at a chart: the book may lose 2% / 3% / 4% of NAV in a day before each action;
    # a sleeve may lose 1% / 1.5% / 2% of NAV (its contribution). The calm years then price those lines in false alarms.
    loss_lines = {("book", ""): (-0.02, -0.03, -0.04), ("strategy", "momentum"): (-0.01, -0.015, -0.02),
                  ("strategy", "trend"): (-0.01, -0.015, -0.02), ("strategy", "market"): (-0.01, -0.015, -0.02)}
    doc = build_limit_book(p99, loss_lines, "Alex (risk owner, fictional composite)", "2030-01-01", roster)
    doc["limits"].append({"metric": "msg_rate", "scope": "gate", "subject": "", "direction": "above", "unit": "orders per second at the gate",
                          "yellow": 2 * healthy_rate, "orange": 3 * healthy_rate, "red": 4 * healthy_rate})
    C.save_text("limit_book_v1.yaml", f"# limit book v1: exposure lines by RULE from Y01-Y04 (1.25/1.5/2 x p99); loss lines are risk appetite in NAV (book -2/-3/-4%, sleeve contribution -1/-1.5/-2%); msg rate 2/3/4 x the healthy A2.1 day\n"
                + yaml.safe_dump(doc, sort_keys=False))
    book = LimitBook(doc)
    assert book.problems() == [], book.problems()

    def run(closed_loop: bool, book_kill: bool = True):
        pending = {"kill_book": False}
        alive = {k: True for k in ib.names}
        flat_from = {}                                   # sleeve -> first day it is flat
        eng_events = []

        def executor(spec, sev, ts):
            if sev == "red":
                d = int(ts.timestamp() // 86400 - BASE.timestamp() // 86400)
                if spec.scope == "strategy":
                    flat_from.setdefault(spec.subject, d + 1)
                elif spec.scope == "book" and book_kill:
                    pending["kill_book"] = True
                    for k in ib.names:
                        flat_from.setdefault(k, d + 1)

        eng = LimitEngine(book, executor if closed_loop else None)
        rows, rets = [], []
        for d in range(*C.Y05):
            for k in ib.names:
                alive[k] = not (k in flat_from and d >= flat_from[k])
            s = ib.snapshot(d, alive)
            for i in range(len(SNAPSHOTS)):
                vals = {("book", "", "gross"): s["gross"][i], ("book", "", "net_abs"): s["net_abs"][i],
                        ("book", "", "sector_net_abs_max"): s["sector_net_abs_max"][i], ("book", "", "name_abs_max"): s["name_abs_max"][i],
                        ("book", "", "daily_loss"): s["book_ret"][i]}
                for k in ib.names:
                    if alive[k]:
                        vals[("strategy", k, "daily_loss")] = ib.cap[k] * s["ret_" + k][i]
                ev = eng.evaluate(ts_of(d, i), vals)
                for e in ev:
                    eng_events.append((d, i, e))
            rets.append(s["book_ret"][-1])
            rows.append(s)
        return eng, rows, np.array(rets), flat_from, eng_events

    def summarize(rets):
        wealth = np.cumprod(1 + rets)
        peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
        crash = rets[C.CRASH[0] - C.Y05[0]: C.CRASH[1] - C.Y05[0]]
        return {"year_return_pct": round((wealth[-1] - 1) * 100, 2), "max_drawdown_pct": round(float((wealth / peak - 1).min()) * 100, 2),
                "crash_window_return_pct": round((np.prod(1 + crash) - 1) * 100, 2), "worst_day_pct": round(float(rets.min()) * 100, 2)}

    eng_o, rows_o, rets_o, _, ev_o = run(False)
    eng_c, rows_c, rets_c, flat_from, ev_c = run(True)
    eng_s, rows_s, rets_s, flat_s, ev_s = run(True, book_kill=False)
    by_sev = lambda ev: {s: sum(1 for _, _, e in ev if e.kind in ("OPEN", "ESCALATE") and e.severity == s) for s in ("yellow", "orange", "red")}   # noqa: E731
    by_metric = {}
    for _, _, e in ev_o:
        if e.kind in ("OPEN", "ESCALATE"):
            key = f"{e.key[0]}.{e.key[1] or 'book'}.{e.key[2]}" if e.key[1] else f"{e.key[0]}.{e.key[2]}"
            by_metric.setdefault(key, {"yellow": 0, "orange": 0, "red": 0})[e.severity] += 1
    first = {}
    for d, i, e in ev_o:
        if e.kind in ("OPEN", "ESCALATE"):
            first.setdefault(e.severity, {"metric": ".".join(x for x in e.key if x), "day_in_Y05": d - C.Y05[0], "time": "%02d:%02d" % SNAPSHOTS[i], "value": round(e.value, 4)})
    # calm-years alert budget: the same engine over Y01-Y04 (no kills)
    eng_cal = LimitEngine(book)
    for d in range(*C.CALIBRATION):
        s = snaps[d]
        for i in range(len(SNAPSHOTS)):
            vals = {("book", "", m): s[m][i] for m in ("gross", "net_abs", "sector_net_abs_max", "name_abs_max")}
            vals[("book", "", "daily_loss")] = s["book_ret"][i]
            for k in ib.names:
                vals[("strategy", k, "daily_loss")] = ib.cap[k] * s["ret_" + k][i]
            eng_cal.evaluate(ts_of(d, i), vals)
    cal_counts = {s: sum(1 for e in eng_cal.events if e.kind in ("OPEN", "ESCALATE") and e.severity == s) for s in ("yellow", "orange", "red")}
    cal_incident_days = {s: len({(e.ts - BASE).days for e in eng_cal.events if e.kind in ("OPEN", "ESCALATE") and e.severity == s}) for s in ("yellow", "orange", "red")}
    y5_incident_days = {s: len({d for d, _, e in ev_o if e.kind in ("OPEN", "ESCALATE") and e.severity == s}) for s in ("yellow", "orange", "red")}
    sector_events = []
    for d, i, e in ev_o:
        if e.key[2] == "sector_net_abs_max" and e.kind in ("OPEN", "ESCALATE"):
            sector_events.append({"day_in_Y05": d - C.Y05[0], "time": "%02d:%02d" % SNAPSHOTS[i], "sector": int(np.abs(rows_o[d - C.Y05[0]]["_sector"][i]).argmax()), "value": round(e.value, 4), "line": e.line})
    # breach log, events, heatmap
    bl = pd.DataFrame(eng_c.breach_log)
    if len(bl):
        bl["opened_day"] = [(t - BASE).days - C.Y05[0] for t in bl["opened"]]
        bl["opened_time"] = [t.strftime("%H:%M") for t in bl["opened"]]
        bl["cleared_day"] = [(t - BASE).days - C.Y05[0] for t in bl["cleared"]]
        bl = bl.drop(columns=["opened", "cleared"])
    C.save_csv("limits_breach_log", bl)
    acts = {(a["ts"], a["key"], a["severity"]): a for a in eng_c.actions_taken}
    ev_rows = []
    for d, i, e in ev_c:
        a = acts.get((e.ts, e.key, e.severity)) if e.kind in ("OPEN", "ESCALATE") else None
        ev_rows.append({"day_in_Y05": d - C.Y05[0], "time": "%02d:%02d" % SNAPSHOTS[i], "metric": ".".join(x for x in e.key if x), "kind": e.kind, "severity": e.severity,
                        "value": round(e.value, 5), "line": e.line, "owner": a["owner"] if a else "", "action": a["do"] if a else "", "executed": a["executed"] if a else ""})
    C.save_csv("limits_events", pd.DataFrame(ev_rows))
    yellow_line = book.by_key[("book", "", "sector_net_abs_max")].yellow
    hm = []
    for bkt in range(0, 252, 5):
        days = [d for d in range(C.Y05[0] + bkt, min(C.Y05[0] + bkt + 5, C.Y05[1]))]
        sec = np.max([np.abs(rows_o[d - C.Y05[0]]["_sector"]).max(axis=0) for d in days], axis=0)
        for s_ in range(10):
            hm.append({"week5_start_day": bkt, "sector": SECTORS[s_], "utilisation_of_yellow": round(float(sec[s_] / yellow_line), 3)})
    C.save_csv("limits_heatmap_sector_long", pd.DataFrame(hm))
    hm_df = pd.DataFrame(hm)
    worst = hm_df.loc[hm_df["utilisation_of_yellow"].idxmax()]
    worst = {"day_offset": int(worst["week5_start_day"]), "sector": worst["sector"], "utilisation_of_yellow": float(worst["utilisation_of_yellow"])}
    summary = {
        "label": "SIMULATED; intraday path is a straight line from open to close (ILLUSTRATIVE)",
        "book": "three sleeves, equal capital: momentum (120/5 decile long-short, share counts held 21 days), trend (200-day time-series momentum, long-only), market (equal weight, long-only)",
        "calibration_years": "Y01-Y04 (indices 252-1259), replay year Y05 (1260-1511), crash 1335-1379",
        "loss_lines_risk_appetite_nav": {f"{a}.{b or 'book'}": list(v) for (a, b), v in loss_lines.items()},
        "p99_exposures_calibration": p99, "daily_sigma_calibration": {f"{a}.{b or 'book'}": v for (a, b), v in sig.items()}, "loss_line_in_sigma_book": [round(x / sig[("book", "")], 2) for x in loss_lines[("book", "")]],
        "limit_book_digest": book.digest, "limits": doc["limits"],
        "snapshots_per_day": len(SNAPSHOTS),
        "open_loop": {"events_by_severity": by_sev(ev_o), "by_metric": by_metric, "first_trips": first, "book_year": summarize(rets_o)},
        "closed_loop": {"events_by_severity": by_sev(ev_c), "sleeves_flat_from_day_in_Y05": {k: int(v - C.Y05[0]) for k, v in flat_from.items()},
                        "book_year": summarize(rets_c), "actions_executed": sum(1 for a in eng_c.actions_taken if a["executed"]), "breaches_logged": len(eng_c.breach_log)},
        "grind_before_first_red": {"crash_starts_day_in_Y05": C.CRASH[0] - C.Y05[0], "first_red_day_in_Y05": first["red"]["day_in_Y05"],
                                   "book_return_over_the_days_between_pct": round((np.prod(1 + rets_o[C.CRASH[0] - C.Y05[0]: first["red"]["day_in_Y05"]]) - 1) * 100, 2),
                                   "red_day_book_return_pct": round(float(rets_o[first["red"]["day_in_Y05"]]) * 100, 2),
                                   "loss_already_booked_at_the_0930_snapshot_pct": first["red"]["value"] * 100},
        "closed_loop_strategy_kills_only": {"sleeves_flat_from_day_in_Y05": {k: int(v - C.Y05[0]) for k, v in flat_s.items()}, "book_year": summarize(rets_s),
                                            "events_by_severity": by_sev(ev_s)},
        "calm_years_Y01_Y04_events": cal_counts, "calm_years_incident_days": cal_incident_days, "calm_years_red_and_orange_day_indexes": sorted({(e.ts - BASE).days for e in eng_cal.events if e.kind in ("OPEN", "ESCALATE") and e.severity in ("orange", "red")}), "Y05_open_loop_incident_days": y5_incident_days, "sector_yellow_events": sector_events, "calm_years_alerts_per_year": {s: round(v / 4, 2) for s, v in cal_counts.items()},
        "sleeve_crash_window_return_pct_open_loop": {k: round(float(np.prod(1 + np.array([rows_o[d - C.Y05[0]]["ret_" + k][-1] for d in range(*C.CRASH)])) - 1) * 100, 2) for k in ib.names},
        "heatmap_worst_cell_5day_bucket": worst, "crash_starts_day_in_Y05": C.CRASH[0] - C.Y05[0],
        "exposure_limits_tripped_in_Y05": {m: any(k.endswith(m) for k in by_metric) for m in ("gross", "net_abs", "sector_net_abs_max", "name_abs_max")},
    }
    C.save_json("limits_summary", summary)
    print("p99:", {k: round(v, 4) for k, v in p99.items()}, "sigma:", {k: round(v, 5) for k, v in summary["daily_sigma_calibration"].items()})
    print("lines:"); [print("  ", s["scope"], s.get("subject", ""), s["metric"], s["yellow"], s["orange"], s["red"]) for s in doc["limits"]]
    print("calm years events:", cal_counts, "per year:", summary["calm_years_alerts_per_year"])
    print("open loop :", summary["open_loop"]["events_by_severity"], summary["open_loop"]["book_year"])
    print("by metric :", by_metric)
    print("first trips:", first)
    print("closed loop:", summary["closed_loop"])
    print("strategy kills only:", summary["closed_loop_strategy_kills_only"])
    print("grind:", summary["grind_before_first_red"])
    print("crash window by sleeve (open loop):", summary["sleeve_crash_window_return_pct_open_loop"])
    print("incident days: calm", cal_incident_days, "Y05", y5_incident_days, "| sector events", sector_events)
    print("heatmap worst:", summary["heatmap_worst_cell_5day_bucket"], "| exposure limits tripped in Y05:", summary["exposure_limits_tripped_in_Y05"])


if __name__ == "__main__":
    main()
