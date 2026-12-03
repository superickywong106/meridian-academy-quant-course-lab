"""A1.6: a chaos-monkey week on a (simulated) paper account, with the faults injected one at a time and then all together.

Run:   python3 course_lab/experiments/a1_chaos_week.py        (numpy + pandas, about 2 minutes)

The week: Mon 21 Dec to Fri 25 Dec 2026 on the US calendar (R6 section 2.1, [V-search]): Thursday 24 Dec closes at 13:00, Friday 25 Dec
is a holiday. The two weeks 14-25 Dec are replayed; Ground-Truth days 143-151 stand in for the 9 sessions (ILLUSTRATIVE mapping:
the market has no real dates). The book is the Course 2 momentum book (rebalance every 21 days, exit buffer 1.0) built IN THIRDS on
Mon/Tue/Wed (a small-live ramp), on a simulated US$2m paper account, children sliced over the session (6 per order).

Part 1, the matrix: each fault alone, twice. DESK = every control on (state machine dedupe, sequence-gap replay, end-of-day
reconciliation with broker-first resync, pre-flight clock check, stale-quote gate, calendar-aware scheduler). NAIVE = every control off.
For each fault we record who noticed it (state machine, sequence gap, reconciliation, another control) and the damage left at the
end of the week in each version: BOOK ERROR (shares where our books differ from the broker's) and EXPOSURE ERROR (shares where the
broker's positions differ from the book's targets, as a share of target gross).
Part 2, the week: all faults at once, DESK versus NAIVE, day by day.

Outputs (course_lab/outputs/L3/a1/): chaos_matrix.csv, chaos_week_days.csv, chaos_week.json.
ILLUSTRATIVE fault sizes: probabilities and windows are chosen to bite, not measured. "kill -9" restarts the OMS broker-first.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from a1_common import gtm, save_csv, save_json
from desk import (US, DayMap, DeskRunner, FaultPlan, LiveBook, Outage, RejectWindow, RunConfig, SimConfig, SimMarket, StaleWindow, stale_quote,
                  summarize)

NY = ZoneInfo("America/New_York")
MON, TUE, WED, THU, FRI = (date(2026, 12, d) for d in (21, 22, 23, 24, 25))
EQUITY = 2_000_000.0


def at(d, hhmm):
    h, m = map(int, hhmm.split(":"))
    return datetime.combine(d, time(h, m), tzinfo=NY).astimezone(timezone.utc)


def world():
    g = gtm.generate()
    market = SimMarket(g)
    dm = DayMap.from_calendar(US, date(2026, 12, 14), 9, first_day=143)
    dates = [dm.session(d).date for d in dm.days()] + [FRI]
    return market, dm, dates, LiveBook(market, ramp=(1 / 3, 2 / 3, 1.0))


ALL_CONTROLS = ("dedupe", "replay_gaps", "auto_resync", "preflight", "stale_gate", "catch_up_wave", "calendar", "broker_first_restart")


def run(world_, faults, off=(), seed=7, **over):
    """Run the week with every control on, except the ones named in `off`."""
    market, dm, dates, book = world_
    off = set(ALL_CONTROLS) if off == "all" else set(off)
    assert off <= set(ALL_CONTROLS), off
    cfg = dict(equity=EQUITY, n_slices=6, seed=seed, keep_orders=True, top_up="calendar", use_quotes=True, gate_checks=[stale_quote(120.0)])
    if "dedupe" in off:
        cfg["dedupe"] = False
    if "replay_gaps" in off:
        cfg["replay_gaps"] = False
    if "auto_resync" in off:
        cfg["auto_resync"] = False
    if "preflight" in off:
        cfg["preflight_clock_check"] = False
    if "stale_gate" in off:
        cfg.update(gate_checks=[], use_quotes=False)
    if "catch_up_wave" in off:
        cfg["top_up"] = None
    if "calendar" in off:
        cfg.update(top_up="fixed", naive_scheduler=True)
    if "broker_first_restart" in off:
        cfg["restart_mode"] = "empty"
    cfg.update(over)
    r = DeskRunner(market, dm, book.fresh(), RunConfig(**cfg), SimConfig(), faults)
    r.run(dates=dates)
    return r


FULL_BOOK = [1]          # gross shares of the fully built book (set from the clean run): exposure errors are shares of THIS, never of a collapsed target


def damage(r: DeskRunner) -> dict:
    """End-of-week damage: book error (OMS vs broker) and exposure error (broker positions vs the full book's targets, as % of the full book's gross)."""
    b = r.broker.pos
    syms = set(r.oms.positions) | set(b)
    book_err = sum(abs(r.oms.positions.get(s, 0) - b.get(s, 0)) for s in syms)
    tgt = r.book.targets
    syms2 = set(tgt) | set(b)
    exp_err = sum(abs(tgt.get(s, 0) - b.get(s, 0)) for s in syms2)
    full = FULL_BOOK[0]
    peak = max((100.0 * l.exposure_err_shares / full for l in r.logs), default=0.0)
    return {"book_error_shares": int(book_err), "exposure_error_pct": round(100.0 * exp_err / full, 2), "peak_exposure_error_pct": round(peak, 2),
            "end_gross_pct_of_full_book": round(100.0 * sum(abs(v) for v in b.values()) / full, 1)}


def signals(r: DeskRunner) -> dict:
    logs = r.logs
    s = summarize(logs)
    sm = s.get("note_DUP_SEQ", 0) + s.get("note_DUP_EXEC", 0) + s.get("note_DUP_REJECT_IGNORED", 0) + s.get("anomaly_OVERFILL", 0) + s.get("anomaly_ORPHAN_FILL", 0)
    over_sent = sum(1 for l in logs if l.intended_shares and l.accepted_shares > 1.02 * l.intended_shares)
    return {"state_machine": int(sm), "seq_gap_days": sum(1 for l in logs if l.gaps_found or l.gaps_unresolved), "recon_break_days": s.get("break_days", 0),
            "halted_days": sum(1 for l in logs if l.halted), "gate_refusals": sum(s.get(k, 0) for k in s if k.startswith("refused_")),
            "market_closed_rejects": s.get("reject_MARKET_CLOSED", 0), "other_rejects": sum(v for k, v in s.items() if k.startswith("reject_") and k != "reject_MARKET_CLOSED"),
            "sent_over_intended_days": over_sent, "accepted_shares": s["accepted_shares"], "intended_shares": s["intended_shares"]}


def faults_catalogue(w):
    clean = run(w, None)
    short = min(clean.broker.pos, key=clean.broker.pos.get)             # the biggest short in the book: the recall victim
    skew = dict(skew_by_date={WED: timedelta(minutes=95)})
    return short, {
        "clean": dict(plan=lambda: FaultPlan(), off=[]),
        "duplicate_fill_same_exec_id": dict(plan=lambda: FaultPlan(p_dup_fill=0.3), off=["dedupe"]),
        "duplicate_fill_new_exec_id": dict(plan=lambda: FaultPlan(p_dup_new_exec=0.05), off=["auto_resync"]),
        "out_of_order_reports": dict(plan=lambda: FaultPlan(p_reorder=0.3), off=["dedupe"]),
        "lost_ack_same_id_retry": dict(plan=lambda: FaultPlan(p_ack_lost=0.05), off=["replay_gaps", "dedupe"]),
        "lost_ack_new_id_retry_BUG": dict(plan=lambda: FaultPlan(p_ack_lost=0.05), off=[], over=dict(new_id_on_retry=True)),
        "disconnect_with_replay": dict(plan=lambda: FaultPlan(outages=[Outage(at(MON, "10:36"), at(MON, "10:56"), replay=True)]), off=["replay_gaps"]),
        "disconnect_lossy_seq_gap": dict(plan=lambda: FaultPlan(outages=[Outage(at(MON, "10:36"), at(MON, "10:56"), replay=False, visible_gap=True)]), off=["auto_resync"]),
        "disconnect_lossy_silent": dict(plan=lambda: FaultPlan(outages=[Outage(at(MON, "10:36"), at(MON, "10:56"), replay=False, visible_gap=False)]), off=["auto_resync"]),
        "reject_storm_4h": dict(plan=lambda: FaultPlan(reject_windows=[RejectWindow(at(TUE, "09:15"), at(TUE, "13:30"))]), off=["catch_up_wave"]),
        "stale_price_3h": dict(plan=lambda: FaultPlan(stale_windows=[StaleWindow(at(TUE, "11:00"), at(TUE, "14:00"))]), off=["stale_gate"]),
        "clock_skew_95min": dict(plan=lambda: FaultPlan(), off=["preflight"], over=skew),
        "kill_minus_9_at_10_31": dict(plan=lambda: FaultPlan(), off=["broker_first_restart", "auto_resync"], over=dict(restarts=[at(MON, "10:31")])),
        "short_recall_buy_in": dict(plan=lambda: FaultPlan(recalls=[(at(TUE, "11:00"), short)]), off=["auto_resync"]),
        "half_day_and_holiday": dict(plan=lambda: FaultPlan(reject_windows=[RejectWindow(at(THU, "09:15"), at(THU, "11:00"))]), off=["calendar"], over=skew),
    }


def main():
    w = world()
    short, cat = faults_catalogue(w)
    FULL_BOOK[0] = sum(abs(q) for q in run(w, None).book.targets.values())
    rows = []
    for name, spec in cat.items():
        over = spec.get("over", {})
        d = run(w, spec["plan"](), (), **over)
        n = run(w, spec["plan"](), spec["off"], **over)
        sd, sn = signals(d), signals(n)
        dd, dn = damage(d), damage(n)
        st = d.broker.stats
        injected = (st["dup_fills_sent"] + st["dup_new_exec_sent"] + st["msgs_lost"] + st["acks_lost"] + st["reordered"] + st["recalls"]
                    + st["rejects_SESSION_BLOCKED"] + sd["halted_days"] + (1 if name.startswith("disconnect") else 0))
        rows.append({"fault": name, "control_removed_in_naive": "+".join(spec["off"]) or "none", "injected_events": int(injected),
                     "state_machine_flags": sd["state_machine"], "seq_gap_days": sd["seq_gap_days"], "recon_break_days": sd["recon_break_days"],
                     "halted_days": sd["halted_days"], "gate_refusals": sd["gate_refusals"], "sent_over_intended_days": sd["sent_over_intended_days"],
                     "naive_recon_break_days": sn["recon_break_days"], "naive_book_error_shares": dn["book_error_shares"], "naive_end_gross_pct_of_full_book": dn["end_gross_pct_of_full_book"], "naive_peak_exposure_error_pct": dn["peak_exposure_error_pct"], "naive_end_exposure_error_pct": dn["exposure_error_pct"],
                     "desk_book_error_shares": dd["book_error_shares"], "desk_end_gross_pct_of_full_book": dd["end_gross_pct_of_full_book"], "desk_peak_exposure_error_pct": dd["peak_exposure_error_pct"], "desk_end_exposure_error_pct": dd["exposure_error_pct"],
                     "naive_market_closed_rejects": sn["market_closed_rejects"], "desk_market_closed_rejects": sd["market_closed_rejects"],
                     "desk_recovered_without_manual_action": dd["book_error_shares"] == 0 and dd["exposure_error_pct"] < 1.0 and sd["sent_over_intended_days"] == 0})
    mx = pd.DataFrame(rows)
    save_csv("chaos_matrix", mx)

    # Part 2: everything at once. DESK = every control on. NAIVE = every control off.
    allf = lambda: FaultPlan(outages=[Outage(at(MON, "10:36"), at(MON, "10:56"), replay=False, visible_gap=True)],           # noqa: E731
                             reject_windows=[RejectWindow(at(TUE, "09:15"), at(TUE, "13:30")), RejectWindow(at(THU, "09:15"), at(THU, "11:00"))],
                             stale_windows=[StaleWindow(at(TUE, "11:00"), at(TUE, "14:00"))], recalls=[(at(TUE, "11:00"), short)],
                             p_dup_fill=0.15, p_dup_new_exec=0.02, p_reorder=0.2, p_ack_lost=0.02)
    over = dict(skew_by_date={WED: timedelta(minutes=95)}, restarts=[at(TUE, "14:05")])
    desk, naive = run(w, allf(), (), **over), run(w, allf(), "all", **over)
    days = []
    for label, r in (("desk", desk), ("naive", naive)):
        for l in r.logs:
            days.append({"desk": label, "date": l.date.isoformat(), "intended_shares": l.intended_shares, "accepted_shares": l.accepted_shares, "fill_shares": l.fill_shares,
                         "rejects": sum(l.rejects.values()), "reject_reasons": dict(l.rejects), "gate_refusals": sum(l.refused.values()), "halted": l.halted,
                         "recon_breaks": sum(l.breaks.values()), "break_kinds": dict(l.breaks), "adjustments": l.adjustments, "reconnects": l.reconnects,
                         "restarts": l.restarts, "dup_ignored": l.notes["DUP_SEQ"] + l.notes["DUP_EXEC"], "fill_before_ack": l.notes["FILL_BEFORE_ACK"],
                         "exposure_error_pct": round(100.0 * l.exposure_err_shares / FULL_BOOK[0], 2), "ghost_day": bool(l.notes["GHOST_DAY"])})
    save_csv("chaos_week_days", pd.DataFrame(days))
    clean = run(w, None)
    mon = {l.date: l for l in clean.logs}[MON]
    res = {"clean_monday": {"children": mon.children, "fill_before_ack": mon.notes["FILL_BEFORE_ACK"], "late_ack": mon.notes["LATE_ACK"], "intended_shares": mon.intended_shares,
                            "fill_shares": mon.fill_shares},
           "desk": {**signals(desk), **damage(desk), "broker_stats": dict(desk.broker.stats), "adjustments_logged": len(desk.oms.adjustments)},
           "naive": {**signals(naive), **damage(naive), "broker_stats": dict(naive.broker.stats)},
           "recall_victim": short, "equity": EQUITY, "sessions": 9, "week": "2026-12-21..25",
           "matrix_recovered": int(mx[mx.fault != "clean"].desk_recovered_without_manual_action.sum()), "matrix_faults": int((mx.fault != "clean").sum())}
    save_json("chaos_week", res)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(mx.drop(columns=["control_removed_in_naive"]).to_string(index=False))
    print(pd.DataFrame(days)[["desk", "date", "intended_shares", "accepted_shares", "fill_shares", "rejects", "gate_refusals", "halted", "recon_breaks", "adjustments", "restarts", "exposure_error_pct", "ghost_day"]].to_string(index=False))
    print(res["clean_monday"], res["desk"], res["naive"], sep="\n")


if __name__ == "__main__":
    main()
