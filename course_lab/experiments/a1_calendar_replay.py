"""A1.5: replay two weeks (Mon 14 Dec to Fri 25 Dec 2026) across an HK half day and a US early close; list which jobs fire at the wrong time.

Run:   python3 course_lab/experiments/a1_calendar_replay.py        (numpy + pandas, about 10 seconds)

Calendars come from course_lab/desk/calendars.py (data: research/quant/R6). The window contains, on the US side, an early close on
Thu 24 Dec (13:00) and a holiday on Fri 25 Dec (R6 section 2.1, [V-search]: FACT-TBC); on the HK side a half day on Thu 24 Dec (12:00 close; the
2026 circular calls it a non-settlement day, R6 section 1.1, [V]) and the Christmas holiday on Fri 25 Dec. The HK 2026 holiday list in R6 says
"include", so every HK session here carries assumed=True: the calendar is not proven complete.
A "calendar-blind" job runs at a fixed local time on every weekday. The table says what that does on each date. The last block replays the
desk (simulated broker) with a calendar-blind top-up job versus a calendar-aware one.

Outputs (course_lab/outputs/L3/a1/): calendar_jobs.csv (one row per job x weekday), calendar_settlement.csv (naive weekday arithmetic vs the
calendar's settlement date), calendar_replay.json (counts, digests, the desk replay).
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from a1_chaos_week import FULL_BOOK, MON, THU, WED, FRI, at, damage, run, world
from a1_common import save_csv, save_json
from desk import HK, US, RejectWindow, FaultPlan

# (name, venue, fixed local time, anchor): the job is meant to act BEFORE the close (pre) or AFTER it (post)
JOBS = [("US pre-open submit", "US", time(9, 29), "pre_open"),
        ("US MOC submit (NYSE cutoff 15:50)", "US", time(15, 50), "pre_close"),
        ("US end-of-day reconcile", "US", time(16, 30), "post_close"),
        ("HK close snapshot", "HK", time(16, 0), "post_close"),
        ("HK end-of-day reconcile", "HK", time(16, 30), "post_close")]
CALS = {"US": US, "HK": HK}


def weekdays(a: date, b: date):
    d = a
    while d <= b:
        if d.weekday() < 5:
            yield d
        d += timedelta(days=1)


def naive_settle(d: date, lag: int) -> date:
    n = 0
    while n < lag:
        d += timedelta(days=1)
        n += d.weekday() < 5
    return d


def main():
    rows, counts = [], {}
    for name, venue, t, anchor in JOBS:
        cal = CALS[venue]
        zone = ZoneInfo(cal.tz)
        for d in weekdays(date(2026, 12, 14), date(2026, 12, 25)):
            fire = datetime.combine(d, t, tzinfo=zone)
            s = cal.session(d)
            if s is None:
                status, close = "fires on a holiday", None
            else:
                close = s.close_utc.astimezone(zone)
                if anchor == "pre_close" and fire > close:
                    status = f"fires {fire - close} AFTER the close: the order is rejected"
                elif anchor == "post_close" and s.kind == "half" and fire - close > timedelta(hours=1):
                    status = f"half day: runs {fire - close} after the close (the close was {close:%H:%M})"
                else:
                    status = "ok"
            rows.append({"job": name, "venue": venue, "date": d.isoformat(), "weekday": d.strftime("%a"), "fixed_local_time": t.isoformat(),
                         "session_kind": "holiday" if s is None else s.kind, "close_local": close.strftime("%H:%M") if close else "", "assumed_calendar": bool(s and s.assumed),
                         "status": status, "wrong": status != "ok"})
    jobs = pd.DataFrame(rows)
    save_csv("calendar_jobs", jobs)
    counts = {j: int(jobs[(jobs.job == j) & jobs.wrong].shape[0]) for j, *_ in JOBS}

    srows = []
    for venue, lag in (("US", 1), ("HK", 2)):
        cal = CALS[venue]
        for d in weekdays(date(2026, 12, 21), date(2026, 12, 24)):
            if cal.is_session(d):
                srows.append({"venue": venue, "sell_date": d.isoformat(), "weekday": d.strftime("%a"), "naive_plus_weekdays": naive_settle(d, lag).isoformat(),
                              "calendar_settlement_date": cal.settlement_date(d, lag).isoformat(), "naive_is_wrong": naive_settle(d, lag) != cal.settlement_date(d, lag),
                              "assumed_calendar": not cal.known(d)})
    settle = pd.DataFrame(srows)
    save_csv("calendar_settlement", settle)

    w = world()
    FULL_BOOK[0] = sum(abs(q) for q in run(w, None).book.targets.values())
    skew = {WED: timedelta(minutes=95)}
    storm = lambda: FaultPlan(reject_windows=[RejectWindow(at(THU, "09:15"), at(THU, "11:00"))])      # noqa: E731
    blind = run(w, storm(), ["calendar"], skew_by_date=skew)
    aware = run(w, storm(), (), skew_by_date=skew)
    by = lambda r: {l.date: l for l in r.logs}                                                         # noqa: E731
    replay = {"blind_thu_market_closed_rejects": by(blind)[THU].rejects["MARKET_CLOSED"], "blind_fri_ghost_day": bool(by(blind)[FRI].notes["GHOST_DAY"]),
              "blind_thu_fill_shares": by(blind)[THU].fill_shares, "aware_thu_market_closed_rejects": by(aware)[THU].rejects["MARKET_CLOSED"],
              "aware_thu_fill_shares": by(aware)[THU].fill_shares, "thu_intended_shares": by(aware)[THU].intended_shares,
              "blind_thu_end_exposure_error_pct": None, "aware_has_friday_log": FRI in by(aware)}
    replay["blind_thu_end_exposure_error_pct"] = damage(blind)["exposure_error_pct"]
    replay["aware_thu_end_exposure_error_pct"] = damage(aware)["exposure_error_pct"]
    save_json("calendar_replay", {"wrong_firings_by_job": counts, "jobs_total": len(jobs), "wrong_total": int(jobs.wrong.sum()), "settlement_naive_wrong": int(settle.naive_is_wrong.sum()),
                                  "settlement_rows": len(settle), "digests": {"US": US.digest(), "HK": HK.digest()}, "desk_replay": replay,
                                  "note": "HK sessions are assumed=True: R6 lists the 2026 holidays with 'include'"})
    pd.set_option("display.width", 250, "display.max_colwidth", 80)
    print(jobs[jobs.wrong][["job", "date", "weekday", "session_kind", "close_local", "status"]].to_string(index=False))
    print(settle.to_string(index=False))
    print(counts, replay, US.digest(), HK.digest())


if __name__ == "__main__":
    main()
