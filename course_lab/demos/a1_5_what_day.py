"""A1.5: the 'what day is it?' bugs, in code. Time zones, daylight saving, half days, holidays, and one pandas 3 change.

Run:   uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 python course_lab/demos/a1_5_what_day.py   (about 2 seconds)

Output captured with Python 3.12, pandas 3.0.5, 2026-10-27. Every number below is computed here (the tz database via zoneinfo, the calendars in
course_lab/desk/calendars.py); calendar data is from research/quant/R6 (US: section 2.1 [V-search], FACT-TBC; HK: section 1.1 [V]).
"""
from __future__ import annotations

import os
import sys
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
import a1_common  # noqa: E402,F401
from desk import HK, US, aware, local_date  # noqa: E402

NY, HKT = ZoneInfo("America/New_York"), ZoneInfo("Asia/Hong_Kong")


def main():
    print("1. a cron job fixed at 20:00 UTC, written in the summer 'for the 4pm New York close'")
    for d in (date(2026, 10, 30), date(2026, 11, 2)):
        c = datetime.combine(d, time(16, 0), tzinfo=NY).astimezone(timezone.utc)
        job = datetime.combine(d, time(20), tzinfo=timezone.utc)
        when = "at the close" if job == c else f"{c - job} BEFORE the close"
        print(f"   {d:%a %d %b}  16:00 New York is {c:%H:%M} UTC -> the 20:00 UTC job fires {when}")
    flip = next(d for d in (date(2026, 10, 30) + timedelta(days=k) for k in range(1, 6))
                if datetime.combine(d, time(12), tzinfo=NY).utcoffset() != datetime.combine(d - timedelta(days=1), time(12), tzinfo=NY).utcoffset())
    print(f"   (New York's clocks change on {flip:%a %d %b %Y}; the tz database knows, a hard-coded UTC hour does not)")

    print("2. what date is it?  01:00 UTC on Tue 22 Dec 2026")
    t = datetime(2026, 12, 22, 1, 0, tzinfo=timezone.utc)
    print(f"   Hong Kong: {local_date(t, 'Asia/Hong_Kong')}   New York: {local_date(t, 'America/New_York')}   UTC: {t.date()}")

    print("3. the same wall-clock hour: one day later, across the New York time change (pandas 3.0.5)")
    ts = pd.Timestamp("2026-10-31 12:00", tz="America/New_York")
    print(f"   start                      {ts}")
    print(f"   + pd.offsets.Day(1)        {ts + pd.offsets.Day(1)}   (a calendar day: same wall-clock time)")
    print(f"   + pd.Timedelta(hours=24)   {ts + pd.Timedelta(hours=24)}   (24 elapsed hours: one hour off the clock)")
    print("   a local time that does not exist:", end=" ")
    try:
        pd.Timestamp("2026-03-08 02:30", tz="America/New_York")
    except Exception as e:  # noqa: BLE001
        print(type(e).__name__, str(e)[:60])
    print("   a naive datetime entering the desk:", end=" ")
    try:
        aware(datetime(2026, 12, 21, 9, 30))
    except ValueError as e:
        print("ValueError:", str(e)[:50])

    print("4. half days and holidays: US early close and HK half day, Thu 24 Dec 2026")
    for name, cal in (("US", US), ("HK", HK)):
        s = cal.session(date(2026, 12, 24))
        z = ZoneInfo(cal.tz)
        print(f"   {name} {s.kind:<4} closes {s.close_utc.astimezone(z):%H:%M} local = {s.close_utc:%H:%M} UTC   Fri 25 Dec session: {cal.session(date(2026, 12, 25))}   assumed calendar: {s.assumed}")
    print("5. the same instant in two markets: 14:30 UTC on Thu 24 Dec")
    t = datetime(2026, 12, 24, 14, 30, tzinfo=timezone.utc)
    print(f"   New York {t.astimezone(NY):%H:%M} (US open: {US.session(date(2026, 12, 24)).is_open(t)})   Hong Kong {t.astimezone(HKT):%H:%M} on {t.astimezone(HKT):%a %d %b} (HK open: {HK.session(date(2026, 12, 24)).is_open(t)})")
    print("6. calendar-as-code digests (diff these every January):", "US", US.digest(), "HK", HK.digest())


if __name__ == "__main__":
    main()
