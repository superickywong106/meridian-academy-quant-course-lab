"""E3.1 demo: one venue calendar per market, and why joining two venues by calendar DATE manufactures a fake signal.

Run (Python 3.12; numpy + pandas + the standard-library zoneinfo only):
    uv run --no-project --python 3.12 --with pandas==3.0.5 --with numpy python course_lab/demos/e3_1_cross_venue_clock.py

Part 1  session clocks from each venue's published times, converted with zoneinfo (the IANA time-zone database)
        [session times: research/quant/R6_market_structure_venues.md sections 1.1, 2.1, 3.1; HK rows tagged [V], the rest [V-search]]
Part 2  the share of a 168-hour week each venue is open for continuous trading [MATH from the session times]
Part 3  a TOY two-venue world with ZERO predictability by construction (a latent price that moves every 30 minutes, 24/7, plus
        two venues that only sample it during their own sessions). SIMULATED. No holidays, no lunch gap, no real data.
        Joining by date "finds" a strong link between Hong Kong and US returns; joining by timestamp finds none.
Part 4  (defined first, used by Parts 1 and 3) a minimal VenueCalendar, a sketch of the object lesson I1.3 builds properly,
        carrying the 2026 Hong Kong half days.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

UTC = ZoneInfo("UTC")
HK, NY = ZoneInfo("Asia/Hong_Kong"), ZoneInfo("America/New_York")


# ---------------------------------------------------------------------------
# Part 4 first, because Parts 1 and 3 use it.  A sketch of a per-venue calendar object.
# ---------------------------------------------------------------------------
@dataclass
class VenueCalendar:
    name: str
    tz: ZoneInfo
    sessions: dict                                   # session name -> (start, end) as local datetime.time
    half_day_sessions: dict = field(default_factory=dict)
    half_days: frozenset = frozenset()               # dates with the half-day timetable
    holidays: frozenset = frozenset()
    as_of: str = ""                                  # when the timetable was read
    source: str = ""                                 # where it was read

    def is_open(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays

    def session_utc(self, d: date, session: str) -> tuple[datetime, datetime]:
        """Start and end of a session on local date d, as timezone-aware UTC datetimes (never naive)."""
        if not self.is_open(d):
            raise ValueError(f"{self.name} is closed on {d}")
        table = self.half_day_sessions if d in self.half_days else self.sessions
        start, end = table[session]
        mk = lambda t: datetime.combine(d, t, tzinfo=self.tz).astimezone(UTC)
        return mk(start), mk(end)


HKEX = VenueCalendar(
    name="HKEX securities", tz=HK,
    sessions={"pre_opening": (time(9, 0), time(9, 30)), "morning": (time(9, 30), time(12, 0)),
              "afternoon": (time(13, 0), time(16, 0)), "closing_auction": (time(16, 0), time(16, 10))},   # the close is random inside 16:08-16:10
    half_day_sessions={"pre_opening": (time(9, 0), time(9, 30)), "morning": (time(9, 30), time(12, 0)),
                       "closing_auction": (time(12, 0), time(12, 10))},                                   # no afternoon session
    half_days=frozenset({date(2026, 2, 16), date(2026, 12, 24), date(2026, 12, 31)}),
    holidays=frozenset({date(2026, 10, 19)}),                                                              # one of the 2026 full-day holidays
    as_of="2026-10-20", source="HKEX trading hours page + SEHK circular CT/075/25 (R6 section 1.1)")
NYSE = VenueCalendar(
    name="NYSE/Nasdaq core", tz=NY,
    sessions={"core": (time(9, 30), time(16, 0))}, as_of="2026-10-20", source="NYSE/Nasdaq hours pages (R6 section 2.1, [V-search])")


def demo_part1():
    print("PART 1: session clocks, converted with zoneinfo")
    d = date(2026, 10, 20)
    for cal, sess in [(HKEX, "pre_opening"), (HKEX, "morning"), (HKEX, "afternoon"), (HKEX, "closing_auction"), (NYSE, "core")]:
        s, e = cal.session_utc(d, sess)
        print(f"  {d} {cal.name:<17}{sess:<16} local {s.astimezone(cal.tz):%H:%M}-{e.astimezone(cal.tz):%H:%M}  =  UTC {s:%H:%M}-{e:%H:%M}")
    CT = ZoneInfo("America/Chicago")
    start_ct = datetime.combine(d - timedelta(days=1), time(17, 0), tzinfo=CT)         # Globex: the session that ends at 16:00 CT on d began at 17:00 CT the day before
    end_ct = datetime.combine(d, time(16, 0), tzinfo=CT)
    print(f"  {d} CME Globex (ES)  session   local {start_ct:%a %H:%M}-{end_ct:%a %H:%M} CT  =  UTC {start_ct.astimezone(UTC):%a %H:%M}-{end_ct.astimezone(UTC):%a %H:%M}; one-hour break {end_ct.astimezone(UTC):%H:%M}-{start_ct.astimezone(UTC):%H:%M} UTC")
    print(f"  {d} crypto spot (24/7)          UTC 00:00-24:00, no close; daily candles are cut at 00:00 UTC by default on Binance, or at 00:00 Hong Kong time (16:00 UTC) with timeZone=8")
    hk_close = HKEX.session_utc(d, "closing_auction")[0]
    print(f"  Hong Kong closing auction starts {hk_close.astimezone(NY):%H:%M} New York time on the SAME calendar date,")
    print(f"  {(NYSE.session_utc(d, 'core')[0] - hk_close).total_seconds() / 3600:.1f} hours before the US open that day.")
    for d2 in (date(2026, 10, 20), date(2026, 11, 2)):
        s, e = NYSE.session_utc(d2, "core")
        print(f"  US core session on {d2}: UTC {s:%H:%M}-{e:%H:%M}   (the daylight-saving switch moves it by an hour)")
    print("  HK half day, Thu 24 Dec 2026:", {k: tuple(f"{x:%H:%M}" for x in HKEX.session_utc(date(2026, 12, 24), k)) for k in ("morning", "closing_auction")}, "(UTC)")
    try:
        HKEX.session_utc(date(2026, 10, 19), "morning")
    except ValueError as err:
        print(f"  Mon 19 Oct 2026: {err} (a 2026 HK holiday; New York was open that day, R6 section 2.1)")


def demo_part2():
    print("\nPART 2: hours open for continuous trading per 168-hour week [MATH]")
    hk = 5 * (2.5 + 3.0)                    # 09:30-12:00 and 13:00-16:00, five days; auctions and lunch excluded
    us = 5 * 6.5                            # 09:30-16:00, five days
    cme = (5 * 24 - 1) - 4 * 1              # Sun 17:00 CT -> Fri 16:00 CT = 119 h, minus the Mon-Thu 16:00-17:00 maintenance break
    crypto = 168.0
    for name, h in [("Hong Kong stocks (continuous)", hk), ("US stocks (core session)", us), ("CME equity-index futures (Globex)", cme), ("Crypto spot (24/7)", crypto)]:
        print(f"  {name:<36}{h:>6.1f} h   {100 * h / 168:>5.1f}% of the week")


# ---------------------------------------------------------------------------
# Part 3: a toy world in which NOTHING is predictable
# ---------------------------------------------------------------------------
def toy_world(n_days: int = 1500, seed: int = 11):
    rng = np.random.default_rng(seed)
    start = datetime(2022, 1, 3, tzinfo=UTC)                        # a Monday
    grid = pd.date_range(start, periods=(n_days + 7) * 48 + 1, freq="30min")   # 30-minute grid, every calendar day (weekends too)
    latent = pd.Series(np.cumsum(rng.normal(0, 0.002, len(grid))), index=grid)  # log price of "the global asset"; iid shocks => no predictability
    days = pd.bdate_range("2022-01-04", periods=n_days)             # same weekday calendar for both venues (no holidays: a simplification)
    rows = []
    for d in days:
        dd = d.date()
        hk_open = datetime.combine(dd, time(9, 30), tzinfo=HK).astimezone(UTC)
        hk_close = datetime.combine(dd, time(16, 0), tzinfo=HK).astimezone(UTC)
        us_close = datetime.combine(dd, time(16, 0), tzinfo=NY).astimezone(UTC)
        prev = (d - pd.tseries.offsets.BDay(1)).date()
        us_prev_close = datetime.combine(prev, time(16, 0), tzinfo=NY).astimezone(UTC)
        rows.append({"date": d, "hk_open": hk_open, "hk_close": hk_close, "us_close": us_close, "us_prev_close": us_prev_close})
    t = pd.DataFrame(rows)
    px = lambda col: latent.reindex(pd.DatetimeIndex(t[col])).to_numpy()
    t["hk_oc"] = px("hk_close") - px("hk_open")                      # HK open-to-close log return on this date: what you can trade
    t["us_cc"] = px("us_close") - px("us_prev_close")                # US close-to-close log return stamped with the same DATE
    return t


def demo_part3():
    print("\nPART 3: toy world, zero predictability by construction (SIMULATED, 1,500 weekdays, seed 11)")
    t = toy_world()
    # (a) join by calendar date: today's US return "predicts" today's HK open-to-close return
    c_date = t["hk_oc"].corr(t["us_cc"])
    pnl_date = np.sign(t["us_cc"]) * t["hk_oc"]
    # (b) join by timestamp: use the latest US close that happened BEFORE the Hong Kong open
    hk = t[["date", "hk_open", "hk_oc"]].copy()
    us = pd.DataFrame({"us_close": t["us_close"], "us_cc": t["us_cc"]})
    for df, col in ((hk, "hk_open"), (us, "us_close")):
        df[col] = df[col].astype("datetime64[ns, UTC]")
    merged = pd.merge_asof(hk.sort_values("hk_open"), us.sort_values("us_close"), left_on="hk_open", right_on="us_close", direction="backward").dropna()
    c_ts = merged["hk_oc"].corr(merged["us_cc"])
    pnl_ts = np.sign(merged["us_cc"]) * merged["hk_oc"]
    sh = lambda x: float(x.mean() / x.std(ddof=1) * np.sqrt(252))
    print(f"  join by DATE      : corr(US return, HK open-to-close return) = {c_date:+.2f}   'strategy' Sharpe = {sh(pnl_date):+.1f}")
    print(f"  join by TIMESTAMP : same two series, US close taken BEFORE the HK open  = {c_ts:+.2f}   'strategy' Sharpe = {sh(pnl_ts):+.1f}")
    wk = t["date"].dt.weekday
    c_tf, c_mon = t.loc[wk > 0, "hk_oc"].corr(t.loc[wk > 0, "us_cc"]), t.loc[wk == 0, "hk_oc"].corr(t.loc[wk == 0, "us_cc"])
    print(f"  by weekday, date join: Tue-Fri {c_tf:+.2f}, Monday {c_mon:+.2f} (a Monday US return spans the weekend)")
    print(f"  [MATH] a 6.5-hour HK window inside a 24-hour US window overlaps sqrt(6.5/24) = {np.sqrt(6.5 / 24):.2f}; inside a 72-hour weekend window sqrt(6.5/72) = {np.sqrt(6.5 / 72):.2f}")
    print("         the timestamp join overlaps nothing: 0")
    print("  The US return stamped with date D ends at 16:00 New York time on D, AFTER Hong Kong has closed on D.")


if __name__ == "__main__":
    demo_part1()
    demo_part2()
    demo_part3()
