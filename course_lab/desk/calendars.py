"""Trading calendars as code: one authority object per venue, with its source and its blind spots written next to the data.

Data below comes from research/quant/R6 (section numbers in each comment). Provenance travels with the data:
  * US 2026 holidays and early closes: R6 section 2.1, tagged [V-search] (confirmed by search results only): FACT-TBC.
  * HK 2026 holidays are the list R6 section 1.1 prints with the word "include": it is NOT proven complete, so HK 2026
    is not in `complete_years`; sessions on HK dates in a year that is not complete come back with assumed=True.
    HK half days (2026 and 2027) are [V] from the SEHK circulars. HK 2027 holidays are not in R6 at all.
  * Settlement lags: US T+2 -> T+1 on 28 May 2024 (R6 section 2.4, [V-search]); HK T+2 (R6 section 1.7, [V]).
    HKEX targets T+1 in 2H 2028; that is a target, not a rule, so it is NOT in the table.
Do not hard-code a holiday list in a live system. Load the exchange's file each year and diff it (digest() is for that).
GTM days have no real dates ("synthetic calendar, labels only"), so a replay says which real session each synthetic day
stands for: DayMap.
"""
from __future__ import annotations

import hashlib
import json
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Iterable, Sequence
from zoneinfo import ZoneInfo

from .clock import UTC, aware

_EARLY = date(1900, 1, 1)

# (valid_from, lag in settlement days). Never apply one lag across a 2020-2026 sample (R6 section 2.4, 7 item 9).
SETTLEMENT_LAG = {
    "US": ((_EARLY, 2), (date(2024, 5, 28), 1)),
    "HK": ((_EARLY, 2),),
}


def settlement_lag(venue: str, trade_date: date) -> int:
    lag = None
    for start, n in SETTLEMENT_LAG[venue]:
        if trade_date >= start:
            lag = n
    return lag


@dataclass(frozen=True)
class Session:
    venue: str
    date: date
    intervals: tuple          # ((open_utc, close_utc), ...) continuous trading intervals; HK has a lunch gap
    kind: str = "full"        # "full" | "half"
    assumed: bool = False     # True when the calendar does not cover this year completely

    @property
    def open_utc(self) -> datetime:
        return self.intervals[0][0]

    @property
    def close_utc(self) -> datetime:
        return self.intervals[-1][1]

    def is_open(self, t: datetime) -> bool:
        return any(a <= t < b for a, b in self.intervals)


class CalendarIncomplete(LookupError):
    pass


class ExchangeCalendar:
    def __init__(self, venue: str, tz: str, regular: Sequence[tuple], holidays: dict, half_days: dict | None = None,
                 complete_years: Iterable[int] = (), non_settlement: Iterable[date] = (), source: str = ""):
        self.venue, self.tz, self.zone = venue, tz, ZoneInfo(tz)
        self.regular = tuple(regular)
        self.holidays = dict(holidays)
        self.half_days = dict(half_days or {})            # date -> tuple of (open, close) local times
        self.complete_years = frozenset(complete_years)
        self.non_settlement = frozenset(non_settlement)
        self.source = source

    # ---- sessions
    def known(self, d: date) -> bool:
        return d.year in self.complete_years

    def is_session(self, d: date, strict: bool = False) -> bool:
        if strict and not self.known(d):
            raise CalendarIncomplete(f"{self.venue} calendar is not complete for {d.year}: load the exchange's file first")
        return d.weekday() < 5 and d not in self.holidays

    def _utc(self, d: date, t: time) -> datetime:
        return datetime.combine(d, t, tzinfo=self.zone).astimezone(UTC)

    def session(self, d: date, strict: bool = False) -> Session | None:
        if not self.is_session(d, strict):
            return None
        local = self.half_days.get(d, self.regular)
        kind = "half" if d in self.half_days else "full"
        return Session(self.venue, d, tuple((self._utc(d, a), self._utc(d, b)) for a, b in local), kind, not self.known(d))

    def next_session(self, d: date, n: int = 1) -> date:
        """The n-th session strictly after d."""
        step = timedelta(days=1)
        while n > 0:
            d += step
            if self.is_session(d):
                n -= 1
        return d

    def sessions(self, start: date, n: int) -> list:
        """The first n sessions on or after `start`."""
        out, d = [], start
        while len(out) < n:
            s = self.session(d)
            if s is not None:
                out.append(s)
            d += timedelta(days=1)
        return out

    # ---- settlement
    def is_settlement_day(self, d: date) -> bool:
        return self.is_session(d) and d not in self.non_settlement

    def settlement_date(self, trade_date: date, lag: int | None = None) -> date:
        """Trade date + `lag` settlement days (default: the venue's lag on that date). Half days that the circular calls
        non-settlement days do not count (HK 2026, R6 section 1.1)."""
        lag = settlement_lag(self.venue, trade_date) if lag is None else lag
        d = trade_date
        while lag > 0:
            d += timedelta(days=1)
            if self.is_settlement_day(d):
                lag -= 1
        return d

    # ---- calendar-as-code: diff this every January
    def digest(self) -> str:
        blob = {"venue": self.venue, "tz": self.tz, "regular": [(a.isoformat(), b.isoformat()) for a, b in self.regular],
                "holidays": sorted(d.isoformat() for d in self.holidays),
                "half": {d.isoformat(): [(a.isoformat(), b.isoformat()) for a, b in v] for d, v in sorted(self.half_days.items())},
                "complete": sorted(self.complete_years), "non_settlement": sorted(d.isoformat() for d in self.non_settlement)}
        return hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:12]


_US_REGULAR = ((time(9, 30), time(16, 0)),)
_US_HOLIDAYS = {date(2026, 1, 1): "New Year's Day", date(2026, 1, 19): "MLK Day", date(2026, 2, 16): "Presidents Day",
                date(2026, 4, 3): "Good Friday", date(2026, 5, 25): "Memorial Day", date(2026, 6, 19): "Juneteenth",
                date(2026, 7, 3): "Independence Day (observed)", date(2026, 9, 7): "Labor Day",
                date(2026, 11, 26): "Thanksgiving", date(2026, 12, 25): "Christmas Day"}
_US_EARLY = {date(2026, 11, 27): ((time(9, 30), time(13, 0)),), date(2026, 12, 24): ((time(9, 30), time(13, 0)),)}

_HK_REGULAR = ((time(9, 30), time(12, 0)), (time(13, 0), time(16, 0)))
_HK_HALF = ((time(9, 30), time(12, 0)),)
_HK_HOLIDAYS_2026 = [date(2026, 2, 17), date(2026, 2, 18), date(2026, 2, 19), date(2026, 4, 3), date(2026, 4, 6), date(2026, 4, 7),
                     date(2026, 5, 1), date(2026, 5, 25), date(2026, 6, 19), date(2026, 7, 1), date(2026, 10, 1), date(2026, 10, 19),
                     date(2026, 12, 25)]
_HK_HALF_DAYS = [date(2026, 2, 16), date(2026, 12, 24), date(2026, 12, 31), date(2027, 2, 5), date(2027, 12, 24), date(2027, 12, 31)]

US = ExchangeCalendar("US", "America/New_York", _US_REGULAR, _US_HOLIDAYS, _US_EARLY, complete_years=(2026,),
                      source="R6 section 2.1 [V-search] (FACT-TBC)")
HK = ExchangeCalendar("HK", "Asia/Hong_Kong", _HK_REGULAR, {d: "HK holiday (name not in R6)" for d in _HK_HOLIDAYS_2026},
                      {d: _HK_HALF for d in _HK_HALF_DAYS}, complete_years=(),
                      non_settlement=[d for d in _HK_HALF_DAYS if d.year == 2026],
                      source="R6 section 1.1 [V]; 2026 holiday list is 'include' (not proven complete); 2027 holidays not in R6")


def weekday_calendar(tz: str = "America/New_York", venue: str = "SIM") -> ExchangeCalendar:
    """Every weekday is a session, no holidays: exactly the Ground-Truth Market's own synthetic calendar."""
    cal = ExchangeCalendar(venue, tz, _US_REGULAR, {}, {}, complete_years=range(1900, 2300), source="GTM synthetic calendar")
    return cal


class DayMap:
    """Which real session each Ground-Truth day is replayed on. Day index -> Session."""

    def __init__(self, sessions: Sequence[Session], first_day: int = 0):
        self.sessions, self.first_day = list(sessions), first_day
        self._opens = [s.open_utc for s in self.sessions]
        self._closes = [s.close_utc for s in self.sessions]
        self._by_date = {s.date: first_day + i for i, s in enumerate(self.sessions)}

    @classmethod
    def from_calendar(cls, cal: ExchangeCalendar, start: date, n_days: int, first_day: int = 0) -> "DayMap":
        return cls(cal.sessions(start, n_days), first_day)

    @classmethod
    def from_gtm_dates(cls, dates, tz: str = "America/New_York") -> "DayMap":
        cal = weekday_calendar(tz)
        return cls([cal.session(ts.date()) for ts in dates], 0)

    def __len__(self) -> int:
        return len(self.sessions)

    def days(self) -> range:
        return range(self.first_day, self.first_day + len(self.sessions))

    def session(self, day: int) -> Session:
        return self.sessions[day - self.first_day]

    def day_of_date(self, d: date) -> int | None:
        return self._by_date.get(d)

    def last_closed(self, t: datetime) -> int | None:
        """Day index of the latest session that has closed by t, or None."""
        i = bisect_right(self._closes, t) - 1
        return None if i < 0 else self.first_day + i

    def session_at(self, t: datetime, lead: timedelta = timedelta(0)):
        """(day, session) whose [open - lead, close] contains t, else None."""
        aware(t)
        i = bisect_right(self._opens, t + lead) - 1
        if i < 0:
            return None
        s = self.sessions[i]
        return (self.first_day + i, s) if t <= s.close_utc else None
