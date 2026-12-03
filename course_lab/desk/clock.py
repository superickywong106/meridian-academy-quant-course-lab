"""Clocks. A live desk has two kinds of time: the exchange's (true) and its own server's (which drifts).

    SimClock      true time in the simulator; only moves forward
    SkewedClock   what a drifting server clock reads: truth + offset
    SkewMonitor   compares local time with the broker's timestamps; says "do not trade" when they disagree

Every datetime in this package is timezone-aware. A naive datetime raises: "what time zone is that?" is not a question
to leave to the machine you happen to run on (lesson A1.5).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from statistics import median
from typing import Protocol
from zoneinfo import ZoneInfo

UTC = timezone.utc


def aware(t: datetime) -> datetime:
    if t.tzinfo is None:
        raise ValueError(f"naive datetime {t!r}: attach a time zone (zoneinfo.ZoneInfo) before it enters the desk")
    return t


def local_date(t: datetime, tz: str) -> date:
    """The calendar date it is in `tz` at instant `t`. 'Today' depends on where you stand."""
    return aware(t).astimezone(ZoneInfo(tz)).date()


class Clock(Protocol):
    def now(self) -> datetime: ...


class SimClock:
    """True simulated time. set() refuses to go backwards: a replay that rewinds the clock hides ordering bugs."""

    def __init__(self, start: datetime):
        self._t = aware(start)

    def now(self) -> datetime:
        return self._t

    def set(self, t: datetime) -> None:
        t = aware(t)
        if t < self._t:
            raise ValueError(f"clock cannot go backwards: {t.isoformat()} < {self._t.isoformat()}")
        self._t = t

    def advance(self, **kw) -> None:
        self.set(self._t + timedelta(**kw))


class SkewedClock:
    """A server clock that has drifted: reads truth + offset. The fault injector for 'clock skew'."""

    def __init__(self, truth: Clock, offset: timedelta):
        self.truth, self.offset = truth, offset

    def now(self) -> datetime:
        return self.truth.now() + self.offset


class ClockSkewError(RuntimeError):
    pass


@dataclass(frozen=True)
class SkewReading:
    offset_s: float | None      # median(local - broker), seconds; includes one-way latency (well under a second)
    samples: int
    ok: bool


class SkewMonitor:
    """Detect clock skew against the broker's timestamps. observe() every inbound message (or server_time reply)."""

    def __init__(self, tolerance_s: float = 2.0, window: int = 25):
        self.tolerance_s, self.window = tolerance_s, window
        self._d: list[float] = []

    def observe(self, local: datetime, remote: datetime) -> None:
        self._d.append((aware(local) - aware(remote)).total_seconds())
        del self._d[:-self.window]

    def reading(self) -> SkewReading:
        if not self._d:
            return SkewReading(None, 0, False)          # no evidence is not the same as a good clock
        m = float(median(self._d))
        return SkewReading(m, len(self._d), abs(m) <= self.tolerance_s)

    def assert_ok(self) -> SkewReading:
        r = self.reading()
        if not r.ok:
            raise ClockSkewError(f"local clock differs from the broker's by {r.offset_s} s (tolerance {self.tolerance_s} s)")
        return r

    def reset(self) -> None:
        self._d.clear()
