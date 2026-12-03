from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from desk import (HK, US, CalendarIncomplete, ClockSkewError, DayMap, SimClock, SkewedClock, SkewMonitor, aware, local_date,
                  settlement_lag, weekday_calendar)

UTC = timezone.utc
NY = ZoneInfo("America/New_York")


def test_naive_datetime_is_refused():
    with pytest.raises(ValueError, match="naive"):
        aware(datetime(2026, 12, 21, 9, 30))
    with pytest.raises(ValueError):
        SimClock(datetime(2026, 12, 21, 9, 30))


def test_sim_clock_never_goes_backwards():
    c = SimClock(datetime(2026, 12, 21, 14, 0, tzinfo=UTC))
    c.advance(minutes=5)
    with pytest.raises(ValueError, match="backwards"):
        c.set(datetime(2026, 12, 21, 14, 0, tzinfo=UTC))


def test_skewed_clock_and_monitor():
    truth = SimClock(datetime(2026, 12, 21, 14, 0, tzinfo=UTC))
    fast = SkewedClock(truth, timedelta(minutes=25))
    assert fast.now() - truth.now() == timedelta(minutes=25)
    mon = SkewMonitor(tolerance_s=2.0)
    assert not mon.reading().ok and mon.reading().samples == 0         # no evidence is not a good clock
    mon.observe(truth.now(), truth.now() + timedelta(milliseconds=40))
    assert mon.reading().ok
    mon.reset()
    for _ in range(5):
        mon.observe(fast.now(), truth.now())
    assert not mon.reading().ok and abs(mon.reading().offset_s - 1500) < 1
    with pytest.raises(ClockSkewError):
        mon.assert_ok()


def test_us_2026_holidays_and_early_closes_match_r6():
    for d in (date(2026, 1, 19), date(2026, 4, 3), date(2026, 7, 3), date(2026, 11, 26), date(2026, 12, 25)):
        assert US.session(d) is None, d
    for d in (date(2026, 11, 27), date(2026, 12, 24)):
        s = US.session(d)
        assert s.kind == "half" and s.close_utc.astimezone(NY).time() == time(13, 0)
    assert US.session(date(2026, 12, 23)).kind == "full"
    assert US.session(date(2026, 12, 26)) is None                       # Saturday


def test_dst_moves_the_utc_time_of_the_us_close():
    before, after = US.session(date(2026, 10, 30)), US.session(date(2026, 11, 2))     # clocks go back on 1 Nov 2026
    assert before.close_utc.hour == 20 and after.close_utc.hour == 21                 # 16:00 New York is 20:00 UTC, then 21:00 UTC
    assert before.close_utc.astimezone(NY).time() == after.close_utc.astimezone(NY).time() == time(16, 0)


def test_hk_half_day_has_no_afternoon_and_lunch_gap_on_full_days():
    half, full = HK.session(date(2026, 12, 24)), HK.session(date(2026, 12, 23))
    assert half.kind == "half" and len(half.intervals) == 1
    assert half.close_utc.astimezone(ZoneInfo("Asia/Hong_Kong")).time() == time(12, 0)
    assert len(full.intervals) == 2
    noon = datetime(2026, 12, 23, 12, 30, tzinfo=ZoneInfo("Asia/Hong_Kong"))
    assert not full.is_open(noon)                                                      # lunch break


def test_incomplete_calendar_is_flagged_not_silent():
    assert HK.session(date(2026, 12, 23)).assumed and not US.session(date(2026, 12, 23)).assumed
    assert US.session(date(2027, 3, 3)).assumed                                        # we have no 2027 US holiday list
    with pytest.raises(CalendarIncomplete):
        HK.session(date(2026, 12, 23), strict=True)
    with pytest.raises(CalendarIncomplete):
        US.session(date(2027, 3, 3), strict=True)


def test_settlement_dates_by_market_and_date():
    assert settlement_lag("US", date(2024, 5, 27)) == 2 and settlement_lag("US", date(2024, 5, 28)) == 1
    assert settlement_lag("HK", date(2026, 12, 22)) == 2
    assert US.settlement_date(date(2026, 11, 25)) == date(2026, 11, 27)                # T+1 over Thanksgiving
    # HK T+2 from Tue 22 Dec 2026: Wed 23 counts, Thu 24 is a half day and a non-settlement day, Fri 25 is a holiday
    assert HK.settlement_date(date(2026, 12, 22)) == date(2026, 12, 28)


def test_calendar_digest_changes_when_the_data_changes():
    from desk.calendars import ExchangeCalendar
    base = ExchangeCalendar("X", "UTC", ((time(9), time(17)),), {date(2026, 1, 1): "a"}, complete_years=[2026])
    more = ExchangeCalendar("X", "UTC", ((time(9), time(17)),), {date(2026, 1, 1): "a", date(2026, 5, 4): "b"}, complete_years=[2026])
    assert base.digest() == base.digest() and base.digest() != more.digest()


def test_daymap_maps_synthetic_days_to_real_sessions():
    dm = DayMap.from_calendar(US, date(2026, 12, 21), 4, first_day=1000)
    assert [dm.session(d).date for d in dm.days()] == [date(2026, 12, 21), date(2026, 12, 22), date(2026, 12, 23), date(2026, 12, 24)]
    assert dm.day_of_date(date(2026, 12, 24)) == 1003 and dm.day_of_date(date(2026, 12, 25)) is None
    t = dm.session(1003).open_utc
    assert dm.session_at(t)[0] == 1003
    assert dm.session_at(t - timedelta(minutes=30), lead=timedelta(minutes=60))[0] == 1003   # pre-open window
    assert dm.session_at(t - timedelta(minutes=30)) is None
    assert dm.session_at(dm.session(1003).close_utc + timedelta(minutes=1)) is None          # half day: closed after 13:00 New York
    assert dm.last_closed(dm.session(1002).close_utc + timedelta(hours=1)) == 1002


def test_what_day_is_it_depends_where_you_stand():
    t = datetime(2026, 12, 22, 1, 0, tzinfo=UTC)         # 01:00 UTC Tuesday
    assert local_date(t, "Asia/Hong_Kong") == date(2026, 12, 22) and local_date(t, "America/New_York") == date(2026, 12, 21)


def test_weekday_calendar_is_the_gtm_calendar(g):
    cal = weekday_calendar()
    assert all(cal.is_session(ts.date()) for ts in g.dates[:300])
