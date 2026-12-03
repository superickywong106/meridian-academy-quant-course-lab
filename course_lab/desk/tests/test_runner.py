"""End-to-end: the whole stack on the two December 2026 weeks (14-25 Dec), US calendar, with one fault at a time.

Mon 21 Dec is the first deployment day (the book is built in thirds on 21, 22 and 23 Dec), Thu 24 Dec is a US early close
(13:00), Fri 25 Dec is a holiday. GTM days 143-151 stand in for those sessions (ILLUSTRATIVE mapping)."""
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from desk import (US, DayMap, DeskRunner, FaultPlan, LiveBook, Outage, RejectWindow, RunConfig, SimConfig, StaleWindow, summarize)

NY = ZoneInfo("America/New_York")
MON, TUE, WED, THU, FRI = (date(2026, 12, d) for d in (21, 22, 23, 24, 25))


def at(d, hhmm):
    h, m = map(int, hhmm.split(":"))
    return datetime.combine(d, time(h, m), tzinfo=NY).astimezone(timezone.utc)


@pytest.fixture(scope="module")
def dm():
    return DayMap.from_calendar(US, date(2026, 12, 14), 9, first_day=143)


@pytest.fixture(scope="module")
def dates(dm):
    return [dm.session(d).date for d in dm.days()] + [FRI]


def run(market, dm, dates, faults=None, **cfg):
    base = dict(equity=2e6, n_slices=6, seed=7, keep_orders=True, top_up="calendar")
    base.update(cfg)
    r = DeskRunner(market, dm, LiveBook(market, ramp=(1 / 3, 2 / 3, 1.0)), RunConfig(**base), SimConfig(), faults)
    r.run(dates=dates)
    by = {l.date: l for l in r.logs}
    return r, by


@pytest.fixture(scope="module")
def clean(market, dm, dates):
    return run(market, dm, dates)


def test_clean_week_orders_sent_equal_orders_intended_and_every_day_reconciles(clean):
    r, by = clean
    for d in (MON, TUE, WED):
        assert by[d].intended_shares > 40_000 and by[d].accepted_shares == by[d].intended_shares
        assert not by[d].breaks and not by[d].rejects and not by[d].refused
    assert by[THU].intended_shares == 0 and summarize(r.logs)["breaks"] == 0
    assert sum(by[d].notes["FILL_BEFORE_ACK"] for d in (MON, TUE, WED)) > 100        # out-of-order reports are the normal case


def test_the_run_is_deterministic(market, dm, dates, clean):
    r2, by2 = run(market, dm, dates)
    assert [l.nav for l in r2.logs] == [l.nav for l in clean[0].logs] and r2.oms.digest() == clean[0].oms.digest()


def test_duplicate_fills_and_reordering_are_absorbed_by_the_state_machine(market, dm, dates):
    r, by = run(market, dm, dates, FaultPlan(p_dup_fill=0.3, p_reorder=0.3))
    s = summarize(r.logs)
    assert s["note_DUP_SEQ"] > 100 and s["breaks"] == 0 and s["accepted_shares"] == s["intended_shares"]


def test_lossy_disconnect_is_missed_by_the_state_machine_found_by_reconciliation_and_repaired(market, dm, dates, clean):
    faults = FaultPlan(outages=[Outage(at(MON, "10:36"), at(MON, "10:56"), replay=False, visible_gap=True)])
    r, by = run(market, dm, dates, faults)
    assert by[MON].reconnects == 1 and by[MON].gaps_unresolved > 0                    # the sequence gap is visible and cannot be replayed
    assert by[MON].breaks["POSITION_MISMATCH"] > 0 and by[MON].adjustments > 0        # reconciliation finds it, resync repairs it
    assert not by[TUE].breaks and by[TUE].gaps_unresolved == 0
    assert abs(by[TUE].intended_shares / clean[1][TUE].intended_shares - 1) < 0.02     # and tomorrow is sized from the repaired book


def test_silent_loss_has_no_gap_so_only_reconciliation_can_see_it(market, dm, dates):
    faults = FaultPlan(outages=[Outage(at(MON, "10:36"), at(MON, "10:56"), replay=False, visible_gap=False)])
    r, by = run(market, dm, dates, faults)
    assert by[MON].gaps_unresolved == 0 and by[MON].breaks["POSITION_MISMATCH"] > 0 and not by[TUE].breaks


def test_without_the_resync_the_error_persists_and_tomorrow_is_sized_from_a_wrong_book(market, dm, dates):
    faults = FaultPlan(outages=[Outage(at(MON, "10:36"), at(MON, "10:56"), replay=False, visible_gap=False)])
    r, by = run(market, dm, dates, faults, auto_resync=False)
    assert by[MON].breaks and by[TUE].breaks and by[WED].breaks                    # the break is found every night and never closed


def test_a_duplicate_fill_with_a_new_exec_id_is_flagged_as_overfill_and_found_by_reconciliation(market, dm, dates):
    r, by = run(market, dm, dates, FaultPlan(p_dup_new_exec=0.1))
    assert by[MON].breaks["POSITION_MISMATCH"] > 0 and by[MON].anomalies["OVERFILL"] > 0 and by[MON].adjustments > 0


def test_a_reject_storm_is_invisible_to_reconciliation_and_repaired_by_the_catch_up_wave(market, dm, dates):
    r, by = run(market, dm, dates, FaultPlan(reject_windows=[RejectWindow(at(TUE, "09:15"), at(TUE, "13:30"))]))
    assert by[TUE].rejects["SESSION_BLOCKED"] > 100 and not by[TUE].breaks            # both books agree on a wrong position
    assert by[TUE].accepted_shares == by[TUE].intended_shares                          # the wave re-sent the rejected slices (same decision, new attempt)
    assert by[TUE].fill_shares > 0.97 * by[TUE].intended_shares


def test_lost_acks_with_the_same_id_retry_never_double_send_and_the_new_id_bug_does(market, dm, dates):
    faults = lambda: FaultPlan(p_ack_lost=0.1)                                         # noqa: E731
    good, gby = run(market, dm, dates, faults(), top_up=None)
    bad, bby = run(market, dm, dates, faults(), top_up=None, new_id_on_retry=True)
    assert all(gby[d].accepted_shares == gby[d].intended_shares for d in (MON, TUE, WED))
    assert bby[MON].accepted_shares > 1.03 * bby[MON].intended_shares                  # orders sent > orders intended
    assert not bby[MON].breaks                                                         # ...and reconciliation does not notice: both books hold the double
    assert summarize(good.logs)["note_DUP_REJECT_IGNORED"] > 0


def test_clock_skew_is_stopped_by_the_preflight_check_and_causes_rejects_without_it(market, dm, dates):
    skew = {WED: timedelta(minutes=95)}
    on, by_on = run(market, dm, dates, skew_by_date=skew)
    off, by_off = run(market, dm, dates, skew_by_date=skew, preflight_clock_check=False)
    assert by_on[WED].halted.startswith("CLOCK_SKEW") and by_on[WED].accepted_shares == 0 and not by_on[WED].rejects
    assert by_on[WED].refused["KILL_SWITCH"] > 0
    assert by_off[WED].rejects["MARKET_CLOSED"] > 0 and not by_off[WED].halted
    assert by_on[THU].accepted_shares == by_on[THU].intended_shares > 40_000          # the held-back orders go out the next session


def test_stale_quotes_are_refused_by_the_gate(market, dm, dates):
    from desk import stale_quote
    faults = FaultPlan(stale_windows=[StaleWindow(at(TUE, "11:00"), at(TUE, "14:00"))])
    r, by = run(market, dm, dates, faults, use_quotes=True, gate_checks=[stale_quote(120)])
    assert by[TUE].refused["STALE_QUOTE"] > 50 and by[MON].refused["STALE_QUOTE"] == 0


def test_kill_minus_9_mid_day_recovers_broker_first_with_no_break(market, dm, dates):
    r, by = run(market, dm, dates, restarts=[at(MON, "10:31")])
    assert by[MON].restarts == 1 and not by[MON].breaks and by[MON].accepted_shares == by[MON].intended_shares
    assert by[MON].fill_shares > 0.95 * by[MON].intended_shares


def test_a_calendar_blind_scheduler_fires_on_the_holiday_and_after_the_half_day_close(market, dm, dates):
    storm = lambda: FaultPlan(reject_windows=[RejectWindow(at(THU, "09:15"), at(THU, "11:00"))])      # noqa: E731
    skew = {WED: timedelta(minutes=95)}            # Wednesday is halted by the clock check, so Thursday has a full day of orders to send
    naive, nby = run(market, dm, dates, storm(), top_up="fixed", naive_scheduler=True, skew_by_date=skew)
    aware, aby = run(market, dm, dates, storm(), top_up="calendar", skew_by_date=skew)
    assert nby[THU].rejects["MARKET_CLOSED"] > 0                                       # the 15:30 top-up job runs 2.5 hours after the 13:00 close
    assert nby[FRI].notes["GHOST_DAY"] == 1
    assert aby[THU].rejects["MARKET_CLOSED"] == 0 and FRI not in aby
    assert aby[THU].fill_shares > nby[THU].fill_shares                                 # the calendar-aware desk finished the job


def test_kill_switch_reduce_only_refuses_new_exposure(market, dm, dates):
    r = DeskRunner(market, dm, LiveBook(market, ramp=(1 / 3, 2 / 3, 1.0)), RunConfig(equity=2e6, n_slices=2, seed=7), SimConfig())
    r.gate.kill.engage("drill", "morgan", at(MON, "09:00"), mode="reduce_only")
    r.run(dates=dates)
    assert sum(l.accepted_shares for l in r.logs) == 0 and sum(l.refused["KILL_SWITCH"] for l in r.logs) > 100
