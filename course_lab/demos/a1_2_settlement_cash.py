"""A1.2: the same rotation in a cash account on two markets: sell on Tuesday, buy something else with the proceeds on Wednesday.

Run:   python3 course_lab/demos/a1_2_settlement_cash.py        (numpy + pandas, about 5 seconds)

The simulated broker (course_lab/desk/broker.py) lets a cash-account buy use only SETTLED cash. Settlement lags come from
course_lab/desk/calendars.py: US T+1 since 28 May 2024 (R6 section 2.4, [V-search]: FACT-TBC), HK T+2 (R6 section 1.7, [V]). Mon 14 to Fri 18 Dec 2026
carry Ground-Truth days 400-404 (ILLUSTRATIVE mapping). The 'margin' and 'locate' limits in the simulator are illustrative; R6 has no row for them.
Also prints the settlement date of a sell on each day of Mon 21 to Thu 24 Dec 2026 under each market's calendar.
"""
from __future__ import annotations

import os
import sys
from datetime import date, timedelta

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
from a1_common import gtm  # noqa: E402
from desk import HK, US, DayMap, MsgKind, Side, SimBroker, SimClock, SimConfig, SimMarket, WireOrder  # noqa: E402

DAY = 400


def rotation(market, g, cal) -> list:
    dm = DayMap.from_calendar(cal, date(2026, 12, 14), 5, first_day=DAY)
    clock = SimClock(dm.session(DAY).open_utc - timedelta(hours=12))
    adv = np.where(g.age[DAY + 1] >= 1, g.adv_musd[DAY + 1], 0.0)
    a, c = (market.sym(g.sid[DAY + 1, k]) for k in np.argsort(-adv)[:2])
    b = SimBroker(market, dm, clock, SimConfig(latency_ms=0, fill_lo=1.0, pov_cap=1e9, account="cash", calendar=cal), seed=1, cash=0.0)
    b.pos[a] = 100
    out = []
    for day, order in ((DAY + 1, WireOrder("sell", a, Side.SELL, 100)), (DAY + 2, None)):
        s = dm.session(day)
        clock.set(s.open_utc - timedelta(minutes=1))
        if order is None:
            qty = int(0.5 * b.cash / market.prev_close[day, market.slot(day, c)])
            order = WireOrder("buy", c, Side.BUY, qty)
        b.submit(order)
        b.advance()
        clock.set(s.open_utc + timedelta(minutes=1))
        b.advance()
        out += [(s.date.strftime("%a %d %b"), order.cl_ord_id, m.kind.value, m.reason) for m in b.poll() if m.kind in (MsgKind.REJECTED, MsgKind.FILL)]
    return out


def main():
    g = gtm.generate()
    market = SimMarket(g)
    for name, cal in (("US (T+1)", US), ("HK (T+2)", HK)):
        print(name)
        for row in rotation(market, g, cal):
            print("   ", row)
    print("settlement date of a sell:")
    for name, cal in (("US", US), ("HK", HK)):
        for d in (date(2026, 12, 21), date(2026, 12, 22), date(2026, 12, 23), date(2026, 12, 24)):
            if cal.is_session(d):
                print(f"    {name} sell {d:%a %d %b} -> settles {cal.settlement_date(d):%a %d %b}")


if __name__ == "__main__":
    main()
