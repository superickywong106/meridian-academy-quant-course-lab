"""desk: a small, tested live-trading stack against a SIMULATED broker (Course 3, Module A1).

    import sys; sys.path.insert(0, "course_lab")          # from the repo root
    from desk import (SimMarket, DayMap, LiveBook, DeskRunner, RunConfig, SimConfig, FaultPlan, RiskGate, OMS, reconcile)

    market  = SimMarket(gtm.generate())                      # the Ground-Truth Market, in broker form (symbols, opens, closes)
    runner  = DeskRunner(market, DayMap.from_gtm_dates(market.g.dates), LiveBook(market), RunConfig(equity=50_000), SimConfig())
    runner.run(dates=[...]); summarize(runner.logs)          # fills, rejects, breaks, slippage vs the cost model

The pieces (one file each):
    clock.py      SimClock, SkewedClock, SkewMonitor              time, and clock skew against the broker's clock
    calendars.py  ExchangeCalendar, US, HK, DayMap, settlement    sessions, half days, holidays, T+1 / T+2, calendar digest
    orders.py     OrderIntent, client_order_id, OMS, MessageTape  the order state machine; idempotent IDs; raw tape; broker-first adopt
    risk.py       RiskGate, KillSwitch, Approved/Refused          the only path to the router; checks are plug-ins (Module A2 extends)
    router.py     Router                                          accepts only Approved orders; safe retries; cancel_all
    broker.py     Broker protocol, SimBroker, SimMarket, FaultPlan  latency, partial fills, rejects, disconnects, duplicate fills
    recon.py      reconcile, three_way                            internal vs broker (vs administrator)
    book.py       LiveBook, BufferedDecile                        the Course 2 momentum book with the I7.5 turnover control
    runner.py     DeskRunner, RunConfig, summarize                the daily loop that wires it all together

No network and no real broker are used anywhere. Tests:
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with pytest python -m pytest course_lab/desk -q -p no:cacheprovider
"""
from . import _paths  # noqa: F401
from .book import BufferedDecile, LiveBook, live_strategy
from .broker import (Broker, BrokerDisconnected, BrokerSnapshot, FaultPlan, Outage, Quote, RejectWindow, SimBroker, SimConfig,
                     SimMarket, StaleWindow, SubmitTimeout)
from .calendars import HK, US, CalendarIncomplete, DayMap, ExchangeCalendar, Session, settlement_lag, weekday_calendar
from .clock import ClockSkewError, SimClock, SkewedClock, SkewMonitor, aware, local_date
from .orders import (OMS, Adjustment, BrokerMsg, IdConflict, MessageTape, MsgKind, Order, OrderIntent, OrderState, OType, Side,
                     WireOrder, client_order_id, replay_tape)
from .recon import Break, ReconReport, ThreeWayBreak, reconcile, three_way
from .risk import (Approved, Breach, GateContext, KillSwitch, Refused, RiskGate, max_order_notional, max_order_qty, price_band,
                   stale_quote, symbol_tradable)
from .router import Router
from .runner import DayLog, DeskRunner, RunConfig, summarize

__all__ = [n for n in dir() if not n.startswith("_")]
