"""I4.5 demo: (1) the decision-day rule for a timestamped event, and (2) the cache bug that made our negative control equal the strategy.

Run (numpy + pandas only, about 30 s; imports the factory read-only):
    python3 course_lab/demos/i4_5_decision_day_and_cache.py

Part 1  decision_day(known_at, calendar): the first trading day whose CLOSE is at or after the moment the information is known. Weights decided at that close
        trade at the NEXT open (the T+1 rule). Toy calendar and toy timestamps (illustrative, not market data).
Part 2  The same event strategy run twice on the simulated event world: once with the real surprises, once with the surprises replaced by random numbers (a
        negative control). The factory's FeatureCache keys a feature by name, version, code, params and DATA VERSION OF THE PANEL, but not by the feature's own array.
        Two features with the same name and params therefore collide, and the control silently receives the real feature. We found this by writing the control
        and seeing it match the strategy to two decimals. The fix is to put the world into the feature's name or params.
"""
import os
import sys
import warnings

import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
import numpy as np  # noqa: E402
import i4_events as EV  # noqa: E402
from factory import FactoryConfig, FeatureCache, evaluate, panel_from_gtm  # noqa: E402
from factory.data import GTMData  # noqa: E402

# ---- Part 1 ----
cal = pd.to_datetime(["2024-05-06", "2024-05-07", "2024-05-08", "2024-05-09", "2024-05-10"])      # five trading days (toy)
close_time = pd.Timedelta(hours=16)


def decision_day(known_at: pd.Timestamp) -> pd.Timestamp:
    for day in cal:
        if known_at <= day + close_time:
            return day
    raise ValueError("information arrives after the calendar ends")


print("Part 1: when can a strategy act on it? (weights decided at the close of the decision day, filled at the next open)")
for label, ts in (("pre-open announcement, Wed 07:30", "2024-05-08 07:30"), ("post-close announcement, Wed 16:30", "2024-05-08 16:30"), ("filing accepted exactly at the close", "2024-05-08 16:00")):
    d = decision_day(pd.Timestamp(ts))
    print(f"  {label:42s} known_at {ts}  -> decision day {d.date()} ({d.day_name()}), fill at the open of the next trading day")

# ---- Part 2 ----
cfg = FactoryConfig(cost_mult=1.0)
g = GTMData().load(cfg).g
g2, events = EV.build_world(g)
pw = panel_from_gtm(g2)
cache = FeatureCache()
real = EV.event_strategy(events, g.r.shape, "timestamp", EV.HOLD_HONEST)
fake_events = events.copy()
fake_events["surprise"] = np.random.default_rng(99).standard_normal(len(events))
same_name = EV.event_strategy(fake_events, g.r.shape, "timestamp", EV.HOLD_HONEST)                         # same name, same params, DIFFERENT array
print("\nPart 2: the negative control, run through a shared cache")
print("  cache key of the real feature   :", cache.key(real.features[0], pw))
print("  cache key of the control feature:", cache.key(same_name.features[0], pw), " <- identical: a collision")
a = evaluate(real, cfg, data=pw, cache=cache)
b = evaluate(same_name, cfg, data=pw, cache=cache)
print(f"  real surprises    net Sharpe {a.net['sharpe']:5.2f}   gross {a.gross['sharpe']:5.2f}")
print(f"  random surprises  net Sharpe {b.net['sharpe']:5.2f}   gross {b.gross['sharpe']:5.2f}   <- the control 'works' as well as the strategy: that is a bug, not a result")
fixed = EV.event_strategy(fake_events, g.r.shape, "timestamp", EV.HOLD_HONEST, world="shuffled_surprises")
print("  cache key after naming the world:", cache.key(fixed.features[0], pw))
c = evaluate(fixed, cfg, data=pw, cache=cache)
print(f"  random surprises, fixed key  net Sharpe {c.net['sharpe']:5.2f}   gross {c.gross['sharpe']:5.2f}   <- what a control should look like")
