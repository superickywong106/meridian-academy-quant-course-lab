import csv
import os

import numpy as np
import pytest

from desk import LiveBook, live_strategy
from factory import FactoryConfig, GTMData, evaluate

GRID = os.path.join(os.path.dirname(__file__), "..", "..", "outputs", "L2", "i7", "turnover_grid.csv")


def test_the_live_book_rule_reproduces_the_recorded_i7_5_pick():
    """The pre-registered pick (21 days, buffer 1.0, full adjustment) from course_lab/outputs/L2/i7/turnover_grid.csv, through the factory."""
    with open(GRID, newline="") as fh:
        row = next(r for r in csv.DictReader(fh) if (float(r["every_days"]), float(r["buffer_std"]), float(r["speed"])) == (21.0, 1.0, 1.0))
    cfg = FactoryConfig(cost_mult=1.0)
    ts = evaluate(live_strategy(), cfg, data=GTMData().load(cfg))
    assert ts.gross["sharpe"] == float(row["gross_sharpe"]) == 1.39
    assert ts.cost_net_sharpe["1x"] == float(row["net_sharpe_1x"]) == 1.23
    assert ts.cost_net_sharpe["2x"] == float(row["net_sharpe_2x"]) == 1.07
    assert ts.turnover_x == float(row["turnover_x"]) == 7.5


def test_targets_are_dollar_neutral_whole_shares_and_only_change_on_rebalance_days(market):
    book = LiveBook(market)
    nav, first = 1e6, None
    tg = {}
    for t in range(140, 175):
        tg = book.decide(t, nav)
        if t == 147:
            first = dict(tg)
    assert first and all(isinstance(q, int) and q != 0 for q in first.values())
    px = {s: market.last_price(s, 147) for s in first}
    long_v = sum(q * px[s] for s, q in first.items() if q > 0)
    short_v = -sum(q * px[s] for s, q in first.items() if q < 0)
    assert long_v == pytest.approx(nav, rel=0.02) and short_v == pytest.approx(nav, rel=0.02)   # gross 2.0 = 100% long, 100% short
    assert 35 <= sum(q > 0 for q in first.values()) <= 55
    assert book.last_rebalance == 168 and tg != first                                             # 147 + 21


def test_delisting_names_are_dropped_from_targets(market):
    day = next(d for d in sorted(market._delist) if d > 200)
    book = LiveBook(market)
    for t in range(140, day + 1):
        tg = book.decide(t, 1e6)
    assert not set(tg) & set(market.delisted(day))
