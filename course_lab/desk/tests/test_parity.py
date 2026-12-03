import numpy as np
import pytest

from desk import DeskRunner, LiveBook, RunConfig, SimConfig
from desk.tests.reference_book import reference_nav

IDEAL = SimConfig(latency_ms=0, fill_lo=1.0, pov_cap=1e9, max_gross=1e9)


def desk_nav(market, daymap, a, b, equity, sim=IDEAL, seed=0):
    run = DeskRunner(market, daymap, LiveBook(market), RunConfig(equity=equity, seed=seed), sim)
    logs = run.run(dates=[daymap.session(d).date for d in range(a, b)])
    return np.array([run.nav[d] for d in range(a, b)]), logs


@pytest.mark.parametrize("equity", [1e9, 250_000.0])
def test_desk_with_ideal_fills_equals_the_machinery_free_reference(market, daymap, equity):
    """Gate, router, OMS, simulated broker, reconciliation: with ideal execution they must not change the arithmetic."""
    a, b = 140, 420
    nav, logs = desk_nav(market, daymap, a, b, equity)
    book = LiveBook(market)
    ref = reference_nav(market, book.scores, book.uni, a, b, equity)
    assert np.max(np.abs(nav / ref - 1)) < 1e-8
    assert sum(sum(l.breaks.values()) for l in logs) == 0 and sum(l.rejects.total() for l in logs) == 0


def test_realistic_execution_stays_close_to_the_ideal_run_and_never_breaks_reconciliation(market, daymap):
    a, b = 140, 420
    ideal, _ = desk_nav(market, daymap, a, b, 250_000.0)
    real, logs = desk_nav(market, daymap, a, b, 250_000.0, SimConfig(), seed=4)
    assert abs(real[-1] / ideal[-1] - 1) < 0.01
    assert sum(sum(l.breaks.values()) for l in logs) == 0
    assert sum(l.fill_shares for l in logs) >= 0.99 * sum(l.accepted_shares for l in logs)
