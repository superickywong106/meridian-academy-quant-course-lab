"""Shared fixtures. The Ground-Truth Market takes ~1.5 s to build, so it is built once per session."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # course_lab/, so `import desk` works

import pytest  # noqa: E402

import gtm  # noqa: E402
from desk import DayMap, SimMarket  # noqa: E402


@pytest.fixture(scope="session")
def g():
    return gtm.generate()


@pytest.fixture(scope="session")
def market(g):
    return SimMarket(g)


@pytest.fixture(scope="session")
def daymap(g):
    return DayMap.from_gtm_dates(g.dates)


def pytest_collection_modifyitems(items):
    """Warnings are failures in this package (lesson E1.5): yellow text stops nothing, a red test does."""
    for item in items:
        item.add_marker(pytest.mark.filterwarnings("error"))
