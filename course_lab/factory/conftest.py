"""Shared fixtures. Building the Ground-Truth Market takes ~1.5 s, so it is built once per session."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # course_lab/, so `import factory` works

import pytest  # noqa: E402

from factory import FactoryConfig, GTMData  # noqa: E402


@pytest.fixture(scope="session")
def panel():
    return GTMData().load(FactoryConfig(cost_mult=1.0))


@pytest.fixture(scope="session")
def cfg():
    return FactoryConfig(cost_mult=1.0)


def pytest_collection_modifyitems(items):
    """Warnings are failures in this package (lesson E1.5): yellow text stops nothing, a red test does."""
    for item in items:
        item.add_marker(pytest.mark.filterwarnings("error"))
