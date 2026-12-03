"""Shared fixtures. The Ground-Truth Market takes ~1.5 s to build, so it is built once per session."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # course_lab/, so `import riskdesk` and `import desk` work

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def world():
    from riskdesk.world import get_world
    return get_world()


def pytest_collection_modifyitems(items):
    """Warnings are failures here too (lesson E1.5)."""
    for item in items:
        item.add_marker(pytest.mark.filterwarnings("error"))
