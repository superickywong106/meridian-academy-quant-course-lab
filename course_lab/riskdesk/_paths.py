"""Put course_lab/, course_lab/toolkit and course_lab/experiments on sys.path (read-only imports of desk, gtm, strategies, i7_common)."""
from __future__ import annotations

import os
import sys

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (LAB, os.path.join(LAB, "toolkit"), os.path.join(LAB, "experiments")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
