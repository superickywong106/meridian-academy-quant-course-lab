"""Put course_lab/ (gtm, strategies) and course_lab/toolkit on sys.path, as the factory does. desk reads the factory; it never edits it."""
from __future__ import annotations

import os
import sys

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (LAB, os.path.join(LAB, "toolkit")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
