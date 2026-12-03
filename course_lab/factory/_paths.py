"""Make the course_lab modules importable: gtm, strategies (beside this package) and quantkit (in toolkit/).

They are plain modules, not packages, so every course file does the same sys.path dance. This does it once.
If you run a copy of the factory somewhere else, put course_lab/ and course_lab/toolkit/ on PYTHONPATH.
"""
from __future__ import annotations

import os
import sys

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (LAB, os.path.join(LAB, "toolkit")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
