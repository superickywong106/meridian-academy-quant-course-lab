"""I3.6 demo: the truncation test on a WHOLE pipeline (features -> signal -> portfolio), not one feature.

Run (numpy + pandas only; imports the factory read-only; about 20 s):
    python3 course_lab/demos/i3_6_pipeline_truncation.py

Two versions of the lab strategy (lesson I3.6): a clean one, and an 'AI-written' one whose neutraliser subtracts each sector's average score over the
WHOLE history. Both use the same feature, and the feature passes the factory's perturbation test in both. Only a test that runs the
whole pipeline on a market cut off at day t can see the difference.
    gap(t) = largest |weight on day t with all the data  -  weight on day t when the data after t is deleted|     must be exactly 0
Simulated data. Not investment advice.
"""
import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "experiments")]
from factory import FactoryConfig  # noqa: E402
from factory.data import GTMData  # noqa: E402
from factory.parts import Momentum  # noqa: E402
from factory.testing import perturbation_gap, truncate_panel  # noqa: E402
from i3_lab_ship import make_strategy, pipeline_weights  # noqa: E402

cfg = FactoryConfig(cost_mult=1.0)
panel = GTMData().load(cfg)
DAYS = (300, 900, 1500, 2100, 2800)


def pipeline_truncation_gap(strategy):
    W = pipeline_weights(strategy, panel, cfg)                                           # all the data
    gaps = [float(np.abs(pipeline_weights(strategy, truncate_panel(panel, t), cfg)[t] - W[t]).max()) for t in DAYS]
    return gaps


print("feature perturbation test (change returns after day t; features up to t must not move):", perturbation_gap(Momentum(120, 5), panel))
for name, st in (("clean pipeline", make_strategy(21, True, True)), ("AI-written neutraliser", make_strategy(21, True, True, leak=True))):
    gaps = pipeline_truncation_gap(st)
    print(f"{name:<24} gaps at days {DAYS}: {[round(x, 4) for x in gaps]}  ->  {'PASS' if max(gaps) < 1e-12 else 'FAIL'}")
