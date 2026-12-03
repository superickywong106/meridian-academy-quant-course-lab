"""I8.5 demo: a crisis playbook as data, a checker that rejects vague rows, and a dry run of the rules through the Y05 crash.

Run (numpy + pandas + scipy + scikit-learn; about 10 s; run course_lab/experiments/i8_streams.py first):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scipy --with scikit-learn python course_lab/demos/i8_5_playbook_check.py

Part A  The checker. A playbook row is trigger -> action -> who -> time limit. A row passes only if its trigger is a number computed from data the desk already logs, its action is an exposure
        multiplier, its owner is a named role, its time limit is a number of trading days, and it uses none of the words that let discretion back in. It runs on (1) the playbook below and (2) the
        kind of playbook an AI assistant writes when asked 'write me a crisis playbook': both are printed.
Part B  A dry run of the three rules on Book A (equal capital across the five strategies of lesson I8.4, the book that is diversified until the day it isn't), Y02-Y12. It prints WHEN each
        rule fired and what exposure the book carried through the crash window (stream days 1083-1128). It is a test of the mechanics, not a performance claim: the rules were written
        before this run, and no return statistic is printed.
Part C  The test an assistant must pass before an overlay is believed: the exposure on day t may not see day t's return. Perturb one return and the scale must not move up to and including that day.
Simulated data. Not investment advice.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [LAB, os.path.join(LAB, "experiments"), os.path.join(LAB, "toolkit")]
import i8_common as C  # noqa: E402
import i8_overlays as O  # noqa: E402

MEASURES = {"vol_ratio": "book 60-day volatility divided by the median of that volatility over 252 days", "drawdown": "book equity divided by its high-water mark, minus 1"}
BANNED = ("discretion", "consider", "as appropriate", "if needed", "judgement", "judgment", "monitor closely", "review as necessary", "may reduce", "where possible")
PLAYBOOK = [
    {"id": "Y1", "name": "volatility up", "measure": "vol_ratio", "threshold": 1.5, "action": "exposure = median volatility / current volatility, floor 0.25",
     "exposure": "formula", "owner": "risk system (automatic)", "time_limit_days": 5, "after": "PM and CRO read the log within 5 trading days"},
    {"id": "O1", "name": "drawdown", "measure": "drawdown", "threshold": -0.08, "action": "exposure 0.5", "exposure": 0.5, "owner": "PM, countersigned by CRO", "time_limit_days": 63,
     "after": "restore when drawdown is inside 4%, or at day 63 with a written review, whichever is first"},
    {"id": "R1", "name": "book stop", "measure": "drawdown", "threshold": -0.15, "action": "exposure 0 (flat)", "exposure": 0.0, "owner": "CRO", "time_limit_days": 5,
     "after": "written review; restart only at exposure 0.5 and only by a dated amendment to this card"},
]
AI_PLAYBOOK = [
    {"id": "A1", "name": "market stress", "measure": "", "threshold": None, "action": "consider reducing exposure where possible", "exposure": None, "owner": "the team", "time_limit_days": None, "after": "monitor closely"},
    {"id": "A2", "name": "large drawdown", "measure": "drawdown", "threshold": None, "action": "reduce risk as appropriate at the PM's discretion", "exposure": None, "owner": "PM", "time_limit_days": None, "after": ""},
]


def check(rows):
    problems = []
    for r in rows:
        why = []
        if r["measure"] not in MEASURES:
            why.append("trigger is not a measure the desk logs")
        if not isinstance(r["threshold"], (int, float)):
            why.append("trigger has no threshold")
        if r["exposure"] is None:
            why.append("action is not an exposure multiplier")
        if not re.search(r"\b(CRO|PM|risk system)\b", r["owner"] or ""):
            why.append("owner is not a named role")
        if not isinstance(r["time_limit_days"], int):
            why.append("no time limit in trading days")
        text = " ".join(str(v) for v in r.values()).lower()
        hit = [b for b in BANNED if b in text]
        if hit:
            why.append("discretion words: " + ", ".join(hit))
        problems.append((r["id"], why))
    return problems


for label, rows in (("our playbook", PLAYBOOK), ("a typical AI-written playbook", AI_PLAYBOOK)):
    print(f"Part A. checker on {label}")
    for rid, why in check(rows):
        print(f"  {rid}: {'PASS' if not why else 'FAIL  ' + '; '.join(why)}")

print("\nPart B. dry run on Book A, Y02-Y12")
X, costs, gross, books, summ = O.books()
r = books["A equal-capital five"]["r"]
T = len(r)
sd = pd.Series(r).rolling(60).std().shift(1)
ref = sd.rolling(252, min_periods=60).median()
ratio = (sd / ref).fillna(1.0).to_numpy()
s = np.ones(T)
eq = peak = 1.0
cut = False
cut_days = 0
stopped_until = -1
fires = {"Y1": [], "O1": [], "R1": []}
flat_days = 0
for t in range(T):
    vol_scale = float(np.clip(1.0 / ratio[t], 0.25, 1.0)) if ratio[t] > 1.5 else 1.0
    if vol_scale < 1.0 and (not fires["Y1"] or t - fires["Y1"][-1] > 21):
        fires["Y1"].append(t)
    if t <= stopped_until:
        expo = 0.0
    else:
        expo = vol_scale * (0.5 if cut else 1.0)
    s[t] = expo
    flat_days += expo == 0.0
    eq *= 1 + expo * r[t]
    peak = max(peak, eq)
    dd = eq / peak - 1
    if t > stopped_until:
        if dd <= -0.15:
            fires["R1"].append(t)
            stopped_until = t + 63
            cut, cut_days = True, 0                                       # after the review the book restarts at exposure 0.5
            peak = eq                                                     # the written review resets the high-water mark
            continue
        if not cut and dd <= -0.08:
            cut = True
            cut_days = 0
            fires["O1"].append(t)
        elif cut:
            cut_days += 1
            if dd >= -0.04 or cut_days >= 63:
                cut = False
lo, hi = O.CE[0] - O.WIN, O.CE[1] - O.WIN
print(f"  days are stream days (0 = first day of Y01; the book is scored from day 252); the Y05 crash window is days {lo + O.WIN} to {hi + O.WIN}")
for k in ("Y1", "O1", "R1"):
    d = [x + O.WIN for x in fires[k]]
    print(f"  {k}: fired {len(d):2d} times; first at stream day {d[0] if d else '-'}; in the crash window: {sum(1 for x in fires[k] if lo <= x < hi)}")
w = s[lo:hi]
print(f"  exposure in the crash window: first day {w[0]:.2f}, lowest {w.min():.2f}, average {w.mean():.2f}; days flat in the whole run {int(flat_days)} of {T}")
print(f"  all three rules at once: average exposure over the run {s.mean():.2f}")

print("\nPart C. the causality test for an overlay (volatility scaling, as in course_lab/experiments/i8_overlays.py)")
rng = np.random.default_rng(5)
x = rng.normal(0.0004, 0.01, 1000)
a = O.scale_vol(x)
y = x.copy()
y[500] += 0.2                                                           # a +20% shock on day 500
b = O.scale_vol(y)
assert np.array_equal(a[:501], b[:501]), "the scale on day t saw day t's return"
print(f"  scale unchanged up to and including day 500: True; the scale on day 501 moved from {a[501]:.3f} to {b[501]:.3f} (it reacts the day AFTER the shock)")
leaky = pd.Series(x).rolling(60).std().fillna(x.std()).to_numpy()      # the version an assistant writes: no shift(1), so day t's own return is in the window
leaky_y = pd.Series(y).rolling(60).std().fillna(x.std()).to_numpy()
print(f"  the same rolling std WITHOUT shift(1): day 500 moved from {leaky[500]:.4f} to {leaky_y[500]:.4f}: the test fails, as it should")
