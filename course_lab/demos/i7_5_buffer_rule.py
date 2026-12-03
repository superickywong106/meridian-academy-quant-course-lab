"""I7.5 demo: the buffer rule, why an L1 turnover penalty IS a no-trade zone, and the whole-pipeline test for a buffered book.

Run (numpy + pandas; Part B also runs cvxpy if it is installed; about 20 s):
    python3 course_lab/demos/i7_5_buffer_rule.py
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with cvxpy python course_lab/demos/i7_5_buffer_rule.py      # adds the cvxpy check

Part A  the buffer rule on a toy ranking: enter at the entry line, exit only when the score falls `b` standard deviations below it.
Part B  the one-name problem  min  0.5 * a * (w - target)^2 + c * |w - held|:  the answer is a no-trade zone of half-width c / a around what you hold,
        and a trade to the EDGE of the zone, not to the target. Closed form, brute force, and (if installed) cvxpy agree.
Part C  the whole-pipeline truncation test (lesson I3.6) on the buffered momentum book: a clean buffer passes; a buffer whose standard deviation is taken
        over the WHOLE history (a typical AI-written shortcut) fails. The two books come from course_lab/experiments/i7_turnover.py.
Simulated data. Not investment advice.
"""
import os
import sys

import numpy as np

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [LAB, os.path.join(LAB, "experiments")]


def buffered_select(scores, held, k, b):
    """Top-k by score, but a name already held stays while its score >= (k-th best score) - b * std(scores). Returns the chosen indices."""
    order = np.argsort(-scores)
    line = scores[order[k - 1]] - b * scores.std()                      # entry line minus the buffer
    keep = [i for i in order if held[i] and scores[i] >= line][:k]
    chosen = list(keep)
    for i in order:
        if len(chosen) >= k:
            break
        if i not in chosen:
            chosen.append(i)
    return sorted(chosen)


print("Part A. toy: 12 names, hold the top 3; scores wobble a little each rebalance (b = buffer in standard deviations of the score)")
rng = np.random.default_rng(5)
true = np.linspace(2, -2, 12)
held_plain = np.zeros(12, bool)
held_buf = np.zeros(12, bool)
trades_plain = trades_buf = 0
for step in range(1, 7):
    s = true + rng.normal(0, 0.8, 12)
    plain = set(np.argsort(-s)[:3])
    buf = set(buffered_select(s, held_buf, 3, 0.5))
    new_plain, new_buf = np.zeros(12, bool), np.zeros(12, bool)
    new_plain[list(plain)] = True
    new_buf[list(buf)] = True
    if step > 1:
        trades_plain += int((new_plain != held_plain).sum())
        trades_buf += int((new_buf != held_buf).sum())
    held_plain, held_buf = new_plain, new_buf
    print(f"  rebalance {step}: plain top-3 {sorted(int(i) for i in plain)}   buffered {sorted(int(i) for i in buf)}")
print(f"  name-trades (buys + sells) over rebalances 2 to 6: plain {trades_plain}, buffered {trades_buf}")
print()

print("Part B. L1 turnover penalty = no-trade zone")
a, c = 4.0, 0.8                                                           # curvature (how much you care about missing the target) and the per-unit trading penalty
print(f"  half-width of the zone = c / a = {c / a:.2f}")
for held, target in [(0.00, 0.10), (0.00, 0.30), (0.20, 0.60), (0.50, 0.35), (0.50, 0.10)]:
    closed = held + np.sign(target - held) * max(abs(target - held) - c / a, 0.0)
    grid = np.linspace(-1, 1, 200001)
    brute = grid[np.argmin(0.5 * a * (grid - target) ** 2 + c * np.abs(grid - held))]
    line = f"  held {held:+.2f}  target {target:+.2f}  ->  closed form {closed:+.3f}   brute force {brute:+.3f}"
    try:
        import cvxpy as cp
        w = cp.Variable()
        cp.Problem(cp.Minimize(0.5 * a * cp.square(w - target) + c * cp.abs(w - held))).solve(solver=cp.CLARABEL)
        line += f"   cvxpy {float(w.value):+.3f}"
    except ImportError:
        line += "   cvxpy: not installed"
    print(line)
print()

print("Part C. whole-pipeline truncation test on the buffered momentum book (gap = largest change in the weights ON day t when the data after t is deleted)")
from i7_common import momentum_scores, setup  # noqa: E402
from i7_turnover import BufferedDecile  # noqa: E402
from factory import Context, FactoryConfig  # noqa: E402
from factory.testing import truncate_panel  # noqa: E402

g, panel = setup()
cfg = FactoryConfig(cost_mult=1.0)
DAYS = (300, 900, 1500, 2100, 2800)
for label, leak in (("clean buffer (std of the day's scores)", False), ("shortcut: std over the whole history", True)):
    pf = BufferedDecile(0.1, 21, 1.0, 1.0, leak=leak)
    W = pf.weights(Context(panel, cfg, cfg.rng()), momentum_scores(panel))
    gaps = []
    for t in DAYS:
        cut = truncate_panel(panel, t)
        Wt = pf.weights(Context(cut, cfg, cfg.rng()), momentum_scores(cut))
        gaps.append(float(np.abs(Wt[t] - W[t]).max()))
    print(f"  {label:<40} gaps at days {DAYS}: {[round(x, 4) for x in gaps]}  ->  {'PASS' if max(gaps) < 1e-12 else 'FAIL'}")
