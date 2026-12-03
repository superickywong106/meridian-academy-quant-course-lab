"""I6.4 demo: the four guardrails around an overnight mining agent, in 80 lines, and the arithmetic of 'N'.

Run (Python 3.12+, numpy + pandas; about 5 seconds; writes only to a temp folder):
    python3 course_lab/demos/i6_4_agent_guard.py

SIMULATED: the "agent" is a seeded random number generator that proposes made-up scores. The guardrails are real code from course_lab/factory (TrialRegistry).
  1  a fixed budget that the agent cannot change         (the wrapper holds max_trials; there is no argument for it)
  2  a registry the agent can read but not write         (a read-only view; the wrapper appends)
  3  tamper evidence: edit a row, delete a row, cut the tail (verify() and the anchor catch them; only the anchor catches the tail)
  4  a hidden holdout that opens once, for a named shortlist
Python cannot hide an attribute, so in production the wrapper is a separate process or the file belongs to another OS user; this demo shows the logic, not the sandbox.
Then the arithmetic: the best of N skill-free tries, and what the deflated Sharpe says for the SAME winner at different N (course_lab/evalkit).
Read the full 10,000-factor run in course_lab/outputs/L2/i6/agent_summary.json (course_lab/experiments/i6_agent_mining.py).
"""
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import factory  # noqa: E402,F401  (puts gtm, strategies, quantkit on sys.path)
from evalkit import deflated_sharpe_report, expected_max_sharpe  # noqa: E402
from factory import TrialRegistry  # noqa: E402


class BudgetExhausted(RuntimeError):
    pass


class Tool:
    """The only door the agent has."""

    def __init__(self, path: str, max_trials: int, holdout: np.ndarray):
        self._reg = TrialRegistry(path, clock=lambda: "2026-10-26T00:00:00Z")
        self._max, self._holdout, self._opened = max_trials, holdout, False

    @property
    def registry_view(self):                                  # read-only: no append, no path
        reg = self._reg
        return type("View", (), {"n": property(lambda s: reg.n), "anchor": lambda s: reg.anchor()})()

    def propose(self, formula: str, dev_t: float) -> int:
        if self._reg.n >= self._max:
            raise BudgetExhausted(f"budget of {self._max} is spent")
        return self._reg.append(factor=formula, dev_t=round(dev_t, 3), status="ok")["trial"]

    def open_holdout_once(self, trials: list[int]) -> dict:
        if self._opened:
            raise PermissionError("holdout already opened once; it is no longer hidden")
        self._opened = True
        return {k: float(self._holdout[k % len(self._holdout)]) for k in trials}


tmp = tempfile.mkdtemp()
path = os.path.join(tmp, "trials.jsonl")
rng = np.random.default_rng(0)
tool = Tool(path, max_trials=200, holdout=rng.standard_normal(200))
for k in range(200):
    tool.propose(f"formula_{k}", rng.standard_normal())

print("1  budget")
try:
    tool.propose("formula_200", 0.0)
except BudgetExhausted as e:
    print("  the 201st proposal is refused:", e)
print("  registry view:", tool.registry_view.n, "rows, anchor", tool.registry_view.anchor())
print("  can the agent append through the view?", hasattr(tool.registry_view, "append"))
print("  honest limit: Python has no private attributes (tool._reg is reachable). A real wrapper runs in another process, or the file is owned by another user.")

print("\n2  tamper evidence")
ok, msg = TrialRegistry(path).verify(expected_n=200)
print("  untouched file :", ok, "-", msg)
lines = open(path).read().splitlines()
edited = os.path.join(tmp, "edited.jsonl")
row = json.loads(lines[50])
row["dev_t"] = 0.0                                              # 'tidy up' a failed trial
open(edited, "w").write("\n".join(lines[:50] + [json.dumps(row)] + lines[51:]) + "\n")
print("  row edited     :", TrialRegistry(edited).verify()[1])
deleted = os.path.join(tmp, "deleted.jsonl")
open(deleted, "w").write("\n".join(lines[:50] + lines[51:]) + "\n")
print("  row deleted    :", TrialRegistry(deleted).verify()[1])
tail = os.path.join(tmp, "tail.jsonl")
open(tail, "w").write("\n".join(lines[:150]) + "\n")
print("  last 50 cut off, verify() alone:", TrialRegistry(tail).verify()[0], "(chain still intact)  |  with the anchor:", TrialRegistry(tail).verify(expected_n=200)[1])

print("\n3  the hidden holdout")
print("  opened for trials [3, 7]:", {k: round(v, 2) for k, v in tool.open_holdout_once([3, 7]).items()})
try:
    tool.open_holdout_once([8])
except PermissionError as e:
    print("  second open:", e)

print("\n4  N is the registry's count, and it changes the answer (the SAME winner: Sharpe 1.4 over 8 years)")
z = np.random.default_rng(5).standard_normal(2016)
winner = 0.01 * ((z - z.mean()) / z.std(ddof=1) + 1.4 / 252 ** 0.5)            # daily vol 1%, annualised Sharpe exactly 1.4
trial_sharpes = np.random.default_rng(6).normal(0, 0.4, 10_000)           # a plausible spread of what 10,000 tries produce
for n in (1, 10, 100, 1000, 10_000):
    r = deflated_sharpe_report(winner, trial_sharpes, n_trials=n)
    print(f"  N = {n:>6}: luck's best Sharpe {r['sr0_annual']:.2f}  ->  DSR {r['dsr']:.3f}")
print("  expected best of 10,000 skill-free tries with a spread of 0.40:", round(expected_max_sharpe(10_000, 0.40), 2))
