"""I5.3 demo: a search budget the harness enforces. `max_trials` is written first; trial max+1 is refused until a dated amendment is appended.

Run (Python 3.12; about 40 s):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scikit-learn --with scipy python course_lab/demos/i5_3_search_budget.py
BudgetedRegistry subclasses the factory's TrialRegistry (the factory itself is read-only). A seeded random search over a ridge model's penalty and the book's no-trade band
stands in for the Optuna loop (the budget logic is the same: one check before every evaluate()). Budget 12; we ask for 15. Simulated data. Not investment advice.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "experiments")]
from factory import TrialRegistry  # noqa: E402
from i5_common import BandBook, MLSpec, cfg_for, load_world, make_strategy  # noqa: E402
from factory import evaluate  # noqa: E402


class BudgetExceeded(RuntimeError):
    pass


class BudgetedRegistry(TrialRegistry):
    def __init__(self, path, max_trials, clock):
        super().__init__(path, clock=clock)
        self.max_trials, self.amendments = max_trials, []

    def require_budget(self):                                            # call BEFORE the expensive part
        if self.n >= self.max_trials:
            raise BudgetExceeded(f"trial {self.n + 1} refused: budget of {self.max_trials} is spent; append a dated amendment (reason, approver) to continue")

    def amend(self, new_max, reason, approver, date):
        self.amendments.append({"date": date, "from": self.max_trials, "to": new_max, "reason": reason, "approver": approver})
        self.max_trials = new_max

    def append(self, **fields):                                          # backstop: even a caller that forgot require_budget() cannot write row max+1
        self.require_budget()
        return super().append(**fields, budget=self.max_trials, amendments=len(self.amendments))


W, panel = load_world()
reg = BudgetedRegistry(str(Path(tempfile.mkdtemp()) / "trials.jsonl"), max_trials=12, clock=lambda: "2026-10-26T00:00:00Z")
cfg = cfg_for()
rng = np.random.default_rng(3)
for k in range(1, 16):
    alpha, exit_frac = float(10 ** rng.uniform(0, 5)), float(rng.choice([0.10, 0.15, 0.25, 0.35]))
    try:
        reg.require_budget()
    except BudgetExceeded as e:
        print(f"  {e}")
        reg.amend(15, "three more penalties around the best region, pre-agreed with the reviewer", "research lead", "2026-10-26")
        print(f"  amendment appended: budget {reg.amendments[-1]['from']} -> {reg.amendments[-1]['to']} on {reg.amendments[-1]['date']} (approver: {reg.amendments[-1]['approver']})")
    pred, _ = W.scores(MLSpec(f"ridge_a{alpha:.0f}", ("mom", "rev", "vol", "size"), "dm20", "ridge", (("alpha", alpha),)))
    ts = evaluate(make_strategy(f"demo_ridge_a{alpha:.0f}_band{exit_frac}", "demo_search", W.to_scores(pred, np.isfinite(pred)), BandBook(0.10, exit_frac)), cfg, data=panel, registry=reg)
    print(f"trial {k:>2}: penalty {alpha:>9.1f}  band {exit_frac:.2f}  net Sharpe {ts.net['sharpe']:>5.2f}   N = {ts.n_trials}")
rows = reg.rows()
print(f"\nregistry: {reg.verify(expected_n=15)[1]}; last row carries budget={rows[-1]['budget']} amendments={rows[-1]['amendments']}; anchor {reg.anchor()}")
