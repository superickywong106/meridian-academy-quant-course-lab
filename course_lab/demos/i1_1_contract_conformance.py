"""I1.1 demo: the harness rejects a strategy that breaks its contract, and swapping strategies never touches the evaluator.

Run (numpy + pandas only, about 12 s):
    python3 course_lab/demos/i1_1_contract_conformance.py

Part 1: three different strategies, ONE evaluate() call line. Part 2: four planted portfolios that break the weights contract
(a NaN, gross over the cap, a weight on a stock that was not trading, the wrong shape). The harness rejects each; it never repairs.
Part 3: the two ways to ask for a flattering answer by accident, refused at the config.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from factory import ContractError, FactoryConfig, Strategy, evaluate, momentum_120_5, reversal_5d, strategy_zero  # noqa: E402
from factory.parts import NoSignal  # noqa: E402

cfg = FactoryConfig(cost_mult=1.0)
print("--- part 1: swap the strategy, keep the evaluator ---")
for strategy in (strategy_zero(), momentum_120_5(), reversal_5d()):
    print(evaluate(strategy, cfg).headline())            # <- the only line that mentions a strategy


class Bad:
    """A portfolio is just a class with weights(ctx, scores). These four each break one clause of the contract."""
    gross_cap = 2.0

    def __init__(self, kind):
        self.kind = kind

    def weights(self, ctx, scores):
        T, N = ctx.panel.shape
        w = np.zeros((T, N))
        live = np.flatnonzero(ctx.panel.pit[400])
        if self.kind == "nan":
            w[400, live[0]] = np.nan
        elif self.kind == "gross":
            w[400, live[:8]] = 0.5                         # 8 names x 0.5 = gross 4.0 on one day, against a cap of 2.0
        elif self.kind == "ghost":
            j, k = np.argwhere(~ctx.panel.pit)[0]
            w[j, k] = 0.05                                # a weight on a stock that was not trading that day
        elif self.kind == "shape":
            w = w[:-1]
        return w


print("--- part 2: four broken portfolios ---")
for kind in ("nan", "gross", "ghost", "shape"):
    try:
        evaluate(Strategy(f"bad_{kind}", (), NoSignal(), Bad(kind)), cfg)
    except ContractError as e:
        print(f"REJECTED  {e}")

print("--- part 3: flattering defaults are refused ---")
for label, make in (("no cost_mult given", lambda: FactoryConfig()),
                    ("same-bar fill without permission", lambda: FactoryConfig(cost_mult=1.0, execution="same_bar"))):
    try:
        make()
    except (TypeError, ValueError) as e:
        print(f"REFUSED   {label}: {str(e)[:110]}")
