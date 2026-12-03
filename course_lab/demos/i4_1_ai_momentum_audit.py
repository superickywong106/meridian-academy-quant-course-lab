"""I4.1 demo: two plausible-looking 'AI-written' momentum features, and the one test that catches both.

Run (numpy + pandas only, about 25 s; imports the factory read-only):
    python3 course_lab/demos/i4_1_ai_momentum_audit.py

Three features on the Ground-Truth Market (seed 3, evaluation from index 252), each through the factory at 1x costs:
  clean   the 120/5 momentum score divided by the stock's trailing 60-day volatility                  (point-in-time)
  leak A  the same score, but ranked with pandas rank() on its default axis: each stock against its OWN WHOLE HISTORY, not against other stocks that day
  leak B  the same score divided by each slot's standard deviation over the WHOLE sample
Then the perturbation test (rewrite the returns AFTER day t; does any score on or before day t change?) and the truncation test (weights on day t, with and
without the data after t). Both must be exactly 0.0.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
import warnings
warnings.filterwarnings("ignore")
import i4_momentum as M  # noqa: E402
from factory import FactoryConfig, FeatureCache, evaluate  # noqa: E402
from factory.data import GTMData  # noqa: E402
from factory.testing import perturbation_gap  # noqa: E402

cfg = FactoryConfig(cost_mult=1.0)
panel = GTMData().load(cfg)
cache = FeatureCache()
cases = [("clean: vol-scaled 120/5", M.VolScaledMomentum(120, 5, 60), M.volscaled_strategy(60)),
         ("leak A: rank() on axis 0", M.LeakyMomentumRankAxis(), M.leaky_strategy(M.LeakyMomentumRankAxis())),
         ("leak B: full-sample volatility", M.LeakyVolScaledMomentum(), M.leaky_strategy(M.LeakyVolScaledMomentum()))]
print(f"{'feature':34s} {'gross':>6s} {'net':>6s}  {'perturbation gap':>17s}  {'truncation gap':>15s}  verdict")
for label, feat, strat in cases:
    ts = evaluate(strat, cfg, data=panel, cache=cache)
    gap = perturbation_gap(feat, panel)
    tg = M.truncation_gap(strat, panel, cfg, days=(300, 1500, 2800))
    print(f"{label:34s} {ts.gross['sharpe']:6.2f} {ts.net['sharpe']:6.2f}  {gap:17.4f}  {tg:15.4f}  {'PASS' if gap == 0 and tg == 0 else 'FAIL: the future leaked in'}")
print("\nNeither leak looks 'too good to be true': one is far WORSE than the clean score, one is a hair better. Only the tests see them.")
