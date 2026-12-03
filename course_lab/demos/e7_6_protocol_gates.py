"""E7.6 demo: the kill gates as code, with tests, filed against run IDs.

Run (numpy + pandas only; needs the outputs of course_lab/experiments/e7_walkforward.py, already in the repo):
    python3 course_lab/demos/e7_6_protocol_gates.py          # prints the post-mortem table and runs the checks
    python3 -m pytest course_lab/demos/e7_6_protocol_gates.py -q   # the same checks as pytest tests (if pytest is installed)

The two gates are the ones written down BEFORE the experiment ran (see the docstring of e7_walkforward.py):
    A  survives double costs:   net Sharpe at 2x costs > 0
    B  beats the baseline:      net Sharpe at 1x costs > buy-and-hold Sharpe
A variant that fails either gate is KILLED. verdict() below is the whole policy; the tests make sure the post-mortem file can
never drift away from the data it is filed against: change a gate, a number or a run ID and a test goes red.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

E7 = Path(__file__).resolve().parents[1] / "outputs" / "L1" / "e7"
REGISTRY = pd.read_csv(E7 / "registry.csv")
GATES = json.loads((E7 / "kill_gates.json").read_text())
MARKET = GATES["market_buy_hold_sharpe"]


def verdict(net_1x: float, net_2x: float, market: float = MARKET) -> tuple[str, str]:
    reasons = []
    if not net_2x > 0:
        reasons.append("fails 2x costs")
    if not net_1x > market:
        reasons.append("does not beat buy-and-hold")
    return ("KILL", "; ".join(reasons)) if reasons else ("KEEP-ON-WATCH", "passes A and B")


def run_id(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]


def row(family: str, p1: int, p2: int) -> pd.Series:
    return REGISTRY[(REGISTRY.family == family) & (REGISTRY.param_1 == p1) & (REGISTRY.param_2 == p2)].iloc[0]


# ---------------------------------------------------------------------------------------------- tests
def test_as_built_strategy_zero_is_killed():
    r = row("strategy_zero", 20, 10)
    assert (r.net_sharpe_1x, r.net_sharpe_2x) == (0.01, -0.43)
    assert verdict(r.net_sharpe_1x, r.net_sharpe_2x) == ("KILL", "fails 2x costs; does not beat buy-and-hold")


def test_no_strategy_zero_variant_survives():
    sz = REGISTRY[REGISTRY.family == "strategy_zero"]
    assert len(sz) == 60
    assert all(verdict(a, b)[0] == "KILL" for a, b in zip(sz.net_sharpe_1x, sz.net_sharpe_2x))
    assert sz.net_sharpe_1x.max() < MARKET


def test_stored_verdicts_match_the_policy():
    for r in REGISTRY.itertuples():
        assert verdict(r.net_sharpe_1x, r.net_sharpe_2x)[0] == r.verdict, r.run_id


def test_run_ids_are_recomputable():
    cfg = {"family": "breakout", "params": [20, 10], "universe": "point_in_time", "execution": "t+1_open", "cost_mult": 1,
           "gtm_seed": 3, "eval_start_day": 252}
    assert run_id(cfg) == row("strategy_zero", 20, 10).run_id


def test_the_filter_can_pass_something_but_barely():
    """A gate that kills everything has not been shown to work. One of 84 variants passes, by one hundredth of a Sharpe point."""
    passed = REGISTRY[REGISTRY.verdict != "KILL"]
    assert len(passed) == 1 and (passed.iloc[0].param_1, passed.iloc[0].param_2) == (180, 10)
    assert passed.iloc[0].net_sharpe_2x == 0.01


def main():
    print(f"market buy-and-hold Sharpe (Y01-Y12): {MARKET} | variants filed: {len(REGISTRY)} "
          f"(Strategy Zero {GATES['trial_count_N']['strategy_zero']}, momentum {GATES['trial_count_N']['momentum']})")
    print("\nPOST-MORTEM TABLE")
    print(f"{'what':56s} {'run id':9s} {'net 1x':>7s} {'net 2x':>7s}  verdict / reason")
    for r in GATES["post_mortem_rows"]:
        print(f"{r['name']:56s} {r.get('run_id', '-'):9s} {r['net_sharpe_1x']:7.2f} {r['net_sharpe_2x']:7.2f}  {r['verdict']}: {r['reason']}")
    print("\nCOUNTS (variants / fail 2x / fail baseline / killed / kept on watch)")
    for fam, c in GATES["counts"].items():
        print(f"  {fam:14s} {c['variants']:3d} / {c['fail_gate_A_2x']:3d} / {c['fail_gate_B_market']:3d} / {c['killed']:3d} / {c['kept_on_watch']:3d}"
              f"   best net Sharpe {c['best_net_sharpe_1x']:5.2f}, median {c['median_net_sharpe_1x']:5.2f}")
    print("\nCHECKS")
    for t in [test_as_built_strategy_zero_is_killed, test_no_strategy_zero_variant_survives, test_stored_verdicts_match_the_policy,
              test_run_ids_are_recomputable, test_the_filter_can_pass_something_but_barely]:
        t()
        print(f"  PASS  {t.__name__}")


if __name__ == "__main__":
    main()
