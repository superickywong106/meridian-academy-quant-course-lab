"""A8.1 demo: what the one-change rule, the registry and a bar set in advance do to false discoveries in a simulated research sprint.

Run:  python3 course_lab/demos/a8_1_one_change_rule.py        (numpy + pandas via the factory, about 10 s, deterministic; writes only to a temp folder)
Needs nothing but the repo. It re-runs the 4,000 simulated sprints of experiments/a8_1_sprint_hygiene.py (same world, same seeds) and then replays ONE null-world sprint
through the real factory TrialRegistry (fixed clock) in both styles, and runs the one-change guard over each registry. It is a model of a research PROCESS (see a8_common.py),
not of a market: its numbers show which way each habit pushes, not your real false-discovery rate.
Simulated data. Not investment advice.
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
from a8_common import NIGHTS, RUNS, bar, best_of, one_change_violations  # noqa: E402
import a8_1_sprint_hygiene as exp  # noqa: E402

rows = {r["arm"]: r for r in exp.arms_table()}
print(f"{exp.N_SPRINTS} simulated sprints, 50 backtests each, 70% null worlds. A 'claim' = the sprint's best run clears the bar.")
print(f"{'arm':<26} {'bar (SR)':>8}  {'claims in null worlds':>22}  {'false share of claims':>22}  {'finds the real edge':>20}")
for name in ("five_knobs_naive_t2", "five_knobs_as_practised", "five_knobs_all_logged", "one_change_no_count", "one_change_registry"):
    r = rows[name]
    print(f"{name:<26} {r['bar_annual_sharpe']:8.3f}  {100 * r['claim_rate_in_null_worlds']:21.1f}%  {100 * r['false_share_of_claims']:21.1f}%  {100 * r['power_real_and_correct']:19.1f}%")

s, fk, oc = exp.exemplar()
tmp = tempfile.mkdtemp()
print(f"\nExemplar: null world {s} (there is NO edge to find). Both styles get the same 50 backtests, logged in a factory.TrialRegistry:")
for label, runs, style, fam in (("five knobs overnight", fk, "best", "a8_1_five_knobs"), ("one change at a time", oc, "one_change", "a8_1_one_change")):
    reg = exp.write_registry(os.path.join(tmp, fam + ".jsonl"), runs, fam)
    ok, msg = reg.verify(RUNS)
    b = best_of(runs, style)
    bad = one_change_violations(reg.rows())
    print(f"  {label:<22} registry: {msg}; N = {reg.n}; guard flags {len(bad)} of {reg.n - 1} runs as 'changed more than one knob'; best run {b['run']}: SR {b['sr_hat']:.2f}")
    print(f"  {'':<22} bar at N = {NIGHTS} (a notebook that counts nights): {bar(NIGHTS):.3f} -> {'CLAIM' if b['sr_hat'] >= bar(NIGHTS) else 'no claim'};  bar at N = {RUNS} (the registry): {bar(RUNS):.3f} -> {'CLAIM' if b['sr_hat'] >= bar(RUNS) else 'no claim'}")
print("\nThe guard, on the one-change registry: 0 violations is the rule working. On the five-knob registry it names every run that cannot be attributed to a single change.")
