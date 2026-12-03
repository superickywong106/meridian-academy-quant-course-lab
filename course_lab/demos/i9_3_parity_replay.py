"""I9.3 demo: replay the Ground-Truth Market through a LIVE feature engine one day at a time, compare every cell with the research feature, plant a one-bar bug, triage the diff like an
incident, and run the golden-day test.

Run (Python 3.12, pandas 3.0.5, numpy 2.5.4; about 20 s):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 python course_lab/demos/i9_3_parity_replay.py

Research = factory.parts.Momentum(120, 5) and Reversal(5) (read-only). Live = course_lab/experiments/i9_parity_lib.py, a SIMULATED live engine (it sees one day at a time and keeps its
own state). Hypothetical backtest on simulated data. Not investment advice.
"""
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "toolkit"), str(LAB / "experiments")]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import i9_parity_lib as P  # noqa: E402
from factory import FactoryConfig, GTMData  # noqa: E402
from factory.parts import Momentum, Reversal  # noqa: E402

panel = GTMData().load(FactoryConfig(cost_mult=1.0))
g, N = panel.g, panel.g.r.shape[1]
print(f"numpy {np.__version__} | pandas {pd.__version__} | {g.r.shape[0]:,} days x {N} slots\n")


def parity_test(research, live, label, rtol=1e-9, atol=1e-12):
    """The test CI runs. Value for value, not Sharpe for Sharpe."""
    rep = P.compare(research, live, rtol=rtol, atol=atol)
    ok = rep["mismatch_cells_total"] == 0
    print(f"  {'PASS' if ok else 'FAIL'}  {label:<44} mismatching cells {rep['mismatch_cells_total']:>9,} of {rep['cells_with_a_research_value']:>9,} | bit-identical {str(rep['bit_identical']):<5} | max abs diff {rep['max_abs_diff']:.2e}")
    return rep


for fname, feat in (("momentum 120/5", Momentum(120, 5)), ("reversal 5", Reversal(5))):
    key = fname.split()[0]
    research = np.asarray(feat.compute(panel))
    print(f"FEATURE {fname}")
    parity_test(research, P.replay(P.make_live(key, N, index_mode="log"), g, panel), "L0 same arithmetic as research")
    parity_test(research, P.replay(P.make_live(key, N, index_mode="cumprod"), g, panel), "L1 idiomatic live code: idx = idx * (1 + r)")
    bug = P.replay(P.make_live(key, N, index_mode="log", bug="stale_bar"), g, panel)
    rep = parity_test(research, bug, "L2 one-bar timing bug")
    t0, i0 = rep["first_mismatch_day_slot"]
    print(f"        first mismatching cell (day, slot) = {rep['first_mismatch_day_slot']}: research {research[t0, i0]:+.6f}, live {bug[t0, i0]:+.6f}")
    print(f"        triage: {P.triage(research, bug)}")
    cold = P.replay(P.make_live(key, N, index_mode="log"), g, panel, start=2000)
    parity_test(research[2000:], cold[2000:], "L3 restart on day 2000, empty history")
    eng = P.make_live(key, N, index_mode="log")
    eng.warm_up(g.r[1870:2000], g.age[1870:2000])
    warm = P.replay(eng, g, panel, start=2000)
    parity_test(research[2000:], warm[2000:], "L3b restart + 130-day warm-up")
    print()

print("TOLERANCE IS A POLICY, not a guess: for rolling volatility (pandas rolling std vs two incremental recipes) the saved experiment measured")
import json  # noqa: E402
for k, v in json.load(open(LAB / "outputs" / "L2" / "i9" / "parity_float_tolerance.json")).items():
    print(f"  {k:<58} bit-identical in {v['bit_identical_cells_pct']:>4}% of cells | max relative diff {v['max_rel_diff']:.1e} | cells over 1e-9: {v['cells_over_1e-9']}")

print("\nGOLDEN DAY: frozen inputs (131 days x 40 slots) and the research value for day 2000; CI replays them through a cold engine")
gi = pd.read_csv(LAB / "outputs" / "L2" / "i9" / "golden_day_inputs.csv", float_precision="round_trip")      # the default float parser is not round-trip exact
rr, aa, pp = (gi.pivot(index="offset", columns="slot", values=c).to_numpy() for c in ("r", "age", "pit"))
eng = P.make_live("momentum", rr.shape[1], index_mode="log")
for k in range(131):
    out = eng.on_close(rr[k], aa[k].astype(int), pp[k].astype(bool))
want = json.load(open(LAB / "outputs" / "L2" / "i9" / "parity_golden_day.json"))
slots = want["slots"]
mom = np.asarray(Momentum(120, 5).compute(panel))[2000, slots]
print(f"  inputs sha256 (first 16) {want['inputs_sha256_16']} | replay within the 1e-9 policy: {np.allclose(out, mom, rtol=1e-9, atol=1e-12)} | bit-identical: {np.array_equal(out, mom)} | "
      f"max relative diff {np.max(np.abs(out - mom) / np.abs(mom)):.1e}")
print(f"  live engine's own output hash {want['live_output_sha256_16']}: a regression test on the engine itself (this one IS bit-exact run to run)")
