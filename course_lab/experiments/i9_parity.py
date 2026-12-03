"""I9.3 experiment: research <-> live feature parity. Replay the Ground-Truth Market day by day through an incremental live engine, compare every cell with the
vectorised research feature, plant a one-bar timing bug, and see what the P&L says versus what the parity test says.

Run (about 1 minute; deterministic):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 python course_lab/experiments/i9_parity.py

The research side is the factory (course_lab/factory, imported READ-ONLY): Momentum(120, 5) with the weekly decile book (momentum_120_5, the planted slow edge) and
Reversal(5) with the daily decile book (reversal_5d, the planted fast edge). The live side is course_lab/experiments/i9_parity_lib.py (a SIMULATED live engine:
the Ground-Truth Market has no live feed; "live" here means 'sees one day at a time and keeps its own state').

Outputs (course_lab/outputs/L2/i9/):
  parity_matrix.csv       feature x live implementation: bit-identical?, mismatching cells, largest relative difference, identical weights, gross and net Sharpe
  parity_triage.json      the stale-bar bug classified like an incident (share of cells equal to research one bar earlier)
  parity_float_tolerance.json  rolling volatility: pandas vs two incremental recipes: how big the float differences are, so the tolerance can be MEASURED
  parity_golden_day.json  the frozen golden day (inputs hash, expected values, what exact/tolerant replay gives) + golden_day_inputs.csv (the inputs)
  parity_summary.json     headline numbers for the lesson
"""
from __future__ import annotations

import hashlib
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i9_common as C  # noqa: E402
import i9_parity_lib as P  # noqa: E402
import quantkit as qk  # noqa: E402
from factory import FactoryConfig, GTMData, GTMExecution, momentum_120_5, reversal_5d  # noqa: E402
from factory.contracts import Context  # noqa: E402
from factory.parts import Momentum, Reversal  # noqa: E402

warnings.filterwarnings("ignore")
COLD_START_DAY = 2000
GOLDEN_DAY, GOLDEN_SLOTS = 2000, 40


def overlap_pct(Wa: np.ndarray, Wb: np.ndarray, rows: slice) -> float:
    """Share of the research book's dollars (gross) that the other book also holds, on the same side, averaged over days that hold a book."""
    a, b = Wa[rows], Wb[rows]
    same = np.sign(a) == np.sign(b)
    common = np.where(same, np.minimum(np.abs(a), np.abs(b)), 0.0).sum(axis=1)
    gross = np.abs(a).sum(axis=1)
    ok = gross > 0
    return float(100 * np.mean(common[ok] / gross[ok]))


def book(strategy, scores, panel, cfg, sim):
    ctx = Context(panel, cfg, cfg.rng())
    W = strategy.portfolio.weights(ctx, scores)
    f = sim.run(panel, W, cfg)
    return W, qk.tear_sheet(f.gross, start=C.START)["sharpe"], qk.tear_sheet(f.net, start=C.START)["sharpe"]


def main():
    cfg = FactoryConfig(cost_mult=1.0)
    panel = GTMData().load(cfg)
    g = panel.g
    sim = GTMExecution()
    N = g.r.shape[1]
    feats = {"momentum": (Momentum(120, 5), momentum_120_5()), "reversal": (Reversal(5), reversal_5d())}
    rows, triage_out = [], {}
    for fname, (feat, strat) in feats.items():
        research = np.asarray(feat.compute(panel))
        W0, g0, n0 = book(strat, research, panel, cfg, sim)
        rows.append({"feature": fname, "live_implementation": "research (the reference)", "bit_identical": True, "mismatch_cells": 0, "mismatch_share_pct": 0.0, "max_abs_diff": 0.0,
                     "weights_identical_rows_pct": 100.0, "book_overlap_pct": 100.0, "gross_sharpe": g0, "net_sharpe": n0, "first_mismatch": ""})
        variants = [("L0 same arithmetic as research (log-sum index)", dict(index_mode="log"), 0, False),
                    ("L1 idiomatic live code (idx = idx * (1 + r))", dict(index_mode="cumprod"), 0, False),
                    ("L2 one-bar timing bug (reads history before pushing today)", dict(index_mode="log", bug="stale_bar"), 0, False),
                    (f"L3 restart on day {COLD_START_DAY}, empty history", dict(index_mode="log"), COLD_START_DAY, False),
                    (f"L3b restart on day {COLD_START_DAY}, 130-day warm-up first", dict(index_mode="log"), COLD_START_DAY, True)]
        for label, kw, start, warm in variants:
            eng = P.make_live(fname, N, **kw)
            if warm:
                eng.warm_up(g.r[start - 130:start], g.age[start - 130:start])
            live = P.replay(eng, g, panel, start=start)
            rep = P.compare(research, live, rows=slice(start, None))
            if start == 0:
                W, gs, ns = book(strat, live, panel, cfg, sim)
                same_rows = float(np.mean(np.all(W == W0, axis=1)) * 100)
                ov = overlap_pct(W0, W, slice(C.START, None))
            else:
                ctx = Context(panel, cfg, cfg.rng())
                W = strat.portfolio.weights(ctx, live)
                same_rows = float(np.mean(np.all(W[start:] == W0[start:], axis=1)) * 100)
                ov = overlap_pct(W0, W, slice(start, None))
                gs = ns = None
            rows.append({"feature": fname, "live_implementation": label, "bit_identical": rep["bit_identical"], "mismatch_cells": rep["mismatch_cells_total"],
                         "mismatch_share_pct": rep["mismatch_share_pct"], "max_abs_diff": rep["max_abs_diff"], "weights_identical_rows_pct": round(same_rows, 1), "book_overlap_pct": round(ov, 1),
                         "gross_sharpe": gs, "net_sharpe": ns, "first_mismatch": "" if rep["first_mismatch_day_slot"] is None else str(rep["first_mismatch_day_slot"]),
                         "nan_pattern_mismatch": rep["nan_pattern_mismatch_cells"]})
            if label.startswith("L2"):
                triage_out[fname] = {"compare": rep, "triage": P.triage(research, live)}
    matrix = pd.DataFrame(rows)
    # ------------------------------------------------------------------------------------------- float tolerance: rolling volatility
    r = g.r
    batch = pd.DataFrame(r).rolling(20).std().to_numpy()
    T = r.shape[0]
    ring_recompute = np.full(r.shape, np.nan)
    run_sum = np.full(r.shape, np.nan)
    s1, s2 = np.zeros(N), np.zeros(N)
    r0 = np.nan_to_num(r)
    for t in range(T):
        s1 += r0[t] - (r0[t - 20] if t >= 20 else 0.0)
        s2 += r0[t] ** 2 - ((r0[t - 20] ** 2) if t >= 20 else 0.0)
        if t >= 19:
            ring_recompute[t] = np.std(r[t - 19:t + 1], axis=0, ddof=1)
            run_sum[t] = np.sqrt(np.maximum((s2 - s1 * s1 / 20.0) / 19.0, 0.0))
    ok = np.isfinite(batch) & np.isfinite(ring_recompute)
    tol = {}
    for nm, arr in (("recompute the 20-day window each day (np.std, ddof=1)", ring_recompute), ("running sums (add today, subtract the day that left)", run_sum)):
        with np.errstate(all="ignore"):
            rel = np.abs(arr - batch) / np.abs(batch)
        tol[nm] = {"cells": int(ok.sum()), "bit_identical_cells_pct": round(100 * float((arr[ok] == batch[ok]).mean()), 1), "max_rel_diff": float(np.nanmax(np.where(ok, rel, np.nan))),
                   "cells_over_1e-9": int((rel[ok] > 1e-9).sum()), "cells_over_1e-12": int((rel[ok] > 1e-12).sum())}
    # ------------------------------------------------------------------------------------------- the golden day
    t0 = GOLDEN_DAY
    elig = np.flatnonzero(panel.pit[t0] & (g.age[t0] >= 130))[:GOLDEN_SLOTS]
    lo = t0 - 130
    gi = pd.DataFrame([(k, int(s), g.r[lo + k, s], int(g.age[lo + k, s]), int(panel.pit[lo + k, s])) for k in range(131) for s in elig], columns=["offset", "slot", "r", "age", "pit"])
    C.save_csv("golden_day_inputs", gi.assign(r=gi.r.map(lambda v: repr(float(v)))))
    in_hash = hashlib.sha256(gi.to_csv(index=False).encode()).hexdigest()[:16]
    mom_res = np.asarray(Momentum(120, 5).compute(panel))[t0, elig]
    eng = P.make_live("momentum", len(elig), index_mode="log")
    rr = gi.pivot(index="offset", columns="slot", values="r").to_numpy()
    aa = gi.pivot(index="offset", columns="slot", values="age").to_numpy()
    pp = gi.pivot(index="offset", columns="slot", values="pit").to_numpy().astype(bool)
    out = None
    for k in range(131):
        out = eng.on_close(rr[k], aa[k], pp[k])
    golden = {"day": t0, "slots": [int(s) for s in elig], "inputs_rows": int(len(gi)), "inputs_sha256_16": in_hash, "expected_from_research_first3": [repr(float(v)) for v in mom_res[:3]],
              "replay_first3": [repr(float(v)) for v in out[:3]], "replay_bit_identical_to_research": bool(np.array_equal(out, mom_res)),
              "replay_max_rel_diff": float(np.max(np.abs(out - mom_res) / np.abs(mom_res))), "replay_within_1e-12": bool(np.allclose(out, mom_res, rtol=1e-12, atol=0)),
              "live_output_sha256_16": hashlib.sha256(np.ascontiguousarray(out).tobytes()).hexdigest()[:16],
              "note": "the replay starts with an empty history inside the 131 input days, so its index base differs from research by float noise, not by a decision"}
    C.save_csv("parity_matrix", matrix)
    C.save_json("parity_triage", triage_out)
    C.save_json("parity_float_tolerance", tol)
    C.save_json("parity_golden_day", golden)
    mm = matrix.set_index(["feature", "live_implementation"])
    summ = {"versions": C.versions(),
            "momentum_research_gross_net": [float(mm.loc[("momentum", "research (the reference)"), "gross_sharpe"]), float(mm.loc[("momentum", "research (the reference)"), "net_sharpe"])],
            "reversal_research_gross_net": [float(mm.loc[("reversal", "research (the reference)"), "gross_sharpe"]), float(mm.loc[("reversal", "research (the reference)"), "net_sharpe"])]}
    C.save_json("parity_summary", summ)
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print(matrix.drop(columns=["nan_pattern_mismatch"], errors="ignore").to_string(index=False))
    print(triage_out)
    print(tol)
    print(golden)


if __name__ == "__main__":
    main()
