"""E10.2 demo: clone-to-result. Rebuild the Lie Ledger from source on a clean machine and compare it with the published golden numbers.

Run (what `make repro` does; Python 3.13, numpy 2.5.4, pandas 3.0.5 from course_lab/demos/e10_2_project/uv.lock):
    uv run --locked --project course_lab/demos/e10_2_project python course_lab/demos/e10_2_repro.py \
        --out course_lab/outputs/L1/e10/repro_build/repro_report.json --trials course_lab/outputs/L1/e10/capstone_trials.csv
or simply:  make -f course_lab/demos/e10_2_Makefile repro        (about 15 s once the environment is installed)

What it proves, in order:
  1. STAMP     which Python, NumPy and pandas ran, plus short sha256 fingerprints of the code, the market config and the lockfile
  2. REBUILD   regenerates the Ground-Truth Market (seed 3) and the five Strategy Zero lines from source; reads NO cached result
  3. COMPARE   every rebuilt number against the golden file in course_lab/outputs/L1/ (Sharpe within 0.01, final wealth within 0.1%)
  4. LEDGER    prints the Lie Ledger last, the way every run should end (lesson E10.5 desk trick)
Exit code 0 = REPRODUCED. Exit code 1 = at least one number moved: a human must look. A golden number is never "fixed" by editing the golden file.
Canary: `--seed 4` rebuilds a different world. Exit code 1 is the CORRECT answer, and `make canary` checks that CI really does go red.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB)]
import gtm  # noqa: E402
import strategies  # noqa: E402

START = 252                                      # Y00 is warm-up; scoring covers Y01-Y12 (3,024 days)
GOLD = LAB / "outputs" / "L1"
LOCK = LAB / "demos" / "e10_2_project" / "uv.lock"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12] if path.exists() else "not-found"


def momentum_weights(g: gtm.GTM, pit: np.ndarray) -> np.ndarray:
    """120/5 momentum long-short, exactly as l1_experiments.exp_real_edge() builds it."""
    elig = pit & (g.age >= 130)
    idx = g.adjusted_index()
    past = np.vstack([np.full((125, idx.shape[1]), np.nan), idx[:-125]])
    skip = np.vstack([np.full((5, idx.shape[1]), np.nan), idx[:-5]])
    return strategies.decile_long_short(np.where(elig, skip / past - 1, np.nan), elig, 0.1, 5)


def ledger_text(rows: list[tuple[str, str]], width: int = 58) -> str:
    bar = "-" * width
    out = ["LIE LEDGER  .  Strategy Zero  .  Sharpe ratio", bar]
    out += [f"{left:<{width - 8}}{right:>8}" for left, right in rows]
    return "\n".join(out + [bar])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="write a JSON report here (e.g. build/repro_report.json)")
    ap.add_argument("--trials", help="a trial registry CSV (reports/trials.csv): its row count is printed on the ledger")
    ap.add_argument("--seed", type=int, default=3, help="canary: any seed other than 3 changes the world, so the golden check MUST fail")
    args = ap.parse_args()
    t0 = time.perf_counter()

    # 1. STAMP -----------------------------------------------------------------------------------------------
    stamp = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "machine": platform.machine(),
             "sha256_gtm_py": sha(LAB / "gtm.py"), "sha256_strategies_py": sha(LAB / "strategies.py"),
             "sha256_market_config": sha(GOLD / "market_config.json"), "sha256_uv_lock": sha(LOCK)}
    print("STAMP    " + "  ".join(f"{k.replace('sha256_', '#')}={v}" for k, v in stamp.items()))

    # 2. REBUILD ---------------------------------------------------------------------------------------------
    g = gtm.generate(gtm.GTMConfig(seed=args.seed))                              # seed 3 = the published run
    pit = (g.sid >= 0) & (g.age >= 1)
    surv = g.survivors_mask() & (g.age >= 1)
    w_surv, w_pit = strategies.breakout(g, 20, 10, surv), strategies.breakout(g, 20, 10, pit)
    C = gtm.pnl_from_weights(g, w_pit, "t+1_open")
    rebuilt = {
        "A_as_built_by_AI": gtm.stats(gtm.pnl_from_weights(g, w_surv, "same_bar")["gross"], start=START),
        "B_fix_lookahead_T+1": gtm.stats(gtm.pnl_from_weights(g, w_surv, "t+1_open")["gross"], start=START),
        "C_fix_survivorship_PIT": gtm.stats(C["gross"], start=START),
        "D_add_costs": gtm.stats(C["net"], start=START),
        "baseline_market_buy_hold": gtm.stats(g.mkt, start=START),
    }
    pm = gtm.pnl_from_weights(g, momentum_weights(g, pit), "t+1_open")
    mom = {"gross": gtm.stats(pm["gross"], start=START), "net": gtm.stats(pm["net"], start=START)}

    # 3. COMPARE ---------------------------------------------------------------------------------------------
    gold_sz = json.loads((GOLD / "strategy_zero.json").read_text())["stages"]
    gold_mom = json.loads((GOLD / "real_edge_momentum.json").read_text())
    checks: list[tuple[str, float, float, bool]] = []

    def compare(name: str, got: dict, want: dict) -> None:
        ok_sharpe = abs(got["sharpe"] - want["sharpe"]) <= 0.01
        ok_wealth = abs(got["final_wealth"] / want["final_wealth"] - 1) <= 1e-3
        checks.append((name, got["sharpe"], want["sharpe"], bool(ok_sharpe and ok_wealth)))

    for k, v in rebuilt.items():
        compare(k, v, gold_sz[k])
    compare("momentum 120/5 gross", mom["gross"], gold_mom["gross"])
    compare("momentum 120/5 net", mom["net"], gold_mom["net"])
    print(f"\nCOMPARE  rebuilt from source in {time.perf_counter() - t0:.1f} s, no cached result read")
    print(f"  {'number':<28}{'rebuilt':>9}{'golden':>9}   match")
    for name, got, want, ok in checks:
        print(f"  {name:<28}{got:>9.2f}{want:>9.2f}   {'yes' if ok else 'NO  <-- stop and investigate'}")
    reproduced = all(ok for *_, ok in checks)

    # 4. LEDGER ----------------------------------------------------------------------------------------------
    s = {k: v["sharpe"] for k, v in rebuilt.items()}
    rows = [("As built by AI (same-bar, survivors, no costs)", f"{s['A_as_built_by_AI']:.2f}"),
            ("Lie #1 removed: trade at the next open (T+1)", f"{s['B_fix_lookahead_T+1']:.2f}"),
            ("Lie #2 removed: point-in-time universe", f"{s['C_fix_survivorship_PIT']:.2f}"),
            ("Lie #3 removed: pay the spread", f"{s['D_add_costs']:.2f}"),
            ("Lie #4: buy-and-hold market, same years", f"{s['baseline_market_buy_hold']:.2f}")]
    trials_n = None
    if args.trials and Path(args.trials).exists():
        reg = pd.read_csv(args.trials)
        trials_n = len(reg)
        by = reg["status"].value_counts().to_dict() if "status" in reg else {}
        rows.append(("Lie #5: trials counted (rows in the registry)",
                     f"N={trials_n}"))
        rows.append(("   promote / hold / kill", f"{by.get('promote', 0)}/{by.get('hold', 0)}/{by.get('kill', 0)}"))
    print("\nLEDGER\n" + ledger_text(rows))
    print(f"\nVERDICT  {'REPRODUCED: all ' + str(len(checks)) + ' numbers match the golden files.' if reproduced else 'MISMATCH: do not publish. Find out why before you touch a golden file.'}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"stamp": stamp, "ledger_sharpe": s, "momentum": mom, "trials_in_registry": trials_n,
                                              "checks": [{"number": n, "rebuilt": a, "golden": b, "match": ok} for n, a, b, ok in checks],
                                              "reproduced": reproduced}, indent=2, default=float))
        print(f"REPORT   written to {args.out}")
    return 0 if reproduced else 1


if __name__ == "__main__":
    raise SystemExit(main())
