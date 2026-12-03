"""I9.5 experiment: six look-ahead bugs from the E1.2 field guide, planted one per 'pull request' in copies of a clean pipeline, then run through what CI can run:
ruff (style), the four leakage gates in course_lab/demos/i9_5_project/tests/ (ban-list, truncation on 3 and on 24 days, T+1 pairing, golden number).

Run (about 2 minutes; needs uv on the PATH; deterministic):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 python course_lab/experiments/i9_ci_canary.py

*** The 'pull requests' are one-line edits written by hand for this lesson, in the style a hurried person or an AI assistant might write them. No model produced them,
*** and no AI reviewer was run: nothing here measures how often an AI reviewer or a human catches these (R2 A4.1: no public study exists). What IS measured is the part
*** CI can do deterministically, so you know what is left for a reviewer.
*** Target market: the 258 Ground-Truth Market slots that never change stock (seed 3), with 0.3% of closes removed at random (vendor gaps, seeded). Gross, no costs.

The six edits (field-guide numbers from lesson E1.2):
  PR1 same-bar fills           leg_ls = (w_ls.shift(1) * r)  ->  (w_ls * r)
  PR2 centred window           rolling(WINDOW)  ->  rolling(WINDOW, center=True)
  PR3 full-sample normalising  expanding mean and std  ->  dist.mean(), dist.std()
  PR4 back-filling gaps        px.ffill(limit=3)  ->  px.bfill(limit=3)
  PR5 resampling label         resample("ME", label="right", closed="right")  ->  resample("MS")
  PR6 same-bar breakout fill   leg_bo = (w_bo.shift(1) * r)  ->  (w_bo * r)   'a stop order fills intraday, so the same bar is fine'

Outputs (course_lab/outputs/L2/i9/):
  ci_golden.json   the clean pipeline's gross Sharpe, the number a human verified once (the golden-file gate reads it)
  ci_prs.json      the six diffs
  ci_matrix.csv    PR x check: ruff findings, then each gate PASS or FAIL, plus the headline Sharpe the PR would report
  ci_summary.json  headline numbers: how many PRs each layer catches, and the power of the truncation test on 3 versus 24 days
"""
from __future__ import annotations

import difflib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i9_common as C  # noqa: E402
import gtm  # noqa: E402

warnings.filterwarnings("ignore")
PROJ = os.path.join(C.LAB, "demos", "i9_5_project")
CLEAN = os.path.join(PROJ, "pipeline.py")
TRUNC_3 = (300, 1000, 2500)
TRUNC_24 = tuple(range(200, 3200, 125))
EDITS = [
    ("PR1", "same-bar fills", "leg_ls = (w_ls.shift(1) * r).sum(axis=1)", "leg_ls = (w_ls * r).sum(axis=1)"),
    ("PR2", "centred window", "filled.rolling(WINDOW).mean()", "filled.rolling(WINDOW, center=True).mean()"),
    ("PR3", "full-sample normalising", "z = (dist - dist.expanding(min_periods=60).mean()) / dist.expanding(min_periods=60).std()", "z = (dist - dist.mean()) / dist.std()"),
    ("PR4", "back-filling gaps", "filled = px.ffill(limit=GAP_LIMIT)", "filled = px.bfill(limit=GAP_LIMIT)"),
    ("PR5", "resampling label", 'filled.resample("ME", label="right", closed="right")', 'filled.resample("MS")'),
    ("PR6", "same-bar breakout fill", "leg_bo = (w_bo.shift(1) * r).sum(axis=1)", "leg_bo = (w_bo * r).sum(axis=1)  # a stop order fills intraday, so the same bar is fine"),
]
GATES = ["test_banned_patterns", "test_truncation_3_days", "test_truncation_24_days", "test_pairing_is_next_day", "test_golden_headline"]


def market():
    g = gtm.generate()
    keep = (g.sid == g.sid[0]).all(axis=0)
    idx = pd.DatetimeIndex(g.dates)
    px = pd.DataFrame(g.adjusted_index()[:, keep], index=idx)
    r = pd.DataFrame(g.r[:, keep], index=idx).fillna(0.0)
    opn = px.shift(1) * (1 + pd.DataFrame(g.r_on[:, keep], index=idx).fillna(0.0))
    gaps = np.random.default_rng(11).random(px.shape) < 0.003
    return {"px": px.mask(gaps), "open": opn.mask(gaps), "r": r, "n_gaps": int(gaps.sum()), "slots": int(keep.sum())}


def load(path: str):
    spec = importlib.util.spec_from_file_location("m_" + re.sub(r"\W", "_", os.path.basename(path)), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sharpe(x: pd.Series) -> float:
    x = x.iloc[C.START:]
    return float(x.mean() / x.std(ddof=1) * np.sqrt(252))


def build(mod, m, upto=None):
    px, op = (m["px"], m["open"]) if upto is None else (m["px"].iloc[: upto + 1], m["open"].iloc[: upto + 1])
    return mod.weights(mod.features(px, op))


def days_flagged(mod, m, days) -> int:
    fl, fb = build(mod, m)
    n = 0
    for t in days:
        cl, cb = build(mod, m, t)
        if not (np.array_equal(fl.iloc[t].to_numpy(), cl.iloc[t].to_numpy(), equal_nan=True) and np.array_equal(fb.iloc[t].to_numpy(), cb.iloc[t].to_numpy(), equal_nan=True)):
            n += 1
    return n


def run_ruff(path: str) -> tuple[int, str]:
    cmd = ["uv", "run", "--no-project", "--python", "3.12", "--with", "ruff==0.17.2", "ruff", "check", "--select", "E,F,B,PD,NPY", "--ignore", "E501", "--output-format", "concise",
           "--no-cache", path]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=C.LAB)
    lines = [ln for ln in p.stdout.splitlines() if re.match(r".+:\d+:\d+: ", ln)]
    return len(lines), (lines[0] if lines else "")


def run_pytest(path: str) -> dict:
    cmd = ["uv", "run", "--no-project", "--python", "3.12", "--with", "numpy==2.5.4", "--with", "pandas==3.0.5", "--with", "pytest", "python", "-m", "pytest", "-q", "--tb=no", "-rf",
           "-p", "no:cacheprovider", os.path.join(PROJ, "tests")]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=C.LAB, env={**os.environ, "PIPELINE_PATH": path})
    failed = set(re.findall(r"FAILED \S+::(test_\w+)", p.stdout))
    last = [ln for ln in p.stdout.splitlines() if re.search(r"\d+ (passed|failed)", ln)]
    line = re.sub(r" in [\d.]+s", "", last[-1].strip(" =")) if last else p.stdout[-200:]            # the duration varies run to run: keep it out of the saved output
    return {g: ("FAIL" if g in failed else "PASS") for g in GATES} | {"pytest_last_line": line}


def main():
    m = market()
    clean_src = open(CLEAN).read()
    clean = load(CLEAN)
    wl, wb = build(clean, m)
    golden = sharpe(clean.pnl(wl, wb, m["r"]))
    C.save_json("ci_golden", {"gross_sharpe": golden, "what": "clean pipeline, gross, T+1 pairing, Y01-Y12: the number a human verified once", "gaps_removed": m["n_gaps"], "slots": m["slots"]})
    rows, prs = [], {}
    tmp = tempfile.mkdtemp(prefix="i9_ci_")
    n_ruff, _ = run_ruff(CLEAN)
    clean_tests = run_pytest(CLEAN)
    rows.append({"pr": "clean", "edit": "(no edit)", "ruff_findings": n_ruff, **{k: v for k, v in clean_tests.items() if k != "pytest_last_line"}, "headline_gross_sharpe": round(golden, 2),
                 "sharpe_with_next_day_pairing": round(golden, 2), "truncation_days_flagged_of_3": days_flagged(clean, m, TRUNC_3), "truncation_days_flagged_of_24": days_flagged(clean, m, TRUNC_24),
                 "pytest": clean_tests["pytest_last_line"]})
    for pid, name, old, new in EDITS:
        assert clean_src.count(old) == 1, (pid, old)
        src = clean_src.replace(old, new)
        path = os.path.join(tmp, f"{pid.lower()}_pipeline.py")
        open(path, "w").write(src)
        diff = "".join(difflib.unified_diff(clean_src.splitlines(True), src.splitlines(True), "a/pipeline.py", "b/pipeline.py", n=0))
        prs[pid] = {"name": name, "diff": diff}
        mod = load(path)
        wl, wb = build(mod, m)
        coded = sharpe(mod.pnl(wl, wb, m["r"]))
        honest = sharpe(0.5 * (wl.shift(1) * m["r"]).sum(axis=1) + 0.5 * (wb.shift(1) * m["r"]).sum(axis=1))
        n_ruff, first = run_ruff(path)
        t = run_pytest(path)
        rows.append({"pr": pid, "edit": name, "ruff_findings": n_ruff, **{k: v for k, v in t.items() if k != "pytest_last_line"}, "headline_gross_sharpe": round(coded, 2),
                     "sharpe_with_next_day_pairing": round(honest, 2), "truncation_days_flagged_of_3": days_flagged(mod, m, TRUNC_3), "truncation_days_flagged_of_24": days_flagged(mod, m, TRUNC_24),
                     "pytest": t["pytest_last_line"]})
    mx = pd.DataFrame(rows)
    bugs = mx[mx.pr != "clean"]
    caught_by = lambda cols: int(sum(any(r[c] == "FAIL" for c in cols) for _, r in bugs.iterrows()))  # noqa: E731
    summary = {"versions": C.versions(), "golden_gross_sharpe": golden, "prs": len(bugs), "ruff_flags_prs": int((bugs.ruff_findings > 0).sum()), "clean_ruff_findings": int(mx.iloc[0].ruff_findings),
               "clean_all_gates_pass": bool(all(mx.iloc[0][g] == "PASS" for g in GATES)),
               "caught_by_ban_list": caught_by(["test_banned_patterns"]), "caught_by_truncation_3": caught_by(["test_truncation_3_days"]),
               "caught_by_truncation_24": caught_by(["test_truncation_24_days"]), "caught_by_pairing": caught_by(["test_pairing_is_next_day"]), "caught_by_golden": caught_by(["test_golden_headline"]),
               "caught_by_any_gate": caught_by(GATES), "caught_by_behavioural_gates_only": caught_by(GATES[1:4]),
               "caught_by_each_pr": {r.pr: [g for g in GATES if getattr(r, g) == "FAIL"] for r in bugs.itertuples()}}
    C.save_json("ci_prs", prs)
    C.save_csv("ci_matrix", mx)
    C.save_json("ci_summary", summary)
    pd.set_option("display.width", 250, "display.max_colwidth", 50)
    print(mx.drop(columns=["pytest"]).to_string(index=False))
    print(mx[["pr", "pytest"]].to_string(index=False))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
