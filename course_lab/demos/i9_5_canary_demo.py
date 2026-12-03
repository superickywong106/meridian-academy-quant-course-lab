"""I9.5 demo: the CI gates on the clean pipeline, then on two seeded 'pull requests', then the pandas 2 versus 3 matrix.

Run (needs uv on the PATH; Python 3.12, numpy 2.5.4, pandas 3.0.5 and 2.2.3, pytest, ruff 0.17.2; about 1 minute):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 python course_lab/demos/i9_5_canary_demo.py

The project under test is course_lab/demos/i9_5_project/ (pipeline.py + tests/). The full six-PR table is course_lab/experiments/i9_ci_canary.py (about 90 s).
Hypothetical backtest on simulated data. Not investment advice: the pipeline is a CI target, not a strategy. The 'pull requests' are one-line edits written by hand.
"""
import difflib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
PROJ = LAB / "demos" / "i9_5_project"
CLEAN = (PROJ / "pipeline.py").read_text()
UV = ["uv", "run", "--no-project", "--python", "3.12"]


def pytest(extra_with, env=None, flags=()):
    cmd = UV + ["--with", "numpy==2.5.4", *extra_with, "--with", "pytest", "python", "-m", "pytest", "-q", "--tb=line", "-p", "no:cacheprovider", *flags, str(PROJ / "tests")]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=LAB, env={**os.environ, **(env or {})})
    return [ln for ln in p.stdout.splitlines() if ln.startswith(("FAILED", "E  ", "/")) or re.search(r"\d+ (passed|failed)", ln) or "Error" in ln]


def ruff(path):
    p = subprocess.run(UV + ["--with", "ruff==0.17.2", "ruff", "check", "--select", "E,F,B,PD,NPY", "--ignore", "E501", "--no-cache", str(path)], capture_output=True, text=True, cwd=LAB)
    return (p.stdout.strip().splitlines() or [""])[-1] or p.stderr.strip()


print("PART 1  the clean pipeline")
print("  ruff :", ruff(PROJ / "pipeline.py"))
for ln in pytest(["--with", "pandas==3.0.5"])[-2:]:
    print("  pytest:", ln)

PRS = {"PR4 back-filling gaps": ("filled = px.ffill(limit=GAP_LIMIT)", "filled = px.bfill(limit=GAP_LIMIT)"),
       "PR1 same-bar fills": ("leg_ls = (w_ls.shift(1) * r).sum(axis=1)", "leg_ls = (w_ls * r).sum(axis=1)")}
tmp = Path(tempfile.mkdtemp(prefix="i9_5_"))
for i, (name, (old, new)) in enumerate(PRS.items(), start=2):
    src = CLEAN.replace(old, new)
    f = tmp / f"pr{i}_pipeline.py"
    f.write_text(src)
    print(f"\nPART {i}  {name}")
    print("  diff :", " | ".join(ln for ln in difflib.unified_diff(CLEAN.splitlines(), src.splitlines(), lineterm="", n=0) if ln[:1] in "+-" and ln[:3] not in ("+++", "---")))
    print("  ruff :", ruff(f))
    for ln in pytest(["--with", "pandas==3.0.5"], env={"PIPELINE_PATH": str(f)}, flags=("-rf",)):
        print("  pytest:", ln[:230])

print("\nPART 4  the pandas matrix on the CLEAN pipeline (what nox or a CI matrix does), warnings as errors")
for pv in ("2.2.3", "3.0.5"):
    out = pytest(["--with", f"pandas=={pv}"], flags=("-W", "error"))
    print(f"  pandas {pv}: {out[-1] if out else '?'}")
    bad = [ln for ln in out if "DeprecationWarning" in ln]
    if bad:
        print("      first cause:", bad[0][:200])
