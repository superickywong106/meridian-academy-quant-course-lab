"""E2.4 desk trick: break your own code on purpose, then see which tests notice.

Run (Python 3.12; takes about a minute because it runs the real test suite nine times, four at a time):
    uv run --no-project --python 3.12 --with pandas==3.0.5 --with numpy --with pytest --with hypothesis python course_lab/demos/e2_4_break_it_on_purpose.py

For each "mutant" it copies quantkit.py to a temp folder, changes exactly ONE thing the way a tired human
(or an AI) might, and runs course_lab/toolkit/test_quantkit.py against the broken copy.
A mutant that survives means your tests would not have noticed that bug.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TOOLKIT = Path(__file__).resolve().parents[1] / "toolkit"
LAB = TOOLKIT.parent
SRC = (TOOLKIT / "quantkit.py").read_text()

MUTANTS = [
    ("M1 TRADING_DAYS 252 -> 365",           "TRADING_DAYS = 252", "TRADING_DAYS = 365"),
    ("M2 wealth: 1 + sum(r), not compound",  "return np.cumprod(1.0 + x)", "return 1.0 + np.cumsum(x)"),
    ("M3 std(ddof=1) -> std() (NumPy default)", "x.std(ddof=1)", "x.std()"),
    ("M4 drawdown peak ignores starting $1", "np.maximum.accumulate(np.concatenate(([1.0], wealth)))[1:]", "np.maximum.accumulate(wealth)"),
    ("M5 no guard for constant returns",     "x.size < 2 or np.ptp(x) == 0.0", "x.size < 2"),
    ("M6 silent fillna(0) on bad input",     "    x = np.asarray(returns, dtype=float)\n    if x.ndim != 1:", "    x = np.nan_to_num(np.asarray(returns, dtype=float))\n    if x.ndim != 1:"),
    ("M7 underwater: < 0 -> <= 0",           "under = _drawdown(_clean(returns)) < 0", "under = _drawdown(_clean(returns)) <= 0"),
    ("M8 CAGR = mean * 252",                 "return final ** (1.0 / years) - 1.0 if final > 0 else -1.0", "return float(x.mean()) * periods_per_year"),
    ("M9 return divides by new price",       "r = p[1:] / p[:-1] - 1.0", "r = (p[1:] - p[:-1]) / p[1:]"),
]

EXAMPLE = ("known_answer", "hand_calculation", "steady_year", "order_changes", "opening_loss", "bad_input", "missing_price", "pandas_in")
GOLDEN = ("reproduces", "every_published", "gtm_peak")


def kind(test_id: str) -> str:
    name = test_id.split("::")[1]
    if name.startswith("test_agrees_with_gtm"):
        return "differential"
    if any(k in name for k in GOLDEN):
        return "golden"
    if any(k in name for k in EXAMPLE):
        return "example"
    return "property"


def run(mutant):
    name, old, new = mutant
    assert SRC.count(old) >= 1, f"{name}: pattern not found in quantkit.py"
    tmp = Path(tempfile.mkdtemp(prefix="mutant_"))
    try:
        (tmp / "quantkit.py").write_text(SRC.replace(old, new))
        shutil.copy(TOOLKIT / "test_quantkit.py", tmp / "test_quantkit.py")
        out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=no", "-rf", str(tmp)],
                             capture_output=True, text=True, cwd=tmp, env={**os.environ, "COURSE_LAB": str(LAB)}, timeout=600)
        failed = [line.split()[1] for line in out.stdout.splitlines() if line.startswith("FAILED ")]
        return name, failed
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


t0 = time.perf_counter()
with ThreadPoolExecutor(max_workers=4) as pool:
    results = list(pool.map(run, MUTANTS))

print(f"{'mutant':<42}{'killed?':<9}{'example':>8}{'property':>10}{'differential':>14}{'golden':>8}")
survivors = 0
for name, failed in results:
    counts = {k: sum(kind(t) == k for t in failed) for k in ("example", "property", "differential", "golden")}
    survivors += not failed
    print(f"{name:<42}{'YES' if failed else 'NO  <--':<9}{counts['example']:>8}{counts['property']:>10}{counts['differential']:>14}{counts['golden']:>8}")
print(f"\n{len(MUTANTS) - survivors} of {len(MUTANTS)} mutants killed, {survivors} survived. Took {time.perf_counter() - t0:.0f} s on {os.cpu_count()} cores.")
