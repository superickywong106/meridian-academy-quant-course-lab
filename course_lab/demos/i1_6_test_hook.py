"""I1.6 demo: a hook command that runs the parity tests and exits 2 when they are red, shown green and then red on a mutated copy.

Run (needs pytest):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with pytest python course_lab/demos/i1_6_test_hook.py

What a hook for Claude Code's Stop event would run when the agent says it is done: the parity tests only (about 15 s), failing loudly.
Exit code 2 is the code Claude Code treats as 'block' for PreToolUse hooks (research/quant/R2 section A6). R2 lists the Stop event but marks how a
Stop hook blocks as unverified: read the hooks guide before you rely on it, and keep the same tests as a required CI check regardless.
Part 1 runs the real factory. Part 2 copies the package to a temporary folder, applies a one-line 'improvement' to the hold loop
(runs 9 days, not 10), and runs the same command there. The repo itself is never modified.
"""
import os
import shutil
import subprocess
import sys
import tempfile

LAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def hook(pkg_parent: str) -> int:
    """The hook command: parity tests, one failure is enough, summary to stderr, exit 2 on red."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([os.path.abspath(LAB), os.path.abspath(os.path.join(LAB, "toolkit"))])}
    r = subprocess.run([sys.executable, "-m", "pytest", os.path.join(pkg_parent, "factory", "tests", "test_parity.py"), "-q", "-x", "-p", "no:cacheprovider"],
                       capture_output=True, text=True, env=env, cwd=pkg_parent)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith(("FAILED", "ERROR")) or " passed" in ln or " failed" in ln]
    summary = "; ".join(lines) or r.stdout.strip().splitlines()[-1]
    if r.returncode != 0:
        print(f"PARITY RED: {summary}", file=sys.stderr)
        return 2
    print(f"parity green: {summary}")
    return 0


print("--- part 1: the real factory ---")
code = hook(os.path.abspath(LAB))
print("hook exit code:", code)

print("--- part 2: a copy with one 'improvement' ---")
with tempfile.TemporaryDirectory() as tmp:
    shutil.copytree(os.path.join(LAB, "factory"), os.path.join(tmp, "factory"), ignore=shutil.ignore_patterns("__pycache__"))
    os.makedirs(os.path.join(tmp, "outputs", "L1"))
    for name in ("strategy_zero.json", "real_edge_momentum.json", "cost_sensitivity.json"):
        shutil.copy(os.path.join(LAB, "outputs", "L1", name), os.path.join(tmp, "outputs", "L1", name))
    parts = os.path.join(tmp, "factory", "parts.py")
    src = open(parts).read()
    assert "for k in range(self.hold):" in src
    open(parts, "w").write(src.replace("for k in range(self.hold):", "for k in range(self.hold - 1):"))
    code = hook(tmp)
    print("hook exit code:", code, "(2 = block: the agent sees the failing test name and must fix the code, not the test)")
