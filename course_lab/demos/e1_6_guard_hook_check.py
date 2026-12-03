"""E1.6 demo: a Claude Code PreToolUse hook is enforcement, not advice. Here is the guard script, tested.

Run (Python 3.12; standard library only, so no packages needed):
    uv run --no-project --python 3.12 python course_lab/demos/e1_6_guard_hook_check.py

Claude Code runs a PreToolUse hook before a tool call and passes the call as JSON on stdin.
Exit code 2 blocks the call and sends stderr back to the model (documented behaviour, see research/quant/R2 §A6).
This script writes the exact guard text used in course_lab/templates/CLAUDE.md to a temp file and feeds it
four sample calls, the way the harness would. It checks the SCRIPT; it cannot prove your settings.json is wired up.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

GUARD = r'''#!/usr/bin/env python3
"""PreToolUse hook: the agent may not edit evidence, invariants or its own rulebook. Exit 2 = block."""
import json
import sys

PROTECTED = ("/data/raw/", "/tests/invariants/", "/AGENTS.md", "/CLAUDE.md", "/.claude/", "/.cursor/rules/")

call = json.load(sys.stdin)
args = call.get("tool_input") or {}
path = args.get("file_path") or args.get("notebook_path") or ""
path = "/" + path.replace("\\", "/").lstrip("/")
if any(p in path for p in PROTECTED):
    print(f"BLOCKED: {path} is read-only for the agent. Explain the change you want and ask the human.", file=sys.stderr)
    sys.exit(2)
sys.exit(0)
'''

samples = [
    ("edit a research module", {"tool_name": "Edit", "tool_input": {"file_path": "/work/quant-lab/src/quantlab/signals.py"}}),
    ("overwrite raw vendor data", {"tool_name": "Write", "tool_input": {"file_path": "/work/quant-lab/data/raw/prices_2026.csv"}}),
    ("weaken an invariant test", {"tool_name": "Edit", "tool_input": {"file_path": "tests/invariants/test_truncation.py"}}),
    ("edit the rulebook (Windows path)", {"tool_name": "Edit", "tool_input": {"file_path": "C:\\work\\quant-lab\\AGENTS.md"}}),
]
with tempfile.TemporaryDirectory() as d:
    script = Path(d) / "guard_paths.py"
    script.write_text(GUARD)
    for label, payload in samples:
        r = subprocess.run([sys.executable, str(script)], input=json.dumps(payload), capture_output=True, text=True)
        verdict = "BLOCK" if r.returncode == 2 else "allow"
        print(f"{label:<34} exit={r.returncode}  {verdict}  {r.stderr.strip()[:60]}")
print("Limit: this guards the file-edit tools only. A shell command can still write data/raw, so ALSO run: chmod -R a-w data/raw")
