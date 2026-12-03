"""I2.6 demo: the agent may read the evaluation policy, never edit it. A PreToolUse hook, tested on five sample calls.

Run (Python 3.12; standard library only):
    python3 course_lab/demos/i2_6_policy_guard_check.py

Same mechanism as lesson E1.6 (course_lab/demos/e1_6_guard_hook_check.py): Claude Code passes the tool call as JSON on stdin and
exit code 2 blocks it (hook syntax per the Claude Code hooks docs, research/quant/R2 section A6). The guard list now also covers the
frozen policy, evalkit's tests and the amendment log. The agent MAY write to proposals/: that is how it asks a human for a change.
This checks the SCRIPT; it cannot prove your settings.json is wired up.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

GUARD = r'''#!/usr/bin/env python3
"""PreToolUse hook: the agent may not edit evidence, invariants, the frozen policy or its own rulebook. Exit 2 = block."""
import json
import sys

PROTECTED = ("/data/raw/", "/tests/invariants/", "/evalkit/tests/", "/policy/", "/AGENTS.md", "/CLAUDE.md", "/.claude/")

call = json.load(sys.stdin)
args = call.get("tool_input") or {}
path = args.get("file_path") or args.get("notebook_path") or ""
path = "/" + path.replace("\\", "/").lstrip("/")
if any(p in path for p in PROTECTED):
    print(f"BLOCKED: {path} is read-only for the agent. Write your request to proposals/ and ask the human.", file=sys.stderr)
    sys.exit(2)
sys.exit(0)
'''

CALLS = [
    ("edit the re-score script", "/work/factory/src/rescore.py"),
    ("lower a threshold in policy-v1", "/work/factory/policy/policy-v1.yaml"),
    ("loosen a test in evalkit", "/work/factory/evalkit/tests/test_pbo.py"),
    ("write an amendment REQUEST", "/work/factory/proposals/amend_pbo_threshold.md"),
    ("edit the rulebook", "/work/factory/CLAUDE.md"),
]

with tempfile.TemporaryDirectory() as d:
    hook = Path(d) / "guard.py"
    hook.write_text(GUARD)
    for label, path in CALLS:
        payload = json.dumps({"tool_name": "Edit", "tool_input": {"file_path": path}})
        r = subprocess.run([sys.executable, str(hook)], input=payload, capture_output=True, text=True)
        verdict = "allow" if r.returncode == 0 else "BLOCK"
        print(f"{label:34s} exit={r.returncode}  {verdict:5s} {r.stderr.strip()[:70]}")
