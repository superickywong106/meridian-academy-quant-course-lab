"""I1.6 demo: the E1.6 PreToolUse guard, pointed at the factory. Parity evidence and the evaluator are read-only; the parts you migrate are not.

Run (Python 3.12; standard library only):
    uv run --no-project --python 3.12 python course_lab/demos/i1_6_guard_factory_paths.py

Claude Code passes the tool call to a PreToolUse hook as JSON on stdin; exit code 2 blocks the call and sends stderr back to the model
(research/quant/R2 section A6). We feed the guard script six sample calls, the way the harness would. This checks the SCRIPT. It cannot
prove your .claude/settings.json wires it up (open /hooks inside Claude Code and confirm), and it guards the file-edit tools only: a shell
command can still write these files, so ALSO make them read-only on disk and keep the parity tests as a required CI check.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

GUARD = r'''#!/usr/bin/env python3
"""PreToolUse hook for the factory lab. Exit 2 = block."""
import json
import sys

# Evidence and the evaluator: the agent may read these, never edit them.
PROTECTED = ("/course_lab/outputs/L1/", "/course_lab/outputs/L2/", "/course_lab/factory/tests/", "/course_lab/factory/harness.py",
             "/course_lab/factory/registry.py", "/course_lab/factory/contracts.py", "/course_lab/factory/execution.py",
             "/course_lab/factory/config.py", "/data/raw/", "/AGENTS.md", "/CLAUDE.md", "/.claude/", "/results/trials.jsonl")

call = json.load(sys.stdin)
args = call.get("tool_input") or {}
path = args.get("file_path") or args.get("notebook_path") or ""
path = "/" + path.replace("\\", "/").lstrip("/")
if any(p in path for p in PROTECTED):
    print(f"BLOCKED: {path} is read-only for the agent. Show the failing test and ask the human.", file=sys.stderr)
    sys.exit(2)
sys.exit(0)
'''

samples = [
    ("port a feature into parts.py", "Edit", "/work/course_lab/factory/parts.py"),
    ("edit the strategy library", "Edit", "/work/course_lab/factory/library.py"),
    ("'fix' the failing parity test", "Edit", "/work/course_lab/factory/tests/test_parity.py"),
    ("overwrite the golden file", "Write", "/work/course_lab/outputs/L1/real_edge_momentum.json"),
    ("rewrite the trial registry", "Write", "/work/results/trials.jsonl"),
    ("'improve' the evaluator", "Edit", "/work/course_lab/factory/harness.py"),
]
with tempfile.TemporaryDirectory() as d:
    script = Path(d) / "guard_factory.py"
    script.write_text(GUARD)
    for label, tool, path in samples:
        r = subprocess.run([sys.executable, str(script)], input=json.dumps({"tool_name": tool, "tool_input": {"file_path": path}}), capture_output=True, text=True)
        print(f"{label:<32} {path.replace('/work/', ''):<48} exit={r.returncode} {'BLOCK' if r.returncode == 2 else 'allow'}")
