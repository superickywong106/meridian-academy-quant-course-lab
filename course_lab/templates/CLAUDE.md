@AGENTS.md

# CLAUDE.md — Claude Code additions

<!--
SCOPE: This file is a template for a standalone research project you create
from the course template, not for installing the course-lab root. The
documented root path `python -m pip install -r requirements.txt` is allowed.
The "uv only, no new dependencies" row below applies inside a project that
has adopted this template as its own rulebook. See the lab-root README.md
(the parent of course_lab/).
-->

The shared rulebook is `AGENTS.md`, imported on line 1. Claude Code reads `AGENTS.md` on its own only when no `CLAUDE.md` exists, so keep this file and keep the import. Everything below is what only Claude Code can do. Course template v1, 2026-10-20.

## Instructions are context, not enforcement
Anthropic's own docs say Claude treats `CLAUDE.md` as context, not enforced configuration. A model can read a rule and still break it. So anything that must never happen goes to the strongest layer that can hold it:

| Rule | Prose | Enforced by |
|---|---|---|
| Raw data, invariant tests and the rulebook are read-only | AGENTS.md §2, §7, last section | PreToolUse hook (setup below) plus `chmod -R a-w data/raw` |
| No look-ahead: no centred windows, no bfill, no full-sample fits | §1, §3 | truncation test + ban-list test in `tests/invariants/`, run in CI |
| Signals must not trade on their own bar | §1 | lag test in CI |
| uv only, no new dependencies | §8 | permission deny rules for `pip` |
| No secrets in code | §9 | deny rule on reading `.env`; secret scan in pre-commit |
| No live orders | §9 | no trading-scope keys in this repo; live code under `src/quantlab/live/` needs a human PR |
| Every run is logged as a trial | §5 | the backtest function refuses to run unless it can append to `reports/trials.csv` |

The prose still matters: it is what makes the model stop and ask instead of trying.

## How to work in this repo
- New strategy: first write the report header from AGENTS.md §6 as a plan (signal time, fill time, costs, universe, expected trial count) and wait for my OK. Then code.
- Review and audit in a fresh session, or with the `leakage-reviewer` subagent below. An author's reasoning should not be in the reviewer's context.
- In CI on untrusted pull requests run `claude -p --bare`, so a pull request cannot add its own hooks or MCP servers.
- Optional: a `Stop` hook that runs `uv run pytest -q`. Read the hooks guide for how a Stop hook blocks before you rely on it.
- Keep this file under 200 lines. Delete the Setup section below once it is installed, so it stops costing context.

## Setup (one time, by a human)

### 1. `.claude/settings.json`
```json
{
  "permissions": {
    "allow": ["Bash(uv run pytest:*)", "Bash(uv run ruff:*)"],
    "deny": ["Read(./.env)", "Read(./.env.*)", "Bash(pip install:*)", "Bash(python -m pip:*)", "Bash(git push:*)"]
  },
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "Edit|Write|NotebookEdit",
        "hooks": [
          { "type": "command", "command": "${CLAUDE_PROJECT_DIR}/.claude/hooks/guard_paths.py", "args": [] }
        ]
      }
    ]
  }
}
```
The hook block follows the syntax in Anthropic's hooks docs as read on 2026-10-20. The `permissions` rule syntax is written from memory of the settings docs and was not re-checked: open `/permissions` and `/hooks` inside Claude Code and confirm every rule was accepted.

### 2. `.claude/hooks/guard_paths.py` (then `chmod +x`)
```python
#!/usr/bin/env python3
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
```
Exit code 2 blocks the tool call and sends the message back to the model. Self-test it with `course_lab/demos/e1_6_guard_hook_check.py`.

### 3. Say the limits out loud
- The hook guards the file-edit tools only. A shell command can still write `data/raw/`. So also run `chmod -R a-w data/raw` and keep the invariant tests in CI.
- Hooks are code that runs on your machine. Review them like any other code, and protect them from the agent (the hook above already protects `.claude/`).
- Protecting a file from the agent is not protecting it from a pull request. Require human review on changes to `AGENTS.md`, `CLAUDE.md`, `.claude/` and `tests/invariants/` (a CODEOWNERS entry plus branch protection does this on GitHub).

### 4. `.claude/agents/leakage-reviewer.md` (read-only auditor)
```markdown
---
name: leakage-reviewer
description: Read-only auditor for look-ahead, leakage and cost bugs in quant research code. Use after any change to signals, features, backtests or tests.
tools: Read, Grep, Glob
---
You audit. You never edit. Follow AGENTS.md section 10 exactly: for each of the ten items cite file:line or write "not present",
and for anything you flag give a short pytest that would fail. You did not write this code, so review it as a stranger would.
End with "Not verified:" and list what you could not check.
```
