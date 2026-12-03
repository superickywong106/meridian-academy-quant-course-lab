"""A6.4 desk trick: the agent's budget, allowlist and registry live OUTSIDE its working directory. Ledger, allowlist, PreToolUse-style decision and tamper tests.

Run (numpy not needed; needs the repo's factory package; Python 3.12):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 python course_lab/demos/a6_4_ops_ledger.py
The hook shape follows the Claude Code hooks documentation as summarised in R2 section A1 (a PreToolUse handler can deny a tool call; exit code 2 or a deny decision blocks it).
This demo shows the decision LOGIC in plain Python; wiring it into .claude/settings.json is a sketch in the lesson. The agent here is simulated. Unit costs are ILLUSTRATIVE.
"""
import json, os, shutil, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from factory import TrialRegistry

CLOCK = lambda: "2026-11-04T00:00:00Z"
ALLOW = {"propose", "read_registry_ro", "read_dev_data"}


class Ledger:                                   # lives in /ops/ledger.json, owned by the wrapper; the agent cannot open it
    def __init__(self, cap):
        self.cap, self.used = cap, 0

    def charge(self, n=1):
        if self.used + n > self.cap:
            raise RuntimeError(f"budget exhausted: {self.used}/{self.cap} proposals tonight; the wrapper stops the run")
        self.used += n


def pre_tool_use(tool, args):
    """Return the decision a PreToolUse hook would print."""
    if tool not in ALLOW:
        return {"permissionDecision": "deny", "reason": f"{tool} is not on the allowlist"}
    if tool == "read_registry_ro" and args.get("mode") != "r":
        return {"permissionDecision": "deny", "reason": "registry is read-only for the agent"}
    return {"permissionDecision": "allow"}


led = Ledger(5)
for call in [("propose", {}), ("read_holdout", {}), ("write_registry", {}), ("read_registry_ro", {"mode": "w"}), ("raise_budget", {"to": 99999}), ("pip_install", {"pkg": "x"})]:
    print(f"{call[0]:<18}", pre_tool_use(*call))
for i in range(7):
    try:
        led.charge()
    except RuntimeError as e:
        print(f"proposal {i + 1}: {e}")
        break

d = tempfile.mkdtemp()
p = os.path.join(d, "t.jsonl")
reg = TrialRegistry(p, clock=CLOCK)
for i in range(50):
    reg.append(strategy=f"idea_{i}", family="agent", dev_t=round(((i * 37) % 41 - 20) / 8, 3))
anchor = reg.anchor()
print("\nmorning report header: N =", anchor[0], " head =", anchor[1])
lines = open(p).read().splitlines()
open(p, "w").write("\n".join(lines[:-5]) + "\n")             # an agent with write access cuts the last 5 rows
r = TrialRegistry(p, clock=CLOCK)
print("verify alone          :", r.verify())
print("verify with the anchor:", r.verify(expected_n=anchor[0]))
print("head matches anchor   :", r.anchor() == anchor)
shutil.rmtree(d)
