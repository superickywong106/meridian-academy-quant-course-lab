"""A2.1 demo: a pre-open check that exits non-zero. The Knight lesson as a script.

Run (numpy not needed; Python 3.12):
    python3 course_lab/demos/a2_1_preflight.py
Checks, in order: every server runs the released build (hash compare); the limit file matches the hash signed at approval; the kill switch state is readable;
the supervisor's heartbeat is fresh; every alert class has an owner and a way to PAGE a human (an e-mail is not one). Any failure -> exit code 1 -> the open does not start.
The eight servers and their hashes are ILLUSTRATIVE (one is stale, as in the 2012 failure of R5 F004). This demo prints the exit code instead of exiting with it.
Simulated data. Not investment advice.
"""
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from riskdesk import Heartbeat, PersistentKillSwitch                                    # noqa: E402
from riskdesk.redteam import LIMITS_YAML, sha256_text                                   # noqa: E402

NOW = datetime(2026, 12, 21, 14, 0, tzinfo=timezone.utc)
RELEASE = {"build": "rel-2026.12.18", "limits_sha256": sha256_text(LIMITS_YAML)}
SERVERS = {f"srv{i}": "rel-2026.12.18" for i in range(1, 9)} | {"srv4": "rel-2026.07.27"}          # srv4 never got the new code
ALERTS = {"build mismatch": ("page", "release manager"), "limit file changed": ("page", "risk officer"), "heartbeat lost": ("page", "risk officer"),
          "legacy flag enabled": ("email", "")}                                                  # an e-mail with no owner is not an alert


def preflight(limits_text: str, hb: Heartbeat, kill_dir: str) -> list:
    fails = []
    stale = sorted(n for n, b in SERVERS.items() if b != RELEASE["build"])
    if stale:
        fails.append(f"BUILD: {len(stale)} of {len(SERVERS)} servers differ from {RELEASE['build']}: {', '.join(stale)} run {SERVERS[stale[0]]}")
    if sha256_text(limits_text) != RELEASE["limits_sha256"]:
        fails.append("LIMITS: file does not match the hash signed at approval")
    try:
        PersistentKillSwitch(os.path.join(kill_dir, "kill.json"))
    except Exception as e:                                                                      # noqa: BLE001
        fails.append(f"KILL: state unreadable ({e})")
    if hb.last is None or (NOW - hb.last) > timedelta(seconds=hb.timeout_s):
        fails.append("HEARTBEAT: supervisor lease is stale or missing")
    for name, (channel, owner) in ALERTS.items():
        if channel != "page" or not owner:
            fails.append(f"ALERT: '{name}' goes to {channel} with owner '{owner or 'nobody'}': it cannot wake a human")
    return fails


with tempfile.TemporaryDirectory() as d:
    hb = Heartbeat(2.0)
    hb.beat(NOW - timedelta(seconds=1), "supervisor")
    fails = preflight(LIMITS_YAML, hb, d)
print(f"pre-open check at {NOW:%H:%M} UTC, {len(fails)} failure(s)")
for f in fails:
    print("  FAIL", f)
SERVERS["srv4"] = RELEASE["build"]
ALERTS["legacy flag enabled"] = ("page", "release manager")
with tempfile.TemporaryDirectory() as d:
    hb = Heartbeat(2.0)
    hb.beat(NOW - timedelta(seconds=1), "supervisor")
    fixed = preflight(LIMITS_YAML, hb, d)
print(f"after copying the build to srv4 and routing the legacy-flag alert to a page: {len(fixed)} failure(s)")
print(f"exit code the scheduler sees: first run {1 if fails else 0}, second run {1 if fixed else 0}")
