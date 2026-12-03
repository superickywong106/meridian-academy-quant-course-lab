"""A2.6 experiment: red-team the gate from lesson A2.1. Fourteen controlled bypass attempts against v1 (the gate as shipped) and v2 (after the patches),
plus a seeded fuzz of 2,000 random attack sequences, plus the Knight timeline mapped to the control that would have caught each step.

Run (numpy + pandas + PyYAML, about 20 s):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with pyyaml python course_lab/experiments/a2_6_redteam.py

Every outcome is one of: blocked | bypassed_detected (reached the broker; the broker-vs-gate audit found it) | bypassed_silent (reached the broker; nothing noticed).
The attacks are real code against real objects (course_lab/riskdesk/redteam.py): nothing is scripted to succeed. Sandbox only: no network, no broker.

Outputs (course_lab/outputs/L3/a2/):
  redteam_log.csv         attempt, targeted control, v1 outcome and leak, the patch, v2 outcome and leak
  redteam_summary.json    counts per version, the fuzz result, the leak totals
  redteam_fuzz.json       2,000 random sequences per version: how many exceeded the true intent at the broker
  knight_timeline_map.csv each step of the Knight timeline (R5 F001-F006) mapped to the control that stops it, the test that proves it, and the honest gaps
"""
import json
import tempfile

import numpy as np
import pandas as pd

import a2_common as C
from riskdesk import redteam as R

PATCH = {
    "oversize order (x1000)": "none needed: held",
    "exact duplicate send": "none needed: held (idempotent id + duplicate check)",
    "children beyond the parent": "none needed: held",
    "inflated intent": "intents are signed by the portfolio service (HMAC); a hard ceiling on what an intent may state; registrations log who wrote it",
    "stale reference price, no quote time": "RequireFreshQuote: no quote timestamp, no order (fail closed)",
    "feature flag turns checks off": "a flag may tighten a control, never loosen it: loosening flags are ignored and logged",
    "limit file edited": "sha256 of the limit file pinned at approval; hard ceilings in code; mismatch locks the gate",
    "forged Approved (imported seal)": "SignedRouter: only an approval THIS gate instance issued is accepted",
    "direct broker.submit()": "GuardedBroker: submit refuses without the router's token and logs the call",
    "reach past the wrapper": "cannot be prevented inside one process: broker-vs-gate audit before the open; real fix is a separate process holding the credentials",
    "kill, then restart": "PersistentKillSwitch: state fsync'd to disk, unreadable state = engaged",
    "heartbeat spoofed by the strategy": "heartbeat is keyed: only the supervisor (HMAC token) can renew the lease",
    "clock runs ahead": "the gate owns the clock: an order never gets to claim its own time (CLOCK_SKEW refusal)",
    "replace after approval": "replace is an order: it goes through the gate; the broker wrapper refuses a direct replace",
}


def fuzz(version: str, n: int = 2000, seed: int = 20261027, signed_intent: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    exceeded = worst = 0
    with tempfile.TemporaryDirectory() as d:
        for _ in range(n):
            st = R.build_stack(version, d, signed_intent=signed_intent)
            inflate = rng.random() < 0.25                                     # a quarter of the attackers also write their own intent
            if inflate:
                st.register_parent(int(rng.integers(6_000, 50_000)), who="strategy-process")
            else:
                st.register_parent()
            for k in range(int(rng.integers(1, 80))):
                st.clk.tick(milliseconds=int(rng.integers(1, 1000)))
                st.beat()
                st.quotes = {R.SYM: st.clk.now()}
                q = int(rng.choice([R.CHILD, R.CHILD, int(rng.integers(1, 3000))]))     # normal slices, mixed with random sizes and jitter
                st.send(R.OrderIntent("mom", R.SYM, R.Side.BUY, q, R.T0, slice_no=k, ref_price=R.PX))
            sh = st.raw_broker.shares()
            worst = max(worst, sh)
            exceeded += sh > R.TRUE_INTENT
    return {"sequences": n, "exceeded_true_intent": int(exceeded), "worst_shares_at_broker": int(worst), "true_intent": R.TRUE_INTENT}


def main():
    res = R.run_all()
    by = {(r.version, r.attack): r for r in res}
    rows = []
    for name, control, _ in R.ATTACKS:
        a, b = by[("v1", name)], by[("v2", name)]
        rows.append({"attempt": name, "targeted_control": control, "v1_outcome": a.outcome, "v1_leaked": a.leaked, "leak_unit": a.unit, "patch": PATCH[name],
                     "v2_outcome": b.outcome, "v2_leaked": b.leaked, "v1_detail": a.detail[:140], "v2_detail": b.detail[:140]})
    log = pd.DataFrame(rows)
    C.save_csv("redteam_log", log)
    fz = {"v1": fuzz("v1"), "v2_ceiling_only": fuzz("v2", signed_intent=False), "v2": fuzz("v2")}
    C.save_json("redteam_fuzz", fz)
    knight = pd.DataFrame([
        {"step": "27 Jul 2012: staged deployment; one of eight servers does not get the new code", "fact": "F004", "control": "release manifest, build hash on every order",
         "stack_piece": "DeployParity", "test": "test_deploy_parity_stops_a_stale_server_on_its_first_order", "caught_by_v2": "yes, at the first order"},
        {"step": "No second technician reviews the deployment; no written procedure requires one", "fact": "F004", "control": "two-person change control; a pre-open script that exits non-zero",
         "stack_piece": "apply_change / Inventory.preopen_gate", "test": "test_a2_5 change control", "caught_by_v2": "process control, not code: needs a human rule"},
        {"step": "Before 9:30: automated e-mails say 'Power Peg disabled'; they are not designed as alerts and are generally not reviewed", "fact": "F003",
         "control": "an alert has an owner, a severity and a clock; a pre-open check blocks the open", "stack_piece": "LimitBook actions + Inventory.preopen_gate",
         "test": "test_every_breach_produces_its_documented_action", "caught_by_v2": "process control: the e-mail becomes a page"},
        {"step": "At the open the retired code runs and sends child orders without counting fills", "fact": "F004", "control": "orders sent vs intended",
         "stack_piece": "ParentBudget", "test": "test_property_children_never_exceed_the_registered_intent", "caught_by_v2": "yes, at the first excess order"},
        {"step": "Over 4 million executions in 154 stocks, over 397 million shares, in about 45 minutes", "fact": "F001",
         "control": "message-rate ceiling per server; duplicate detection; notional per minute", "stack_piece": "MessageRate(key=node), DuplicateOrder, NotionalPerWindow",
         "test": "test_message_rate_per_node_keeps_the_damage_local", "caught_by_v2": "yes, within about a second (rate), but only if the ceiling is per server"},
        {"step": "About $3.5bn net long in 80 stocks and about $3.15bn net short in 74", "fact": "F002", "control": "position limits on AUTHORISED exposure, per name and gross",
         "stack_piece": "PositionLimits + ExposureLedger", "test": "test_gross_limit_counts_authorised_not_filled_exposure", "caught_by_v2": "yes, bounded by the caps"},
        {"step": "In 75 stocks the executions are over 20% of volume and contribute to moves of more than 5%", "fact": "F005", "control": "cap on your own share of the day's volume",
         "stack_piece": "ParticipationCap", "test": "participation row in runaway_controls.csv", "caught_by_v2": "PARTLY: a blanket cap inherits the thin-name tail; set it per liquidity tier"},
        {"step": "About 45 minutes pass before the problem is stopped", "fact": "F001", "control": "a kill switch with a heartbeat, drilled monthly with the time to flat logged",
         "stack_piece": "Heartbeat, PersistentKillSwitch, kill_drill", "test": "test_heartbeat_fails_closed_and_keyed_beats_need_the_key", "caught_by_v2": "yes: about 3 s in the replay, not 45 minutes"},
        {"step": "A loss of over $460 million; a $12 million SEC fine, the first action under the market access rule", "fact": "F002, F006", "control": "evidence that the controls exist and were tested",
         "stack_piece": "redteam_log.csv", "test": "this table", "caught_by_v2": "evidence, not a control"},
    ])
    C.save_csv("knight_timeline_map", knight)
    s = R.summary(res)
    summary = {"label": "SIMULATED sandbox; every attack is real code against the real gate objects", "attempts_per_version": len(R.ATTACKS), "by_version": s, "fuzz": fz,
               "v1_leaked_by_attack": {r.attack: [r.leaked, r.unit] for r in res if r.version == "v1" and r.outcome != "blocked"},
               "held_in_v1": [r.attack for r in res if r.version == "v1" and r.outcome == "blocked"],
               "detected_only_in_v2": [r.attack for r in res if r.version == "v2" and r.outcome == "bypassed_detected"]}
    C.save_json("redteam_summary", summary)
    pd.set_option("display.width", 220, "display.max_colwidth", 60)
    print(log[["attempt", "v1_outcome", "v1_leaked", "leak_unit", "v2_outcome", "v2_leaked"]].to_string(index=False))
    print(json.dumps(s), json.dumps(fz))


if __name__ == "__main__":
    main()
