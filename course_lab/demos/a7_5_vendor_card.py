"""A7.5 demo: the ten-question vendor card, a decision rule that fails closed, and a hash-chained decision log with a fixed clock.

Run (standard library only; Python 3.12):
    python3 course_lab/demos/a7_5_vendor_card.py
The ten questions are PRACTICE ADVICE (R3 section 7.3, tagged [H]; not a regulatory list). The two vendors are FICTIONAL. 'Legal sign-off' is a human step the script
cannot do: it only refuses to say 'approve' without one. Not legal advice.
"""
import hashlib
import json

CLOCK = "2026-11-04T00:00:00Z"
QUESTIONS = [
    ("provenance", "Can the vendor evidence how the data was collected, and under whose terms?"),
    ("consent", "Is consent / terms-of-service coverage documented for every source?"),
    ("mnpi", "Is there a written MNPI assessment by a named person at the vendor?"),
    ("personal", "Is personal data absent, or its jurisdictions and basis documented?"),
    ("licence", "Does the licence cover our use (internal, non-display / automated)?"),
    ("change_of_control", "Does the licence survive a change of control at the vendor?"),
    ("pit_history", "Is history point-in-time, with panel composition changes disclosed?"),
    ("exclusivity", "Do we know how many other buyers there are?"),
    ("continuity", "Do we know what happens to the strategy if supply stops?"),
    ("signoff", "Is there one named internal owner and a legal sign-off on file?"),
]


def decide(card):
    missing = [k for k, _ in QUESTIONS if card.get(k) is not True]
    if "signoff" in missing or "provenance" in missing or "mnpi" in missing:
        return "REJECT (a hard question is open: " + ", ".join(m for m in missing if m in ("provenance", "mnpi", "signoff")) + ")"
    return "ESCALATE (open: " + ", ".join(missing) + ")" if missing else "APPROVE for the pilot"


vendors = {
    "vendor-A (fictional 'exclusive app-usage panel')": dict(provenance=False, consent=False, mnpi=False, personal=False, licence=True, change_of_control=False,
                                                              pit_history=False, exclusivity=True, continuity=False, signoff=False),
    "vendor-B (fictional licensed shipping-data feed)": dict(provenance=True, consent=True, mnpi=True, personal=True, licence=True, change_of_control=False,
                                                              pit_history=True, exclusivity=True, continuity=True, signoff=True),
}
prev, log = "0" * 64, []
for name, card in vendors.items():
    row = {"at": CLOCK, "vendor": name, "answers": {k: card[k] for k, _ in QUESTIONS}, "decision": decide(card), "prev": prev}
    prev = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
    row["hash"] = prev
    log.append(row)
    yes = sum(card[k] is True for k, _ in QUESTIONS)
    print(f"{name}\n  answered yes: {yes}/10   decision: {row['decision']}\n  hash {prev[:16]}")

ok, p = True, "0" * 64
for row in log:
    body = {k: v for k, v in row.items() if k != "hash"}
    ok &= body["prev"] == p
    p = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    ok &= p == row["hash"]
print("chain verified:", ok)
