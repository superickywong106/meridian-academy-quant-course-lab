"""A9.4 demo: an alert is a page with an owner and a clock, not a line in an inbox.

Run (standard library only; Python 3.12; deterministic):
    python3 course_lab/demos/a9_4_alert_router.py

The stream below is ILLUSTRATIVE and invented: 100 pre-open messages, one of which matters. It is NOT the Knight Capital e-mail stream (R5 F003: 97 automated
e-mails, not designed as alerts, generally not reviewed) and NOT the Citigroup alert stream (R5 F040: 711 alerts, 65 hard blocks, soft blocks overridden); it only
shows the routing rule those two stories argue for. Severity names and the SLA minutes follow the A2.2 limit book (yellow 15 minutes to the risk officer; orange and
red: the system freezes first and pages). Simulated. Not investment advice.
"""
import random

SEVERITY_SLA = {"info": None, "yellow": 15, "orange": 0, "red": 0}      # minutes to acknowledge; 0 = system acts first, then pages


def make_stream(seed=3):
    rng = random.Random(seed)
    msgs = []
    for i in range(94):
        msgs.append({"id": i, "key": f"cron:{rng.choice(['sync', 'backup', 'rotate', 'heartbeat_ok'])}", "sev": "info", "text": "job finished"})
    msgs += [{"id": 94 + k, "key": "build:parity", "sev": "orange", "text": "server 4 build hash differs from the release manifest"} for k in range(4)]   # the same fault, 4 times
    msgs += [{"id": 98, "key": "feed:stale", "sev": "yellow", "text": "price feed 7 minutes old"}, {"id": 99, "key": "cron:sync", "sev": "info", "text": "job finished"}]
    rng.shuffle(msgs)
    return msgs


# ---------------------------------------------------------------- the code on screen
def route(msgs, on_call="risk_officer", backup="pm"):
    """Dedupe by key; only yellow and above become pages; every page has an owner and a clock; no acknowledgement -> the backup is paged."""
    seen, pages = set(), []
    for m in msgs:
        if m["sev"] == "info" or m["key"] in seen:
            continue
        seen.add(m["key"])                                              # ◀ four copies of one fault are one page
        sla = SEVERITY_SLA[m["sev"]]
        pages.append({"key": m["key"], "sev": m["sev"], "owner": on_call, "ack_within_min": sla if sla else 5,           # 5 is an ILLUSTRATIVE acknowledgement clock for pages the system already acted on
                       "escalates_to": backup,
                      "action": "freeze new risk first, then page" if m["sev"] in ("orange", "red") else "review exposure, write one line in the log"})
    return pages
# ---------------------------------------------------------------- end of the code on screen


def main():
    msgs = make_stream()
    inbox = sum(1 for _ in msgs)
    pages = route(msgs)
    print(f"{inbox} messages in the inbox. Messages that ask a human to do something: 0 (nobody is asked).")
    print(f"After routing: {len(pages)} pages.")
    for p in pages:
        print(f"  [{p['sev']:>6}] {p['key']:<14} owner={p['owner']:<13} ack within {p['ack_within_min']:>2} min, else {p['escalates_to']:<3} | {p['action']}")
    assert len(pages) == 2 and any(p["key"] == "build:parity" for p in pages)
    print("test passed: the one real fault (build parity) is a page with an owner and a clock.")


if __name__ == "__main__":
    main()
