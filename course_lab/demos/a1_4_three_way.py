"""A1.4: three-way reconciliation: internal book, broker statement, independent administrator.

Run:   python3 course_lab/demos/a1_4_three_way.py        (numpy + pandas, about 5 seconds)

Runs the first deployment day on the SIMULATED broker (Mon 21 Dec 2026 stands in for GTM day 148; ILLUSTRATIVE mapping), then builds the
administrator's book independently: from the raw tape only, with its own tiny parser and no shared OMS code. Three breaks are injected, one
per source, and desk.recon.three_way() names the odd one out. The 'administrator' here is a stand-in: real NAV strikes come from a third party.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
from a1_chaos_week import MON, run, world  # noqa: E402
from desk import FaultPlan, three_way  # noqa: E402


def admin_book(tape_lines) -> dict:
    """Independent re-computation: one pass over the raw tape, fills deduplicated by exec_id, delistings removed. No OMS involved."""
    seen, pos = set(), Counter()
    for line in tape_lines:
        m = json.loads(line)
        if m["kind"] == "FILL" and m["exec_id"] not in seen:
            seen.add(m["exec_id"])
            pos[m["symbol"]] += m["qty"] * (1 if m["side"] == "BUY" else -1)
        elif m["kind"] == "CORP_ACTION":
            pos.pop(m["symbol"], None)
    return {k: v for k, v in pos.items() if v}


def main():
    w = world()
    r = run(w, FaultPlan(p_dup_fill=0.2, p_reorder=0.2), (), tape=True)
    internal = {k: v for k, v in r.oms.positions.items() if v}
    broker = dict(r.broker.snapshot().positions)
    admin = admin_book(r.tape.lines)
    print(f"all three agree before we touch anything: {internal == broker == admin}   ({len(broker)} positions, {len(r.tape.lines)} tape lines)")
    syms = sorted(broker)
    internal[syms[0]] += 17                              # our book: a fill applied twice by a bug
    broker[syms[1]] = broker[syms[1]] - 40               # the broker's statement: a fill it never reported to us
    admin.pop(syms[2])                                   # the administrator: a trade file that arrived late
    for b in three_way(internal, broker, admin):
        print(f"   {b.symbol}: internal {b.internal:>6}  broker {b.broker:>6}  admin {b.admin:>6}   -> suspect: {b.culprit}")


if __name__ == "__main__":
    main()
