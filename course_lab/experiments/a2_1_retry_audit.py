"""A2.1 experiment (cold-open payoff): the A1.6 retry bug, seen by the broker-vs-gate audit.

Run (numpy + pandas, about 40 s):
    python3 course_lab/experiments/a2_1_retry_audit.py

In lesson A1.6 a lost acknowledgement plus a retry that mints a NEW client order ID sent more shares than intended on 3 of 3 live days while every control stayed quiet.
That retry happens INSIDE the router, after the gate. So a check at the gate cannot see it. A comparison of what reached the broker with what the gate approved can.
Same week, same seed and same fault plan as a1_chaos_week.py (imported read-only); the only change is the gate: riskdesk.HardenedGate, which records every approval it issues.
For each day: shares intended, shares the broker accepted, orders at the broker the gate never approved, and the shares in them.
Control run: the correct same-ID retry. Expected: nothing unapproved.

Outputs (course_lab/outputs/L3/a2/): retry_audit.json, retry_audit_days.csv
"""
import pandas as pd

import a2_common as C
import a1_chaos_week as W
from desk import DeskRunner, FaultPlan, RunConfig, SimConfig, stale_quote, symbol_tradable
from riskdesk import HardenedGate


def run(new_id_on_retry: bool):
    market, dm, dates, book = W.world()
    gate = HardenedGate([symbol_tradable(), stale_quote(120.0)])
    cfg = RunConfig(equity=W.EQUITY, n_slices=6, seed=7, keep_orders=True, top_up="calendar", use_quotes=True, gate_checks=[], new_id_on_retry=new_id_on_retry)
    r = DeskRunner(market, dm, book.fresh(), cfg, SimConfig(), FaultPlan(p_ack_lost=0.05), gate=gate)
    r.run(dates=dates)
    approved = {a.intent.cl_ord_id for a in gate.issued.values()}
    by_day = {}
    for cl, rec in r.broker._orders.items():
        d = by_day.setdefault(rec.day, {"orders": 0, "unapproved_orders": 0, "unapproved_shares": 0})
        d["orders"] += 1
        if cl not in approved:
            d["unapproved_orders"] += 1
            d["unapproved_shares"] += rec.wire.qty
    rows = []
    for l in r.logs:
        d = by_day.get(l.day, {"orders": 0, "unapproved_orders": 0, "unapproved_shares": 0})
        rows.append({"date": str(l.date), "intended_shares": l.intended_shares, "accepted_shares": l.accepted_shares,
                     "sent_over_intended": bool(l.intended_shares and l.accepted_shares > 1.02 * l.intended_shares), **d})
    return rows, len(approved)


def main():
    out = {}
    for label, flag in (("retry_with_new_id_BUG", True), ("retry_with_same_id", False)):
        rows, n_app = run(flag)
        df = pd.DataFrame(rows)
        df.insert(0, "run", label)
        out[label] = {"days": len(df), "gate_approvals": n_app, "days_sent_over_intended": int(df.sent_over_intended.sum()),
                      "unapproved_orders_at_broker": int(df.unapproved_orders.sum()), "unapproved_shares": int(df.unapproved_shares.sum()),
                      "days_with_unapproved": int((df.unapproved_orders > 0).sum()), "accepted_shares": int(df.accepted_shares.sum()), "intended_shares": int(df.intended_shares.sum()),
                      "first_day_flagged": next((r["date"] for r in rows if r["unapproved_orders"] > 0), None)}
        out[label]["days_table"] = rows
        print(label, {k: v for k, v in out[label].items() if k != "days_table"})
    C.save_csv("retry_audit_days", pd.DataFrame([dict(run=k, **r) for k, v in out.items() for r in v["days_table"]]))
    C.save_json("retry_audit", {k: {kk: vv for kk, vv in v.items() if kk != "days_table"} for k, v in out.items()})


if __name__ == "__main__":
    main()
