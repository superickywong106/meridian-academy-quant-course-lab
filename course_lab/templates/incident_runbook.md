<!--
Incident-command runbook for a small live desk. Course template v1 (2026-11-05), lesson A9.4. Educational template only. NOT legal, tax or regulatory advice.
HOW TO USE
  1. Copy to docs/incident_runbook.md and fill every ⟨…⟩ with names, numbers and commands from YOUR set-up. A runbook with a blank is a plan to improvise.
  2. Print it. Put the on-call phone numbers in it. The first minute of an incident is not the time to open a wiki that needs the system that is down.
  3. Rehearse it: python3 course_lab/demos/a2_1_kill_switch_drill.py (the kill switch), python3 course_lab/demos/a9_4_alert_router.py (alert routing). Run a drill every ⟨quarter⟩ and log the time to flat.
  4. Timing numbers in the examples are ILLUSTRATIVE teaching inputs from course_lab/experiments/a9_4_incident_clock.py. Replace them with the times you measure in drills.
  5. Any statement about what a regulator, exchange or broker REQUIRES you to do or report during an incident is a question for counsel and for the venue's own rules. Write the answer in section 9.
-->

# Incident runbook · ⟨desk or firm⟩ · version ⟨v1⟩ · reviewed ⟨date⟩ by ⟨name⟩

## 0. The one rule
**If something is wrong with positions or orders and the cause is not understood, FLATTEN OR FREEZE FIRST, DIAGNOSE SECOND.**
Pre-authorised: ⟨incident commander⟩ may engage the kill switch (reduce-only) without asking anyone. Diagnosing starts after the freeze, not before. Restarting a service does not clear the kill switch (it is persistent).

## 1. Roles (one person can hold several hats; the hats must still be named)
| role | does | name | backup | reach by |
|---|---|---|---|---|
| Incident commander (IC) | decides: freeze, flatten, resume; owns the clock; nobody else gives orders | ⟨…⟩ | ⟨…⟩ | ⟨phone⟩ |
| Operator (hands) | runs the commands the IC orders; touches the kill switch and the broker screens | ⟨…⟩ | ⟨…⟩ | ⟨phone⟩ |
| Scribe | writes the timeline as it happens: time, what we saw, who decided, what was done (the log file is the scribe if you are alone) | ⟨…⟩ | ⟨…⟩ | ⟨channel⟩ |
| Comms | sends the templates in section 6; talks to the broker and, where relevant, investors | ⟨…⟩ | ⟨…⟩ | ⟨phone⟩ |
| Solo desk: the IC is you; the second pair of eyes is ⟨named person or a fresh read-only AI session⟩; the AI coding assistant never holds a role that can touch orders. |

## 2. Severity and the first five minutes
| level | looks like | page | first action (within ⟨5⟩ min of the page) |
|---|---|---|---|
| SEV1 | unexplained positions or orders, books disagree, orders leaking, a limit breached and growing | IC + Operator, phone call | freeze (kill switch, reduce-only) → state of the book → decide flatten or hold |
| SEV2 | one venue or feed down, a reject storm, a stale feed, a limit in orange | IC, message + call | stop new risk on that scope → check broker snapshot → decide |
| SEV3 | a monitor red with no exposure impact | on-call, message | log it, fix in hours, retro if repeated |
First five minutes: (1) freeze, (2) acknowledge the page and name the IC out loud or in the channel, (3) open the log, (4) read the broker's own snapshot of positions and open orders, not ours, (5) decide: flatten, hedge elsewhere, or hold with a stop time.

## 3. Decision tree: unexplained exposure
1. Does our book match the broker's snapshot? **No** → freeze; do not trade; go to the reconciliation entry (section 5, entry 1). **Yes** → 2.
2. Is exposure outside the band in the limit book? **Yes** and cause unknown → flatten to the band (reduce-only), then diagnose. **No** → diagnose with the book frozen for ⟨15⟩ min.
3. Is the market impaired (halt, outage, volatility pause, rejected orders)? **Yes** → section 4.
4. Is the cause a release or a config change? **Yes** → roll back to the last tagged release only through the normal change path with a second person; never hot-fix on one server.

## 4. Halts, outages and impaired markets (look up YOUR venue's rules; do not guess)
| situation | what we do | who | rules to read in advance |
|---|---|---|---|
| a venue halts or is down | stop new risk there; list positions stuck; can any be hedged elsewhere? decide by ⟨time⟩; cancel what can be cancelled | IC | ⟨venue circular or rulebook page⟩ |
| a volatility pause or cooling-off on a name | orders may be rejected or only accepted in a band; do not chase; do not retry in a loop | Operator | ⟨venue volatility-control page⟩ |
| a broker or prime outage | switch to ⟨backup route⟩ for reduce-only orders; call the broker's desk | IC / Comms | ⟨broker runbook⟩ |
| a data feed is wrong or stale | freeze strategies using it; compare with the second source; do not "fix" prices by hand | Operator | ⟨data licence and vendor status page⟩ |
| margin or financing call | read the broker's calculation; reduce risk before the deadline; log | IC | ⟨prime agreement⟩ |

## 5. Entries for faults the desk could not recover from alone (course lab chaos matrix, A1.6)
1. **Duplicate fill under a new execution id** (books disagree): freeze → pull the broker's fill file → find the duplicate → adjust by a logged correction → three-way reconcile (internal, broker, administrator) → resume only when the break is zero.
2. **Retry under a new client id after a lost acknowledgement** (twin orders): stop the retry loop → cancel the twin at the broker → count shares sent versus intended → resume with idempotent keys only.
3. **Short recalled, forced buy-in:** log the buy-in → check the borrow list and locates → decide cover or replace at the next session → note the cost in the attribution.
4. ⟨add your own after every incident: see section 8⟩

## 6. Communication templates (fill, check a second pair of eyes, send)
**Internal, first 10 minutes:** `⟨time⟩ SEV⟨n⟩. Symptom: ⟨what we see⟩. Exposure: ⟨gross/net/names⟩. Action taken: ⟨frozen/flattening⟩. IC: ⟨name⟩. Next update: ⟨time⟩.`
**Broker, first call:** `This is ⟨name⟩ at ⟨firm⟩, account ⟨id⟩. We have an operational issue and we are in reduce-only mode. Please confirm current positions and open orders and tell us of any cancels in flight.`
**Investor or partner note (within ⟨24 h⟩; wording reviewed by ⟨second person⟩; ask counsel what notice you owe under your documents):** `What happened (facts, times). What it cost so far, worst case first. What we did. What we are doing next. When you will hear from us again. We do not speculate on recovery.`

## 7. Stand-down
Resume only when: the cause is named or the exposure is flat; books agree three ways; the IC says "resume" in the log with the time; the second person has seen the log. Partial resume at ⟨half⟩ size is allowed for ⟨one session⟩.

## 8. Retro (within ⟨2⟩ working days, blameless, ends in tests not slogans)
For each finding: the fact · the control that was missing · a test that fails today · the owner · the date. The runbook gains one entry or one changed line per incident. Nothing is closed until a failing test exists.

## 9. Questions for counsel and the venue (answers go here, with dates)
- What do we owe a regulator, exchange or broker, and by when, after an operational incident? ⟨…⟩
- What do our fund documents or mandates say we owe investors, and by when? ⟨…⟩
- ⟨…⟩

*Keep the kill switch, the contact sheet and this file available offline. The AI coding assistant may summarise logs and draft notes during an incident; it never holds orders, config or the kill switch.*
