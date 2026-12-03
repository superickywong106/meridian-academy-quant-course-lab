<!--
Promotion / demotion committee minutes. Course template v1 (2026-11-04), lesson A8.2. Hypothetical backtest on simulated data. Not investment advice.
HOW TO USE
  1. One file per meeting: docs/minutes/YYYY-MM-DD.md. The agenda is a list of lifecycle moves (A5.4 states), each with an evidence file. No evidence file, no vote.
  2. The rules are written before the meeting (section 1) and change only by dated amendment. Members are RULES first (each reads one evidence source), people second.
  3. Every vote that differs from the outcome goes in the dissent log. The log is append-only. Score each entry later against what happened.
  4. Solo operator: write the memo (section 6) at least 24 hours before you decide, hash it, and decide from the memo. Fresh-session AI reviewer = the Skeptic.
  Run the worked example: python3 course_lab/demos/a8_2_committee_vote.py
-->

# Committee minutes: ⟨date⟩

Chair (rotates): ⟨name or role⟩ · Present: ⟨names⟩ · Memo hash (solo): ⟨sha256_12⟩ · Memo written: ⟨datetime, at least 24 h before⟩

## 1. Rules in force (dated; amend, never edit)
- PROMOTE needs every member to say PROMOTE. Any KILL line in the dossier is a KILL. Otherwise HOLD, with a review date and what would change our mind.
- A member with no evidence file votes HOLD.
- Demotion triggers are mechanical (capacity above the tell number, a pre-written kill criterion fired): the committee records them; it does not vote them.

## 2. Members (each reads ONE source)
| member | reads | votes PROMOTE when |
|---|---|---|
| Evidence | dossier / policy gate | every promote line passes, no kill line trips |
| Confirmation | pre-registered confirmation run | the pre-registered rule passes |
| Skeptic | the fresh-session review (REVIEW.md) | 0 fatal findings; open "not checked" items listed |
| Operations | chaos matrix, reconciliation log, runbook | every fault recovered or owned; kill path drilled |
| Capacity | capacity memo | a memo less than a quarter old; size inside the tell number |

## 3. Agenda and decisions
| item | move | evidence file | Evidence | Confirmation | Skeptic | Operations | Capacity | outcome | review date |
|---|---|---|---|---|---|---|---|---|---|
| ⟨strategy⟩ | Paper -> Live | ⟨path⟩ | | | | | | PROMOTE / HOLD / KILL | ⟨date⟩ |

## 4. Dissent log (append-only)
| # | item | member | vote | outcome | reason (one line, with a number) | what would change my mind | scored later (right / wrong / unclear, date) |
|---|---|---|---|---|---|---|---|

## 5. Actions
| action | owner | due | closes which line |
|---|---|---|---|

## 6. Solo memo (written 24+ hours before, then hashed)
- Bet and move: ⟨…⟩
- Promote only if: ⟨thresholds⟩ · Kill if: ⟨thresholds⟩ · Size if promoted: ⟨inside the tell number⟩
- What would change my mind: ⟨…⟩
- Reviewer prompt used (fresh session, read-only): ⟨path to review_prompt.md⟩

## 7. Next meeting
⟨date⟩ · standing items: retire-by renewals due within 90 days, open actions, dissent entries to score.
