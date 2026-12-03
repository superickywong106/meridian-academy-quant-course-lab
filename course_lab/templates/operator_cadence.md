<!--
Operator cadence: daily, weekly and monthly rituals for a tiny live desk. Course template v1 (2026-11-04), lesson A8.5. Hypothetical backtest on simulated data. Not investment advice.
HOW TO USE
  1. Copy to docs/operator_cadence.md. Each ritual has a time box, an owner, a backup, a command or file, and what it can STOP. A ritual that cannot stop anything is a meeting.
  2. Schedule with cron or Prefect, convert times with the tz database, never a fixed UTC hour (A1.5). Quiet hours are scheduled too.
  3. Pre-open command (exit code 1 on RED): python3 course_lab/demos/a8_5_preopen_check.py ; echo $?
  4. Numbers from the simulated data: python3 course_lab/experiments/a8_5_cadence.py
-->

# Operator cadence

## Daily (about 25 minutes of attention, plus alerts that interrupt only when something is wrong)
| when | ritual | time box | reads | can stop |
|---|---|---|---|---|
| before the open | pre-open checklist (10 checks: calendar, clock skew, broker snapshot, reconciliation, kill switch, gross vs book, registry chain, retire-by dates, telemetry, open items) | 10 min | `a8_5_preopen_check.py` | the day's orders on RED |
| intraday | monitors only: kill-switch, stale quote, reject storm, limit breach (A2) | 0 min unless paged | alert channel | orders, via the gate |
| after the close | reconciliation vs broker; telemetry line appended; open items updated | 15 min | desk reconcile; telemetry file | next morning's start |

## Weekly (about 90 minutes)
| ritual | time box | reads | can stop |
|---|---|---|---|
| review: telemetry week blocks (>= 3 days out of band raises an item), fills vs model, rejects, breaks, slippage vs the gap band | 40 min | weekly block table | a strategy's size |
| registry check: anchor (N, head hash) printed and compared with last week | 5 min | `TrialRegistry.anchor()` | any promotion |
| research stand-up: one-change log, roadmap priority, kill list | 30 min | research_registry.csv | a bet |
| deep-work blocks: two protected blocks, no alerts except RED | 2 x 3 h | n/a | nothing; that is the point |

## Monthly (about half a day)
| ritual | time box | reads | can stop |
|---|---|---|---|
| promotion / demotion committee | 90 min | promotion_committee_minutes.md | a move, a size |
| capacity memo refresh if AUM changed by more than ⟨x⟩ % | 60 min | capacity memo | a scale-up |
| retire-by renewals due within 90 days; evidence files attached or it retires | 30 min | lifecycle table | a strategy |
| bus-factor map and fire-drill result; access list review; personal-trading attestations | 45 min | team hygiene reports | an access grant |
| kill of the month; post-mortems closed with a failing test | 30 min | kills ledger | nothing; it keeps criticism paid |

## Rules
- A ritual that finds a problem writes it to open_items with an owner and a date. The next ritual starts there.
- If a ritual is skipped twice, either it is wrong or the desk is too busy: fix one of them, in writing.
- Every alert maps to a ritual that owns it. An alert with no owner is deleted or assigned.
