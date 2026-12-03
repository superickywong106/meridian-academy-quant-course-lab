# Promotion committee minutes (worked example, simulated data)

Date: 2026-11-04 · Chair: rotating rule-engine · Quorum: all five rules · Rule: PROMOTE needs 5 of 5; any KILL line is a KILL; otherwise HOLD

## momentum 120/5 sleeve: Paper -> Live => HOLD

| member | vote | evidence |
|---|---|---|
| Evidence | HOLD | 4 promote line(s) not passed: DSR >= 0.95 [FAIL]; 95% CI lower bound > 0 [FAIL]; net Sharpe at 2x costs > 0 [FAIL]; t-statistic >= 3.0 [FAIL] |
| Confirmation | PROMOTE | pre-registered confirmation passed |
| Skeptic | PROMOTE | fresh-session review: 0 fatal, 0 fix, 2 note; 4 rubric items NOT CHECKED (caveat, not a veto) |
| Operations | HOLD | 11 of 14 chaos faults recovered with no manual action; open: duplicate_fill_new_exec_id, lost_ack_new_id_retry_BUG, short_recall_buy_in |
| Capacity | HOLD | no capacity memo file for this strategy (no file, no vote) |

## event drift sleeve: Paper -> Live => HOLD

| member | vote | evidence |
|---|---|---|
| Evidence | HOLD | 1 promote line(s) not passed: PBO <= 0.20 [FAIL] |
| Confirmation | PROMOTE | pre-registered confirmation passed |
| Skeptic | PROMOTE | fresh-session review: 0 fatal, 0 fix, 2 note; 4 rubric items NOT CHECKED (caveat, not a veto) |
| Operations | HOLD | 11 of 14 chaos faults recovered with no manual action; open: duplicate_fill_new_exec_id, lost_ack_new_id_retry_BUG, short_recall_buy_in |
| Capacity | HOLD | no capacity memo file for this strategy (no file, no vote) |

## I8.6 book: Paper -> Live => HOLD

| member | vote | evidence |
|---|---|---|
| Evidence | HOLD | 3 promote line(s) not passed: CPCV median path >= 0.50; PBO <= 0.20 [OPEN]; DSR >= 0.95 [OPEN]; pre-registered confirmation on 10 fresh markets [OPEN] |
| Confirmation | HOLD | confirmation OPEN |
| Skeptic | PROMOTE | fresh-session review: 0 fatal, 0 fix, 2 note; 4 rubric items NOT CHECKED (caveat, not a veto) |
| Operations | HOLD | 11 of 14 chaos faults recovered with no manual action; open: duplicate_fill_new_exec_id, lost_ack_new_id_retry_BUG, short_recall_buy_in |
| Capacity | PROMOTE | memo exists: tell number US$1.30m; first live size must sit inside it (synthetic dollars) |

## a1_live_candidate: demotion check => RESIZE

Mechanical: AUM 12.49 against tell number 2.91 (US$m, synthetic). The rule fired, so nobody votes.

## Dissent log

6 entries, hash-chained, head `45e684553b9a`. Each entry is scored later against what actually happened (column `scored_later`).

