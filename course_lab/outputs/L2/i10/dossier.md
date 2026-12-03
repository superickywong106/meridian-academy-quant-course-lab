# Promotion dossier under policy-v1.1 (adopted 2026-10-27, before scoring)

Hypothetical backtest on simulated data. Not investment advice. N = 314. Registry: 4 rows, chain intact.

## I8.6 book: HOLD

| kind | line | threshold | value | status |
|---|---|---|---|---|
| kill | headline net Sharpe >= 0.50 | 0.5 | 1.63 | pass |
| kill | CPCV 5th-percentile path > 0; lag retention >= 0.75 | None | None | OPEN: not run for a book (no search family to cross-validate) |
| promote | CPCV median path >= 0.50; PBO <= 0.20 | None | None | OPEN: not defined for a book; sizing x was chosen on the same tape |
| promote | DSR >= 0.95 (N = 314) | 0.95 | 0.99 | 0.66 | OPEN: depends on the spread assumed; policy-v1 has no book rule |
| promote | 95% interval lower bound > 0 | 0 | 1.06 | pass |
| promote | net Sharpe at 2x costs > 0 | 0 | 0.57 | pass |
| promote | t-statistic >= 3.0 | 3.0 | 5.64 | pass |
| promote | pre-registered confirmation on 10 fresh markets | 1 | None | OPEN: not run for the book |
| promote | tail ratio <= 150 days (v1.1) | 150 | 56.2 | pass |
| kill | cutoff gate: IC gap <= 3 standard errors (v1.1) | 3.0 | None | n/a: lineage scan found no language-model component |

Blocking: 3 line(s). Borrow and financing: not modelled. Capital: paper only, band US$0.65m to US$1.30m (synthetic).

## momentum 120/5 sleeve: HOLD

| kind | line | threshold | value | status |
|---|---|---|---|---|
| kill | headline net Sharpe >= baseline | 0.5 | 0.5428 | pass |
| kill | CPCV 5th-percentile path Sharpe > 0 | 0.0 | 0.5957 | pass |
| kill | lag retention (+1 day) >= 0.75 | 0.75 | 1.1185 | pass |
| promote | CPCV median path Sharpe >= baseline | 0.5 | 0.849 | pass |
| promote | DSR >= 0.95 (N from registry) | 0.95 | 0.0007 | FAIL |
| promote | PBO <= 0.20 | 0.2 | 0.0637 | pass |
| promote | 95% CI lower bound > 0 | 0.0 | -0.016 | FAIL |
| promote | net Sharpe at 2x costs > 0 | 0.0 | -0.2283 | FAIL |
| promote | t-statistic >= 3.0 | 3.0 | 1.8804 | FAIL |
| promote | pre-registered confirmation passed | 1.0 | 1.0 | pass |
| promote | tail ratio <= 150 days (v1.1) | 150 | 134.3 | pass |
| kill | cutoff gate: IC gap <= 3 standard errors (v1.1) | 3.0 | None | n/a: lineage scan found no language-model component |

Blocking: 4 line(s). Borrow and financing: not modelled. Capital: paper only, band US$0.65m to US$1.30m (synthetic).

## event drift sleeve: HOLD

| kind | line | threshold | value | status |
|---|---|---|---|---|
| kill | headline net Sharpe >= baseline | 0.5 | 1.5328 | pass |
| kill | CPCV 5th-percentile path Sharpe > 0 | 0.0 | 1.1641 | pass |
| kill | lag retention (+1 day) >= 0.75 | 0.75 | 0.9603 | pass |
| promote | CPCV median path Sharpe >= baseline | 0.5 | 1.2906 | pass |
| promote | DSR >= 0.95 (N from registry) | 0.95 | 0.9813 | pass |
| promote | PBO <= 0.20 | 0.2 | 0.229 | FAIL |
| promote | 95% CI lower bound > 0 | 0.0 | 0.9835 | pass |
| promote | net Sharpe at 2x costs > 0 | 0.0 | 0.8435 | pass |
| promote | t-statistic >= 3.0 | 3.0 | 5.3097 | pass |
| promote | pre-registered confirmation passed | 1.0 | 1.0 | pass |
| promote | tail ratio <= 150 days (v1.1) | 150 | 55.5 | pass |
| kill | cutoff gate: IC gap <= 3 standard errors (v1.1) | 3.0 | None | n/a: lineage scan found no language-model component |

Blocking: 1 line(s). Borrow and financing: not modelled. Capital: paper only, band US$0.65m to US$1.30m (synthetic).

