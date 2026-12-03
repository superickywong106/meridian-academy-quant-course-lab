<!--
Research registry: the schema, the eight-field pre-registration card and the rules for the freeze and the one-change habit. Course template v1 (2026-11-04), lessons A8.1 and A8.6.
Hypothetical backtest on simulated data. Not investment advice.
HOW TO USE
  1. Copy this file and research_registry.csv into docs/ in your repo. The CSV is the roadmap + registry INDEX (one row per bet); the machine log of every run stays in the append-only
     trial registry (course_lab/factory/registry.py, one row per evaluate() call). The CSV points at it with `first_trial` and `last_trial`.
  2. Write the card BEFORE the first run. Hash it (sha256 of the card text) and put the first 12 characters in `card_sha256_12`. A card edited after a result is a new bet.
  3. Freeze once per sprint: data hash, code version, policy hash. Re-freeze = a new sprint.
  4. One change per run. The guard: `python3 course_lab/demos/a8_1_one_change_rule.py` shows it; course_lab/experiments/a8_common.py `one_change_violations()` is the function.
  5. Failed, killed and rejected rows stay. Nothing is deleted. N for the deflated Sharpe counts the whole lineage, not the rows of the final table.
-->

# Research registry

## The eight-field pre-registration card (one per bet, written before the first run)
1. **Hypothesis**: one sentence a result could contradict.
2. **Metric**: the one number that decides (e.g. net Sharpe at 1x costs, factory.evaluate).
3. **Split**: the frozen sample and the evaluation start; no re-cut after the first look.
4. **Threshold**: the bar, including the deflation (DSR at the lineage N) and the t-statistic bar.
5. **Seeds**: market seed and run seed.
6. **Commit**: the code version (`factory.harness.code_version()` or `git describe --always --dirty`).
7. **Data hash**: sha256 prefix of the frozen data snapshot.
8. **Kill rule**: what result ends the bet. Written now, when nobody is attached to it.

## CSV columns (research_registry.csv)
| column | meaning |
|---|---|
| bet_id | B0, B1, ... unique within the sprint |
| sprint | sprint id, e.g. S2026-11-A |
| name | short name |
| parent_bet | the bet this one changes ("" for a new root idea) |
| declared_change | the ONE knob changed, as `knob: old -> new` |
| cost_days | estimated cost in working days |
| info_gain_0_3 | expected information gain, 0 (nothing) to 3 (settles a question) |
| priority | info_gain / cost_days |
| card_sha256_12 | hash of the eight-field card, written before the run |
| first_trial / last_trial | rows in the trial registry produced by this bet |
| status | planned / running / killed / held / promoted-candidate / retired |
| verdict_date | date of the decision |
| decision_file | path to the minutes or dossier |
| reviewer | who attacked it (not the builder) |
| lessons | one line, or a test name |

## Freeze (once per sprint)
`freeze.json` holds: frozen_on, data sha256 prefix, code version, policy file hash, prereg hash, lineage N before the sprint. A run whose data or code version differs from the freeze is rejected by the review.

## One-change rule
Each run changes exactly one knob of its parent. A new idea is its own root (parent empty). A run that changes two knobs is split into two runs or rejected. The guard reads `parent_trial` and `changed_knobs`.

## Counting
- N (sprint) = rows in the trial registry for this sprint. N (lineage) = every variant ever tried on this family of ideas. Quote the lineage N next to every Sharpe.
- A bar that depends on N is set in the card, not after the result.
