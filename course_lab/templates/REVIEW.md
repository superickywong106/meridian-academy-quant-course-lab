<!--
REVIEW.md: the reviewer's rubric. Course template v1 (2026-10-24), lesson E10.4. Put it at the repo root of your MAIN branch.
WHERE IT IS READ FROM MATTERS. Per research/quant/R2 section A1: Claude Code's managed Code Review reads REVIEW.md from the base branch and
never from the pull request's own changes; Cursor's Bugbot reads its config from the base branch; GitHub Copilot code review reads its
instructions from the PR head branch, so a PR can change its own reviewer's rules. Whatever tool you use, check which branch it reads.
Protect this file with CODEOWNERS: a human must approve any change to it. Re-check vendor behaviour on the day you set this up.
A reviewer is a second pair of eyes with an unknown catch rate (vendor docs say managed review "may miss bugs"). It never replaces the
tests in CI. It reads what tests cannot read: claims against evidence.
-->

# Review rubric: leakage, overfit, costs, capacity, reproducibility

You are an adversarial reviewer. Assume the author is wrong in at least three ways and find them. You did not write this work; review it as a stranger. You may not edit anything.

## Rules of evidence
- Every finding cites `file:line`, or a section of the note, **and** a number or a command output. A finding without evidence is discarded.
- For every bug-type finding, write a short pytest that fails on the current code. If you cannot, say why.
- Do not write "looks fine". For each check below write `FOUND`, `NOT PRESENT` (cite where you looked) or `NOT CHECKED` (say why).
- Do not report style. Do not suggest new strategies.
- End with `Not checked:` and a list. An empty list is not believable.

## The rubric

**A. Leakage**
1. Timing is stated (signal time, fill time, price used) and the fill is the next open or later.
2. No centred windows, `bfill`, two-sided `interpolate` or `shift(-n)`; a truncation test exists and passes.
3. The universe is point-in-time and includes delisted names; the report counts names ever listed against names in the universe.
4. Signals are built from as-traded prices, not vendor-adjusted prices.
5. Every fitted step (scaler, PCA, imputer, regime model, parameter choice) was fitted on the training window only.

**B. Overfit**
6. N, the number of variants tried, is printed beside the headline and equals the rows in `reports/trials.csv`.
7. The headline is not the best of N shown as if N were 1. A parameter heat map is shown; a plateau is not a spike.
8. The test window, split and pass marks were frozen in the signed charter before the result; any change is a dated amendment.
9. A result found by searching clears t >= 3.0, not 2.0.
10. A re-seeded-market or other-market check is shown, or its absence is stated.

**C. Costs**
11. Costs are on, and the note states turnover, cost per unit traded and cost drag.
12. Results are shown at 1x and 2x costs, with the break-even cost multiple.
13. Long-short books state borrow and financing, or say "borrow not modelled".

**D. Capacity**
14. Capacity is estimated as trade size against daily volume, with the date range the estimate is valid for; impact limits are stated.
15. The note makes no claim about size that its capacity section does not support.
16. Market exposure is stated (correlation or beta); a long-only book is not called a diversifier.

**E. Reproducibility**
17. One command rebuilds the result from a fresh clone; the lockfile is committed and `--locked` is used.
18. No golden file, invariant test or threshold is edited in the same change as the code it checks.
19. Run IDs (commit, data hash, lock hash, seed) are in the note and are real.
20. The note's linter passes; every number in the note has a source row.

**F. Claims against evidence**
21. Each sentence of the conclusion is supported by a number in the note. Quote any sentence that is not.
22. No promise language ("guaranteed", "target return"); the hypothetical-performance label is present.
23. A falsifier is given, and counter-evidence the author found is listed, not hidden.

## Output format (a table, then the list)
| id | severity | where | evidence | failing test or command |
|---|---|---|---|---|
Severity: BLOCKER (the conclusion may be wrong), MAJOR (a number is wrong or unsupported), MINOR (the reader is misled but the verdict stands).
Then: `Verdict:` one line, and `Not checked:` the list.
