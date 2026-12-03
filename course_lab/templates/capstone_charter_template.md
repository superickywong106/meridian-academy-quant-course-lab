<!--
Capstone charter: ONE page, signed and dated BEFORE you run the final test. Course template v1 (2026-10-24), lesson E10.1.
Hypothetical backtest on simulated data. Not investment advice.
HOW TO USE
  1. Copy this file to docs/charter.md in your repo. Replace the worked example (Strategy Zero) with your own question.
  2. Write section 2 (FAIL criteria) FIRST, before sections 1 and 3. Then fill in the rest.
  3. Commit it. Tag it: `git tag charter/<id>-v1`. Only then run the final test.
  4. Changing a threshold later needs a dated amendment at the bottom, with the reason. Never edit the original lines.
EVERY NUMBER BELOW IS FROM course_lab/outputs/L1/ (checked by the note linter in E10.3) unless it is labelled [MATH].
The worked example was written AFTER the course showed its answer, so it is a teaching example, not a pre-registration.
The three thresholds are inherited from earlier lessons (E6.4, E1.4, E4.2): none was tuned to this strategy's results.
-->

# Capstone charter: Strategy Zero on trial

Charter ID: `sz-charter-v1` · Owner: ⟨your name⟩ · Human reviewer (not the author): ⟨name⟩ · Date: ⟨date⟩ · Tag: `charter/sz-v1`

## 1. The question (one sentence that ends in a number)

> Over Y01-Y12 on the point-in-time universe, does the 20-day-high breakout (hold 10 days, equal weight, long-only, traded at the next open, with the course cost model) earn a net Sharpe of at least **0.50** at 1x costs, a net Sharpe above **0** at 2x costs, and a t-statistic of at least **3.0**?

## 2. FAIL criteria (written first)

KILL the idea if **any** of these is true. Each one is a number a stranger can check.

| # | Fails if | Why this line |
|---|---|---|
| F1 | net Sharpe at 1x costs < **0.50** (buy-and-hold's Sharpe over the same years) | the cheapest alternative must be beaten (lesson E6.4) |
| F2 | net Sharpe at 2x costs <= **0** | a strategy that cannot survive double the cost estimate is a hope (lesson E1.4) |
| F3 | gross Sharpe falls by more than half when the trade is delayed one more day, or the result only exists with a same-bar fill | timing bug (lessons E1.2, E7.2) |
| F4 | the number of variants tried (N) is not printed next to the headline | a Sharpe without its N is not a result (lesson E4.2) |
| F5 | the result cannot be rebuilt from a fresh clone with one command | a rumour, not a result (lesson E10.2) |

## 3. PASS criteria

- **PROMOTE** only if F1-F5 all pass **and** the t-statistic of the net returns is at least **3.0** (t = Sharpe x sqrt(years) [MATH]; on 12 years that needs a net Sharpe of 0.87). 3.0 is the higher bar for a result you searched for (lesson E4.2).
- **HOLD** (more data or lower costs needed) if F1 passes but F2 or the t-statistic fails.
- **KILL** otherwise.

## 4. Is it tradable? (can I act on it)

| Check | Strategy Zero |
|---|---|
| Universe I can actually get | about 500 live names a day, point-in-time, 783 ever listed (a survivor-only list would hide 36.1% of them) |
| Napkin test (lesson E1.4) | 19.2 bps edge per unit traded vs 18.7 bps cost; at 2x costs (37.4 bps) the edge is smaller than the toll. **Predicts KILL before any trial runs** |
| Cost I can measure | the course half-spread model, 43.1x turnover a year, 8.04% a year |
| Capacity | trades are tiny slices: a typical trade reaches 10% of a day's volume only at about $6.1bn of capital (illustrative; impact not modelled) |
| Cadence and data cost | daily bars; no paid data needed |

## 5. Is it testable? (can the data answer it)

- Window: Y01-Y12 = **12 years**. [MATH] The smallest net Sharpe that reaches t = 2 on 12 years is 2 / sqrt(12) = **0.58**. A smaller edge cannot be told from luck here.
- Frozen before looking: universe rule, cost model, seed (3), metric, the pass marks above, the split (Y01-Y06 to choose, Y07-Y12 to confirm).
- Trials allowed for this question: **60** (the 12 look-backs x 5 holds grid). Each one gets a row in `reports/trials.csv`, failures included.
- Baselines shown beside every result: buy-and-hold, cash, 200 random 20-stock monkeys.

## 6. Is it humble? (the size of the claim)

- I claim only: this rule, this universe, this window, this cost model.
- I do **not** claim anything about breakouts in real markets, other windows, or other cost levels.
- A KILL on one 12-year run means "not shown", not "proven false". The re-seeded-markets check (40 universes) is how I say how often this test would be wrong.

## 7. Amendments (append-only; dated; with the reason)

*(none)*
