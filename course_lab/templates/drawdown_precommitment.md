<!--
Drawdown pre-commitment contract. Course template v1 (2026-11-05), lesson A9.3. Educational template only. NOT legal, tax or regulatory advice. Not investment advice.
HOW TO USE
  1. Fill every ⟨…⟩ BEFORE the first dollar of outside or personal risk capital, while nothing hurts. Sign and date it. Put the file under version control and tag it (git tag precommit-v1).
  2. The numbers shown in the ladder are ILLUSTRATIVE (they are the A9.3 simulation's lines for a book with about 9.5% annual volatility). Your lines come from YOUR book's volatility,
     your runway and your investors' terms. Run the simulation on your own returns first: python3 course_lab/experiments/a9_3_drawdown_psychology.py
  3. A line you cannot test is decoration. Section 6 says how each line is checked.
  4. If an investor or counterparty has rights over drawdowns (mandate limits, redemptions), ask counsel how this contract sits beside those documents. The contract does not replace them.
  5. The only way to change a line is a dated amendment (section 5). Never change a line during a drawdown.
-->

# Drawdown pre-commitment · ⟨desk or firm⟩ · version ⟨v1⟩ · signed ⟨YYYY-MM-DD⟩ · effective ⟨YYYY-MM-DD⟩

## 1. What the drawdown is measured on
- Account: ⟨which NAV: the fund, the sleeve, the personal account⟩. Peak: ⟨running peak of that NAV, daily close, after fees⟩.
- Measured by: ⟨a script and a file, not a person⟩ at ⟨time⟩ each session. The number is posted to ⟨channel⟩ whether or not a line is hit.
- A drawdown is "5% of what?" Write the denominator: ⟨…⟩.

## 2. The ladder (reduce → halve → stop and review)
| rung | drawdown from peak at the close | what happens next session | who can change the size by hand |
|---|---|---|---|
| 0 | below ⟨5%⟩ | full size, as per the book's sizing | nobody; the book's rules size it |
| 1 reduce | ⟨5%⟩ or worse | risk at ⟨0.75⟩ x of normal | nobody alone (section 4) |
| 2 halve | ⟨8%⟩ or worse | risk at ⟨0.50⟩ x of normal | nobody alone (section 4) |
| 3 stop and review | ⟨12%⟩ or worse | risk to zero (flat, or reduce-only) for ⟨21⟩ sessions; review meeting held in the first ⟨3⟩ | nobody alone (section 4) |
- Stepping back up: only when the drawdown is ⟨2⟩ points inside the line, never on a hunch.
- After the review: restart at ⟨0.5⟩ x. A second stop needs ⟨15%⟩ (a higher line, so the restart is not stopped by the same loss).
- A gap can cross two lines in one close. The lower rung applies at once; the log notes the gap.

## 3. Banned, in writing
- No doubling down, no adding risk, no "getting back to flat" while below rung 1.
- No change to a line, a denominator, or the measurement script while below rung 1.
- No new strategy, new leverage, or new instrument launched to "make it back".
- No dropping the ladder because "this time is different". The review meeting may say why; the ladder still runs until the amendment is signed.

## 4. Overrides: never one person alone
- An override of rung ⟨1 or 2⟩ needs two different named people: requester ⟨name⟩ and approver ⟨name⟩. Rung 3 is not overridable, only amendable (section 5).
- Every override is logged with reason, expiry (no longer than ⟨one session⟩) and both names, before the order, not after.
- If there is only one of you: the second person is ⟨named outsider: adviser, co-founder, board member⟩, reached by ⟨phone, message⟩ and logged by them.

## 5. Amendments
- Only on a day when the drawdown is below rung 1, with a dated entry, the reason, the old line, the new line, and the second signature.
- Every amendment is a git commit and a new tag (precommit-v2 …). The investor note names the amendment.

## 6. How each line is checked
| line | check | owner | frequency |
|---|---|---|---|
| ladder state matches the drawdown | script compares the logged size with the ladder for every session | ⟨ops⟩ | daily |
| no unlogged override | override log vs order log | ⟨second person⟩ | weekly |
| no line changed in a drawdown | `git log` on this file vs the drawdown series | ⟨second person⟩ | monthly and on every rung change |
| the review happened | meeting note exists within ⟨3⟩ sessions of a stop | ⟨founder⟩ | on event |

## 7. Communication (see lesson A9.5)
- On any rung change: a note to ⟨investors or partners⟩ within ⟨24 hours⟩, worst drawdown first, what the ladder did, what happens next. No promise of a recovery.

## 8. Signatures
Signed ⟨name, role⟩ ______ ⟨date⟩    Countersigned ⟨second person⟩ ______ ⟨date⟩

*Everything in angle brackets is a placeholder for you to decide. The simulations behind the example numbers are in lesson A9.3; they are simulated and illustrative, and a ladder costs some return in exchange for a shallower worst case.*
