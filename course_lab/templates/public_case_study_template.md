<!--
Public-safe case study. Course template v1 (2026-11-05), lesson A10.4. Educational template only. NOT legal, tax, compliance or investment advice. Hypothetical backtest on simulated data. Not investment advice.
HOW TO USE
  1. Copy to docs/case_study.md. Fill every ⟨…⟩. Run: python3 course_lab/demos/a10_4_public_check.py docs/case_study.md   (exit 1 = fix before publishing).
  2. Three lanes, never merged: BACKTEST, PAPER, LIVE. Each number carries its lane. A LIVE lane with zero months is a valid, honest entry.
  3. Share process, not fragile parameters (section 6). The worked numbers below are from this course's SIMULATED market, not a real market.
  4. Anything that would be seen by clients, investors or the public may be regulated marketing, and hypothetical-performance rules differ by place. Ask counsel BEFORE publishing (awareness level only; the SEC Marketing Rule treatment is a [FACT-TBC] item in this course).
  5. No claim that a result is guaranteed, risk-free or "AI-powered" unless the system really does it. The SEC's AI-washing cases are about false claims (R2 section E3).
-->

# ⟨Title⟩: a case study in ⟨what you tested⟩ · ⟨date⟩ · repo tag ⟨v1.0⟩

**Hypothetical backtest on simulated data. Not investment advice.** (Delete this line only if every number below is live and recomputable from fills.)

## 1. Summary in four sentences
⟨What the idea was. What the evidence says. What failed. What would change my mind.⟩

## 2. The three lanes (never merged)
| Lane | Period | Return and risk | Built from | Months |
|---|---|---|---|---|
| BACKTEST | ⟨…⟩ | CAGR ⟨…⟩, Sharpe ⟨…⟩, max drawdown ⟨…⟩ | historical data, ideal fills | ⟨…⟩ |
| PAPER | ⟨…⟩ | ⟨…⟩ | simulator or broker paper account | ⟨…⟩ |
| LIVE | ⟨…⟩ | ⟨…⟩ or "none yet" | raw orders, fills, fees and NAV, rebuilt and tied out | ⟨0 is allowed⟩ |
*Worked example (SIMULATED, A9.5): backtest CAGR 10.8%, Sharpe 1.17; paper CAGR 10.1%, Sharpe 1.09; LIVE: 0 months.*

## 3. Worst first
Worst drawdown ⟨…⟩ · longest time below a previous peak ⟨…⟩ · worst month ⟨…⟩ · losing years ⟨…⟩. *Example: -14.6% worst drawdown, 469 days below a peak.*

## 4. What failed on the way (the ledger)
| Claim | Before | After | What removed it |
|---|---|---|---|
| ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |

## 5. Process evidence (the part an allocator reads first)
Charter tagged ⟨tag, date⟩ · trial counter N = ⟨…⟩ · policy hash ⟨12 hex⟩ · pre-flight ⟨passed / failed with owners and expiry dates⟩ · red-team scoreboard ⟨…⟩ · lockfile ⟨12 hex⟩ · registry anchor ⟨N, head⟩.

## 6. What I am NOT publishing
| Out (parameters) | In (process) |
|---|---|
| exact look-backs, thresholds, weights, sleeve split | the question, the tests, the counts |
| the ticker or ID list, the data vendor's paid fields | data version hash, universe rule in words |
| the live order sizes, venues, broker account details | the gate, kill path and runbook design |
| anything under an NDA or from a previous employer | what I would do differently |
| keys, paths, hostnames, email addresses | the repo tag and how to reproduce |

## 7. Limits and disclosures
⟨What this does not show. Conflicts of interest. Whether you are managing anyone else's money (if yes, stop and ask counsel).⟩

## 8. Reproduce
`git checkout ⟨tag⟩ && uv sync --locked && ⟨one command⟩`  ·  expected hash ⟨12 hex⟩
