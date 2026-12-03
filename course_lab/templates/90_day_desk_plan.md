<!--
90-day desk plan. Course template v1 (2026-11-05), lesson A10.6. Educational template only. Not investment advice. NOT legal, tax or regulatory advice.
HOW TO USE
  1. Copy to docs/plan_90d.md. Fill YOUR numbers. There is no template return anywhere in this file on purpose: the runway section takes your costs and your cash, nothing else.
  2. Fill section 1 (stop date and extension criteria) FIRST, before section 2 or 3. Sign, date, tag it: git tag plan-90d-v1. Then run: python3 course_lab/demos/a10_6_plan_lint.py docs/plan_90d.md
  3. Pick ONE path: A (solo, small capital) or B (PM inside a firm). Delete the other. Each path has exactly three wins: research, live-ops, risk-and-process.
  4. A win is a file or a number someone else can check on day 90. "Improve the model" is not a win.
  5. Review on days 30, 60, 90 against section 4. Amend by dated line at the bottom; never edit the original lines.
-->

# 90-day desk plan · ⟨name⟩ · written ⟨YYYY-MM-DD⟩ · tag plan-90d-v1

## 1. Runway, evidence and the stop date (write this first)
- Cash I can spend on this without hurting my life: ⟨…⟩ · monthly burn (data, tools, living costs I take from it): ⟨…⟩ · runway = ⟨…⟩ months.
- My book's paper Sharpe: ⟨…⟩. [MATH] years to t = 2 is (2 / Sharpe)². Mine: ⟨…⟩ years. It is longer than my runway: ⟨yes / no⟩.
- STOP DATE: ⟨YYYY-MM-DD⟩. On that date, if none of the extension criteria is met, I stop, flatten, and write the retro.
- EXTENSION CRITERIA (process and risk, not P&L; at most three): ⟨e.g. live-vs-simulator gap inside the gap-band; process score at least 10 of 12; no unowned pre-flight FAIL⟩.
- What would make me stop EARLIER: ⟨the drawdown ladder's last line; a broken kill drill; a signature I cannot get⟩.
*Reference: with a true Sharpe of 1.0 a 12-month live record still reads negative about 16% of the time (A10.6, SIMULATED).*

## 2. Path A: Alex, solo, about US$50k
| Weeks | Research win | Live-ops win | Risk-and-process win |
|---|---|---|---|
| 1-4 | ⟨e.g. pin the environment, commit the lockfile; pre-flight check 4 closed⟩ | ⟨e.g. paper account running the ladder's first rung with daily reconciliation⟩ | ⟨e.g. drawdown contract signed, runbook printed⟩ |
| 5-8 | ⟨e.g. replicate one paper with the strict screen; fill the replication log⟩ | ⟨e.g. shadow week with the gap-band card⟩ | ⟨e.g. second reader found and signed (check 9); kill path signed (check 8)⟩ |
| 9-13 | ⟨e.g. pre-registered confirmation on fresh markets⟩ | ⟨e.g. small live only if checks 8, 9, 10 are closed; else stay in shadow⟩ | ⟨e.g. day-90 retro and the next 90-day plan⟩ |
Budget rule: fixed costs stay low until live evidence exists. Alex's size is set by the tell number, not by enthusiasm.

## 3. Path B: Morgan, PM, about US$3bn firm
| Weeks | Research win | Live-ops win | Risk-and-process win |
|---|---|---|---|
| 1-4 | ⟨e.g. capacity memo re-fitted on own fills; sleeve size set by the tell number⟩ | ⟨e.g. second-operator test on the runbook⟩ | ⟨e.g. committee rules written before the agenda; dissent log opened⟩ |
| 5-8 | ⟨e.g. decay monitor on live residuals with the ex-delisting split⟩ | ⟨e.g. kill drill logged, time to flat⟩ | ⟨e.g. operational due-diligence binder rebuilt from fills⟩ |
| 9-13 | ⟨e.g. adversarial review by someone outside the team⟩ | ⟨e.g. the sleeve at its first size step⟩ | ⟨e.g. allocator-facing note: worst first, lanes separate⟩ |
Note: a book with a capacity tell number of a few US$ million is a sleeve of a US$3bn firm, not the firm. Say so in the plan.

## 4. Reviews (append one line each)
| Day | Wins done (files) | Stop date still right? | Criteria met? | Change (dated amendment) |
|---|---|---|---|---|
| 30 | | | | |
| 60 | | | | |
| 90 | | | | |

## 5. The sentence I carry out the door
"I will stop when ⟨…⟩, and I wrote that down on ⟨date⟩ before my first live order."
