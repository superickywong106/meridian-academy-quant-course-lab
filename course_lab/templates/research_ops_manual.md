<!--
Research Ops Manual: ONE document a new hire can run a promotion decision from. Course template v1 (2026-10-27), lesson I10.3.
Hypothetical backtest on simulated data. Not investment advice.
HOW TO USE
  1. Copy this file to docs/research_ops_manual.md in your repo. Every section has a RULE, WHERE it lives, the COMMAND that runs it, and an OWNER.
  2. The worked example in each section is the Course 2 capstone's own practice (book of two HOLDs). Replace it with yours; keep the shape.
  3. Every number the manual quotes sits in the `facts` block at the end, with the file it comes from. `python3 course_lab/demos/i10_3_new_hire_test.py` checks them,
     checks that every path exists, and re-runs the promotion decision from the manual's own command. A manual that fails the check does not go to the new hire.
  4. Owners are roles, then names: a rule with no second person who can run it is a key-person risk.
  5. Changing a rule is a dated amendment (section 11), never an edit of the rule's old text.
-->

# Research Ops Manual: ⟨your firm or repo⟩

Version: ⟨v1⟩ · Date: ⟨date⟩ · Author: ⟨name⟩ · Second reader (not the author): ⟨name⟩ · Backup operator: ⟨name⟩

## 0. What this manual is for
- RULE: a new hire can reproduce any promotion decision in one working day using only this document and the repo.
- Worked example: the capstone dossier (`course_lab/outputs/L2/i10/dossier.md`). Verdict for the book: HOLD. Paper only. Review date 2027-01-26.

## 1. The harness
- RULE: five contracts (data, feature, model, portfolio, execution-sim) and ONE evaluation function; costs are mandatory (no default); the lag test is inside it.
- WHERE: `course_lab/factory/` (read-only for research code and for the AI assistant); evaluation tools in `course_lab/evalkit/`.
- COMMAND: `uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with pytest python -m pytest course_lab/factory -q -p no:cacheprovider`
- OWNER: ⟨role⟩.

## 2. Evaluation policy
- RULE: the policy file is frozen and dated. A threshold changes only by a dated amendment that applies to the NEXT dossier. Old verdicts stay on record.
- WHERE: `course_lab/demos/i2_6_policy_v1.yaml` (frozen 2026-10-26), `course_lab/demos/i10_2_policy_v1_1.yaml` (adopted 2026-10-27: cutoff gate, tail gate).
- COMMAND: `python3 course_lab/demos/i10_2_gate.py --policy course_lab/demos/i10_2_policy_v1_1.yaml`   # run-in-test
- Exit codes: 0 every candidate PROMOTE · 1 any HOLD or KILL · 2 the policy file is not the pre-registered one.

## 3. Trial registry
- RULE: one row per variant tried, failures included, hash-chained, fixed clock in published outputs. N next to every Sharpe. N counts the whole lineage, not the rows of the final table.
- WHERE: `course_lab/outputs/L2/i8/trials_i8_6.jsonl` and the registries listed in `course_lab/outputs/L2/i10/freeze_2026-10-27.json`.
- COMMAND: `python3 -c "print(open('course_lab/outputs/L2/i10/trials_i10_2.jsonl').read().count(chr(10)))"`
- Worked example: N = 314 for the book; evaluating the same candidates under a new line is not a new variant (the registry row says so).

## 4. Promotion, hold and kill
- RULE: KILL if any kill line trips. PROMOTE only if every promote line passes. Otherwise HOLD, with a review date and "what would change my mind". An OPEN line counts as not passed.
- RULE: KILL and UNTESTED strategies get zero risk. HOLD gets an incubation budget (paper). Real money is a separate human decision outside this manual.
- Decision rights: the author proposes, a different person approves. Solo operators: wait 24 hours and use the fresh-session reviewer (section 8).
- Worked example: momentum sleeve HOLD (4 lines fail), event-drift sleeve HOLD (PBO 0.229 against 0.20), book HOLD (3 lines open).

## 5. Data and universe policy
- RULE: the universe is point-in-time, hashed and frozen. Never "today's index list". Delisting returns are used, never zero-filled. A swap of universe trips the hash guard.
- WHERE: `course_lab/demos/i10_1_freeze_rules.yaml`, `course_lab/outputs/L2/i10/freeze_2026-10-27.json`.
- Also: data-quality monitors and point-in-time queries from Module I9; a vendor correction creates a new data version, never an overwrite.
- Not modelled, said out loud: borrow and financing, short-sale eligibility, halts. They are blockers for any live short book.

## 6. Build, parity and reproducibility
- RULE: pinned environment, locked install, one command from a fresh clone, research-live parity test on a golden day.
- WHERE: lockfile `course_lab/demos/e10_2_project/uv.lock`; run manifest in `course_lab/outputs/L2/i9/obs_manifest_A.json`.
- Pins used for the capstone: numpy 2.5.4, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, cvxpy 1.9.3, Python 3.12.

## 7. AI-tool policy
- RULE: an AI coding assistant may read the repo, propose diffs, write tests first and end with "Not verified:". It may NOT edit the policy files, `tests/invariants/`, the rules files, the registry or `data/raw`; it may not run sweeps unasked; it may not hold trading keys.
- WHERE: rules in `course_lab/templates/AGENTS.md` and `course_lab/templates/CLAUDE.md` (human-owned, changed by reviewed pull request); a path-guard hook blocks the edit tools.
- Keep an AI-use log (tool, version, prompt, diff, approver) beside the commit. Keep the tool inventory current.
- Regulatory mapping (direction, not law; not legal advice): the SFC circular of 12 Nov 2024 names four principles (senior-management oversight, model risk management, cybersecurity and data, third parties). MAS guidelines on AI risk management are effective 7 Oct 2027.

## 8. Review and red team
- RULE: the builder and the attacker are different people or different agents. The attacker uses the rubric and a fresh session. Every finding is classed fatal, fix or note.
- WHERE: `course_lab/templates/REVIEW.md` (read from the base branch; protect it with CODEOWNERS), `course_lab/templates/review_prompt.md`.
- Plant a canary first. A reviewer that misses the canary is trusted less.

## 9. Incident path (research)
- RULE: a wrong number found after a decision: stop promotions, freeze the evidence, log it, find the root cause, add the test that would have caught it, re-run affected dossiers, tell the approver. Blameless.
- Live incidents belong to the desk runbook (Course 3).

## 10. The new-hire test
- RULE: a new hire, given only this manual, reproduces the capstone verdict in a day. Run `python3 course_lab/demos/i10_3_new_hire_test.py`; the day-one list is: read, run section 2's command, find the three OPEN lines, say what would close each.

## 11. Amendments (append-only, dated, with the reason)
| date | section | old | new | reason | approver |
|---|---|---|---|---|---|
| 2026-10-27 | 2 | policy-v1 | policy-v1.1 adds cutoff gate and tail gate | proposed in I6.6 and I4.6; adopted before the dossier was scored | ⟨name⟩ |

## Facts (checked by the new-hire test: `id | value | source`)
```facts
n_book | 314 | course_lab/outputs/L2/i10/freeze_2026-10-27.json::n_at_freeze
tell_number_musd | 1.305 | course_lab/outputs/L2/i8/book_summary.json::capacity.tell_the_allocator_musd
tail_limit_days | 150 | course_lab/outputs/L2/i10/preregistration.json::tail_limit_days
book_verdict | HOLD | course_lab/outputs/L2/i10/dossier.json::candidates.0.verdict
book_net_sharpe | 1.63 | course_lab/outputs/L2/i10/dossier.json::book_net_sharpe
event_pbo | 0.229 | course_lab/outputs/L2/i10/excuse_preview.json::event_drift_pbo
universe_sha256_12 | a57802c1257c | course_lab/outputs/L2/i10/freeze_2026-10-27.json::universe.sha256_12
policy_v1_1_sha256_12 | 5b5be545b1ff | sha256_12:course_lab/demos/i10_2_policy_v1_1.yaml
```
