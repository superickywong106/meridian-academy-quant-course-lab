<!--
Pre-flight checklist: the last check before a book goes near a broker. Course template v1 (2026-10-27), lesson I10.5.
Hypothetical backtest on simulated data. Not investment advice.
HOW TO USE
  1. Copy to docs/preflight.md. Each row is a check with an owner, a command or file, and a result that is PASS, FAIL or MANUAL. Nothing is "mostly".
  2. The machine-checkable rows are run by `python3 course_lab/demos/i10_5_preflight.py`, which exits NON-ZERO on any FAIL. Make that script a required CI check and a gate before deploy.
  3. A MANUAL row needs a name and a date in the sign-off file. The author may not sign their own deployment: change control needs a second person (Knight, 2012: one of eight
     servers missed the new code and no second person reviewed the deployment; SEC order, R5 F004).
  4. A FAIL is fixed or accepted in writing with an expiry date, by someone other than the author. Never deleted.
Worked example below = the Course 2 capstone book at the end of Module I10. It is research-ready and NOT live-ready.
-->

# Pre-flight: ⟨book name⟩ · ⟨date⟩ · ⟨version tag⟩

| # | Check | Command or evidence | Owner | Result |
|---|---|---|---|---|
| 1 | Policy files equal what was pre-registered | `python3 course_lab/demos/i10_2_gate.py --policy course_lab/demos/i10_2_policy_v1_1.yaml` (exit 2 = changed) | ⟨role⟩ | PASS |
| 2 | Universe hash equals the freeze | `course_lab/outputs/L2/i10/freeze_2026-10-27.json` | ⟨role⟩ | PASS |
| 3 | Registries verify (chain intact, N anchored in the report) | hash chain of `trials_i10_2.jsonl`, `freeze_log.jsonl` | ⟨role⟩ | PASS |
| 4 | Environment pinned: every `--with` has `==`, lockfile committed, `--locked` in CI | `uv lock`, `uv sync --locked` | ⟨role⟩ | PASS for I10 commands; FAIL for the inherited I8.6 command |
| 5 | Tests exist and pass with warnings as errors | `uv run pytest -q -W error` | ⟨role⟩ | MANUAL / PASS |
| 6 | Secret scan clean; no trading-scope key in this repo or environment | pre-commit secret scanner; `env` names | ⟨role⟩ | PASS |
| 7 | Parity: research and live compute the same feature on a golden day | `course_lab/outputs/L2/i9/parity_summary.json` | ⟨role⟩ | PASS |
| 8 | Kill-path worksheet filled (stage, who, how fast, what happens to open orders) and reviewed | `killpath_review.md` signed | ⟨role⟩ | FAIL until Course 3 |
| 9 | Second reviewer signed the deployment (not the author) | `signoff.json` with two different names | ⟨role⟩ | FAIL until signed |
| 10 | Not modelled, and a blocker for live: borrow, financing, short-sale eligibility, fees | dossier and book page v2 say "not modelled" | ⟨role⟩ | FAIL (accepted for paper only) |
| 11 | Verdict allows the stage asked for | HOLD allows paper and shadow; nothing here allows real capital | ⟨role⟩ | PASS for paper |

Exit rule: any FAIL means no deployment past paper. Write the accepted risks, their owner and their expiry date below.

## Accepted risks (owner, expiry)
- ⟨risk⟩ · ⟨owner⟩ · ⟨date⟩
