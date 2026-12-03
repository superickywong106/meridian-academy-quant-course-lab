<!--
Personal trading policy checklist for a small research team. Course template v1 (2026-11-04), lesson A8.4. NOT LEGAL ADVICE.
The numbers in angle brackets are PLACEHOLDERS for you and your counsel to fill; the course does not state what any regulator requires. Where you are licensed, the regulator's
code of conduct and your compliance adviser decide. A policy nobody can check is decoration: every line says how it is checked.
Run the pre-clearance example: python3 course_lab/demos/a8_4_team_hygiene.py
-->

# Personal trading policy: ⟨firm or desk⟩ · version ⟨v1⟩ · date ⟨…⟩ · approved by ⟨name⟩

| # | rule | how it is checked | owner |
|---|---|---|---|
| 1 | Who is covered: every employee, contractor, and household member whose accounts they control | access list vs signed forms | ⟨ops⟩ |
| 2 | Accounts are disclosed on joining and re-confirmed every ⟨period⟩ | dated form on file; reminder in the cadence | ⟨ops⟩ |
| 3 | Holdings statements provided on joining and every ⟨period⟩ | statements filed with the form | ⟨ops⟩ |
| 4 | Pre-clearance before any trade in ⟨scope⟩; approval valid ⟨N⟩ trading days | request log with timestamps | ⟨approver, not the requester⟩ |
| 5 | Restricted list: any name the desk holds, has working orders in, or is researching | list generated from positions and the pipeline each morning | ⟨ops⟩ |
| 6 | Blackout ⟨N⟩ days after a desk order in the name | check against the order log | ⟨ops⟩ |
| 7 | Minimum holding period ⟨N⟩ days | request log | ⟨approver⟩ |
| 8 | No trading on material non-public information; escalate doubts to ⟨name⟩ before acting | training record; escalation log | ⟨compliance adviser⟩ |
| 9 | No use of desk research, signals or data for personal accounts beyond what the policy allows | access list; data licences | ⟨founder⟩ |
| 10 | Approver cannot approve their own request; the founder's requests go to ⟨second person⟩ | log shows two names | ⟨second person⟩ |
| 11 | Breaches are recorded, reviewed, and the policy tested again; blameless where it was honest | breach log; dated amendments | ⟨founder⟩ |
| 12 | Leaver: confirm no pending requests; remind of continuing confidentiality | leaver checklist | ⟨ops⟩ |

Annual test: take last year's request log and re-run rules 4-7 as code. Every denial must have a reason; every approval must pass.
