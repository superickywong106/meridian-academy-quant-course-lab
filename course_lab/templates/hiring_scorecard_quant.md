<!--
Hiring scorecard for a first quant collaborator. Course template v1 (2026-11-04), lesson A8.4. NOT LEGAL ADVICE. Employment, IP and personal-trading rules differ by place
and by contract: have counsel review the contract and the policy before you use them. Nothing here names a firm or states a regulation.
HOW TO USE
  1. Write the role spec and the work sample BEFORE you see a candidate. Score each section 0-3 with one line of evidence. Two interviewers score separately, then compare.
  2. Score the work sample on the artefacts it produces, not on how the candidate talks.
  3. Items marked [GATE] must be 3 (or a documented exception) before an offer.
-->

# Hiring scorecard: ⟨role⟩ · candidate ⟨id⟩ · date ⟨…⟩ · interviewers ⟨A, B⟩

## 1. Role spec (written first)
- Mission in one sentence: ⟨…⟩ · Owns these duties from the bus-factor map: ⟨…⟩ · First 30 days deliverable: ⟨…⟩
- Access needed (least privilege): ⟨systems and level⟩ · Hours/term/contractor or employee: ⟨…⟩

## 2. Work sample (2-3 hours, paid, on synthetic data)
Task: given a registry, a dossier and a REVIEW.md, find what is wrong and write the failing test. Use `course_lab/demos/e10_4_seeded_bugs.py` style plants.
| item | 0 | 1 | 2 | 3 | evidence |
|---|---|---|---|---|---|
| Finds the planted leakage / timing bug | misses | finds by luck | finds, no test | finds and writes the failing test | |
| Counts N honestly (registry, lineage) | ignores | counts final table | counts runs | counts the lineage | |
| Says "not checked" and lists it | never | vague | lists | lists with owner | |
| Reproduces a result from a fresh clone | no | with help | yes | yes, and fixes the docs | |

## 3. Competencies
| area | question to ask | score 0-3 | evidence |
|---|---|---|---|
| Statistics of selection | "You tried 40 variants and one works. What do you report?" | | |
| Markets and costs | "Why does the 2x-cost result matter more than the headline?" | | |
| Code hygiene | tests first, one change per commit, no notebook state | | |
| AI tool discipline | what they let an AI coding assistant touch, and what they never do | | |
| Communication | one-page note a PM would read | | |
| Disagreement | a time they killed their own idea | | |

## 4. [GATE] Team hygiene
| item | status |
|---|---|
| IP assignment and prior-employer obligations disclosed; no prior-employer code or data brought in (counsel reviewed) | ⟨ok / open⟩ |
| Confidentiality and what happens to the repo, keys and notes at leaving | ⟨ok / open⟩ |
| Personal-trading policy read and signed (see personal_trading_policy_checklist.md) | ⟨ok / open⟩ |
| Access list: joiner grants written, no shared secrets, leaver steps agreed | ⟨ok / open⟩ |
| Bus factor after hire: which duty moves from 1 to 2 | ⟨duty⟩ |

## 5. Decision
Total ⟨/…⟩ · Gate items closed ⟨y/n⟩ · Both interviewers' notes attached ⟨y/n⟩ · Decision ⟨offer / no / second work sample⟩ · Reason in one line: ⟨…⟩
