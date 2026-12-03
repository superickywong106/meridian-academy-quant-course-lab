"""A4.3 demo: never hard-code a compliance date. Store the rule with an 'as of' and a source, and make stale entries loud.
Run: python3 course_lab/demos/a4_3_rule_registry.py   (standard library only; deterministic)
Entries are copied from research/quant/R6 sections 2.6-2.7 (tag [V-search]: [FACT-TBC], open the primary page before filming). Today is fixed so the output is stable.
"""
from datetime import date

TODAY = date(2026, 11, 4)
MAX_AGE_DAYS = 14
RULES = [  # (rule, what we believe, as_of, status)
    ("SEC Rule 605 amendments, compliance", "1 Aug 2026 (was 14 Dec 2025)", date(2026, 10, 20), "V-search"),
    ("SEC tick size / access-fee cap", "first business day of Nov 2027 (conflict flag open)", date(2026, 10, 20), "V-search"),
    ("SEC Rule 611 order-protection rule", "rescission proposed, not adopted", date(2026, 10, 20), "V-search"),
    ("Nasdaq closing-cross cut-offs", "UNVERIFIED", date(2026, 10, 20), "unverified"),
]
for rule, belief, as_of, status in RULES:
    age = (TODAY - as_of).days
    flag = "RE-CHECK" if age > MAX_AGE_DAYS or status != "V" else "ok"
    print(f"{flag:9s} {rule:38s} age {age:3d} d  [{status}]  {belief}")
