"""I6.3 demo: the entity-mask test, the cutoff test and the cutoff calendar for an LLM-derived signal.

Run (Python 3.12+, numpy + pandas; about 15 seconds):
    python3 course_lab/demos/i6_3_mask_test.py

SIMULATED: the corpus is synthetic and the "hosted model" is a seeded function with a planted memory of every outcome before its training cutoff (the start of Y09).
Three parts: 1 masking on real strings, and a scan for what masking misses; 2 the cutoff test on the item-level rank IC (precise) beside the Sharpe gap (noisy);
3 a cutoff calendar for two ILLUSTRATIVE models (made-up names and dates) as of the course date 2026-10-26.
"""
import math
import os
import re
import sys
from datetime import date

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
import i6_common as C  # noqa: E402
from i6_llm_sentiment import MEMORY, rank_ic  # noqa: E402

COMMON = {"The", "A", "An", "Even", "As", "It", "Q1", "Q2", "Q3", "Q4"}


def mask(text: str, entity: str) -> str:
    return text.replace(entity, "[COMPANY]")


def residual_identifiers(masked: str) -> list[str]:
    """Capitalised words left after masking: product names, people, places. A scan, not a guarantee."""
    words = re.findall(r"\b[A-Z][a-z]+(?:\s[A-Z][A-Za-z]*)*\b", masked.replace("[COMPANY]", ""))
    return [w for w in words if w not in COMMON]


print("PART 1  masking real strings (made-up company Zelvo)")
for text in ("Zelvo Corp raises full-year guidance", "Zelvo Corp unveils Pro X and the Nordhaven plant", "Mondra Labs names new auditor"):
    ent = "Zelvo Corp" if text.startswith("Zelvo") else "Mondra Labs"
    mk = mask(text, ent)
    print(f"  {mk!r:<62} residual capitalised words: {residual_identifiers(mk)}")

g, pit = C.setup()
df = C.make_news(g, pit)
m = C.cap_mask(g, df)
d = df[m]
pre, post = d.day.to_numpy() < C.CUTOFF, d.day.to_numpy() >= C.CUTOFF
y = d.drift.to_numpy()

print("\nPART 2  the cutoff test, on item-level rank IC (standard error about 1/sqrt(n))")
se = 1 / math.sqrt(min(pre.sum(), post.sum()))
print(f"  items before the cutoff: {int(pre.sum())}, after: {int(post.sum())}, IC standard error {se:.4f}")
rows = []
for name, masked, memory in (("hosted, names visible", False, MEMORY), ("hosted, entity-masked", True, MEMORY), ("time-restricted (no memory)", False, 0.0)):
    sc = np.mean([C.sim_llm_scores(df, prompt=k, masked=masked, memory=memory, cutoff_day=C.CUTOFF) for k in range(3)], axis=0)[m]
    a, b = rank_ic(sc[pre], y[pre]), rank_ic(sc[post], y[post])
    sh = C.split_sharpes(C.news_pnl(g, pit, df, np.mean([C.sim_llm_scores(df, prompt=k, masked=masked, memory=memory, cutoff_day=C.CUTOFF) for k in range(3)], axis=0))["gross"])
    flag = "FLAG: memory" if (a - b) > 3 * se else "ok"
    print(f"  {name:<30} IC before {a:.4f}  after {b:.4f}  gap {a - b:+.4f} = {(a - b) / se:5.1f} SE   |  gross Sharpe {sh['sharpe_before']:.2f} -> {sh['sharpe_after']:.2f} (SE {sh['se_after']:.2f})   {flag}")

print("\nPART 3  the cutoff calendar (ILLUSTRATIVE models, made-up cutoffs; today is 2026-10-26)")
today = date(2026, 10, 26)
for name, cutoff in (("model-A", date(2024, 6, 30)), ("model-B", date(2025, 3, 31))):
    clean_years = (today - cutoff).days / 365.25
    print(f"  {name}: cutoff {cutoff}  first clean day {date.fromordinal(cutoff.toordinal() + 1)}  clean years so far {clean_years:.1f}")
print("  years of clean data for t = 2 at a true Sharpe of 0.5:", (2 / 0.5) ** 2, "| at 1.0:", (2 / 1.0) ** 2, "  [MATH: years = (t / Sharpe)^2]")
