"""E9.6 demo: the cutoff test for an LLM-derived signal, and the signal card that makes it impossible to forget.

Run (Python 3.12, pandas 3.0.5, numpy 2.5.x; about 5 seconds; numpy + pandas only):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 python course_lab/demos/e9_6_cutoff_audit.py

The signal is the STYLISED memorising model from course_lab/l1_experiments.py::exp_llm_lookahead (rebuilt here with the
same seed and the same arithmetic, so it must reproduce outputs/L1/llm_lookahead_sim.json):
  score = noise, plus a tiny copy of next-day returns (memorised) for every date before the model's training cutoff.
It is a teaching device, not a measurement of any real model. Part 1 splits the P&L at the cutoff and puts a standard error
on each half. Part 2 refuses to accept a signal that has no cutoff on its card. Part 3 shows the same split done wrongly
(a cutoff in the middle of the test) so you can see why the date must come from the model, not from your sample. Part 4 is a
verifier for LLM document extraction: it checks that the quote is really in the source and that the number is really in the quote
(synthetic text and made-up figures; the model's answers are hand-written stand-ins, no model is called).
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
import gtm  # noqa: E402
import strategies as S  # noqa: E402

START = 252
g = gtm.generate()
pit = (g.sid >= 0) & (g.age >= 1)
T, N = g.r.shape
cutoff = START + 8 * 252                                         # first day the model's training data does NOT cover

# --- rebuild the stylised memorising score (same seed and arithmetic as exp_llm_lookahead) ---
rng = np.random.default_rng(21)
nxt = np.vstack([np.nan_to_num(g.r[1:]), np.zeros((1, N))])
z = np.zeros_like(nxt)
for t in range(T):
    ok = pit[t]
    if ok.sum() > 10:
        v = nxt[t, ok]
        z[t, ok] = (v - v.mean()) / (v.std() + 1e-12)
rho = 0.006
score = rng.standard_normal((T, N))
score[:cutoff] += rho * z[:cutoff] / math.sqrt(1 - rho ** 2)
score = np.where(pit, score, np.nan)
pnl = gtm.pnl_from_weights(g, S.decile_long_short(score, pit, 0.1, 1), "t+1_close")["gross"]


def sharpe_with_se(x: np.ndarray) -> tuple[float, float]:
    """Annualised Sharpe and its approximate standard error: sqrt((1 + SR^2 / 2) / years)."""
    sr = x.mean() / x.std(ddof=1) * math.sqrt(252)
    years = len(x) / 252
    return sr, math.sqrt((1 + 0.5 * sr ** 2) / years)


def cutoff_report(pnl_daily: np.ndarray, start: int, cut: int) -> dict:
    pre, post = pnl_daily[start:cut], pnl_daily[cut:]
    (s1, e1), (s2, e2) = sharpe_with_se(pre), sharpe_with_se(post)
    return {"years_before": round(len(pre) / 252, 1), "sharpe_before": round(s1, 2), "se_before": round(e1, 2),
            "years_after": round(len(post) / 252, 1), "sharpe_after": round(s2, 2), "se_after": round(e2, 2),
            "after_over_se": round(s2 / e2, 2)}


print("PART 1  cutoff test: same signal, same rules, split at the model's training cutoff")
rep = cutoff_report(pnl, START, cutoff)
for k, v in rep.items():
    print(f"  {k:<14}{v}")
gold = json.loads((LAB / "outputs" / "L1" / "llm_lookahead_sim.json").read_text())
print("  matches outputs/L1/llm_lookahead_sim.json:", rep["sharpe_before"] == gold["before_cutoff"]["sharpe"] and rep["sharpe_after"] == gold["after_cutoff"]["sharpe"])


# --- Part 2: the signal card ---
def check_signal_card(card: dict) -> list[str]:
    """Return a list of problems. A card with no training cutoff, or a sample that starts before it, is not usable as evidence."""
    problems = []
    for key in ("name", "model_id", "model_version_pinned", "training_cutoff", "prompt_version", "sample_start", "sample_end"):
        if not card.get(key):
            problems.append(f"missing: {key}")
    if card.get("training_cutoff") and card.get("sample_start") and card["sample_start"] < card["training_cutoff"]:
        problems.append("sample overlaps the model's training data: report the post-cutoff half separately")
    return problems


print("\nPART 2  signal card check")
card_bad = {"name": "news_sentiment_v1", "model_id": "hosted-llm", "sample_start": "2015-01-01", "sample_end": "2023-12-31"}
card_good = {"name": "news_sentiment_v1", "model_id": "hosted-llm", "model_version_pinned": "2026-03-01 snapshot", "training_cutoff": "2024-06-30",
             "prompt_version": "p7", "sample_start": "2024-07-01", "sample_end": "2026-09-30"}
print("  card without a cutoff     :", check_signal_card(card_bad))
print("  card with a clean sample  :", check_signal_card(card_good))

# --- Part 3: a wrong split date hides the problem ---
print("\nPART 3  the split date must come from the model, not from your sample")
wrong = cutoff_report(pnl, START, START + 4 * 252)               # a 'sample midpoint' instead of the cutoff
print("  split at the sample midpoint (year 4): after-half Sharpe", float(wrong["sharpe_after"]), "over", float(wrong["years_after"]), "years")
print("  that 'after' half still contains 4 memorised years, so it reads", float(wrong["sharpe_after"]), "instead of", rep["sharpe_after"], "-- the leak is diluted, not removed.")


# --- Part 4: verify an LLM extraction against its own source (no model is called: the answers below are stand-ins) ---
def verify_extraction(extracted: dict, source: str) -> list[str]:
    """The model must quote the sentence it used. Check the quote exists in the source and every number appears in the quote."""
    problems = []
    quote = extracted.get("quote") or ""
    if not quote or quote not in source:
        problems.append("quote is not a verbatim substring of the source")
    for key in ("revenue_low_musd", "revenue_high_musd"):
        v = extracted.get(key)
        if v is not None and not re.search(rf"(?<![\d.]){v:g}(?![\d.])", quote.replace(",", "")):
            problems.append(f"{key}={v:g} does not appear in the quote")
    return problems


source = ("The company expects full-year revenue of between 410 and 430 million dollars, "
          "and capital expenditure of about 60 million dollars. It does not give a profit forecast.")
good = {"revenue_low_musd": 410, "revenue_high_musd": 430,
        "quote": "The company expects full-year revenue of between 410 and 430 million dollars"}
wrong_number = {"revenue_low_musd": 410, "revenue_high_musd": 450,
                "quote": "The company expects full-year revenue of between 410 and 430 million dollars"}
made_up_quote = {"revenue_low_musd": 410, "revenue_high_musd": 430,
                 "quote": "Management guided revenue to the 410 to 430 million range"}
print("\nPART 4  extraction verifier (stand-in answers)")
print("  faithful answer      :", verify_extraction(good, source))
print("  one number invented  :", verify_extraction(wrong_number, source))
print("  paraphrased 'quote'  :", verify_extraction(made_up_quote, source))
