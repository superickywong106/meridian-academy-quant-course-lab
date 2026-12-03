"""I6.2 demo: three paraphrased prompts, a schema that rejects bad answers, a cache that makes reruns free, and the inference bill.

Run (Python 3.12+, numpy + pandas; about 10 seconds):
    python3 course_lab/demos/i6_2_paraphrase_cost.py
    PRICE_PER_MTOK=<your contract price> python3 course_lab/demos/i6_2_paraphrase_cost.py     # optional: prints your own bill

SIMULATED: the headlines are synthetic and the "model" is the seeded function of course_lab/experiments/i6_common.py. No real model is called and the course
never states a price: the price per million tokens is YOUR input (environment variable), and without it the demo prints the formula and stops there.
Four parts: 1 the schema check on stand-in answers, 2 the paraphrase test, 3 the cache, 4 the bill.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
import i6_common as C  # noqa: E402
from i6_llm_sentiment import MEMORY, rank_ic  # noqa: E402

SCHEMA = {"score": (-3.0, 3.0), "confidence": (0.0, 1.0)}          # sketch of a JSON schema: numeric fields with ranges


def validate(answer: str) -> list[str]:
    """Reject anything that is not exactly the JSON we asked for."""
    try:
        obj = json.loads(answer)
    except json.JSONDecodeError:
        return ["not valid JSON"]
    problems = [f"missing: {k}" for k in SCHEMA if k not in obj]
    problems += [f"{k} out of range: {obj[k]}" for k, (lo, hi) in SCHEMA.items() if k in obj and not (isinstance(obj[k], (int, float)) and lo <= obj[k] <= hi)]
    problems += [f"unexpected field: {k}" for k in obj if k not in SCHEMA]
    return problems


print("PART 1  schema check on stand-in answers (hand-written, no model)")
for label, ans in (("good", '{"score": -1.5, "confidence": 0.7}'), ("prose", "The tone is mildly negative."), ("out of range", '{"score": 7, "confidence": 0.7}'),
                   ("extra field", '{"score": 1.0, "confidence": 0.5, "comment": "buy"}')):
    print(f"  {label:<13}{validate(ans)}")

g, pit = C.setup()
df = C.make_news(g, pit)
m = C.cap_mask(g, df)
prompts = [C.sim_llm_scores(df, prompt=k, masked=False, memory=MEMORY, cutoff_day=C.CUTOFF) for k in range(3)]
avg3 = np.mean(prompts, axis=0)

print("\nPART 2  the paraphrase test (tradable items, US$3bn+)")
pairs = [(0, 1), (0, 2), (1, 2)]
print("  rank correlation between prompts:", [round(rank_ic(prompts[i][m], prompts[j][m]), 3) for i, j in pairs])
agree = (np.sign(prompts[0]) == np.sign(prompts[1])) & (np.sign(prompts[1]) == np.sign(prompts[2]))
y = df.drift.to_numpy()
print(f"  all three prompts agree on the sign for {100 * agree[m].mean():.1f}% of items")
print(f"  IC with the tradable drift where they agree: {rank_ic(avg3[m][agree[m]], y[m][agree[m]]):.3f}  |  where they disagree: {rank_ic(avg3[m][~agree[m]], y[m][~agree[m]]):.3f}")
spread = np.std(np.array(prompts), axis=0)
worst = np.argsort(-np.where(m, spread, 0))[:3]
print("  the three most contested headlines:")
for i in worst:
    print(f"    {df.headline[i]!r:<75} scores {[round(float(p[i]), 2) for p in prompts]}")

print("\nPART 3  the cache")
key = lambda text, model, prompt_version: (C.text_hash(text), model, prompt_version)       # noqa: E731
cache, calls = {}, 0
for text in df.headline[m]:
    k = key(text, "sim-hosted-1", "headline-tone-v1")
    if k not in cache:
        calls += 1
        cache[k] = 1
print(f"  {int(m.sum())} tradable headlines, {calls} distinct (text, model, prompt) keys: {100 * (1 - calls / int(m.sum())):.1f}% of the calls are free on a rerun")

print("\nPART 4  the bill [MATH]")
tok = np.ceil(1.3 * df.headline.str.split().str.len().to_numpy()) + 160 + 30
per_item = float(tok[m].mean())
print(f"  tokens per item and pass: {per_item:.0f} (1.3 x words + 160 instructions + 30 answer; illustrative)   three passes: {3 * per_item:.0f}")
print(f"  million tokens for the whole corpus, three passes: {3 * per_item * m.sum() / 1e6:.2f}")
price = os.environ.get("PRICE_PER_MTOK")
if price:
    print(f"  your price {price} per million tokens -> {3 * per_item * m.sum() / 1e6 * float(price):,.2f} for the 13-year corpus; {3 * per_item * 1000 / 1e6 * float(price):,.2f} per 1,000 items")
else:
    print(f"  cost per 1,000 items = 1,000 x tokens per item x (your price per million tokens) / 1,000,000 = {3 * per_item * 1000 / 1e6:.2f} x (your price per million tokens)")
    print("  the course never states a price: set PRICE_PER_MTOK to see your own bill")
