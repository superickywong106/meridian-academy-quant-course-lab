"""I6.6 demo: the one-page LLM model card, and a gate that refuses to run a signal that lacks one.

Run (Python 3.12+, standard library only; under a second; after `python3 course_lab/experiments/i6_llm_signal_lab.py` for the real card):
    python3 course_lab/demos/i6_6_model_card.py

The card is the lab's candidate-A card (course_lab/outputs/L2/i6/lab_model_card.json): SIMULATED provider and model id, no real vendor. The fields are the ones
research/quant/R2 section E1.1 (the SFC circular) and the course's cutoff rule call for: who provides the model, which version, when its training data ends, which
prompts, what a signal costs, where the data goes, and which third-party components sit in the chain (embedding models, vector stores, prompt tools, orchestration).
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
CARD = os.path.join(HERE, "..", "outputs", "L2", "i6", "lab_model_card.json")
REQUIRED = ["name", "provider", "model_id", "model_version_pinned", "training_cutoff", "prompt_versions", "sample_start", "sample_end", "cost_per_signal",
            "data_policy", "third_party_components", "owner", "cache_key"]


def year_of(label: str):
    m = re.search(r"Y(\d+)", str(label))
    return int(m.group(1)) if m else None


def check_card(card: dict) -> list[str]:
    problems = [f"missing: {k}" for k in REQUIRED if not card.get(k)]
    if str(card.get("model_version_pinned", "")).lower() in ("latest", "default"):
        problems.append("model version is not pinned: 'latest' changes under you")
    cut, start = year_of(card.get("training_cutoff")), year_of(card.get("sample_start"))
    if cut is not None and start is not None and start < cut:
        problems.append(f"sample starts in Y{start:02d}, before the training cutoff (Y{cut:02d}): report the post-cutoff half separately")
    return problems


card = json.load(open(CARD))
print("candidate A's card:")
for k in REQUIRED:
    v = card[k]
    print(f"  {k:<24}{v if not isinstance(v, (dict, list)) else json.dumps(v)}")
print("\ncheck:", check_card(card))
bad = {**card, "training_cutoff": "", "owner": "", "model_version_pinned": "latest", "sample_start": "Y02"}
bad2 = {**card, "sample_start": "Y02"}
print("a card with no cutoff, no owner, version 'latest':")
for p in check_card(bad):
    print("  -", p)
print("a complete card, but the sample starts in Y02:")
for p in check_card(bad2):
    print("  -", p)
print("\nthird-party inventory (SFC circular paras 26-29: embedding models, vector stores, prompt management, orchestration):")
for c in card["third_party_components"]:
    print("  -", c)
