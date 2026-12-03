"""A10.4 demo: a publish-safety linter for a case study. Parameters out, process in; lanes labelled; no hype.

Run (python 3.12, standard library; instant):
    python3 course_lab/demos/a10_4_public_check.py                    # lints two built-in drafts
    python3 course_lab/demos/a10_4_public_check.py docs/case_study.md  # lints your file; exit 1 = fix first
It is a regular-expression linter. It finds the obvious; it cannot judge whether a sentence is true or whether counsel would approve. Simulated data. Not investment advice.
"""
import re
import sys

RULES = [
    ("hypothetical label", lambda t: "Hypothetical backtest" in t or "no hypothetical" in t.lower(), True, "add the hypothetical-performance label"),
    ("three lanes named", lambda t: all(k in t for k in ("BACKTEST", "PAPER", "LIVE")), True, "name the BACKTEST, PAPER and LIVE lanes"),
    ("no banned promise words", lambda t: not re.search(r"guarantee|risk-free|can't lose|cannot lose|passive income|proven alpha|never lose", t, re.I), True, "remove promise words"),
    ("no spliced track record", lambda t: not re.search(r"(backtest|simulat\w*)\s*(\+|plus|and|then)\s*live\s*(track|record|return|cagr|sharpe)", t, re.I), True, "report each lane separately"),
    ("no exact parameters", lambda t: not re.search(r"\b(look-?back|window|threshold|half-?life|skip)\b[^.\n]{0,25}\b\d+(\.\d+)?\b", t, re.I), True, "replace exact look-backs and thresholds with words"),
    ("no keys, hosts or e-mail", lambda t: not re.search(r"AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|[\w.]+@[\w.]+\.\w+|\b\d{1,3}(\.\d{1,3}){3}\b", t), True, "remove keys, addresses and hosts"),
    ("worst case stated", lambda t: re.search(r"worst|drawdown", t, re.I) is not None, True, "state the worst drawdown"),
]
BAD = """# My AI fund
Our proven alpha uses a 120 day lookback with skip 5 and a threshold of 0.8. Backtest plus live track record: Sharpe 2.1. Returns are guaranteed by our AI.
Contact me at trader@example.com"""
GOOD = """# Case study
Hypothetical backtest on simulated data. Not investment advice.
BACKTEST: Sharpe 1.17. PAPER: Sharpe 1.09. LIVE: none yet (0 months).
Worst drawdown 14.6%. The look-back and sleeve weights are not published; the process is."""


def lint(name, text):
    fails = [(n, fix) for n, ok, must, fix in RULES if not ok(text)]
    print(f"--- {name}")
    for n, ok, must, fix in RULES:
        print(f"  {'PASS' if ok(text) else 'FAIL':4} {n}" + ("" if ok(text) else f"  -> {fix}"))
    return not fails


if len(sys.argv) > 1:
    sys.exit(0 if lint(sys.argv[1], open(sys.argv[1]).read()) else 1)
a = lint("BAD draft", BAD)
b = lint("GOOD draft", GOOD)
sys.exit(0 if (not a and b) else 1)
