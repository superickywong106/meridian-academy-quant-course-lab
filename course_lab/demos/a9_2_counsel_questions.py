"""A9.2 demo: a decision tree that outputs QUESTIONS FOR COUNSEL, never answers.

Run (standard library only; Python 3.12):
    python3 course_lab/demos/a9_2_counsel_questions.py

NOT legal, tax or regulatory advice. This script does not know whether any activity needs a licence, and it never says. The three trigger questions (whose money?
discretion? marketing?) and the idea that licence analysis comes BEFORE acting are from the Startup Practical Pack, section 8 [FACT-TBC]. Everything after that is
a list of questions to bring to the SFC's published guidance and to a lawyer who works with Hong Kong fund managers. The three scenarios are invented composites.
Exit rule: any trigger answered "yes" or "not sure" means STOP and ask. The script prints STOP; it does not print "OK".
"""
TREE = [
    ("money", "Whose money is it?", {
        "own": [],
        "one_friend_or_family": ["If I run a friend's money 'informally', what exactly makes it asset management or not? Does 'no fee' change that?",
                                 "What is my position if the friend later calls it an investment mandate?"],
        "several_outside": ["At what point does a few outside investors become a fund?", "Which vehicle, if any, do these investors need to sit in before I trade?"],
        "a_fund_vehicle": ["Who is the manager of record, and where is that manager licensed or exempt?"],
    }),
    ("discretion", "Do I decide what to trade without asking the owner first?", {
        "no": [],
        "yes": ["Does managing a portfolio on a discretionary basis for a client or a fund need an SFC licence for my set-up? Which type?",
                "What conditions does the SFC usually attach for a small manager (for example on client assets or investor type)?"],
    }),
    ("marketing", "Will I describe the strategy to anyone who might invest, including on a call, a site or a deck?", {
        "no": [],
        "yes": ["Does telling people about a fund I do NOT manage need its own licence type?",
                "Which of my words count as marketing: a website line, a conference chat, a track-record page?",
                "Who reviews the wording before it goes out?"],
    }),
]
ALWAYS = ["What do I do before the first trade, in what order?", "Which of my service providers (administrator, auditor, broker, custodian) does a licensed manager need on day one?"]


def run(name, answers):
    print(f"\n{name}")
    stop = False
    qs = []
    for key, prompt, branches in TREE:
        a = answers[key]
        print(f"  {prompt:<80} -> {a}")
        if a not in ("own", "no"):
            stop = True
        qs += branches[a]
    print("  STOP: ask the SFC's published guidance and counsel BEFORE acting." if stop else
          "  No trigger answered yes. Still: ask counsel to confirm that reading, in writing, before capital arrives.")
    for i, q in enumerate(qs + ALWAYS, 1):
        print(f"   Q{i}. {q}")
    return stop, len(qs) + len(ALWAYS)


def main():
    out = [run("Scenario 1 (Alex, own US$50k, no outside money)", {"money": "own", "discretion": "no", "marketing": "no"}),
           run("Scenario 2 (Alex, a friend's US$20k 'just to see how it goes')", {"money": "one_friend_or_family", "discretion": "yes", "marketing": "no"}),
           run("Scenario 3 (a small fund raising from several people)", {"money": "several_outside", "discretion": "yes", "marketing": "yes"})]
    print("\nstops:", [s for s, _ in out], "| questions per scenario:", [n for _, n in out])


if __name__ == "__main__":
    main()
