"""A6.5 desk trick: the AI-tool register, as data, with a checker that reads it the way the pre-open script reads the A2.5 model inventory.

Run (standard library only; Python 3.12):
    python3 course_lab/demos/a6_5_ai_register.py

The register rows are ILLUSTRATIVE (a fictional desk's tools, owners and dates). The column 'terms' paraphrases vendor documentation read on 2026-10-20 (R2 section A2, tag P):
commercial tiers state that customer code is not used for training by default; consumer tiers may be. Vendor terms change monthly: re-read them on the day you fill a row.
The checks are a DESIGN, not a regulatory standard: they turn the SFC circular's third-party paragraphs (26-29: due diligence, indemnities, inventory of embedding models,
vector stores, prompt-management and orchestration tools) and the data-security paragraph (22-25) into things a script can fail.
"""
from datetime import date

TODAY = date(2026, 11, 4)                         # the fixed clock of the course
REVIEW_EVERY_DAYS = 180                           # DESIGN CHOICE
MANAGED_MCP_ALLOW = {"duckdb-readonly", "docs-server", "github-readonly"}
ORDER_SCOPE = {"broker-orders"}                   # any MCP server that can place an order

REGISTER = [
    # id, tool, plan tier, terms recorded?, retention recorded?, owner, data classes allowed, MCP servers enabled, third-party parts listed?, last review
    dict(id="T01", tool="AI coding assistant (agent mode)", tier="commercial", terms=True, retention=True, owner="Alex", data=["code", "sim-data"],
         mcp=["duckdb-readonly", "github-readonly"], parts=True, reviewed=date(2026, 9, 14)),
    dict(id="T02", tool="AI code review bot", tier="commercial", terms=True, retention=True, owner="Alex", data=["code"], mcp=[], parts=True, reviewed=date(2026, 8, 2)),
    dict(id="T03", tool="Editor with an AI chat pane", tier="commercial", terms=True, retention=False, owner="Morgan", data=["code"],
         mcp=["duckdb-readonly", "broker-orders"], parts=True, reviewed=date(2026, 7, 1)),
    dict(id="T04", tool="Research notebook assistant", tier="consumer", terms=False, retention=False, owner="", data=["code", "strategy-params"], mcp=[], parts=False,
         reviewed=None),
    dict(id="T05", tool="LLM headline scorer (API)", tier="commercial", terms=True, retention=True, owner="Morgan", data=["public-news"], mcp=[], parts=False,
         reviewed=date(2026, 10, 26)),
]
SENSITIVE = {"code", "strategy-params", "client-data"}


def check(row):
    f = []
    if not row["owner"]:
        f.append("NO_OWNER")
    if row["tier"] == "consumer" and SENSITIVE & set(row["data"]):
        f.append("CONSUMER_TIER_ON_SENSITIVE_DATA")
    if not row["terms"]:
        f.append("TRAINING_TERMS_NOT_RECORDED")
    if not row["retention"]:
        f.append("RETENTION_NOT_RECORDED")
    for s in row["mcp"]:
        if s in ORDER_SCOPE:
            f.append(f"MCP_ORDER_SCOPE:{s}")
        elif s not in MANAGED_MCP_ALLOW:
            f.append(f"MCP_NOT_ON_ALLOWLIST:{s}")
    if not row["parts"]:
        f.append("THIRD_PARTY_PARTS_NOT_LISTED")
    if row["reviewed"] is None:
        f.append("NEVER_REVIEWED")
    elif (TODAY - row["reviewed"]).days > REVIEW_EVERY_DAYS:
        f.append(f"REVIEW_OVERDUE:{(TODAY - row['reviewed']).days}d")
    return f


print(f"AI-tool register as of {TODAY}  (ILLUSTRATIVE rows)\n")
print("id   tool                                 tier         owner   MCP servers                         last review")
for r in REGISTER:
    print(f"{r['id']}  {r['tool']:<36} {r['tier']:<11}  {r['owner'] or '-':<6}  {','.join(r['mcp']) or '-':<34}  {r['reviewed'] or 'never'}")
print()
hard = 0
for r in REGISTER:
    f = check(r)
    hard += bool(f)
    print(f"{r['id']}  {'OK' if not f else 'FINDINGS: ' + ', '.join(f)}")
print(f"\nrows with findings: {hard} of {len(REGISTER)}  ->  exit code {1 if hard else 0}")
print("Unlisted tools are the finding the register cannot print: ask who has a browser extension or a personal chat tab open next to the strategy repo.")
