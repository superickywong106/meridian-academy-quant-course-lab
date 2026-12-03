"""I6.1 demo: two timestamps, one join. published_at is what the document says; known_at is when YOUR system could have had it.

Run (Python 3.12+, pandas only; under a second):
    python3 course_lab/demos/i6_1_known_at_join.py

All rows are SYNTHETIC (made-up stock 7, made-up numbers, dates from the course's synthetic calendar). Four parts:
  1  a decision at 16:00 joined to filings by the printed date, then by the acceptance timestamp (pd.merge_asof on known_at)
  2  an amendment: overwrite-by-key leaks the corrected text backwards; versioned rows do not
  3  a feed check that refuses a table with known_at before published_at, or with no known_at at all
  4  a tool-call log for a "latest value" data tool: the same question asked on two dates gets two answers, and only the log explains why
"""
import hashlib
import json
import os
import tempfile

import pandas as pd

T = pd.Timestamp
filings = pd.DataFrame({
    "stock_id": [7, 7, 7],
    "period": ["Y05-Q1", "Y05-Q2", "Y05-Q2"],
    "version": [1, 1, 2],                                            # row 3 amends row 2
    "published_at": [T("2016-02-10"), T("2016-05-10"), T("2016-05-10")],        # the date on the cover page
    "known_at": [T("2016-02-10 11:20"), T("2016-05-12 17:42"), T("2016-06-14 09:05")],   # when the regulator system accepted it
    "text_change": [0.020, 0.080, 0.035],                            # 1 - cosine similarity with the same quarter last year
})
decisions = pd.DataFrame({"stock_id": 7, "decision_at": [T("2016-02-10 16:00"), T("2016-05-10 16:00"), T("2016-05-12 16:00"), T("2016-05-13 16:00"), T("2016-06-14 16:00")]})

print("PART 1  which filing does each 16:00 decision see?")
naive = pd.merge_asof(decisions, filings.sort_values("published_at"), left_on="decision_at", right_on="published_at", by="stock_id", direction="backward")
honest = pd.merge_asof(decisions, filings.sort_values("known_at"), left_on="decision_at", right_on="known_at", by="stock_id", direction="backward")
show = pd.DataFrame({"decision_at": decisions.decision_at.dt.strftime("%m-%d %H:%M"), "printed_date_join": naive.period + " v" + naive.version.astype("Int64").astype(str),
                     "known_at_join": honest.period.fillna("-") + " v" + honest.version.astype("Int64").astype(str).replace("<NA>", "-")})
print(show.to_string(index=False))
leaks = int((naive.known_at > naive.decision_at).sum())
print(f"  decisions that used a filing not yet accepted: {leaks} of {len(decisions)} (printed-date join)  |  {int((honest.known_at > honest.decision_at).sum())} (known_at join)")

print("\nPART 2  the amendment")
overwrite = filings.sort_values("version").groupby(["stock_id", "period"]).tail(1)            # keep the last version per key: the 'tidy' way
print("  overwrite-by-key keeps:", overwrite[["period", "version", "text_change"]].values.tolist())
print("  a 05-13 decision on Y05-Q2 would see text_change", float(overwrite[overwrite.period == "Y05-Q2"].text_change.iloc[0]), "- but on 05-13 the market only had", float(honest.loc[3, "text_change"]))


def check_feed(df: pd.DataFrame) -> list[str]:
    """A feed without a clock, or with a clock that runs backwards, is not usable as research data."""
    problems = []
    for col in ("published_at", "known_at"):
        if col not in df.columns:
            problems.append(f"missing column: {col}")
    if not problems and (df.known_at < df.published_at).any():
        problems.append("known_at before published_at in %d row(s)" % int((df.known_at < df.published_at).sum()))
    return problems


print("\nPART 3  feed check")
print("  good feed          :", check_feed(filings))
print("  no known_at column :", check_feed(filings.drop(columns="known_at")))
print("  clock runs backward:", check_feed(filings.assign(known_at=filings.published_at - pd.Timedelta(hours=1))))

print("\nPART 4  log every data-tool call")
RESTATED = {"2016-05-12": 410.0, "2016-09-01": 396.5}            # the 'latest value' tool returns whatever is current on the day you ask


def latest_value_tool(asked_on: str) -> dict:
    return {"stock_id": 7, "metric": "revenue_musd", "period": "Y05-Q2", "value": RESTATED[max(k for k in RESTATED if k <= asked_on)]}


logfile = os.path.join(tempfile.mkdtemp(), "tool_calls.jsonl")


def logged_call(asked_on: str, as_of_field: str | None = None) -> dict:
    out = latest_value_tool(asked_on)
    row = {"tool": "latest_value_tool", "asked_on": asked_on, "params": {"stock_id": 7, "metric": "revenue_musd", "period": "Y05-Q2", "as_of": as_of_field},
           "response_sha": hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()[:10], "value": out["value"]}
    with open(logfile, "a") as f:
        f.write(json.dumps(row) + "\n")
    return out


a, b = logged_call("2016-05-12"), logged_call("2016-09-01")
print("  same question, asked on 05-12 and on 09-01:", a["value"], "->", b["value"])
for line in open(logfile):
    r = json.loads(line)
    print("  logged:", r["asked_on"], r["params"]["as_of"], r["response_sha"], r["value"])
print("  the log shows the tool has no as-of field: the 09-01 answer must never fill a 05-12 research row")
