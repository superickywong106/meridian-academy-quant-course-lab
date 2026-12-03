"""I9.3 demo: a data contract as code (pydantic v2): schema, units, timestamps, tolerances and a version rule, and what each one catches.

Run (Python 3.12, pydantic 2.14.1; about 1 s):
    uv run --no-project --python 3.12 --with pydantic==2.14.1 python course_lab/demos/i9_3_data_contract.py

*** The rows are hand-made. The contract is the SHAPE of one daily bar between the ingestion job (lesson I9.1) and every feature that reads it, research or live.
"""
import hashlib
import json
from datetime import date, datetime, timezone

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError


class BarV1_2(BaseModel):
    """contract: bars/1.2 -- close is US dollars per share AS TRADED (not split-adjusted); dollar_volume_musd is US$ millions; trade_date is the exchange's session date."""
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    schema_version: str = Field(pattern=r"^bars/1\.2$")
    stock_id: int = Field(ge=0)
    trade_date: date
    close: float = Field(gt=0, description="USD per share, as traded")
    dollar_volume_musd: float = Field(ge=0, description="US$ millions")
    published_at: AwareDatetime                                         # the instant the vendor published it: timezone-aware, always


MAX_ABS_MOVE = 0.6          # tolerance: a one-day move beyond 60% needs an entry in the event ledger (splits, delistings), or the batch is quarantined


def check_batch(rows: list[dict], prev_close: dict[int, float], ledger: set[int]) -> list[str]:
    """Contract checks that no single row can show: the relationship between today's close and yesterday's."""
    problems = []
    for r in rows:
        p = prev_close.get(r["stock_id"])
        if p and abs(r["close"] / p - 1) > MAX_ABS_MOVE and r["stock_id"] not in ledger:
            problems.append(f"stock {r['stock_id']}: close {r['close']} vs {p} is a {r['close'] / p - 1:+.0%} move with no ledger entry")
    return problems


good = {"schema_version": "bars/1.2", "stock_id": 7, "trade_date": date(2024, 3, 4), "close": 52.31, "dollar_volume_musd": 18.4, "published_at": datetime(2024, 3, 4, 21, 5, tzinfo=timezone.utc)}
cases = {
    "1  a good row": good,
    "2  close as text": {**good, "close": "52.31"},
    "3  a naive timestamp (no time zone)": {**good, "published_at": datetime(2024, 3, 4, 21, 5)},
    "4  a new field the reader does not know": {**good, "exchange_code": "XSIM"},
    "5  the vendor bumps the version to 2.0": {**good, "schema_version": "bars/2.0"},
    "6  close in CENTS (x100): right type, right range": {**good, "close": 5231.0},
}
print(f"pydantic contract {BarV1_2.__name__}; schema sha256 (first 12) {hashlib.sha256(json.dumps(BarV1_2.model_json_schema(), sort_keys=True).encode()).hexdigest()[:12]}  <- commit the schema file; CI diffs it")
for label, row in cases.items():
    try:
        BarV1_2.model_validate(row)
        print(f"  accepted  {label}")
    except ValidationError as e:
        er = e.errors()[0]
        print(f"  REJECTED  {label:<52} {er['type']} at {er['loc'][0]}")
print("\nrow 6 passed the schema: units are a MEANING, and a type cannot see meaning. The cross-row tolerance does:")
print("  ", check_batch([cases["6  close in CENTS (x100): right type, right range"]], prev_close={7: 52.1}, ledger=set()))
print("   a -77% move WITH a ledger entry (say, a delisting) is explained:", check_batch([{**good, "close": 12.0}], {7: 52.1}, ledger={7}) or "no problem")
print("\nVERSION RULE written next to the contract:")
print("  patch (1.2.x)  documentation only.")
print("  minor (1.x)    a new OPTIONAL field. Readers are upgraded BEFORE writers (row 4 shows why: a strict 1.2 reader refuses a 1.3 writer).")
print("  major (x.0)    a rename, a type change, a unit change, or a changed meaning. Writer and reader run side by side (dual-run) until a parity test shows the same features from both.")
