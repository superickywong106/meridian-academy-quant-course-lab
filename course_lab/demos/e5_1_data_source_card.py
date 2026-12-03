"""E5.1 demo: a data-source card that refuses to be half-filled, and the "delisted probe" that tests a price file in one minute.

Run (Python 3.12, pandas 3.0.5, numpy 2.5.4):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 python course_lab/demos/e5_1_data_source_card.py

Part 1  the card: six facts about a feed, written down BEFORE the download. A blank field is a refusal, not a default.
Part 2  the licence gate: a feed licensed for display is not licensed for a script that reads it, let alone an automated strategy (the card says so before you build on it).
Part 3  the delisted probe: ask a price file for names you KNOW left the market. Three files from the Ground-Truth Market (seed 3):
          survivors-only, "delisted names only since year 5" (a vendor that started keeping them late), and the full point-in-time file.
Part 4  fingerprint the raw file the moment it lands (row count, date range, sha256), so you can prove later what you were given.
Everything is synthetic: stocks are numbers, dates are labels. The card fields are the course's own template, not a vendor's.
"""
from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB)]
import gtm  # noqa: E402

UNKNOWN = "UNKNOWN"
USES = ("display", "research_script", "automated_trading")   # a script that merely reads the data is already NON-display use


@dataclass
class DataSourceCard:
    source: str                    # who you are downloading from, and how (library / URL / file)
    licence: str                   # the terms, in one line; "UNKNOWN" until you have read them
    permitted_use: tuple           # subset of USES: what the licence lets you do with the data
    survivorship: str              # "includes delisted names" / "survivors only" / UNKNOWN (run the probe)
    point_in_time: str             # "as-first-reported" / "restated" / "no timestamps" / UNKNOWN
    adjustment: str                # "as traded" / "split-adjusted" / "total return" / UNKNOWN
    cost: str                      # what it costs, with the date you checked it

    def problems(self, intended_use: str) -> list[str]:
        out = [f"field '{f.name}' is blank or UNKNOWN" for f in fields(self) if str(getattr(self, f.name)).strip() in ("", UNKNOWN, "()")]
        if intended_use not in self.permitted_use:
            out.append(f"licence covers {set(self.permitted_use) or '{}'}, you plan '{intended_use}': get non-display use in writing")
        return out


def admit_to_raw(card: DataSourceCard, intended_use: str) -> None:
    p = card.problems(intended_use)
    print(f"  {card.source:<34} intended use: {intended_use:<17} ->", "ADMIT to data/raw" if not p else "REFUSE")
    for x in p:
        print(f"      - {x}")


print("PART 1: the card refuses a blank")
lazy = DataSourceCard("free downloader, 'S&P list'", UNKNOWN, ("research_script",), UNKNOWN, UNKNOWN, UNKNOWN, "$0")
admit_to_raw(lazy, "research_script")

print("\nPART 2: the licence gate (illustrative cards, not real vendors)")
display_feed = DataSourceCard("feed A (display subscription)", "display use only, per screen", ("display",), "includes delisted names",
                              "restated", "as traded", "monthly fee, checked 2026-10-20")
for use in USES:
    admit_to_raw(display_feed, use)

# ---------------- the Ground-Truth Market and three price files ----------------
g = gtm.generate()
T = g.r.shape[0]
tt, ii = np.nonzero(g.sid >= 0)
px = pd.DataFrame({"date": g.dates[tt], "stock_id": g.sid[tt, ii].astype("int64"), "close": np.round(g.close[tt, ii], 4)})

ev = g.events
delisted = ev[ev.event.str.startswith("delist")][["stock_id", "day"]]
last_day_ids = set(g.sid[-1][g.sid[-1] >= 0].tolist())
file_survivors = px[px.stock_id.isin(last_day_ids)]
late_ids = set(delisted[delisted.day >= 5 * 252].stock_id) | last_day_ids          # keeps only delisted names that left in year 5 or later
file_partial = px[px.stock_id.isin(late_ids)]
file_full = px

# the probe list: ten names you KNOW left the market. (In real life: names you remember going bust or being bought. Here: seeded draw.)
rng = np.random.default_rng(3)
probe = sorted(rng.choice(delisted.stock_id.to_numpy(), size=10, replace=False).tolist())
probe_year = {int(s): int(delisted.loc[delisted.stock_id == s, "day"].iloc[0] // 252) for s in probe}


def delisted_probe(df: pd.DataFrame, names: list[int]) -> tuple[int, list[int]]:
    have = set(df.stock_id.unique().tolist())
    missing = [n for n in names if n not in have]
    return len(names) - len(missing), missing


print("\nPART 3: the delisted probe (10 names that left the market; years they left:", sorted(set(probe_year.values())), ")")
for label, df in [("survivors-only file", file_survivors), ("'delisted kept since year 5' file", file_partial), ("full point-in-time file", file_full)]:
    found, missing = delisted_probe(df, probe)
    verdict = "SURVIVORS ONLY" if found == 0 else ("PARTIAL: ask the vendor since when" if found < len(probe) else "covers the probe")
    print(f"  {label:<36} rows {len(df):>9,} | probe found {found:>2} of {len(probe)} | {verdict}")
found, missing = delisted_probe(file_partial, probe)
print("  the partial file is missing names that left in years:", sorted({probe_year[m] for m in missing}), "(years are 0-based; year 0 = warm-up year)")


# ---------------- Part 4: fingerprint the raw file when it lands ----------------
def fingerprint(df: pd.DataFrame) -> dict:
    h = hashlib.sha256(df.to_csv(index=False, float_format="%.4f").encode()).hexdigest()
    return {"rows": len(df), "first_date": str(df.date.min().date()), "last_date": str(df.date.max().date()), "names": int(df.stock_id.nunique()), "sha256": h[:16] + "..."}


print("\nPART 4: fingerprint at landing time")
print("  survivors-only file:", fingerprint(file_survivors))
print("  full file          :", fingerprint(file_full))
