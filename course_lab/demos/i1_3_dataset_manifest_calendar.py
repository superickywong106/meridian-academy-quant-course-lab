"""I1.3 demo: a content-hash manifest that catches a silently restated file, and a calendar diff that catches a silently changed calendar.

Run (numpy only, about 3 s):
    python3 course_lab/demos/i1_3_dataset_manifest_calendar.py

Part 1  Two copies of a small price file: Monday's, and Friday's after the vendor restated ONE price. A manifest is one sha256 per file;
        the dataset ID is the hash of the manifest. We store the ID in every run and fail loudly when it moves. (The same code hashes
        .parquet files byte for byte; here we use .npy so the demo needs nothing but numpy.)
Part 2  A TradingCalendar object per venue and the CI check 'last year's trading-day count must not change'. The synthetic venue
        has one session per weekday in its last full year (260); then a holiday appears retroactively in the vendor feed and the check fails.
        The Hong Kong rows use dates from research/quant/R6 section 1.1 (half days only; load the full holiday list from HKEX each year).
"""
import hashlib
import os
import tempfile
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

# ------------------------------------------------------------------ part 1: dataset IDs
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest(folder: str) -> dict:
    return {name: sha256_file(os.path.join(folder, name))[:12] for name in sorted(os.listdir(folder))}


def dataset_id(m: dict) -> str:
    return hashlib.sha256("".join(f"{k}:{v};" for k, v in sorted(m.items())).encode()).hexdigest()[:12]


def assert_dataset(folder: str, expected_id: str) -> None:
    got = dataset_id(manifest(folder))
    if got != expected_id:
        raise RuntimeError(f"dataset changed: expected {expected_id}, found {got}. Stop: re-run, do not report.")


rng = np.random.default_rng(7)
close = (50 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, (500, 5)), axis=0))).round(2)
with tempfile.TemporaryDirectory() as mon, tempfile.TemporaryDirectory() as fri:
    np.save(os.path.join(mon, "close.npy"), close)
    np.save(os.path.join(mon, "volume.npy"), rng.integers(1_000, 9_000, (500, 5)))
    restated = close.copy()
    restated[120, 2] += 0.01                                          # one price, one cent
    np.save(os.path.join(fri, "close.npy"), restated)
    np.save(os.path.join(fri, "volume.npy"), np.load(os.path.join(mon, "volume.npy")))
    m1, m2 = manifest(mon), manifest(fri)
    print("monday manifest:", m1, "-> dataset", dataset_id(m1))
    print("friday manifest:", m2, "-> dataset", dataset_id(m2))
    print("files that changed:", [k for k in m1 if m1[k] != m2[k]], "| cells that differ:", int((close != restated).sum()))
    try:
        assert_dataset(fri, dataset_id(m1))
    except RuntimeError as e:
        print("CI guard:", e)


# ------------------------------------------------------------------ part 2: the calendar as code
@dataclass(frozen=True)
class TradingCalendar:
    venue: str
    tz: str
    sessions: tuple          # every trading date, sorted
    half_days: frozenset = frozenset()
    regimes: tuple = ()      # (date, note): rule changes that are breaks in the history

    def trading_days(self, year: int) -> int:
        return sum(d.year == year for d in self.sessions)

    def fingerprint(self) -> str:
        return hashlib.sha256((",".join(d.isoformat() for d in self.sessions) + "|" + ",".join(sorted(d.isoformat() for d in self.half_days))).encode()).hexdigest()[:12]


def weekdays(start: date, n: int) -> tuple:
    """The Ground-Truth Market's date labels: business days from 2012-01-02, no holidays at all."""
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return tuple(out)


synthetic = TradingCalendar("XSYN (synthetic)", "UTC", weekdays(date(2012, 1, 2), 13 * 252))
last_full = synthetic.sessions[-1].year - 1
expected = {"year": last_full, "trading_days": synthetic.trading_days(last_full), "fingerprint": synthetic.fingerprint()}
print(f"\nXSYN sessions in {last_full}: {expected['trading_days']}, fingerprint {expected['fingerprint']}")

hk = TradingCalendar("XHKG (half days only, from R6 section 1.1)", "Asia/Hong_Kong", (),
                     half_days=frozenset({date(2026, 2, 16), date(2026, 12, 24), date(2026, 12, 31)}),
                     regimes=((date(2024, 9, 23), "severe-weather trading: market stays open regardless of typhoons"),))
print("XHKG 2026 half days:", sorted(d.isoformat() for d in hk.half_days), "| regime break:", hk.regimes[0][0].isoformat())

vendor = list(synthetic.sessions)
holiday = [d for d in vendor if d.year == last_full][100]
vendor.remove(holiday)                                                # a holiday appears retroactively in the vendor feed
print(f"vendor feed now omits {holiday.isoformat()}")
changed = TradingCalendar(synthetic.venue, synthetic.tz, tuple(vendor))


def calendar_diff(cal: TradingCalendar, exp: dict) -> None:
    n = cal.trading_days(exp["year"])
    if n != exp["trading_days"] or cal.fingerprint() != exp["fingerprint"]:
        raise SystemExit(f"CALENDAR DRIFT {cal.venue} {exp['year']}: {n} sessions, expected {exp['trading_days']}. Build failed.")
    print("calendar ok")


calendar_diff(synthetic, expected)
calendar_diff(changed, expected)
