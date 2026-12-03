"""TrialRegistry: an append-only JSONL file with one row per variant tried. The Trial Counter is the number of rows.

Every row carries the run's identity (config hash, code version, data version, seed) and its result, failures and
rejected runs included. Rows are chained: each stores the hash of the row before it, so editing or deleting a row in
the middle breaks verify(). That catches the sloppy edit and the 'tidy up the failed runs' shortcut. It does NOT stop
someone with write access who recomputes the chain, or who cuts rows off the end: keep the file where the agent
cannot rewrite it, and print `anchor()` (N and the head hash) in every report so a short file is noticed.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Callable

from .config import canonical_json

_GENESIS = "0" * 64


def _row_hash(prev: str, body: dict) -> str:
    return hashlib.sha256((prev + canonical_json(body)).encode()).hexdigest()


class TrialRegistry:
    def __init__(self, path: str, clock: Callable[[], str] | None = None):
        self.path = path
        self._clock = clock or (lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)

    # ---- reading -----------------------------------------------------------------
    def rows(self) -> list[dict]:
        if not os.path.exists(self.path):
            return []
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    @property
    def n(self) -> int:
        """The Trial Counter: how many variants have been tried (rows in the file)."""
        return len(self.rows())

    def count(self, family: str | None = None) -> int:
        rows = self.rows()
        return len(rows) if family is None else sum(r.get("family") == family for r in rows)

    def n_distinct_configs(self) -> int:
        return len({(r.get("strategy"), r.get("config_hash")) for r in self.rows()})

    def anchor(self) -> tuple[int, str]:
        rows = self.rows()
        return len(rows), (rows[-1]["hash"][:12] if rows else "empty")

    # ---- writing -----------------------------------------------------------------
    def append(self, **fields) -> dict:
        """Add one row. There is no update and no delete: this is the only write the class offers."""
        rows = self.rows()
        prev = rows[-1]["hash"] if rows else _GENESIS
        body = {"trial": len(rows) + 1, "utc_time": self._clock(), **fields, "prev": prev}
        row = {**body, "hash": _row_hash(prev, body)}
        line = (canonical_json(row) + "\n").encode("utf-8")
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)
        return row

    # ---- checking ----------------------------------------------------------------
    def verify(self, expected_n: int | None = None) -> tuple[bool, str]:
        rows = self.rows()
        prev = _GENESIS
        for i, row in enumerate(rows, start=1):
            if row.get("trial") != i:
                return False, f"row {i}: expected trial {i}, found {row.get('trial')} (a row was deleted or reordered)"
            body = {k: v for k, v in row.items() if k != "hash"}
            if row.get("prev") != prev:
                return False, f"row {i}: chain broken (previous row changed or was removed)"
            if _row_hash(prev, body) != row.get("hash"):
                return False, f"row {i}: contents do not match their hash (the row was edited)"
            prev = row["hash"]
        if expected_n is not None and expected_n != len(rows):
            return False, f"expected {expected_n} rows but found {len(rows)} (rows cut off the end?)"
        return True, f"{len(rows)} rows, chain intact"
