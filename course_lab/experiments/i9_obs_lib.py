"""I9.6 helpers: a structured JSON logger on top of the standard library's `logging`, a run manifest, and the decision log of a weights matrix.

Imported by i9_observability.py and by the demos i9_6_*.py. Not run directly. Standard library, numpy, pandas, pyarrow.

THE LOGGING RULES (each one blocks a way a log stops being evidence)
  1. one line = one JSON object, keys sorted, signals rounded to 6 decimals, weights exact: a run is diffable with `diff`, and two identical runs write identical bytes
  2. the clock in a line is the SIMULATION clock (day index and the market's date label), never the wall clock; wall time belongs in the manifest, outside the hash
  3. every line carries run_id; the manifest says what that run_id means (config, data, code, lockfile, seed)
  4. a decision is logged where it is MADE (the weights function), with the signal it used, the weight before, the weight after, and reason codes
"""
from __future__ import annotations

import hashlib
import io
import json
import logging

import numpy as np
import pandas as pd


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(record.msg, sort_keys=True, separators=(",", ":"))


class RunLogger:
    """logging.Logger with a JSON formatter writing to a text stream. One logger per run; handlers are removed on close so reruns do not stack."""

    def __init__(self, run_id: str, stream: io.StringIO | None = None):
        self.run_id = run_id
        self.stream = stream or io.StringIO()
        self.logger = logging.getLogger(f"i9.run.{run_id}.{id(self)}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        h = logging.StreamHandler(self.stream)
        h.setFormatter(JsonFormatter())
        self.logger.addHandler(h)
        self._h = h

    def event(self, event: str, **fields) -> None:
        self.logger.info({"event": event, "run_id": self.run_id, **fields})

    def text(self) -> str:
        return self.stream.getvalue()

    def close(self) -> None:
        self.logger.removeHandler(self._h)


def sha(text: str, n: int = 16) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:n]


def run_id_from(parts: dict) -> str:
    return sha(json.dumps(parts, sort_keys=True, separators=(",", ":")), 12)


def action_codes(prev: float, new: float, eligible: bool) -> list[str]:
    """Reason codes derived from the weights themselves, so the log can never claim a reason the weights do not show."""
    if prev == 0 and new > 0:
        return ["ENTER_LONG"]
    if prev == 0 and new < 0:
        return ["ENTER_SHORT"]
    if prev != 0 and new == 0:
        return ["EXIT_RANK"] if eligible else ["EXIT_UNIVERSE"]
    if prev * new < 0:
        return ["FLIP_TO_LONG"] if new > 0 else ["FLIP_TO_SHORT"]
    if new > 0:
        return ["KEEP_LONG"]
    return ["KEEP_SHORT"]


def log_decisions(log: RunLogger, g, W: np.ndarray, scores: np.ndarray, feature: np.ndarray, eligible: np.ndarray, every: int, start: int = 0) -> int:
    """Emit one line per decision. A decision is made on every rebalance day for every name held before or after, and on any other day a held name is dropped."""
    T, N = W.shape
    n = 0
    prev = np.zeros(N)
    for t in range(start, T):
        cur = W[t]
        changed = cur != prev
        rebal = (t % every == 0)
        idx = np.flatnonzero((prev != 0) | (cur != 0)) if rebal else np.flatnonzero(changed)
        for i in idx:
            log.event("decision", day=int(t), t=g.dates[t].strftime("%Y-%m-%d"), symbol=int(g.sid[t, i]), sector=int(g.sector[t, i]), signal=round(float(scores[t, i]), 6) if np.isfinite(scores[t, i]) else None,
                      feature=round(float(feature[t, i]), 6) if np.isfinite(feature[t, i]) else None, prev_w=float(prev[i]), target_w=float(cur[i]),
                      reason=action_codes(float(prev[i]), float(cur[i]), bool(eligible[t, i])))
            n += 1
        prev = cur
    return n


def to_frame(jsonl: str) -> pd.DataFrame:
    rows = [json.loads(ln) for ln in jsonl.splitlines() if ln]
    df = pd.DataFrame(rows)
    df["reason"] = df["reason"].map(lambda r: "+".join(r) if isinstance(r, list) else r)
    return df


def rebuild_weights(dec: pd.DataFrame, g) -> np.ndarray:
    """Replay the decisions: the book on day t is the last target_w logged for each symbol at or before t. If this equals the real weights, the log is complete."""
    T, N = g.sid.shape
    by_day = {d: grp for d, grp in dec.groupby("day")}
    state: dict[int, float] = {}
    out = np.zeros((T, N))
    for t in range(T):
        if t in by_day:
            for s, w in zip(by_day[t].symbol, by_day[t].target_w):
                state[int(s)] = float(w)
        row = g.sid[t]
        for i in np.flatnonzero(row >= 0):
            w = state.get(int(row[i]), 0.0)
            if w:
                out[t, i] = w
    return out
