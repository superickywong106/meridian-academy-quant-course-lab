"""Intraday limits, severities and breach protocols (lesson A2.2).

    LimitBook     the limits as DATA (YAML): a metric, a scope, three lines (yellow / orange / red), who acts and how fast
    LimitEngine   feeds metric values in, gets severity changes, actions and a breach log out. Hysteresis stops flapping.
    Overrides     a named requester, a DIFFERENT named approver, a reason and an expiry. Red cannot be overridden.
    GateExecutor  turns an orange / red action into desk.KillSwitch / StrategyHalt calls (strategy kill vs book kill)
    IntradayBook  exposures of the Ground-Truth Market books at intraday snapshots (straight-line open-to-close path, ILLUSTRATIVE)

A limit is not a number in a PDF. It is a number, a severity, an owner and a clock. If any of the four is missing, nobody acts.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import yaml

from . import _paths  # noqa: F401
import gtm  # noqa: E402

SEV = {"none": 0, "yellow": 1, "orange": 2, "red": 3}
SEV_NAME = {v: k for k, v in SEV.items()}


@dataclass(frozen=True)
class LimitSpec:
    metric: str
    scope: str                  # "book" | "strategy" | "gate"
    subject: str                # "" for the book, the strategy name otherwise
    direction: str              # "above": breach when value >= line.  "below": breach when value <= line (losses are negative)
    yellow: float
    orange: float
    red: float
    unit: str = ""

    @property
    def key(self) -> tuple:
        return (self.scope, self.subject, self.metric)

    def lines(self) -> tuple:
        return (self.yellow, self.orange, self.red)

    def crossed(self, v: float, line: float) -> bool:
        return v >= line if self.direction == "above" else v <= line

    def raw_severity(self, v: float) -> int:
        return sum(1 for ln in self.lines() if self.crossed(v, ln))

    def utilisation(self, v: float) -> float:
        """Value as a share of the YELLOW line: 1.0 = on the first line. The heat map's unit."""
        return v / self.yellow if self.yellow else float("nan")


@dataclass(frozen=True)
class Action:
    severity: str
    owner: str
    sla_min: float
    discretion: bool
    do: str


class LimitBook:
    REQUIRED = ("version", "signed_by", "signed_on", "limits", "actions", "overrides")

    def __init__(self, doc: dict):
        missing = [k for k in self.REQUIRED if k not in doc]
        if missing:
            raise ValueError(f"limit book is missing {missing}")
        self.doc = doc
        self.specs: list = []
        for row in doc["limits"]:
            self.specs.append(LimitSpec(row["metric"], row["scope"], row.get("subject", ""), row["direction"],
                                        float(row["yellow"]), float(row["orange"]), float(row["red"]), row.get("unit", "")))
        self.actions = {sev: Action(sev, a["owner"], float(a["sla_min"]), bool(a["discretion"]), a["do"]) for sev, a in doc["actions"].items()}
        self.by_key = {s.key: s for s in self.specs}
        self.digest = hashlib.sha256(yaml.safe_dump(doc, sort_keys=True).encode()).hexdigest()[:16]

    @classmethod
    def from_yaml(cls, text: str) -> "LimitBook":
        return cls(yaml.safe_load(text))

    def problems(self) -> list:
        """The checks the YAML must pass before it is allowed near a live system (the desk trick: a test for the file)."""
        out = []
        for s in self.specs:
            ls = s.lines()
            ordered = (ls[0] <= ls[1] <= ls[2]) if s.direction == "above" else (ls[0] >= ls[1] >= ls[2])
            if not ordered:
                out.append(f"{s.key}: lines not ordered yellow -> orange -> red")
        for sev in ("yellow", "orange", "red"):
            a = self.actions.get(sev)
            if a is None:
                out.append(f"no documented action for {sev}")
                continue
            if not a.owner or not a.do:
                out.append(f"{sev}: action has no owner or no instruction")
            if sev in ("orange", "red") and a.discretion:
                out.append(f"{sev}: must be mechanical (discretion false)")
        if self.doc["overrides"].get("red_overridable"):
            out.append("red must not be overridable")
        if not self.doc.get("signed_by"):
            out.append("unsigned")
        return out


@dataclass
class Event:
    ts: datetime
    key: tuple
    kind: str                   # OPEN | ESCALATE | DOWNGRADE | CLEAR
    severity: str
    value: float
    line: float


@dataclass
class _State:
    sev: int = 0
    since: datetime | None = None
    peak: float = 0.0
    snaps: int = 0
    opened: datetime | None = None
    acked_by: str = ""
    maxsev: int = 0


class OverrideError(PermissionError):
    pass


class LimitEngine:
    def __init__(self, book: LimitBook, executor=None, hysteresis: float = 0.10):
        self.book, self.executor, self.h = book, executor, hysteresis
        self.state: dict = defaultdict(_State)
        self.events: list = []
        self.breach_log: list = []              # closed breaches: one row per breach from first yellow to clear
        self.actions_taken: list = []
        self.overrides: list = []
        self._pending: dict = {}

    # ---------------------------------------------------------------- severity with hysteresis
    def _severity(self, spec: LimitSpec, st: _State, v: float) -> int:
        sev = spec.raw_severity(v)
        if sev >= st.sev:
            return sev
        keep = 0
        for lvl in range(st.sev, 0, -1):          # stay at the old level until the value is back inside its line by `h`
            line = spec.lines()[lvl - 1]
            exit_line = line * (1 - self.h)
            if (v >= exit_line) if spec.direction == "above" else (v <= exit_line):
                keep = lvl
                break
        return max(sev, keep)

    def evaluate(self, ts: datetime, values: dict) -> list:
        out = []
        for key, v in values.items():
            spec = self.book.by_key.get(key)
            if spec is None or v is None or not np.isfinite(v):
                continue
            st = self.state[key]
            new = self._severity(spec, st, v)
            if new > 0:
                st.peak = max(st.peak, v) if spec.direction == "above" else min(st.peak or v, v)
                st.snaps += 1
            if new != st.sev:
                kind = "OPEN" if st.sev == 0 else "ESCALATE" if new > st.sev else "CLEAR" if new == 0 else "DOWNGRADE"
                line = spec.lines()[max(new, st.sev) - 1]
                ev = Event(ts, key, kind, SEV_NAME[new if new else st.sev], v, line)
                out.append(ev)
                self.events.append(ev)
                if kind == "OPEN":
                    st.opened, st.peak, st.snaps, st.maxsev = ts, v, 1, 0
                if kind in ("OPEN", "ESCALATE"):
                    st.maxsev = max(st.maxsev, new)
                    self._act(spec, SEV_NAME[new], ts, v)
                if kind == "CLEAR":
                    self.breach_log.append({"metric": spec.metric, "scope": spec.scope, "subject": spec.subject, "opened": st.opened, "cleared": ts,
                                            "peak": st.peak, "snapshots": st.snaps, "max_severity": SEV_NAME[st.maxsev]})
                    st.peak, st.snaps, st.opened, st.maxsev, st.acked_by = 0.0, 0, None, 0, ""
                st.sev, st.since = new, ts
        return out

    # ---------------------------------------------------------------- actions and overrides
    def _overridden(self, key: tuple, sev: str, ts: datetime) -> bool:
        return any(o["key"] == key and o["until"] > ts and o["severity"] == sev and o.get("approved_by") for o in self.overrides)

    def _act(self, spec: LimitSpec, sev: str, ts: datetime, v: float) -> None:
        a = self.book.actions[sev]
        rec = {"ts": ts, "key": spec.key, "severity": sev, "value": v, "owner": a.owner, "sla_min": a.sla_min, "do": a.do,
               "executed": False, "overridden": False}
        if sev != "red" and self._overridden(spec.key, sev, ts):
            rec["overridden"] = True
        elif self.executor is not None and not a.discretion:
            self.executor(spec, sev, ts)
            rec["executed"] = True
        self.actions_taken.append(rec)

    def request_override(self, key: tuple, severity: str, requested_by: str, reason: str, now: datetime, hours: float = 1.0) -> int:
        cfg = self.book.doc["overrides"]
        if severity == "red" or severity not in cfg["allowed_for"]:
            raise OverrideError(f"{severity} cannot be overridden")
        if not requested_by or not reason.strip():
            raise OverrideError("an override needs a name and a reason")
        if hours > cfg["max_hours"]:
            raise OverrideError(f"expiry {hours} h is longer than the maximum {cfg['max_hours']} h")
        self.overrides.append({"key": key, "severity": severity, "requested_by": requested_by, "reason": reason, "at": now,
                               "until": now + timedelta(hours=hours), "approved_by": ""})
        return len(self.overrides) - 1

    def approve_override(self, idx: int, approved_by: str) -> None:
        o = self.overrides[idx]
        if not approved_by or approved_by == o["requested_by"]:
            raise OverrideError("nobody overrides a limit alone: the approver must be a different named person")
        if approved_by not in self.book.doc["overrides"]["approvers"]:
            raise OverrideError(f"{approved_by} is not on the approver roster")
        o["approved_by"] = approved_by

    def unacknowledged(self, now: datetime) -> list:
        """Open breaches whose action SLA has run out with nobody acknowledging: the escalation list."""
        late = []
        for key, st in self.state.items():
            if st.sev and not st.acked_by and st.since is not None:
                a = self.book.actions[SEV_NAME[st.sev]]
                if (now - st.since).total_seconds() / 60.0 > a.sla_min:
                    late.append((key, SEV_NAME[st.sev], (now - st.since).total_seconds() / 60.0))
        return late

    def ack(self, key: tuple, who: str) -> None:
        self.state[key].acked_by = who


class GateExecutor:
    """Orange / red actions -> the gate. Strategy scope: StrategyHalt (reduce-only at orange, halt at red).
    Book scope: desk.KillSwitch (reduce-only at orange, halt at red). A strategy kill is not a book kill."""

    def __init__(self, gate, strategy_halt, log: list | None = None):
        self.gate, self.sh, self.log = gate, strategy_halt, log if log is not None else []

    def __call__(self, spec: LimitSpec, sev: str, ts: datetime) -> None:
        if sev == "yellow":
            return
        mode = "reduce_only" if sev == "orange" else "halt"
        if spec.scope == "strategy":
            self.sh.halt(spec.subject, mode)
            self.log.append((ts, "STRATEGY", spec.subject, mode))
        elif spec.scope in ("book", "gate"):
            self.gate.kill.engage(f"{spec.metric} {sev}", "auto:limit-engine", ts, mode=mode)
            self.log.append((ts, "BOOK", "", mode))


# ------------------------------------------------------------------------------------------------ the limit-book builder
def build_limit_book(exposure_p99: dict, loss_lines: dict, signed_by: str, signed_on: str, roster: dict) -> dict:
    """Two different questions, two different sources of numbers.
        EXPOSURE lines come from your own history:   yellow = 1.25 x p99, orange = 1.5 x p99, red = 2 x p99 of the metric in the calm years.
            They say "this is not normal for us".
        LOSS lines come from risk appetite, written in NAV: loss_lines[(scope, subject)] = (yellow, orange, red), negative fractions of NAV
            (a strategy's line is its contribution to NAV). They say "this is more than we agreed to lose". The calm years then tell you
            what the lines COST in false alarms. A limit set after looking at the crash year is a fit."""
    lim = []
    for m, unit in (("gross", "x NAV"), ("net_abs", "x NAV"), ("sector_net_abs_max", "x NAV"), ("name_abs_max", "x NAV")):
        p = exposure_p99[m]
        lim.append({"metric": m, "scope": "book", "direction": "above", "unit": unit,
                    "yellow": round(1.25 * p, 4), "orange": round(1.5 * p, 4), "red": round(2.0 * p, 4)})
    for (scope, subject), (y, o, r) in loss_lines.items():
        lim.append({"metric": "daily_loss", "scope": scope, "subject": subject, "direction": "below",
                    "unit": "loss since the previous close, fraction of NAV" + (" (contribution to NAV)" if scope == "strategy" else ""),
                    "yellow": y, "orange": o, "red": r})
    return {
        "version": 1, "signed_by": signed_by, "signed_on": signed_on, "effective_from": signed_on,
        "roster": roster,
        "limits": lim,
        "actions": {
            "yellow": {"owner": "risk_officer", "sla_min": 15, "discretion": True, "do": "page the risk officer; review the exposure; write one line in the breach log"},
            "orange": {"owner": "system", "sla_min": 0, "discretion": False, "do": "freeze new risk on the scope (reduce-only) and page the risk officer and the PM"},
            "red": {"owner": "system", "sla_min": 0, "discretion": False, "do": "strategy scope: strategy kill, flat at the next open. book scope: book kill. restart only by signed amendment"},
        },
        "overrides": {"allowed_for": ["yellow", "orange"], "red_overridable": False, "max_hours": 6.5, "approvers": ["pm", "risk_officer"],
                      "rule": "requester and approver are different named people; reason and expiry are logged"},
    }


# ------------------------------------------------------------------------------------------------ intraday exposure replay
SNAPSHOTS = ((9, 30), (10, 30), (11, 30), (12, 30), (13, 30), (14, 7), (15, 0), (16, 0))     # 14:07 is the cliffhanger time
TAUS = np.array([((h * 60 + m) - (9 * 60 + 30)) / 390.0 for h, m in SNAPSHOTS])


def drift_weights(w_target: np.ndarray, g, every: int = 21) -> np.ndarray:
    """Weights of a book that HOLDS SHARE COUNTS between rebalances (the desk's LiveBook), as a fraction of its own NAV.
    exec[d] = what is held after the open of day d. Rebalance targets are w_target[d-1] on the days the target changes."""
    T, N = w_target.shape
    rid, ron = np.nan_to_num(g.r_id), np.nan_to_num(g.r_on)
    out = np.zeros((T, N))
    cur = np.zeros(N)
    for d in range(1, T):
        prev_close_target = w_target[d - 1]
        if (d - 1) % every == 0 or not cur.any():
            cur = prev_close_target.copy()
        else:
            x = (1 + rid[d - 1]) * (1 + ron[d])                          # held through the rest of day d-1 and the night
            cur = cur * x / (1 + float(cur @ (x - 1)))
            cur = np.where(g.sid[d] == g.sid[d - 1], cur, 0.0)           # a delisted / replaced slot is closed
        out[d] = cur
    return out


class IntradayBook:
    """The three-sleeve book as exposures at 8 intraday snapshots, day by day, with sleeves that can be switched off.

    Each sleeve k has exec weights E_k[d] (fractions of ITS capital after the open of day d), capital share cap_k, an overnight
    return, an open cost and an intraday return. The intraday path is a straight line from the open to the close
    (ILLUSTRATIVE, the same assumption as desk.SimBroker). Sleeve capital is treated as re-based each morning."""

    def __init__(self, world, sleeve_weights: dict, cap: dict, every: dict | None = None):
        self.w, self.g, self.cap = world, world.g, cap
        self.names = list(sleeve_weights)
        g = self.g
        every = every or {}
        self.E, self.on, self.cost, self.rid = {}, {}, {}, np.nan_to_num(g.r_id)
        for k, W in sleeve_weights.items():
            res = gtm.pnl_from_weights(g, W, "t+1_open")
            ex = res["exec_w"] if k not in every else drift_weights(W, g, every[k])
            prev = np.vstack([np.zeros((1, ex.shape[1])), res["exec_w"][:-1]])
            self.E[k] = ex
            self.on[k] = (prev * np.nan_to_num(g.r_on)).sum(axis=1)
            self.cost[k] = res["cost"]
        self.sector = g.sector

    def snapshot(self, d: int, alive: dict) -> dict:
        """Metrics at every snapshot of day d. Returns {metric: array over snapshots} and 'sleeve_ret_<k>' arrays."""
        taus = TAUS
        rid = self.rid[d]
        n = len(taus)
        nav_rel = np.zeros(n)
        sleeve_ret = {}
        for k in self.names:
            rho = taus * float(self.E[k][d] @ rid)
            sleeve_ret[k] = (1 + self.on[k][d]) * (1 - self.cost[k][d]) * (1 + rho) - 1
            if alive[k]:
                nav_rel += self.cap[k] * sleeve_ret[k]
        nav_rel = 1 + nav_rel                                     # NAV(tau) / NAV(previous close)
        V = np.zeros((n, self.g.r.shape[1]))                     # position values relative to the previous close's NAV
        for k in self.names:
            if alive[k]:
                scale = self.cap[k] * (1 + self.on[k][d]) * (1 - self.cost[k][d])
                V += scale * self.E[k][d][None, :] * (1 + taus[:, None] * rid[None, :])
        wts = V / nav_rel[:, None]
        sec = np.zeros((n, 10))
        for s in range(10):
            sec[:, s] = np.where(self.sector[d] == s, wts, 0.0).sum(axis=1)
        out = {
            "gross": np.abs(wts).sum(axis=1), "net_abs": np.abs(wts.sum(axis=1)),
            "sector_net_abs_max": np.abs(sec).max(axis=1), "name_abs_max": np.abs(wts).max(axis=1),
            "book_ret": nav_rel - 1, "_sector": sec,
        }
        for k in self.names:
            out["ret_" + k] = sleeve_ret[k]
        return out
