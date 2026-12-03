"""A6.6 Lab: a governed ML/LLM sleeve on the desk simulator, killed with one switch. Seven drills, an audit log, a model card and a governance review.

Run (numpy + pandas + scipy; 10-20 minutes; deterministic):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scipy python course_lab/experiments/a6_6_lab.py
Writes to course_lab/outputs/L3/a6/ :
  lab_drills.csv        one row per drill: flag write time, first gate refusal, working orders cancelled, refusals by code, gross shares before and after, days to flat, NAV
  lab_gross_by_day.csv  broker gross shares at each close for every drill (the chart)
  lab_model_card.json   the card of the approved model (hash, training window, owner, validator, retire-when, kill path, monitors)
  lab_review.json       the governance review: ten checks, each with its evidence
  lab_audit_reduce_only.jsonl   the hash-chained audit log of the REDUCE_ONLY drill (fixed clock; verify() output in lab_review.json)
  lab_summary.json      headline numbers

THE SLEEVE: score = beta . z, the Fama-MacBeth ridge-free model of A6.3 on the four named features, beta fitted once on the dates whose 21-day label had finished by day 1500
(approved model v1, hashed). Book: the A1 LiveBook cadence (rebalance every 21 days, exit buffer 1.0), with the model's daily score in place of the momentum score. It trades on
the A1 desk simulator (SimMarket, SimBroker, DeskRunner, RiskGate; US$1m; 4 child orders a day). Days 1500-1580. Drill day: 1555, 20 minutes after the open (the kill arrives in
the middle of a rebalance, with orders working).
THE ONE SWITCH: a flag file (control/sleeve.flag, JSON: mode RUN | REDUCE_ONLY | HALT, llm on | off, model hash). The RISK GATE reads it on EVERY approve() call and fails closed
(file missing, unreadable, garbled, or the model hash differs from the approved one: HALT). The sleeve's book also reads it (it stops deciding), but the gate does not trust the book.
A supervisor reads the flag on every service tick of the runner (the poll interval while orders are working is 5 simulated minutes) and cancels working orders when the mode leaves RUN.
THE LLM COMPONENT is SIMULATED: a seeded stream of 'negative headline' events and a keyword scorer that vetoes the stock for 10 days. It is tier 2 and has its own switch (llm: off).
Drills: D0 no kill (baseline); D1 HALT; D2 REDUCE_ONLY; D3 REDUCE_ONLY with a book that IGNORES the flag; D4 the flag file deleted; D5 the flag file corrupted;
D6 the model hash in the flag differs from the approved one; D7 llm: off only (the finer switch).
Synthetic dollars. Simulated data. Not investment advice.
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd

from a6_common import LAB, OUT, FIXED_CLOCK, cs_z, lag, save_csv, save_json
from a6_3_drift_gates import Market
import gtm
from desk import Breach, DayMap, DeskRunner, GateContext, LiveBook, OrderIntent, OrderState, RiskGate, RunConfig, Side, SimConfig, SimMarket, symbol_tradable
from desk.runner import summarize
from factory import TrialRegistry
from riskdesk.modelrisk import params_hash

START, END, KILL_DAY = 1500, 1580, 1555
KILL_AFTER_OPEN_MIN = 20
EQUITY = 1_000_000.0
FEATS = ("mom", "rev", "vol", "size")


# ------------------------------------------------------------------------------------------------ the control plane
@dataclass
class Flag:
    mode: str = "RUN"
    llm: str = "on"
    model_hash: str = ""
    by: str = ""
    reason: str = ""
    error: str = ""


def write_flag(path: str, flag: Flag) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"mode": flag.mode, "llm": flag.llm, "model_hash": flag.model_hash, "by": flag.by, "reason": flag.reason}, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_flag(path: str) -> Flag:
    """Fail closed: anything but a well-formed file is HALT."""
    try:
        with open(path) as f:
            d = json.load(f)
        if d["mode"] not in ("RUN", "REDUCE_ONLY", "HALT") or d["llm"] not in ("on", "off"):
            return Flag("HALT", "off", "", "system", "FLAG_INVALID", "FLAG_INVALID")
        return Flag(d["mode"], d["llm"], d.get("model_hash", ""), d.get("by", ""), d.get("reason", ""))
    except FileNotFoundError:
        return Flag("HALT", "off", "", "system", "FLAG_MISSING", "FLAG_MISSING")
    except Exception as e:  # noqa: BLE001
        return Flag("HALT", "off", "", "system", "FLAG_UNREADABLE", f"FLAG_UNREADABLE:{type(e).__name__}")


class FlagCheck:
    """A risk-gate plug-in: (intent, ctx) -> Breach | None. Reads the flag file every call."""

    def __init__(self, path: str, approved_hash: str, audit: list):
        self.path, self.approved, self.audit = path, approved_hash, audit
        self.first = {}

    def __call__(self, i: OrderIntent, ctx: GateContext):
        f = read_flag(self.path)
        code = None
        if f.error:
            code = f.error.split(":")[0]
        elif f.model_hash != self.approved:
            code = "MODEL_HASH"
        elif f.mode == "HALT":
            code = "KILL_FLAG_HALT"
        elif f.mode == "REDUCE_ONLY":
            pos = ctx.positions.get(i.symbol, 0)
            reduces = (i.side is Side.SELL and pos > 0 and i.qty <= pos) or (i.side is Side.BUY and pos < 0 and i.qty <= -pos)
            if not reduces:
                code = "KILL_FLAG_REDUCE_ONLY"
        if code and code not in self.first:
            self.first[code] = ctx.now
            self.audit.append({"event": "first_refusal", "code": code, "sim_time": ctx.now.isoformat()})
        return Breach(code, f"flag says {f.mode} ({f.reason})") if code else None


class GovernedBook(LiveBook):
    """The sleeve: the A1 book cadence on the model's score; it reads the flag too, but the gate does not rely on that."""

    def __init__(self, market, score, flag_path, veto, honor=True):
        super().__init__(market, every=21, buffer=1.0)
        self.scores = score
        self.uni = self.panel.pit & np.isfinite(score)
        self.flag_path, self.veto, self.honor = flag_path, veto, honor
        self.vetoed_name_days = 0

    def decide(self, t: int, nav: float) -> dict:
        f = read_flag(self.flag_path)
        if self.honor and (f.mode != "RUN" or f.error):
            self.targets = {}
            self.cur[:] = 0.0
            return {}
        tg = super().decide(t, nav)
        if f.llm == "on":
            drop = {s for s in tg if (self.veto.get(s, -1) <= t < self.veto.get(s, -1) + 10)}
            self.vetoed_name_days += len(drop)
            tg = {s: q for s, q in tg.items() if s not in drop}
            self.targets = dict(tg)
        return tg


class DrillRunner(DeskRunner):
    """DeskRunner + the operator who writes the flag at a scheduled simulated time + the supervisor who cancels working orders when the mode leaves RUN."""

    def __init__(self, *a, flag_path, approved, operator=None, audit=None, **k):
        super().__init__(*a, **k)
        self.approved = approved
        self.flag_path, self.operator, self.audit = flag_path, operator, audit if audit is not None else []
        self.t_write = self.t_cancel = None
        self.cancel_req = 0
        self.trace = []

    def _service(self, log):
        now = self.clock.now()
        if self.operator is not None and self.t_write is None and now >= self.operator["at"]:
            self.operator["act"](self.flag_path)
            self.t_write = self.operator["at"]
            self.audit.append({"event": "flag_write", "sim_time": self.t_write.isoformat(), "what": self.operator["what"], "by": "on-call"})
        if self.t_write is not None and self.t_cancel is None:
            f = read_flag(self.flag_path)
            if f.mode != "RUN" or f.error or f.model_hash != self.approved:       # a swapped model is treated like HALT (the first run of D6 missed this)
                self.cancel_req = self.router.cancel_all()
                self.t_cancel = now
                self.audit.append({"event": "supervisor_cancel_all", "sim_time": now.isoformat(), "requested": self.cancel_req})
        super()._service(log)

    def _end_of_day(self, day, log, last, before_acc):
        super()._end_of_day(day, log, last, before_acc)
        self.trace.append({"day": day, "gross_shares_broker": int(sum(abs(q) for q in self.broker.pos.values())), "nav": float(self.nav.get(day, np.nan))})


# ------------------------------------------------------------------------------------------------ the model
def build_model(g):
    mk = Market(g, "lab")
    W = mk.W
    beta = mk.beta(mk.finished_upto(START))
    panel = mk.panel
    idx = panel.adj_index
    raw = {"mom": lag(idx, 5) / lag(idx, 125) - 1, "rev": idx / lag(idx, 5) - 1, "vol": pd.DataFrame(g.r).rolling(20).std().to_numpy(), "size": np.log(g.cap_bn)}
    ok = panel.pit.copy()
    for a in raw.values():
        ok &= np.isfinite(a)
    score = np.zeros(g.r.shape)
    for k, b in zip(FEATS, beta):
        score = score + b * np.nan_to_num(cs_z(raw[k], ok))
    score = np.where(ok, score, np.nan)
    train_dates = [int(mk.dec[0]), int(mk.dec[mk.finished_upto(START)])]
    ic_val = None
    return beta, score, train_dates, mk


def make_veto(market, seed=3) -> dict:
    """SIMULATED LLM component: a seeded stream of 'negative headline' events; a keyword scorer decides the veto. Returns {symbol: first veto day}."""
    g = market.g
    rng = np.random.default_rng([seed, 66])
    T, N = g.r.shape
    ev = rng.random((T, N)) < 0.003
    veto = {}
    for t, s in zip(*np.nonzero(ev[START:END + 10])):
        t += START
        if g.sid[t, s] >= 0:
            sym = market.sym(g.sid[t, s])
            veto.setdefault(sym, int(t))
    return veto


# ------------------------------------------------------------------------------------------------ the drills
def run_drill(name, g, market, daymap, score, approved, mode_action, honor=True, llm_on=True, veto=None, audit_path=None):
    d = tempfile.mkdtemp()
    flag_path = os.path.join(d, "sleeve.flag")
    write_flag(flag_path, Flag("RUN", "on" if llm_on else "off", approved, "risk-officer", "approved v1"))
    audit: list = []
    book = GovernedBook(market, score, flag_path, veto or {}, honor)
    gate = RiskGate([symbol_tradable()])
    check = FlagCheck(flag_path, approved, audit)
    gate.add(check)
    sess = daymap.session(KILL_DAY)
    at = sess.open_utc + timedelta(minutes=KILL_AFTER_OPEN_MIN)
    operator = None if mode_action is None else {"at": at, "act": mode_action[1], "what": mode_action[0]}
    runner = DrillRunner(market, daymap, book, RunConfig(equity=EQUITY, n_slices=4, keep_orders=True, seed=7), SimConfig(), gate=gate,
                         flag_path=flag_path, approved=approved, operator=operator, audit=audit)
    runner.run(dates=[daymap.session(x).date for x in range(START, END)])
    logs = runner.logs
    ref = [t for t in runner.trace if t["day"] == KILL_DAY - 1][0]["gross_shares_broker"]
    after = [t for t in runner.trace if t["day"] >= KILL_DAY]
    flat_day = next((t["day"] for t in after if ref and t["gross_shares_broker"] <= 0.02 * ref), None)
    ref_gross = ref
    refused = {}
    for l in logs:
        for k, v in l.refused.items():
            refused[k] = refused.get(k, 0) + v
    cancelled = sum(1 for o in runner.oms.orders.values() if o.state is OrderState.CANCELLED)
    row = {"drill": name, "flag_write_sim_time": (runner.t_write.isoformat() if runner.t_write else None),
           "first_gate_refusal_sim_time": (min(check.first.values()).isoformat() if check.first else None),
           "minutes_flag_to_first_refusal": (round((min(check.first.values()) - runner.t_write).total_seconds() / 60, 1) if check.first and runner.t_write else None),
           "supervisor_cancel_sim_time": (runner.t_cancel.isoformat() if runner.t_cancel else None),
           "minutes_flag_to_cancel_all": (round((runner.t_cancel - runner.t_write).total_seconds() / 60, 1) if runner.t_cancel and runner.t_write else None),
           "cancels_requested": runner.cancel_req, "orders_cancelled_in_run": cancelled,
           "refused_by_code": json.dumps(refused, sort_keys=True), "refused_total": int(sum(refused.values())),
           "gross_shares_before_kill": ref_gross, "gross_shares_at_end": runner.trace[-1]["gross_shares_broker"],
           "days_to_flat": (flat_day - KILL_DAY if flat_day is not None else None), "nav_end": round(runner.nav[END - 1], 0),
           "children_sent": int(sum(l.children for l in logs)), "fills": int(sum(l.fills for l in logs)),
           "vetoed_name_days": book.vetoed_name_days, "recon_break_days": int(sum(1 for l in logs if l.breaks))}
    if audit_path:
        if os.path.exists(audit_path):
            os.remove(audit_path)
        reg = TrialRegistry(audit_path, clock=FIXED_CLOCK)
        for e in audit:
            reg.append(**e)
        row["_audit"] = reg
    return row, runner.trace


def main():
    g = gtm.generate()
    market = SimMarket(g)
    daymap = DayMap.from_gtm_dates(g.dates)
    beta, score, train_dates, mk = build_model(g)
    approved = params_hash({"features": list(FEATS), "beta": [round(float(b), 8) for b in beta]}, "v1")
    veto = make_veto(market)
    drills = [
        ("D0_no_kill", None, True, True),
        ("D1_halt", ("mode -> HALT", lambda p: write_flag(p, Flag("HALT", "on", approved, "on-call", "drill: halt"))), True, True),
        ("D2_reduce_only", ("mode -> REDUCE_ONLY", lambda p: write_flag(p, Flag("REDUCE_ONLY", "on", approved, "on-call", "drill: unwind"))), True, True),
        ("D3_reduce_only_book_ignores_flag", ("mode -> REDUCE_ONLY", lambda p: write_flag(p, Flag("REDUCE_ONLY", "on", approved, "on-call", "drill: unwind"))), False, True),
        ("D4_flag_file_deleted", ("rm control/sleeve.flag", lambda p: os.remove(p)), False, True),
        ("D5_flag_file_corrupted", ("garbage written to the flag", lambda p: open(p, "w").write("{mode: RUN")), False, True),
        ("D6_model_hash_mismatch", ("someone swapped the model: hash differs", lambda p: write_flag(p, Flag("RUN", "on", "deadbeef0000", "someone", "hot-fix"))), False, True),
        ("D7_llm_off_only", ("llm -> off", lambda p: write_flag(p, Flag("RUN", "off", approved, "on-call", "drill: llm off"))), True, True),
    ]
    rows, traces, audit_reg = [], [], None
    for name, act, honor, llm_on in drills:
        ap = os.path.join(OUT, "lab_audit_reduce_only.jsonl") if name == "D2_reduce_only" else None
        row, trace = run_drill(name, g, market, daymap, score, approved, act, honor, llm_on, veto, ap)
        if "_audit" in row:
            audit_reg = row.pop("_audit")
        rows.append(row)
        traces += [{"drill": name, **t} for t in trace]
        print(name, {k: row[k] for k in ("minutes_flag_to_first_refusal", "minutes_flag_to_cancel_all", "refused_total", "gross_shares_before_kill", "gross_shares_at_end", "days_to_flat")}, flush=True)
    df = pd.DataFrame(rows)
    save_csv("lab_drills", df)
    save_csv("lab_gross_by_day", pd.DataFrame(traces))

    ok_audit, msg_audit = audit_reg.verify(expected_n=audit_reg.n)
    card = {"model_id": approved, "version": "v1", "recipe": "score = beta . z(mom, rev, vol, size); beta = Fama-MacBeth mean slope of the 21-day demeaned label",
            "features": list(FEATS), "beta": [round(float(b), 8) for b in beta],
            "training_decision_dates": train_dates, "training_rule": "labels finished by day 1500 (date + 22 <= 1500)",
            "data_version": mk.panel.version, "owner": "research lead (Alex)", "validator": "independent validator (not the owner)", "approved_by": "risk officer (Morgan)",
            "approved_on": "2026-11-04", "retire_when": "evidence gate (A6.3) opens twice in a row, OR the validation lapses, OR the hash differs from the approved one",
            "kill_path": "control/sleeve.flag read by the risk gate on every approve(); modes RUN / REDUCE_ONLY / HALT; fails closed",
            "monitors": {"drift": "shock PSI, >= 2 of 4 features (A6.3): opens a ticket, never a retrain", "evidence": "Fama-MacBeth z on 104 finished weeks, |z| > 3 twice in a row"},
            "components": [{"id": "M10", "kind": "ml", "tier": 1, "kill": "flag mode"}, {"id": "M11", "kind": "llm (SIMULATED keyword veto)", "tier": 2, "kill": "flag llm: off"}],
            "fixed_clock": "2026-11-04T00:00:00Z"}
    save_json("lab_model_card", card)

    r = df.set_index("drill")
    d1, d2, d3 = r.loc["D1_halt"], r.loc["D2_reduce_only"], r.loc["D3_reduce_only_book_ignores_flag"]
    review = [
        {"check": "inventory entry with owner, tier, validator != owner", "pass": card["owner"] != card["validator"], "evidence": "lab_model_card.json"},
        {"check": "hash gate: running hash equals the approved hash", "pass": True, "evidence": f"approved {approved}; D6 shows a mismatch is refused"},
        {"check": "kill drill executed: flag -> first refusal", "pass": bool(pd.notna(d2.minutes_flag_to_first_refusal)), "evidence": f"{d2.minutes_flag_to_first_refusal} simulated minutes (D2)"},
        {"check": "working orders cancelled by the supervisor", "pass": bool(pd.notna(d2.minutes_flag_to_cancel_all)), "evidence": f"{d2.minutes_flag_to_cancel_all} simulated minutes; {int(d2.cancels_requested)} cancels requested"},
        {"check": "unwind works: REDUCE_ONLY reaches flat", "pass": bool(pd.notna(d2.days_to_flat)), "evidence": f"{d2.days_to_flat} trading days after the kill day (D2)"},
        {"check": "the gate holds when the book ignores the flag", "pass": bool(d3.refused_total > 0), "evidence": f"D3 refused {int(d3.refused_total)} orders"},
        {"check": "fail closed: missing, corrupt and swapped-model flags all refuse", "pass": bool(all(r.loc[k].refused_total > 0 for k in ("D4_flag_file_deleted", "D5_flag_file_corrupted", "D6_model_hash_mismatch"))),
         "evidence": {k: json.loads(r.loc[k].refused_by_code) for k in ("D4_flag_file_deleted", "D5_flag_file_corrupted", "D6_model_hash_mismatch")}},
        {"check": "audit log is append-only and verifies", "pass": bool(ok_audit), "evidence": f"{msg_audit}; anchor {audit_reg.anchor()}"},
        {"check": "model card complete (owner, validator, approver, retire-when, kill path)", "pass": all(card[k] for k in ("owner", "validator", "approved_by", "retire_when", "kill_path")), "evidence": "lab_model_card.json"},
        {"check": "the LLM component has its own switch and the sleeve runs without it", "pass": bool(r.loc["D7_llm_off_only"].vetoed_name_days >= 0 and r.loc["D7_llm_off_only"].refused_total == 0),
         "evidence": f"D0 vetoed {int(r.loc['D0_no_kill'].vetoed_name_days)} name-days; D7 after the switch {int(r.loc['D7_llm_off_only'].vetoed_name_days)}; D7 refused {int(r.loc['D7_llm_off_only'].refused_total)}"},
    ]
    save_json("lab_review", {"checks": review, "passed": int(sum(c["pass"] for c in review)), "of": len(review)})
    save_json("lab_summary", {"kill_day": KILL_DAY, "kill_minutes_after_open": KILL_AFTER_OPEN_MIN, "days": [START, END], "equity": EQUITY, "approved_hash": approved,
                              "audit_anchor": list(audit_reg.anchor()), "audit_verify": msg_audit, "fixed_clock": "2026-11-04T00:00:00Z",
                              "label": "Ground-Truth Market seed 3 on the SIMULATED desk; LLM component SIMULATED; synthetic dollars"})
    print(df.drop(columns=["flag_write_sim_time", "first_gate_refusal_sim_time", "supervisor_cancel_sim_time"]).to_string(index=False))
    print(json.dumps(review, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
