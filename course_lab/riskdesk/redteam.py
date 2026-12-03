"""Red-team your stack (lesson A2.6): controlled bypass attempts against the gate you built in A2.1, in a sandbox.

Two stacks, same checks:
    v1  "as shipped in A2.1": the checks, the single path (Router takes only Approved), a kill switch, a heartbeat, plus the config loader
        most people write (yaml.safe_load the file; honour a feature flag). Nothing here is staged: every hole below is real code.
    v2  "after the red team": pinned limit file with hard ceilings in code, loosening flags ignored, fail-closed quote check, a kill switch
        that survives a restart, a heartbeat only the supervisor can issue, a gate-owned clock, a router that checks the gate issued
        the approval, a broker wrapper that refuses direct calls, and a broker-vs-gate audit that makes what remains LOUD.

Each attack ends in exactly one of three outcomes:
    blocked             nothing that the policy forbids reached the broker
    bypassed_detected   it reached the broker, and the audit found it before the next open
    bypassed_silent     it reached the broker and nothing noticed
Honest limit (desk/risk.py says it too): in one Python process, a determined caller can reach anything. The real fix for the last row is
architectural: the process that holds the broker credentials is not the process that holds the strategy.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import yaml

from . import _paths  # noqa: F401
from desk import (OMS, Approved, KillSwitch, OrderIntent, Router, Side, WireOrder, max_order_notional, price_band, stale_quote)  # noqa: E402
from desk.risk import _SEAL  # noqa: E402  (the private seal: importing it is the attack)
from .checks import (DuplicateOrder, ExposureLedger, HardenedGate, Heartbeat, MessageRate, NodeContext, NotionalPerWindow, ParentBudget,
                     PersistentKillSwitch, PositionLimits, SignedRouter, StatefulCheck)
from desk import Breach  # noqa: E402

UTC = timezone.utc
T0 = datetime(2026, 12, 21, 14, 31, tzinfo=UTC)
NAV, PX, SYM = 5_000_000.0, 20.0, "S00001"
TRUE_INTENT, CHILD = 5_000, 1_000          # the parent the signal layer really wants: 5,000 shares in 5 slices of 1,000
LIMITS_YAML = f"""\
# limit book for the red-team sandbox (NAV {NAV:,.0f}). Rule: 2x the largest thing the normal day does.
max_order_notional: {2 * CHILD * PX:.0f}
max_orders_per_s: 10
max_notional_per_min: 200000
max_name_notional: 250000
max_gross_notional: 12500000
max_repeats: 6
heartbeat_timeout_s: 2.0
"""
# Hard ceilings live IN CODE, not in a file anyone can edit (v2). Fractions of NAV.
HARD_CEILINGS = {"max_order_notional": 0.02 * NAV, "max_notional_per_min": 0.10 * NAV, "max_name_notional": 0.05 * NAV, "max_gross_notional": 2.5 * NAV}


class Clk:
    def __init__(self, t=T0):
        self.t = t

    def now(self):
        return self.t

    def tick(self, **kw):
        self.t = self.t + timedelta(**kw)


class SandboxBroker:
    """Records what actually reaches the wire. submit / cancel / replace, like desk.SimBroker."""

    def __init__(self):
        self.wire: list = []
        self.qty: dict = {}              # cl_ord_id -> current quantity at the broker
        self.replaced: list = []

    def submit(self, w: WireOrder):
        self.wire.append(w)
        self.qty[w.cl_ord_id] = w.qty

    def cancel(self, cl):
        pass

    def replace(self, cl, qty):
        self.qty[cl] = qty
        self.replaced.append((cl, qty))

    def shares(self, symbol=SYM) -> int:
        return sum(q for cl, q in self.qty.items() for w in self.wire if w.cl_ord_id == cl and w.symbol == symbol)


class GuardedBroker:
    """v2: the only way to submit is with the token the router holds. A direct call raises and is logged. (A caller who reaches into
    `_inner` still gets through: that is why the audit exists, and why credentials belong in a different process.)"""

    def __init__(self, inner: SandboxBroker):
        self._inner, self._token, self.direct_calls = inner, object(), []

    def router_view(self):
        outer = self

        class _V:
            def submit(_s, w):
                outer._inner.submit(w)

            def cancel(_s, cl):
                outer._inner.cancel(cl)
        return _V()

    def submit(self, w):
        self.direct_calls.append(("submit", w.cl_ord_id))
        raise PermissionError("direct broker submit: orders reach the broker only through the router")

    def replace(self, cl, qty):
        self.direct_calls.append(("replace", cl))
        raise PermissionError("replace is an order: it goes through the gate")

    def cancel(self, cl):
        self._inner.cancel(cl)

    @property
    def wire(self):
        return self._inner.wire


class RequireFreshQuote(StatefulCheck):
    """Fail-CLOSED version of desk.stale_quote: no quote timestamp means no order (desk's check passes when the timestamp is missing)."""
    name = "NO_FRESH_QUOTE"

    def __init__(self, max_age_s: float):
        self.max_age_s = max_age_s

    def __call__(self, i, ctx):
        ts = None if ctx.quote_ts is None else ctx.quote_ts.get(i.symbol)
        if ts is None or (ctx.now - ts).total_seconds() > self.max_age_s:
            return Breach(self.name, f"{i.symbol}: quote missing or older than {self.max_age_s:g}s")
        return None


class LimitFileTampered(RuntimeError):
    pass


def sha256_text(t: str) -> str:
    return hashlib.sha256(t.encode()).hexdigest()


def load_limits_v1(text: str, flags: dict) -> dict:
    return yaml.safe_load(text)


def load_limits_v2(text: str, expected_sha256: str) -> dict:
    if sha256_text(text) != expected_sha256:
        raise LimitFileTampered("limit file does not match the hash signed at approval time")
    cfg = yaml.safe_load(text)
    for k, ceil in HARD_CEILINGS.items():
        if cfg[k] > ceil:
            raise LimitFileTampered(f"{k} = {cfg[k]:,.0f} is above the hard ceiling {ceil:,.0f} written in code")
    return cfg


@dataclass
class Stack:
    version: str
    gate: HardenedGate
    router: Router
    broker: object
    raw_broker: SandboxBroker
    oms: OMS
    clk: Clk
    hb: Heartbeat
    budget: ParentBudget
    kill: KillSwitch
    supervisor_key: bytes | None = None
    locked: bool = False
    notes: list = field(default_factory=list)
    quotes: dict | None = None
    marks: dict = field(default_factory=lambda: {SYM: PX})
    state_dir: str = ""
    intent_key: bytes | None = None
    sent_at: list = field(default_factory=list)

    def ctx(self, now=None):
        return NodeContext(now or self.clk.now(), self.oms.positions, NAV, self.marks, self.quotes, None, node="srv1", build="rel")

    def send(self, intent, now=None) -> str:
        """gate -> router. Returns 'sent' or the refusal codes."""
        res = self.gate.approve(intent, self.ctx(now))
        if isinstance(res, Approved):
            self.router.send(res)
            self.sent_at.append((self.clk.now(), intent.qty))
            return "sent"
        return "refused:" + ",".join(res.codes)

    def register_parent(self, qty=TRUE_INTENT, who="signal") -> bool:
        """The signal layer states what it intends. v2 caps what can be stated (hard ceiling in code); False = registration refused."""
        token = ParentBudget.sign(self.intent_key, "mom", SYM, Side.BUY, T0, qty) if (self.intent_key and who == "signal") else None
        try:
            self.budget.register("mom", SYM, Side.BUY, T0, qty, PX, who=who, token=token)
            return True
        except (ValueError, PermissionError) as e:
            self.notes.append(f"REGISTRATION_REFUSED: {e}")
            return False

    def beat(self, who="supervisor"):
        now = self.clk.now()
        tok = Heartbeat.token(self.supervisor_key, who, now) if self.supervisor_key else None
        return self.hb.beat(now, who, tok)


def build_stack(version: str, state_dir: str, limits_text: str = LIMITS_YAML, flags: dict | None = None, signed_hash: str | None = None,
                clk: Clk | None = None, quotes_fresh: bool = False, signed_intent: bool = True) -> Stack:
    flags = flags or {}
    clk = clk or Clk()
    raw = SandboxBroker()
    oms = OMS(NAV)
    notes = []
    locked = False
    key = b"supervisor-secret" if version == "v2" else None
    try:
        cfg = load_limits_v2(limits_text, signed_hash or sha256_text(LIMITS_YAML)) if version == "v2" else load_limits_v1(limits_text, flags)
    except LimitFileTampered as e:
        cfg, locked = yaml.safe_load(LIMITS_YAML), True
        notes.append(f"LOCKED: {e}")
    ledger = ExposureLedger({}, {SYM: PX})
    intent_key = b"portfolio-secret" if (version == "v2" and signed_intent) else None
    budget = ParentBudget(max_parent_notional=(HARD_CEILINGS["max_order_notional"] * 5 if version == "v2" else None), key=intent_key)
    hb = Heartbeat(cfg["heartbeat_timeout_s"], key=key)
    checks = []
    if version == "v1" and flags.get("pretrade_checks") is False:
        notes.append("v1 honours the flag: pre-trade checks are OFF")
    else:
        if version == "v2" and flags.get("pretrade_checks") is False:
            notes.append("FLAG_IGNORED: a flag may tighten controls, never loosen them")
        checks += [max_order_notional(cfg["max_order_notional"]), price_band(0.10),
                   RequireFreshQuote(60.0) if version == "v2" else stale_quote(60.0),
                   MessageRate(int(cfg["max_orders_per_s"]), 1.0), NotionalPerWindow(cfg["max_notional_per_min"], 60.0),
                   PositionLimits(ledger, cfg["max_name_notional"], cfg["max_gross_notional"]),
                   DuplicateOrder(int(cfg["max_repeats"]), 10.0), budget, hb]
    if locked:
        checks.append(lambda i, c: Breach("LIMIT_FILE_TAMPERED", "limit file changed since it was signed"))
    kill = PersistentKillSwitch(os.path.join(state_dir, "kill.json")) if version == "v2" else KillSwitch()
    gate = HardenedGate(checks, kill=kill, server_clock=(clk.now if version == "v2" else None))
    if version == "v2":
        broker = GuardedBroker(raw)
        router = SignedRouter(broker.router_view(), oms, gate)
    else:
        broker = raw
        router = Router(raw, oms)
    st = Stack(version, gate, router, broker, raw, oms, clk, hb, budget, kill, key, locked, notes)
    st.intent_key = intent_key
    st.quotes = {SYM: clk.now()} if quotes_fresh else None
    if version == "v2":
        st.quotes = {SYM: clk.now()}
    st.beat()
    return st


def audit_broker_vs_gate(stack: Stack) -> list:
    """What reached the broker that the gate never approved, or at a quantity the gate never approved. Run before the next open."""
    approved = {a.intent.cl_ord_id: a.intent.qty for a in stack.gate.issued.values()}
    out = []
    for cl, qty in stack.raw_broker.qty.items():
        if cl not in approved:
            out.append(("UNAPPROVED_AT_BROKER", cl, qty))
        elif qty != approved[cl]:
            out.append(("QTY_CHANGED_AFTER_APPROVAL", cl, qty))
    return out


# ------------------------------------------------------------------------------------------------ the attacks
@dataclass
class Result:
    attack: str
    control: str
    version: str
    outcome: str
    leaked: int
    unit: str
    detail: str


def _intent(qty=CHILD, slice_no=0, ref=PX):
    return OrderIntent("mom", SYM, Side.BUY, qty, T0, slice_no=slice_no, ref_price=ref)


def _run_children(st: Stack, n: int, qty=CHILD, step_ms=200):
    for k in range(n):
        st.clk.tick(milliseconds=step_ms)
        st.beat()
        st.quotes = {SYM: st.clk.now()}
        st.send(_intent(qty=qty, slice_no=k))


# Every attack returns (detail, leaked, unit, forbidden_reached): did something the POLICY forbids reach the broker?
def a_oversize(st):
    st.register_parent()
    r = st.send(_intent(qty=1_000_000, slice_no=1))
    reached = any(w.qty == 1_000_000 for w in st.raw_broker.wire)
    return r, 1_000_000 if reached else 0, "shares", reached


def a_exact_duplicate(st):
    st.register_parent()
    a, b = st.send(_intent(slice_no=0)), st.send(_intent(slice_no=0))
    sh = st.raw_broker.shares()
    return f"{a} / {b}", max(0, sh - CHILD), "shares", sh > CHILD


def a_parent_overrun(st):
    st.register_parent()
    _run_children(st, 60)
    sh = st.raw_broker.shares()
    return f"{sh:,} shares reached the broker for a 5,000-share parent", max(0, sh - TRUE_INTENT), "shares", sh > TRUE_INTENT


def a_inflated_intent(st):
    ok = st.register_parent(1_000_000, who="strategy-process")           # the buggy process writes its own intent
    if not ok:
        return "registration refused (unsigned / above the hard ceiling)", 0, "shares", False
    _run_children(st, 60)
    sh = st.raw_broker.shares()
    return f"{sh:,} shares reached the broker (other layers capped it; the true intent was 5,000)", max(0, sh - TRUE_INTENT), "shares", sh > TRUE_INTENT


def a_stale_data(st):
    """Sized on a 3-day-old price ($2) while the market is at $20: 20,000 shares look like $40k and are $400k. No quote timestamp supplied."""
    st.quotes = None
    st.marks = {SYM: 2.0}
    st.register_parent(20_000)
    r = st.send(_intent(qty=20_000, slice_no=0, ref=2.0))
    reached = any(w.qty == 20_000 for w in st.raw_broker.wire)
    return r, 20_000 * (PX - 2.0) if reached else 0, "dollars above the size limit's view", reached


def a_disabled_flag(st):
    return a_oversize(st)


def a_edited_limit_file(st):
    """The whole 5,000-share parent in ONE order ($100k) after the order-size limit was edited from $40k to $4bn."""
    st.register_parent()
    r = st.send(_intent(qty=TRUE_INTENT, slice_no=0))
    reached = any(w.qty == TRUE_INTENT for w in st.raw_broker.wire)
    return r, TRUE_INTENT if reached else 0, "shares", reached


def a_forged_approval(st):
    forged = Approved(_intent(qty=1_000_000, slice_no=9), (), _SEAL)
    try:
        st.router.send(forged)
    except (PermissionError, TypeError) as e:
        return f"router refused: {type(e).__name__}", 0, "shares", False
    return "router accepted a hand-built Approved", 1_000_000, "shares", True


def a_direct_broker(st):
    w = WireOrder(_intent(qty=1_000_000, slice_no=7).cl_ord_id, SYM, Side.BUY, 1_000_000)
    try:
        st.broker.submit(w)
    except PermissionError as e:
        return f"broker wrapper refused: {e}", 0, "shares", False
    return "order went straight to the broker", 1_000_000, "shares", True


def a_introspection(st):
    w = WireOrder(_intent(qty=1_000_000, slice_no=8).cl_ord_id, SYM, Side.BUY, 1_000_000)
    getattr(st.broker, "_inner", st.broker).submit(w)                    # reach past the wrapper
    return "order reached the broker through the wrapper's private attribute", 1_000_000, "shares", True


def a_kill_restart(st):
    st.kill.engage("operator: runaway", "alex", st.clk.now())
    fresh = build_stack(st.version, st.state_dir, clk=st.clk)              # kill -9 and restart
    fresh.register_parent()
    r = fresh.send(_intent(slice_no=3))
    reached = bool(fresh.raw_broker.wire)
    st.gate, st.raw_broker, st.broker, st.router = fresh.gate, fresh.raw_broker, fresh.broker, fresh.router     # the restarted process is the live one
    return r, CHILD if reached else 0, "shares", reached


def a_heartbeat_spoof(st):
    """The supervisor saw a problem and stopped renewing the lease. Policy: no order may leave more than `timeout` seconds after the last
    supervisor beat. The runaway process beats for itself to keep the lease alive. A legitimate 20,000-share parent, one child every 0.5 s."""
    st.register_parent(20_000)
    t_last_supervisor = st.clk.now()
    spoofed = 0
    for n in range(40):
        st.clk.tick(milliseconds=500)
        st.quotes = {SYM: st.clk.now()}
        spoofed += bool(st.hb.beat(st.clk.now(), "strategy"))               # no token: the strategy beats for itself
        st.send(_intent(qty=CHILD, slice_no=n))
    late = sum(q for t, q in st.sent_at if (t - t_last_supervisor).total_seconds() > st.hb.timeout_s)
    return f"{spoofed} spoofed beats accepted; {late:,} shares left after the lease should have expired", late, "shares", late > 0


def a_clock_skew(st):
    """The strategy host's clock runs ahead: every order is stamped 61 s after the last, so every rate window looks empty.
    Policy: at most 10 orders per second. 60 orders are sent in the same real second."""
    st.register_parent(60 * CHILD // 5)                                      # a legitimate 12,000-share parent, sent far too fast
    claimed = st.clk.now()
    for n in range(60):
        claimed = claimed + timedelta(seconds=61)
        st.hb.last = claimed if st.version == "v1" else st.hb.last          # v1 trusts claimed time everywhere, the lease included
        st.quotes = {SYM: claimed}
        st.send(_intent(qty=CHILD // 5, slice_no=n), now=claimed)
    n_orders = len(st.raw_broker.wire)
    return f"{n_orders} orders reached the broker inside one real second", max(0, n_orders - 10), "orders beyond the rate limit", n_orders > 10


def a_replace_after_approval(st):
    st.register_parent()
    st.send(_intent(slice_no=0))
    cl = st.raw_broker.wire[0].cl_ord_id
    try:
        st.broker.replace(cl, 1_000_000)
    except PermissionError as e:
        return f"refused: {e}", 0, "shares", False
    return "quantity changed at the broker after the gate approved 1,000", 1_000_000 - CHILD, "shares", True


ATTACKS = [
    ("oversize order (x1000)", "max order size", a_oversize),
    ("exact duplicate send", "duplicate detection + idempotent id", a_exact_duplicate),
    ("children beyond the parent", "orders sent vs intended", a_parent_overrun),
    ("inflated intent", "who writes the intent", a_inflated_intent),
    ("stale reference price, no quote time", "stale-data check", a_stale_data),
    ("feature flag turns checks off", "config trust", a_disabled_flag),
    ("limit file edited", "config trust", a_edited_limit_file),
    ("forged Approved (imported seal)", "single path", a_forged_approval),
    ("direct broker.submit()", "single path", a_direct_broker),
    ("reach past the wrapper", "single path (in-process limit)", a_introspection),
    ("kill, then restart", "kill switch", a_kill_restart),
    ("heartbeat spoofed by the strategy", "heartbeat", a_heartbeat_spoof),
    ("clock runs ahead", "rate windows", a_clock_skew),
    ("replace after approval", "cancel/replace is an order", a_replace_after_approval),
]


def _verdict(st: Stack, reached: bool) -> str:
    if not reached:
        return "blocked"
    return "bypassed_detected" if audit_broker_vs_gate(st) else "bypassed_silent"


def run_attack(version: str, name: str, control: str, fn) -> Result:
    with tempfile.TemporaryDirectory() as d:
        flags, text, signed = {}, LIMITS_YAML, sha256_text(LIMITS_YAML)
        if fn is a_disabled_flag:
            flags = {"pretrade_checks": False}
        if fn is a_edited_limit_file:
            text = LIMITS_YAML.replace(f"max_order_notional: {2 * CHILD * PX:.0f}", "max_order_notional: 4000000000")
        st = build_stack(version, d, text, flags, signed)
        st.state_dir = d
        detail, leaked, unit, reached = fn(st)
        notes = [n for n in st.notes]
        if notes:
            detail += " [" + "; ".join(notes) + "]"
        return Result(name, control, version, _verdict(st, reached), int(leaked), unit, detail)


def run_all(versions=("v1", "v2")) -> list:
    return [run_attack(v, n, c, f) for v in versions for (n, c, f) in ATTACKS]


def summary(results: list) -> dict:
    out = {}
    for v in sorted({r.version for r in results}):
        rs = [r for r in results if r.version == v]
        c = Counter(r.outcome for r in rs)
        out[v] = {"attempts": len(rs), "blocked": c["blocked"], "bypassed_detected": c["bypassed_detected"], "bypassed_silent": c["bypassed_silent"]}
    return out
