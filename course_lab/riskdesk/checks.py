"""Pre-trade checks for the desk's RiskGate (lesson A2.1). Every check is a plug-in: (intent, ctx) -> Breach | None.

desk.RiskGate is read-only here. We extend it through plug-ins and one subclass (HardenedGate), never by editing desk/.

What each check sees, and what it is blind to (the whole point of the Knight replay):
    max_order_*          one order at a time            blind to many small orders
    MessageRate          attempts per second            bounds a flood, says nothing about intent
    NotionalPerWindow    approved notional per minute   bounds the SPEED of a runaway, never stops it
    PositionLimits       what you have AUTHORISED       stops each name at its cap and the book at its gross cap
    DuplicateOrder       identical orders in a window   stops a repeat, until the repeat changes by one share
    ParentBudget         orders sent vs intended        stops the leak at 1.0x the intent, by construction
    DeployParity         which build sent the order     stops a stale server on its first order
    Heartbeat            a lease renewed by a supervisor  fails closed when whoever renews it stops

Honest limit (same as desk/risk.py): Python cannot make a bypass impossible. The bar is "impossible or loudly audited".
Module A2.6 attacks this code and records what got through.
"""
from __future__ import annotations

import dataclasses
import hashlib
import hmac
import json
import os
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import datetime

from . import _paths  # noqa: F401
from desk import Approved, Breach, GateContext, KillSwitch, Refused, RiskGate, Router, Side  # noqa: E402


@dataclass
class NodeContext(GateContext):
    """GateContext plus WHO sent the order: the server name and the build hash it runs (Knight: one of eight servers)."""
    node: str = ""
    build: str = ""
    adv: dict | None = None             # symbol -> average daily volume in SHARES (for the participation cap)


def price_of(i, ctx) -> float | None:
    return i.ref_price or ctx.marks.get(i.symbol)


def parent_key(i) -> tuple:
    """All children of one decision share (strategy, symbol, side, decision_ts); only slice_no differs (desk.client_order_id)."""
    return (i.strategy, i.symbol, i.side.value, i.decision_ts)


class StatefulCheck:
    name = "check"

    def on_decision(self, intent, result, ctx) -> None:      # called by HardenedGate after every decision
        return None


# ------------------------------------------------------------------------------------------------ rates and sizes
class MessageRate(StatefulCheck):
    """Order attempts per window, refused ones included: a flood keeps the window full, so the block holds while it lasts."""
    name = "MSG_RATE"

    def __init__(self, max_per_window: int, window_s: float = 1.0, key=None):
        """key: ctx -> bucket. None = one global counter (a flood from one server then starves everyone). Per-node keeps the damage local."""
        self.max, self.window_s, self.key, self.qs = max_per_window, window_s, key, defaultdict(deque)

    def __call__(self, i, ctx):
        t = ctx.now
        q = self.qs[self.key(ctx) if self.key else None]
        q.append(t)
        while q and (t - q[0]).total_seconds() > self.window_s:
            q.popleft()
        return Breach(self.name, f"{len(q)} orders in {self.window_s:g}s > {self.max}") if len(q) > self.max else None


class NotionalPerWindow(StatefulCheck):
    """Approved notional in a sliding window (default 60 s). It limits the speed of a leak. It does not end one."""
    name = "MAX_NOTIONAL_PER_MIN"

    def __init__(self, limit: float, window_s: float = 60.0):
        self.limit, self.window_s, self.q, self.total = limit, window_s, deque(), 0.0

    def _prune(self, t):
        while self.q and (t - self.q[0][0]).total_seconds() > self.window_s:
            self.total -= self.q.popleft()[1]

    def __call__(self, i, ctx):
        px = price_of(i, ctx)
        if px is None:
            return Breach("NO_PRICE", f"no reference price for {i.symbol}")
        self._prune(ctx.now)
        add = i.qty * px
        return Breach(self.name, f"{self.total + add:,.0f} in {self.window_s:g}s > {self.limit:,.0f}") if self.total + add > self.limit else None

    def on_decision(self, i, res, ctx):
        if isinstance(res, Approved):
            px = price_of(i, ctx) or 0.0
            self.q.append((ctx.now, i.qty * px))
            self.total += i.qty * px


class DuplicateOrder(StatefulCheck):
    """The same economic order (strategy, symbol, side, qty, type, limit) more than `max_repeats` times in `window_s`."""
    name = "DUPLICATE_ORDER"

    def __init__(self, max_repeats: int = 1, window_s: float = 10.0):
        self.max, self.window_s, self.seen = max_repeats, window_s, defaultdict(deque)

    def __call__(self, i, ctx):
        key = (i.strategy, i.symbol, i.side.value, i.qty, i.otype.value, i.limit)
        q = self.seen[key]
        q.append(ctx.now)
        while q and (ctx.now - q[0]).total_seconds() > self.window_s:
            q.popleft()
        return Breach(self.name, f"{len(q)} identical orders in {self.window_s:g}s (limit {self.max})") if len(q) > self.max else None


class ParticipationCap(StatefulCheck):
    """Shares authorised today in a symbol, as a share of its average daily volume. The SEC order says Knight's executions were over 20% of
    volume in 75 stocks (F005); a cap on your OWN share of the day's volume stops that however many small orders it takes."""
    name = "PARTICIPATION_CAP"

    def __init__(self, max_pct_adv: float):
        self.max_pct, self.today = max_pct_adv, Counter()

    def __call__(self, i, ctx):
        adv = (getattr(ctx, "adv", None) or {}).get(i.symbol)
        if not adv:
            return Breach("NO_ADV", f"no volume reference for {i.symbol}")                       # fail closed: unknown liquidity does not trade
        used = self.today[i.symbol] + i.qty
        return Breach(self.name, f"{i.symbol}: {used:,} shares = {used / adv:.1%} of ADV > {self.max_pct:.0%}") if used > self.max_pct * adv else None

    def on_decision(self, i, res, ctx):
        if isinstance(res, Approved):
            self.today[i.symbol] += i.qty


# ------------------------------------------------------------------------------------------------ exposure
class ExposureLedger:
    """What the gate has AUTHORISED, per symbol, in signed shares: positions as if every approved order fills.
    Fills arrive late; a runaway does not wait for them. resync() re-bases on the OMS (positions + working orders)."""

    def __init__(self, positions: dict | None = None, marks=None):
        self.committed: dict = dict(positions or {})
        self.gross = sum(abs(q) * (marks.get(s) or 0.0) for s, q in self.committed.items()) if marks is not None else 0.0

    def after(self, i) -> int:
        return self.committed.get(i.symbol, 0) + i.side.sign * i.qty

    def add(self, i, px: float) -> None:
        old = self.committed.get(i.symbol, 0)
        new = old + i.side.sign * i.qty
        self.committed[i.symbol] = new
        self.gross += (abs(new) - abs(old)) * px

    def resync(self, oms, marks) -> None:
        syms = set(oms.positions) | {o.symbol for o in oms.open_orders()}
        self.committed = {s: oms.positions.get(s, 0) + oms.working_net(s) for s in syms}
        self.gross = sum(abs(q) * (marks.get(s) or 0.0) for s, q in self.committed.items())


class PositionLimits(StatefulCheck):
    """Per-name and gross caps on AUTHORISED exposure. Orders that shrink exposure always pass (you must be able to get out)."""
    name = "POSITION_LIMIT"

    def __init__(self, ledger: ExposureLedger, name_notional: float, gross_notional: float):
        self.ledger, self.name_limit, self.gross_limit = ledger, name_notional, gross_notional

    def __call__(self, i, ctx):
        px = price_of(i, ctx)
        if px is None:
            return Breach("NO_PRICE", f"no reference price for {i.symbol}")
        old = self.ledger.committed.get(i.symbol, 0)
        new = self.ledger.after(i)
        if abs(new) <= abs(old):
            return None
        if abs(new) * px > self.name_limit:
            return Breach("NAME_LIMIT", f"{i.symbol} {abs(new) * px:,.0f} > {self.name_limit:,.0f}")
        gross_after = self.ledger.gross + (abs(new) - abs(old)) * px
        if gross_after > self.gross_limit:
            return Breach("GROSS_LIMIT", f"gross {gross_after:,.0f} > {self.gross_limit:,.0f}")
        return None

    def on_decision(self, i, res, ctx):
        if isinstance(res, Approved):
            self.ledger.add(i, price_of(i, ctx) or 0.0)


class ParentBudget(StatefulCheck):
    """Orders sent vs intended. The signal layer registers each parent's intended quantity; children may not exceed it.
    No registered parent, no order. This is the control that counts, because it compares what you SENT with what you MEANT."""
    name = "PARENT_BUDGET"

    def __init__(self, tolerance: float = 0.0, max_parent_notional: float | None = None, key: bytes | None = None):
        """key: if set, an intent is accepted only with a token signed by the portfolio service that holds the key (A2.6 patch:
        a ceiling bounds the lie, a signature removes the liar)."""
        self.tol, self.max_parent_notional, self.key = tolerance, max_parent_notional, key
        self.intended: dict = {}
        self.sent: Counter = Counter()
        self.registrations: list = []          # (who, parent, qty): an inflated intent leaves a name behind

    @staticmethod
    def sign(key: bytes, strategy, symbol, side, decision_ts, qty: int) -> str:
        msg = f"{strategy}|{symbol}|{Side(side).value}|{decision_ts.isoformat()}|{int(qty)}".encode()
        return hmac.new(key, msg, hashlib.sha256).hexdigest()

    def register(self, strategy, symbol, side, decision_ts, qty: int, px: float | None = None, who: str = "signal", token: str | None = None) -> None:
        key = (strategy, symbol, Side(side).value, decision_ts)
        if self.key is not None and not (token and hmac.compare_digest(token, self.sign(self.key, strategy, symbol, side, decision_ts, qty))):
            raise PermissionError("intent is not signed by the portfolio service")
        if self.max_parent_notional is not None and px is not None and qty * px > self.max_parent_notional:
            raise ValueError(f"intent {qty} x {px:.2f} exceeds the hard ceiling {self.max_parent_notional:,.0f}")
        self.intended[key] = int(qty)
        self.registrations.append((who, key, int(qty)))

    def __call__(self, i, ctx):
        key = parent_key(i)
        if key not in self.intended:
            return Breach("UNKNOWN_PARENT", f"no registered intent for {i.symbol} {i.side.value}")
        cap = self.intended[key] * (1 + self.tol)
        if self.sent[key] + i.qty > cap + 1e-9:
            return Breach("EXCEEDS_INTENT", f"sent {self.sent[key] + i.qty} > intended {self.intended[key]}")
        return None

    def on_decision(self, i, res, ctx):
        if isinstance(res, Approved):
            self.sent[parent_key(i)] += i.qty


class DeployParity(StatefulCheck):
    """The Knight check: refuse orders from any node whose build hash is not the released one. Costs one string compare."""
    name = "BUILD_MISMATCH"

    def __init__(self, released_build: str):
        self.released = released_build

    def __call__(self, i, ctx):
        build = getattr(ctx, "build", "")
        return None if build == self.released else Breach(self.name, f"node {getattr(ctx, 'node', '?')} runs build '{build or 'unknown'}', released is '{self.released}'")


class StrategyHalt(StatefulCheck):
    """Strategy kill (A2.2): one strategy stops, the book and the other strategies carry on. reduce_only lets it shrink."""
    name = "STRATEGY_HALTED"

    def __init__(self):
        self.halted: dict = {}                  # strategy -> mode ("halt" | "reduce_only")

    def halt(self, strategy: str, mode: str = "halt") -> None:
        self.halted[strategy] = mode

    def release(self, strategy: str) -> None:
        self.halted.pop(strategy, None)

    def __call__(self, i, ctx):
        mode = self.halted.get(i.strategy)
        if mode is None:
            return None
        pos = ctx.positions.get(i.symbol, 0)
        reduces = (i.side is Side.SELL and pos > 0 and i.qty <= pos) or (i.side is Side.BUY and pos < 0 and i.qty <= -pos)
        return None if (mode == "reduce_only" and reduces) else Breach(self.name, f"{i.strategy} is {mode}")


class NodeQuarantine(StatefulCheck):
    """Kill with a SCOPE: stop the server that misbehaves, not the whole desk. HardenedGate fills it from its escalator."""
    name = "NODE_QUARANTINED"

    def __init__(self):
        self.nodes: dict = {}                    # node -> (when, reason)

    def quarantine(self, node: str, now: datetime, reason: str) -> None:
        self.nodes.setdefault(node, (now, reason))

    def release(self, node: str, who: str) -> None:
        if not who:
            raise PermissionError("a quarantine is lifted by a named person")
        self.nodes.pop(node, None)

    def __call__(self, i, ctx):
        node = getattr(ctx, "node", "")
        return Breach(self.name, f"{node}: {self.nodes[node][1]}") if node in self.nodes else None


# ------------------------------------------------------------------------------------------------ heartbeat and kill
class Heartbeat(StatefulCheck):
    """A lease. Orders are allowed only while it is fresh. FAIL-CLOSED: no beat yet, or a stale beat, means no orders.
    key=None: anyone can beat (v1, what you write first). key=bytes: only a supervisor holding the key can (A2.6 patch)."""
    name = "HEARTBEAT_LOST"

    def __init__(self, timeout_s: float, key: bytes | None = None):
        self.timeout_s, self.key, self.last, self.who = timeout_s, key, None, ""

    @staticmethod
    def token(key: bytes, who: str, now: datetime) -> str:
        return hmac.new(key, f"{who}|{now.isoformat()}".encode(), hashlib.sha256).hexdigest()

    def beat(self, now: datetime, who: str, token: str | None = None) -> bool:
        if self.key is not None and not (token and hmac.compare_digest(token, self.token(self.key, who, now))):
            return False
        self.last, self.who = now, who
        return True

    def __call__(self, i, ctx):
        if self.last is None:
            return Breach(self.name, "no heartbeat yet")
        age = (ctx.now - self.last).total_seconds()
        return Breach(self.name, f"last beat {age:.1f}s ago by {self.who} (timeout {self.timeout_s:g}s)") if age > self.timeout_s else None


class PersistentKillSwitch(KillSwitch):
    """desk.KillSwitch keeps its state in memory, so a restart (kill -9 at 10:31, lesson A1.6) forgets it was engaged.
    This one writes its state to disk before it returns, and fails closed if the file cannot be read."""

    def __init__(self, path: str):
        super().__init__()
        self.path = path
        if os.path.exists(path):
            try:
                with open(path) as f:
                    s = json.load(f)
                self.engaged, self.mode, self.reason, self.who = bool(s["engaged"]), s["mode"], s["reason"], s["who"]
            except Exception as e:                      # noqa: BLE001 - unreadable state is treated as engaged
                self.engaged, self.mode, self.reason, self.who = True, "halt", f"kill state unreadable ({type(e).__name__})", "system"

    def _save(self) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"engaged": self.engaged, "mode": self.mode, "reason": self.reason, "who": self.who}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    def engage(self, reason, who, now, mode="halt"):
        super().engage(reason, who, now, mode)
        self._save()

    def release(self, who, now):
        if not who or who in ("auto", "system"):
            raise PermissionError("a kill switch is released by a named person")
        super().release(who, now)
        self._save()


# ------------------------------------------------------------------------------------------------ the gate
class _FailClosed:
    """A check that raises is a REFUSAL, not a pass (the Knight lesson in one line: unknown state does not trade)."""

    def __init__(self, inner):
        self.inner = inner
        self.name = getattr(inner, "name", getattr(inner, "__name__", type(inner).__name__))

    def __call__(self, i, ctx):
        try:
            return self.inner(i, ctx)
        except Exception as e:                           # noqa: BLE001
            return Breach("CHECK_ERROR", f"{self.name}: {type(e).__name__}: {e}")

    def on_decision(self, i, res, ctx):
        hook = getattr(self.inner, "on_decision", None)
        if hook is not None:
            hook(i, res, ctx)


class HardenedGate(RiskGate):
    """desk.RiskGate plus: stateful checks (on_decision), fail-closed wrapping, an escalator that engages the kill switch
    after a burst of hard refusals, and a record of every approval it issued (SignedRouter checks it)."""

    def __init__(self, checks=(), kill=None, escalate: tuple | None = None, server_clock=None, skew_tol_s: float = 2.0):
        """escalate = (n_refusals, window_s, scope) with scope "kill" (halt the whole gate) or "node" (quarantine the sender).
        server_clock: a callable returning the GATE'S OWN time. If given, the time an order claims is never trusted (A2.6 patch)."""
        super().__init__([], kill)
        self.server_clock, self.skew_tol_s = server_clock, skew_tol_s
        for c in checks:
            self.add(c)
        self.escalate = escalate
        self.quarantine = NodeQuarantine()
        if escalate and len(escalate) > 2 and escalate[2] == "node":
            self.add(self.quarantine)
        self._refusals: dict = defaultdict(deque)
        self.issued: dict = {}
        self.counters: Counter = Counter()
        self.first_refusal: dict = {}                    # code -> first datetime it fired

    def add(self, check):
        self.checks.append(_FailClosed(check))
        return self

    def approve(self, intent, ctx):
        if self.server_clock is not None:
            real = self.server_clock()
            if abs((ctx.now - real).total_seconds()) > self.skew_tol_s:
                self.audit.append((real, intent.cl_ord_id, "REFUSED", ("CLOCK_SKEW",)))
                self.counters["refused"] += 1
                self.counters["CLOCK_SKEW"] += 1
                return Refused(intent, (Breach("CLOCK_SKEW", f"order claims {ctx.now.isoformat()}, gate clock says {real.isoformat()}"),))
            ctx = dataclasses.replace(ctx, now=real)
        res = super().approve(intent, ctx)
        for c in self.checks:
            c.on_decision(intent, res, ctx)
        if isinstance(res, Approved):
            self.issued[id(res)] = res
            self.counters["approved"] += 1
        else:
            self.counters["refused"] += 1
            for code in res.codes:
                self.counters[code] += 1
                self.first_refusal.setdefault(code, ctx.now)
            real = [c for c in res.codes if c not in ("NODE_QUARANTINED", "KILL_SWITCH")]
            if self.escalate and real and not self.kill.engaged:
                n, w = self.escalate[0], self.escalate[1]
                scope = self.escalate[2] if len(self.escalate) > 2 else "kill"
                bucket = getattr(ctx, "node", "") if scope == "node" else ""
                q = self._refusals[bucket]
                q.append(ctx.now)
                while q and (ctx.now - q[0]).total_seconds() > w:
                    q.popleft()
                if len(q) >= n:
                    if scope == "node":
                        if bucket not in self.quarantine.nodes:
                            self.quarantine.quarantine(bucket, ctx.now, f"{len(q)} refusals in {w:g}s")
                            self.counters["escalated_to_quarantine"] += 1
                    else:
                        self.kill.engage(f"{len(q)} refusals in {w:g}s", "auto:escalator", ctx.now, "halt")
                        self.counters["escalated_to_kill"] += 1
        return res


class SignedRouter(Router):
    """desk.Router accepts any Approved carrying the module's private seal, and the seal can be imported. This router also
    insists the approval was issued by THIS gate instance (A2.6 patch for 'forge an Approved')."""

    def __init__(self, broker, oms, gate: HardenedGate, **kw):
        super().__init__(broker, oms, **kw)
        self.gate = gate

    def send(self, approved):
        if self.gate.issued.get(id(approved)) is not approved:
            raise PermissionError("approval was not issued by this gate instance")
        return super().send(approved)
