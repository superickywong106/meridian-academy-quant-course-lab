"""Orders: intents, broker messages, the order state machine and the OMS that applies them.

The design rule (lesson A1.2): an order's state is a FUNCTION OF THE FACTS the broker has told us, not of the order the
messages arrived in. So:
  * a fill is a fact keyed by exec_id: applied once, however many times it is delivered;
  * a fill that arrives before the acknowledgement is fine (the ack is implied);
  * a cancel that races a fill loses to the fill: fills are facts, and we never drop one;
  * anything odd is recorded in `anomalies`, never swallowed.
Positions and cash are derived from the unique fills, so the position invariant holds under any duplication/reordering.

States:  NEW -> ACKNOWLEDGED -> PARTIALLY_FILLED -> FILLED      (terminal)
         NEW/ACKNOWLEDGED/PARTIALLY_FILLED -> CANCELLED         (terminal; fills before the cancel stay)
         NEW -> REJECTED                                         (terminal)
A client order ID is a hash of the DECISION (strategy, symbol, decision time, side, slice), where "decision time" is a
business timestamp (the close that triggered the decision), never now(). A retry then produces the same ID.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Iterable

from .clock import UTC, aware


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"

    @property
    def sign(self) -> int:
        return 1 if self is Side.BUY else -1


class OType(str, Enum):
    MKT = "MKT"
    LMT = "LMT"


class OrderState(str, Enum):
    NEW = "NEW"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


TERMINAL = frozenset({OrderState.FILLED, OrderState.CANCELLED, OrderState.REJECTED})


class IdConflict(ValueError):
    """The same client order ID was asked for with different terms: a bug, never a retry."""


def client_order_id(strategy: str, symbol: str, decision_ts: datetime, side: Side | str, slice_no: int = 0) -> str:
    """hash(strategy, symbol, decision time, side[, slice]). Same decision -> same ID, so a retry cannot create a second order."""
    key = "|".join([strategy, symbol, aware(decision_ts).astimezone(UTC).strftime("%Y%m%dT%H%M%SZ"), Side(side).value, str(slice_no)])
    return hashlib.sha256(key.encode()).hexdigest()[:20]


@dataclass(frozen=True)
class OrderIntent:
    strategy: str
    symbol: str
    side: Side
    qty: int
    decision_ts: datetime
    otype: OType = OType.MKT
    limit: float | None = None
    tif: str = "DAY"
    slice_no: int = 0
    ref_price: float | None = None      # the price the sizing used; the risk gate compares it with the market

    def __post_init__(self):
        if int(self.qty) != self.qty or self.qty <= 0:
            raise ValueError(f"order quantity must be a positive whole number, got {self.qty!r}")
        object.__setattr__(self, "qty", int(self.qty))
        aware(self.decision_ts)

    @property
    def cl_ord_id(self) -> str:
        return client_order_id(self.strategy, self.symbol, self.decision_ts, self.side, self.slice_no)


@dataclass(frozen=True)
class WireOrder:
    """What actually crosses the wire to the broker."""
    cl_ord_id: str
    symbol: str
    side: Side
    qty: int
    otype: OType = OType.MKT
    limit: float | None = None
    tif: str = "DAY"

    @classmethod
    def from_intent(cls, i: OrderIntent) -> "WireOrder":
        return cls(i.cl_ord_id, i.symbol, i.side, i.qty, i.otype, i.limit, i.tif)


class MsgKind(str, Enum):
    ACK = "ACK"
    FILL = "FILL"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    CANCEL_REJECTED = "CANCEL_REJECTED"
    REPLACED = "REPLACED"
    CORP_ACTION = "CORP_ACTION"        # the broker removed a position (a delisting settled in cash)


@dataclass(frozen=True)
class BrokerMsg:
    kind: MsgKind
    seq: int                            # broker session sequence number; 0 = this broker does not number its messages
    ts: datetime                        # broker (exchange) time of the event
    cl_ord_id: str = ""
    broker_order_id: str = ""
    exec_id: str = ""
    symbol: str = ""
    side: str = ""
    qty: int = 0
    price: float = 0.0
    reason: str = ""

    def to_json(self) -> str:
        d = asdict(self)
        d["kind"] = self.kind.value
        d["ts"] = self.ts.isoformat()
        return json.dumps(d, sort_keys=True)

    @classmethod
    def from_json(cls, line: str) -> "BrokerMsg":
        d = json.loads(line)
        d["kind"] = MsgKind(d["kind"])
        d["ts"] = datetime.fromisoformat(d["ts"])
        return cls(**d)


@dataclass(frozen=True)
class Fill:
    exec_id: str
    qty: int
    price: float
    ts: datetime


@dataclass
class Order:
    cl_ord_id: str
    symbol: str
    side: Side
    qty: int
    otype: OType = OType.MKT
    limit: float | None = None
    intent: OrderIntent | None = None
    origin: str = "local"                           # "local" | "broker" (an order we never sent: adopted from a fill/snapshot)
    broker_order_id: str = ""
    acked: bool = False
    implied_ack: bool = False
    cancel_requested: bool = False
    cancel_confirmed: bool = False
    rejected: bool = False
    reject_reason: str = ""
    pending_send: bool = False                      # a send failed; retry with the SAME id
    fills: dict = field(default_factory=dict)
    anomalies: list = field(default_factory=list)
    last_replace_seq: int = -1
    adopted_cum: int = 0                            # shares already filled when this order was adopted from a broker snapshot

    @property
    def cum_qty(self) -> int:
        return self.adopted_cum + sum(f.qty for f in self.fills.values())

    @property
    def leaves_qty(self) -> int:
        return 0 if self.state in TERMINAL else max(self.qty - self.cum_qty, 0)

    @property
    def avg_px(self) -> float:
        c = sum(f.qty for f in self.fills.values())
        return sum(f.qty * f.price for f in self.fills.values()) / c if c else 0.0

    @property
    def state(self) -> OrderState:
        c = self.cum_qty
        if self.qty > 0 and c >= self.qty:
            return OrderState.FILLED
        if self.rejected and c == 0:
            return OrderState.REJECTED
        if self.cancel_confirmed:
            return OrderState.CANCELLED
        if c > 0:
            return OrderState.PARTIALLY_FILLED
        if self.acked:
            return OrderState.ACKNOWLEDGED
        return OrderState.NEW

    @property
    def signed_leaves(self) -> int:
        return self.side.sign * self.leaves_qty


class MessageTape:
    """Append-only raw-message tape: every broker message is stored BEFORE it is parsed (desk trick, lesson A1.4)."""

    def __init__(self, path: str | None = None):
        self.path, self.lines = path, []
        self._fh = open(path, "a", encoding="utf-8") if path else None

    def append(self, line: str) -> None:
        self.lines.append(line)
        if self._fh:
            self._fh.write(line + "\n")
            self._fh.flush()

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None


@dataclass(frozen=True)
class Adjustment:
    what: str
    symbol: str
    ours: float
    theirs: float
    reason: str


class OMS:
    """Order management: the internal book. Applies broker messages idempotently; derives positions and cash from fills.

    dedupe=False exists only for the chaos lab's counterfactual ("what if the state machine did not dedupe?")."""

    def __init__(self, cash: float = 0.0, tape: MessageTape | None = None, dedupe: bool = True):
        self.orders: dict = {}
        self.positions: dict = {}
        self.cash = float(cash)
        self.tape, self.dedupe = tape, dedupe
        self.anomalies: list = []
        self.adjustments: list = []
        self.counters: Counter = Counter()
        self._seen_exec: set = set()
        self._contig, self._ahead, self._max_seq = 0, set(), 0
        self._watermark = 0              # messages with seq <= this are already reflected in an adopted broker snapshot

    # ---------------------------------------------------------------- registration (idempotent)
    def register(self, intent: OrderIntent) -> Order:
        existing = self.orders.get(intent.cl_ord_id)
        if existing is not None:
            asked = existing.intent
            if existing.symbol != intent.symbol or existing.side != intent.side or (asked is not None and asked.qty != intent.qty):
                raise IdConflict(f"client order id {intent.cl_ord_id} already used for a different order")
            self.counters["register_duplicate"] += 1
            return existing
        o = Order(intent.cl_ord_id, intent.symbol, intent.side, intent.qty, intent.otype, intent.limit, intent)
        self.orders[o.cl_ord_id] = o
        return o

    # ---------------------------------------------------------------- inbound
    def on_message(self, msg: BrokerMsg) -> list:
        return self.on_raw(msg.to_json())

    def on_raw(self, line: str) -> list:
        if self.tape is not None:
            self.tape.append(line)                       # raw first: parsing may fail, the tape must not
        try:
            msg = BrokerMsg.from_json(line)
        except Exception as e:                           # noqa: BLE001 - the raw line is safe on the tape; report and go on
            self._anomaly("UNPARSEABLE", f"{type(e).__name__}: {line[:80]}")
            return ["UNPARSEABLE"]
        return self.apply(msg)

    def _anomaly(self, code: str, text: str = "", order: Order | None = None) -> None:
        self.counters["anomaly_" + code] += 1
        self.anomalies.append((code, text))
        if order is not None:
            order.anomalies.append(code)

    def _note_seq(self, seq: int) -> bool:
        """Track sequence numbers. Returns False if this seq was already seen (a pure re-delivery)."""
        if seq <= 0:
            return True
        if seq <= self._contig or seq in self._ahead:
            return False
        self._max_seq = max(self._max_seq, seq)
        if seq == self._contig + 1:
            self._contig += 1
            while self._contig + 1 in self._ahead:
                self._ahead.discard(self._contig + 1)
                self._contig += 1
        else:
            self._ahead.add(seq)
        return True

    def seq_gaps(self) -> list:
        """Sequence numbers we expected and never got. A gap is a lost message, found without waiting for reconciliation."""
        return [s for s in range(self._contig + 1, self._max_seq) if s not in self._ahead]

    def forgive_gaps(self) -> None:
        self._contig, self._ahead = self._max_seq, set()

    def apply(self, m: BrokerMsg) -> list:
        notes: list = []
        if m.seq and m.seq <= self._watermark:
            self.counters["before_watermark"] += 1
            return ["BEFORE_WATERMARK"]
        if self.dedupe and not self._note_seq(m.seq):
            self.counters["dup_seq"] += 1
            return ["DUP_SEQ"]
        if not self.dedupe:
            self._note_seq(m.seq)
        if self.dedupe and m.kind is MsgKind.FILL and m.exec_id in self._seen_exec:
            self.counters["dup_exec"] += 1       # an unsequenced re-delivery: caught by the exec id alone
            return ["DUP_EXEC"]
        if m.kind is MsgKind.CORP_ACTION:
            return self._corp_action(m)
        o = self.orders.get(m.cl_ord_id)
        if o is None:
            if m.kind is MsgKind.FILL:
                o = self._adopt(m)
                notes.append("ORPHAN_FILL")
            else:
                self._anomaly("UNKNOWN_ORDER", f"{m.kind.value} for {m.cl_ord_id or '(none)'}")
                return ["UNKNOWN_ORDER"]
        if m.broker_order_id and not o.broker_order_id:
            o.broker_order_id = m.broker_order_id
        o.pending_send = False                           # the broker has spoken about this order: it is not 'unsent' any more
        if m.kind is MsgKind.ACK:
            if o.state in TERMINAL or o.cum_qty > 0:
                notes.append("LATE_ACK")                 # the ack lost the race with a fill: harmless
            o.acked = True
        elif m.kind is MsgKind.FILL:
            notes += self._fill(o, m)
        elif m.kind is MsgKind.REJECTED:
            if m.reason == "DUP_CL_ORD_ID":
                # the broker already has this ID: our retry bounced. The live order must NOT flip to REJECTED.
                self.counters["dup_reject_ignored"] += 1
                notes.append("DUP_REJECT_IGNORED")
            else:
                if o.acked or o.cum_qty:
                    self._anomaly("REJECT_AFTER_ACK", m.reason, o)
                o.rejected, o.reject_reason = True, m.reason
        elif m.kind is MsgKind.CANCELLED:
            if o.state is OrderState.FILLED:
                self._anomaly("CANCEL_AFTER_FILLED", "", o)
            o.cancel_confirmed = True
        elif m.kind is MsgKind.CANCEL_REJECTED:
            o.cancel_requested = False
            notes.append("CANCEL_REJECTED")
        elif m.kind is MsgKind.REPLACED:
            if m.seq > o.last_replace_seq:
                o.qty, o.last_replace_seq = m.qty, m.seq
                if m.price:
                    o.limit = m.price
        return notes

    def _fill(self, o: Order, m: BrokerMsg) -> list:
        notes = []
        if self.dedupe:
            if m.exec_id in self._seen_exec:
                self.counters["dup_exec"] += 1
                return ["DUP_EXEC"]
            self._seen_exec.add(m.exec_id)
            key = m.exec_id
        else:
            key = f"{m.exec_id}~{len(o.fills)}"          # counterfactual: every delivery is a new fill
        if o.state in (OrderState.CANCELLED, OrderState.REJECTED):
            self._anomaly("FILL_AFTER_TERMINAL", o.state.value, o)
        if not o.acked:
            o.acked, o.implied_ack = True, True
            notes.append("FILL_BEFORE_ACK")
        o.fills[key] = Fill(m.exec_id, m.qty, m.price, m.ts)
        s = o.side.sign
        self.positions[o.symbol] = self.positions.get(o.symbol, 0) + s * m.qty
        self.cash -= s * m.qty * m.price
        if o.qty and o.cum_qty > o.qty:
            self._anomaly("OVERFILL", f"{o.cum_qty} > {o.qty}", o)
            notes.append("OVERFILL")
        return notes

    def _adopt(self, m: BrokerMsg) -> Order:
        cid = m.cl_ord_id or f"BROKER-{m.exec_id}"
        o = Order(cid, m.symbol, Side(m.side), m.qty, origin="broker", acked=True, implied_ack=True)
        self.orders[cid] = o
        self._anomaly("ORPHAN_FILL", f"{m.symbol} {m.side} {m.qty}", o)
        return o

    def _corp_action(self, m: BrokerMsg) -> list:
        if self.dedupe and m.exec_id in self._seen_exec:
            self.counters["dup_exec"] += 1
            return ["DUP_EXEC"]
        self._seen_exec.add(m.exec_id)
        ours = self.positions.pop(m.symbol, 0)
        if ours != m.qty:
            self._anomaly("CA_QTY_MISMATCH", f"{m.symbol} ours {ours} broker {m.qty}")
        self.cash += m.qty * m.price                    # the broker's quantity is the one that was cash-settled
        self.counters["corp_action"] += 1
        return ["CORP_ACTION"]

    # ---------------------------------------------------------------- views
    def position(self, symbol: str) -> int:
        return self.positions.get(symbol, 0)

    def open_orders(self) -> list:
        return [o for o in self.orders.values() if o.state not in TERMINAL and not o.pending_send]

    def working_net(self, symbol: str) -> int:
        # pending_send orders count as working: if the send timed out the broker may have them, and under-sending is the safe error
        return sum(o.signed_leaves for o in self.orders.values() if o.symbol == symbol)

    def digest(self) -> str:
        """A fingerprint of the book (positions, cash, every order's state and fills): two OMSes with the same digest agree."""
        blob = {"pos": sorted((k, v) for k, v in self.positions.items() if v), "cash": round(self.cash, 6),
                "orders": sorted((o.cl_ord_id, o.state.value, o.cum_qty, round(o.avg_px, 6)) for o in self.orders.values())}
        return hashlib.sha256(json.dumps(blob).encode()).hexdigest()[:12]

    # ---------------------------------------------------------------- broker-first recovery
    def adopt_broker_state(self, snap, reason: str) -> list:
        """The broker is the book of record. Overwrite positions and cash with its snapshot, and log every change.
        Orders we think are working but the broker no longer has are closed (and flagged)."""
        out = []
        for sym in sorted(set(self.positions) | set(snap.positions)):
            ours, theirs = self.positions.get(sym, 0), snap.positions.get(sym, 0)
            if ours != theirs:
                out.append(Adjustment("position", sym, ours, theirs, reason))
                if theirs:
                    self.positions[sym] = theirs
                else:
                    self.positions.pop(sym, None)
        if abs(self.cash - snap.cash) > max(0.01, 1e-9 * abs(snap.cash)):
            out.append(Adjustment("cash", "", self.cash, snap.cash, reason))
            self.cash = snap.cash
        for cid, o in self.orders.items():
            if o.state in TERMINAL or cid in snap.open_orders:
                continue
            o.cancel_confirmed, o.pending_send = True, False   # the broker has no such working order: it is dead (a DAY order never outlives its day)
            self._anomaly("UNKNOWN_AT_BROKER", cid, o)
        for cid, (sym, side, qty, cum) in snap.open_orders.items():
            if cid not in self.orders:
                self.orders[cid] = Order(cid, sym, Side(side), qty, origin="broker", acked=True, implied_ack=True, adopted_cum=cum)
                out.append(Adjustment("order", sym, 0, qty, reason))
        self.adjustments.extend(out)
        self._watermark = max(self._watermark, getattr(snap, "seq", 0))
        self._max_seq = max(self._max_seq, self._watermark)
        self.forgive_gaps()
        return out


def replay_tape(lines: Iterable[str], cash: float = 0.0, intents: Iterable[OrderIntent] = ()) -> OMS:
    """Rebuild an OMS from the raw tape. Register the intents first (the tape holds what the broker said, not what we asked)."""
    oms = OMS(cash)
    for i in intents:
        oms.register(i)
    for line in lines:
        oms.on_raw(line)
    return oms
