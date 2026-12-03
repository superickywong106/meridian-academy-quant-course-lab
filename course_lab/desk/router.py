"""The router: takes Approved orders from the risk gate, registers them in the OMS and sends them to the broker.

Retries are safe because the client order ID is the decision's hash: sending the same intent twice yields the same order.
`new_id_on_retry=True` is the BUG (a retry that mints a fresh ID), kept so the chaos lab can show who catches it.
"""
from __future__ import annotations

import dataclasses

from .orders import OMS, Order, OrderState, WireOrder
from .risk import _SEAL, Approved


class Router:
    def __init__(self, broker, oms: OMS, new_id_on_retry: bool = False, retry_on_timeout: bool = True):
        self.broker, self.oms, self.new_id_on_retry, self.retry_on_timeout = broker, oms, new_id_on_retry, retry_on_timeout
        self.sent = 0                 # wire sends that did not raise
        self.retries = 0
        self._sent_ids: set = set()
        self._in_retry = False

    def send(self, approved: Approved) -> Order:
        if not isinstance(approved, Approved):
            raise TypeError("Router.send takes an Approved order from RiskGate.approve(); there is no other path to the broker")
        approved.verify()
        order = self.oms.register(approved.intent)
        if order.state is not OrderState.NEW or (order.cl_ord_id in self._sent_ids and not order.pending_send):
            return order                                  # already sent (idempotent): do nothing
        return self._transmit(order)

    def _wire(self, order: Order) -> WireOrder:
        return WireOrder.from_intent(order.intent) if order.intent else WireOrder(order.cl_ord_id, order.symbol, order.side, order.qty)

    def _transmit(self, order: Order) -> Order:
        self._sent_ids.add(order.cl_ord_id)
        try:
            self.broker.submit(self._wire(order))
            order.pending_send = False
            self.sent += 1
        except TimeoutError:
            order.pending_send = True                     # the broker may or may not have it
            if self.retry_on_timeout:
                self._retry(order)                        # what every client library does: try again straight away
        except ConnectionError:
            order.pending_send = True                     # the session is down: retry with the SAME id after reconnect
        return order

    def _retry(self, order: Order) -> None:
        if self._in_retry:                                # one retry per failed send, never a loop
            return
        self._in_retry = True
        try:
            self._retry_once(order)
        finally:
            self._in_retry = False

    def _retry_once(self, order: Order) -> None:
        self.retries += 1
        if self.new_id_on_retry:                          # the bug: a fresh ID makes the retry a second, different order
            fresh = dataclasses.replace(order.intent, slice_no=order.intent.slice_no + 1000 + self.retries)
            order.pending_send = False
            self.send(Approved(fresh, (), _SEAL))
        else:
            self._transmit_once(order)                    # same ID: if the first send got through, the broker bounces this one

    def flush_pending(self) -> int:
        """Retry every order whose send failed. Same ID: if the broker did get it, its duplicate reject is ignored by the OMS."""
        n = 0
        for o in list(self.oms.orders.values()):
            if o.pending_send and o.intent is not None and o.state is OrderState.NEW:
                self._retry(o)
                n += 1
        return n

    def _transmit_once(self, order: Order) -> None:
        try:
            self.broker.submit(self._wire(order))
            order.pending_send = False
            self.sent += 1
        except (TimeoutError, ConnectionError):
            order.pending_send = True

    def cancel_all(self) -> int:
        n = 0
        for o in self.oms.open_orders():
            if not o.cancel_requested:
                o.cancel_requested = True
                try:
                    self.broker.cancel(o.cl_ord_id)
                    n += 1
                except ConnectionError:
                    o.cancel_requested = False
        return n
