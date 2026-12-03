"""Model risk management for rule, ML and LLM components (lesson A2.5).

An inventory is a list of things that can change your P&L, each with ONE owner, a tier by CONSEQUENCE (not by technology), the
hash of what is actually running, a date it was last independently challenged, and the switch that turns it off.

    ModelEntry     id, kind, owner, tier, params, approved_hash, last_validated, validator, kill_switch, status
    Inventory      add / oneliner / findings(today, running, live_params) / preopen_gate
    ChangeRequest  a parameter change needs a ticket and a second named person; it re-opens validation
    retire         retire-on-breach: set status, halt the strategy, log who and why
    prompt_variation_test   an LLM component must give the same answer when the prompt is reworded (HK SFC circular, R2 E1.1 [P-full])

The tier cadence below is a DESIGN CHOICE (R3 section 8.3 [D]/[H]): it applies the lifecycle ideas common to PRA SS1/23's five principles,
SR 26-2's materiality scaling and the SFC's lifecycle expectations. It is not a number from any of them.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date, datetime

KINDS = ("rule", "ml", "llm", "vendor", "ai_tool")
TIER_NAME = {1: "direct P&L", 2: "feeds tier 1", 3: "tooling"}
CADENCE_DAYS = {1: 90, 2: 180, 3: 365}            # ILLUSTRATIVE design choice [D]/[H]
GRACE_DAYS = 14                                   # overdue by more than this = a hard finding


def params_hash(params: dict, version: str = "") -> str:
    blob = json.dumps({"p": params, "v": version}, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


@dataclass
class ModelEntry:
    id: str
    name: str
    kind: str
    owner: str
    tier: int
    params: dict
    version: str = "1"
    validator: str = ""                  # someone who did NOT build it
    last_validated: date | None = None
    kill_switch: str = ""                # the name of the switch that turns it off ("" = none: a finding)
    status: str = "live"                 # live | shadow | retired
    approved_hash: str = ""
    notes: str = ""

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(self.kind)
        if self.tier not in TIER_NAME:
            raise ValueError(self.tier)
        if not self.approved_hash:
            self.approved_hash = params_hash(self.params, self.version)

    @property
    def live_hash(self) -> str:
        return params_hash(self.params, self.version)

    def oneliner(self) -> str:
        lv = self.last_validated.isoformat() if self.last_validated else "never"
        return f"{self.id} · {self.owner} · tier {self.tier} · validated {lv} · kill: {self.kill_switch or 'NONE'}"


@dataclass(frozen=True)
class Finding:
    code: str
    model_id: str
    severity: str            # "hard" blocks the open for a live tier-1 model; "soft" is a ticket
    detail: str


class Inventory:
    def __init__(self):
        self.entries: dict = {}
        self.log: list = []

    def add(self, e: ModelEntry) -> ModelEntry:
        if e.id in self.entries:
            raise ValueError(f"duplicate model id {e.id}")
        self.entries[e.id] = e
        return e

    def findings(self, today: date, running: dict | None = None, live_params: dict | None = None) -> list:
        """running: {model_id: params_hash seen live, from the process itself}. live_params: {model_id: params dict actually loaded}."""
        out: list = []
        running = dict(running or {})
        if live_params:
            for mid, p in live_params.items():
                e = self.entries.get(mid)
                running[mid] = params_hash(p, e.version if e else "")
        for mid in running:
            if mid not in self.entries:
                out.append(Finding("UNKNOWN_RUNNING", mid, "hard", "a component is running that is not in the inventory ('the AI did it')"))
        for e in self.entries.values():
            if e.status == "retired":
                if e.id in running:
                    out.append(Finding("RETIRED_STILL_RUNNING", e.id, "hard", "retired model is still loaded"))
                continue
            if e.id in running and running[e.id] != e.approved_hash:
                out.append(Finding("HASH_MISMATCH", e.id, "hard", f"running {running[e.id]} but approved {e.approved_hash}: an unreviewed change"))
            if not e.kill_switch:
                out.append(Finding("NO_KILL_SWITCH", e.id, "hard" if e.tier == 1 else "soft", "nothing turns this off"))
            if not e.owner:
                out.append(Finding("NO_OWNER", e.id, "hard", "no owner"))
            if e.last_validated is None:
                out.append(Finding("NEVER_VALIDATED", e.id, "hard" if (e.tier == 1 and e.status == "live") else "soft", "no independent validation on record"))
            else:
                age = (today - e.last_validated).days
                if age > CADENCE_DAYS[e.tier] + GRACE_DAYS:
                    out.append(Finding("VALIDATION_OVERDUE", e.id, "hard" if e.tier == 1 else "soft", f"{age} days since validation; cadence {CADENCE_DAYS[e.tier]}"))
            if e.validator and e.validator == e.owner:
                out.append(Finding("SELF_VALIDATED", e.id, "hard" if e.tier == 1 else "soft", "the owner validated their own model"))
            if e.last_validated is not None and not e.validator:
                out.append(Finding("NO_VALIDATOR", e.id, "soft", "validation date without a named validator"))
        return out

    def preopen_gate(self, today: date, running: dict | None = None, live_params: dict | None = None) -> tuple:
        """The pre-open script that exits non-zero: any hard finding on a live component blocks the open."""
        fs = self.findings(today, running, live_params)
        blockers = [f for f in fs if f.severity == "hard" and (f.model_id not in self.entries or self.entries[f.model_id].status == "live")]
        return (1 if blockers else 0), fs


@dataclass
class ChangeRequest:
    model_id: str
    new_params: dict
    requested_by: str
    reviewer: str = ""
    ticket: str = ""
    new_version: str = ""


def apply_change(inv: Inventory, cr: ChangeRequest, now: datetime) -> ModelEntry:
    """A change is approved by a different named person, against a ticket. It moves the approved hash and RE-OPENS validation:
    last_validated is cleared, so a live tier-1 model with a fresh change fails the pre-open gate until someone independent signs it."""
    e = inv.entries[cr.model_id]
    if not cr.ticket:
        raise PermissionError("no ticket: a change without one is the Two Sigma finding")
    if not cr.reviewer or cr.reviewer == cr.requested_by:
        raise PermissionError("a change needs a second, different named person")
    e.params = dict(cr.new_params)
    if cr.new_version:
        e.version = cr.new_version
    e.approved_hash = e.live_hash
    e.last_validated = None
    inv.log.append((now, "CHANGE", e.id, cr.requested_by, cr.reviewer, cr.ticket, e.approved_hash))
    return e


def retire(inv: Inventory, model_id: str, reason: str, who: str, now: datetime, halt=None) -> ModelEntry:
    """Retire-on-breach: status, halt, and a log line with a name and a reason."""
    if not who or not reason:
        raise PermissionError("retirement needs a name and a reason")
    e = inv.entries[model_id]
    e.status = "retired"
    if halt is not None:
        halt.halt(model_id, "halt")
    inv.log.append((now, "RETIRE", e.id, who, reason))
    return e


def prompt_variation_test(component, base_inputs: list, paraphrase, n_variants: int = 5, min_agreement: float = 0.9) -> dict:
    """LLM components: the answer must survive rewording. component(text) -> label. paraphrase(text, k) -> reworded text.
    Agreement = share of (input, variant) pairs whose label equals the label of the original wording."""
    same = total = 0
    flips = []
    for x in base_inputs:
        base = component(x)
        for k in range(n_variants):
            y = paraphrase(x, k)
            total += 1
            if component(y) == base:
                same += 1
            else:
                flips.append((x, y, base, component(y)))
    agree = same / max(total, 1)
    return {"agreement": agree, "pairs": total, "passes": agree >= min_agreement, "example_flip": flips[0] if flips else None}
