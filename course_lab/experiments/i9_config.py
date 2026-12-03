"""I9.4: a typed, validated run configuration (pydantic v2) that wraps the factory's FactoryConfig. Imported by i9_repro.py, i9_observability.py and the I9.4 demos.

    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with pydantic==2.14.1 python course_lab/experiments/i9_config.py

Why a second config class when the factory already has a frozen dataclass? The dataclass checks what the HARNESS needs (cost_mult present and >= 0, an honest
execution rule, a known universe). A desk also needs what the MANDATE needs: no unknown keys (a typo'd key is silently ignored by a plain dict), no string
where a number belongs, sanity ranges that match the account (a gross cap of 20 is an extra zero, not a strategy), and a schema version so an old file
cannot be read by new code by accident. Validate ONCE, at the boundary where the file is read; inside the loop use the frozen object (R1: pydantic validation
costs time in tight loops).

The config hash is the sha256 of the canonical JSON (sorted keys, no spaces) of the whole validated object, so it changes if and only if some setting changes.
"""
from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

MANDATE_MAX_CAPITAL_USD = 10_000_000          # the mandate's size limit for THIS desk (illustrative); a 10x typo must not load
MANDATE_MAX_GROSS = 6.0


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)      # unknown key = error, immutable after load, no silent "1.0" -> 1.0


class Costs(_Strict):
    cost_mult: float = Field(ge=0, le=10)                  # NO default: a backtest that quietly assumes free trading is the oldest lie
    commission_bps: float = Field(default=0.0, ge=0, le=50)


class Execution(_Strict):
    rule: Literal["t+1_open", "t+1_close", "t+2_open", "same_bar"] = "t+1_open"
    allow_bug: bool = False

    @model_validator(mode="after")
    def _same_bar_is_the_bug(self):
        if self.rule == "same_bar" and not self.allow_bug:
            raise ValueError("execution 'same_bar' is the look-ahead bug; set allow_bug = true only to reproduce or canary it")
        return self


class Book(_Strict):
    gross_cap: float = Field(default=2.0, gt=0, le=MANDATE_MAX_GROSS)
    capital_usd: float = Field(gt=0, le=MANDATE_MAX_CAPITAL_USD)


class Seeds(_Strict):
    seed: int = Field(default=0, ge=0, lt=2**32)
    market_seed: int = Field(default=3, ge=0)


class StrategyParams(_Strict):
    name: Literal["momentum", "reversal"] = "momentum"
    window: int = Field(default=120, ge=2, le=500)
    skip: int = Field(default=5, ge=0, le=60)


class RunConfig(_Strict):
    schema_version: Literal["run-config/1"] = "run-config/1"
    universe: Literal["pit", "survivors"] = "pit"
    strategy: StrategyParams = StrategyParams()
    costs: Costs
    execution: Execution = Execution()
    book: Book
    seeds: Seeds = Seeds()

    def canonical(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))

    def hash(self) -> str:
        return hashlib.sha256(self.canonical().encode()).hexdigest()[:12]

    def to_factory(self):
        from factory import FactoryConfig
        return FactoryConfig(cost_mult=self.costs.cost_mult, market_seed=self.seeds.market_seed, seed=self.seeds.seed, universe=self.universe,
                             execution=self.execution.rule, allow_bug=self.execution.allow_bug, commission_bps=self.costs.commission_bps, gross_cap=self.book.gross_cap)


def load(d: dict) -> RunConfig:
    return RunConfig.model_validate(d)


GOOD = {"schema_version": "run-config/1", "universe": "pit", "strategy": {"name": "momentum", "window": 120, "skip": 5}, "costs": {"cost_mult": 1.0},
        "execution": {"rule": "t+1_open"}, "book": {"gross_cap": 2.0, "capital_usd": 5_000_000.0}, "seeds": {"seed": 0, "market_seed": 3}}

if __name__ == "__main__":
    cfg = load(GOOD)
    print("valid:", cfg.hash(), cfg.canonical()[:100], "...")
    try:
        load({**GOOD, "costs": {"cost_mulit": 1.0}})
    except ValidationError as e:
        print(e.errors()[0]["type"], "|", e.errors()[0]["msg"])
