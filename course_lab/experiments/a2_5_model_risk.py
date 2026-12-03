"""A2.5 experiment: a model inventory with hashes and tiers, and what one unreviewed edit does to a live book.

Run (numpy + pandas only, about 15 s):
    python3 course_lab/experiments/a2_5_model_risk.py

Part 1  Alex's desk inventory (ILLUSTRATIVE entries and dates; the models are the real ones built in Courses 2 and 3) and the findings an audit of it produces today.
Part 2  The silent change. The live momentum book (120-day lookback, skip 5, rebalance every 21 days, exit buffer 1.0, gross 2.0) is edited in ways that look like
        tidying: no error, no warning, the book still trades. Net Sharpe and turnover for each edit on the Ground-Truth Market (Y01-Y12, T+1 open, spread-only costs),
        and whether the pre-open hash gate would have stopped it.
Part 3  Change control: a change request with a ticket and a second person moves the approved hash and RE-OPENS validation, so the open is blocked until someone independent signs.

Outputs (course_lab/outputs/L3/a2/): model_inventory.json, model_findings.csv, model_silent_change.csv, model_summary.json
"""
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

import a2_common as C
import gtm
import quantkit as qk
from factory.parts import Momentum
from desk.book import BufferedDecile
from riskdesk.checks import StrategyHalt
from riskdesk.modelrisk import (ChangeRequest, Inventory, ModelEntry, apply_change, params_hash, retire)
from riskdesk.world import get_world

TODAY = date(2026, 10, 27)
APPROVED = {"lookback": 120, "skip": 5, "every": 21, "buffer": 1.0, "frac": 0.1, "gross": 2.0}


def net_stats(w, p):
    scores = Momentum(p["lookback"], p["skip"]).compute(w.live.panel)
    uni = w.live.panel.pit & np.isfinite(scores)

    class _Ctx:
        universe = uni
    W = BufferedDecile(p["frac"], p["every"], p["buffer"], p["gross"]).weights(_Ctx, scores)
    res = gtm.pnl_from_weights(w.g, W, "t+1_open")
    net, gross = res["net"][C.START:], res["gross"][C.START:]
    turn = float(res["turnover"][C.START:].mean() * 252)
    return {"net_sharpe": round(qk.sharpe(net), 2), "gross_sharpe": round(qk.sharpe(gross), 2), "turnover_x_per_year": round(turn, 1),
            "cost_drag_pct_per_year": round(float((gross - net).mean() * 252 * 100), 2), "max_dd_pct": round(qk.max_drawdown(net) * 100, 1)}


def main():
    w = get_world()
    # ---------------------------------------------------------------- part 2 first: the numbers
    variants = [("approved: lookback 120, skip 5, every 21, buffer 1.0", {}),
                ("'tidy' lookback 120 -> 60", {"lookback": 60}), ("'tidy' skip 5 -> 0", {"skip": 0}), ("'faster' rebalance every 21 -> 5 days", {"every": 5}),
                ("'simplify' exit buffer 1.0 -> 0 (plain deciles)", {"buffer": 0.0}), ("'more risk' gross 2.0 -> 3.0", {"gross": 3.0})]
    rows = []
    for name, over in variants:
        p = dict(APPROVED, **over)
        st = net_stats(w, p)
        rows.append({"edit": name, **st, "params_hash": params_hash(p, "1"), "approved_hash": params_hash(APPROVED, "1"),
                     "pre_open_hash_gate": "PASS" if params_hash(p, "1") == params_hash(APPROVED, "1") else "BLOCK (HASH_MISMATCH)"})
        print(rows[-1]["edit"], st)
    sc = pd.DataFrame(rows)
    C.save_csv("model_silent_change", sc)
    # ---------------------------------------------------------------- part 1: inventory
    inv = Inventory()
    d = date.fromisoformat
    inv.add(ModelEntry("M01", "momentum rule 120/5", "rule", "Alex", 1, APPROVED, "1", validator="Morgan (external reviewer)", last_validated=d("2026-09-14"), kill_switch="strategy halt: mom"))
    inv.add(ModelEntry("M02", "limit book v1", "rule", "Alex", 1, {"digest": "see limit_book_v1.yaml"}, "1", validator="Morgan (external reviewer)", last_validated=d("2026-10-05"), kill_switch="book kill switch"))
    inv.add(ModelEntry("M03", "cost model: half-spread + sqrt impact Y=0.5", "rule", "Alex", 2, {"y": 0.5, "spread": "gtm.half_spread_bps"}, "1", validator="Morgan (external reviewer)", last_validated=d("2026-02-20"), kill_switch="strategy halt: mom"))
    inv.add(ModelEntry("M04", "LightGBM ranker (Course 2 I5.6)", "ml", "Alex", 1, {"model": "lgbm", "features": ["mom", "rev", "vol", "size"]}, "1", validator="Alex", last_validated=d("2026-10-26"), kill_switch="revert to ridge baseline", status="shadow"))
    inv.add(ModelEntry("M05", "LLM headline scorer (Course 2 I6.6)", "llm", "Alex", 2, {"model": "pinned-model-id", "prompt_version": "p1"}, "1", validator="", last_validated=None, kill_switch="", status="shadow"))
    inv.add(ModelEntry("M06", "price vendor feed", "vendor", "Alex", 2, {"vendor": "vendor-a", "fields": ["open", "close", "adv"]}, "1", validator="Morgan (external reviewer)", last_validated=d("2026-08-30"), kill_switch="fallback source"))
    inv.add(ModelEntry("T01", "AI coding assistant (research)", "ai_tool", "Alex", 3, {"tool": "assistant", "permissions": "read-only + tests"}, "1", validator="Morgan (external reviewer)", last_validated=d("2026-06-01"), kill_switch="hooks + permissions"))
    # a live process reports what it is running: the momentum model was edited in a notebook; an unlisted component is loaded too
    live = {"M01": dict(APPROVED, lookback=60), "M03": {"y": 0.5, "spread": "gtm.half_spread_bps"}, "X99": {"note": "headline cache job from a notebook"}}
    code, findings = inv.preopen_gate(TODAY, live_params=live)
    fdf = pd.DataFrame([{"code": f.code, "model": f.model_id, "severity": f.severity, "detail": f.detail} for f in findings])
    C.save_csv("model_findings", fdf)
    # ---------------------------------------------------------------- part 3: change control
    now = datetime(2026, 10, 27, 7, 0, tzinfo=timezone.utc)
    inv2 = Inventory()
    inv2.add(ModelEntry("M01", "momentum rule 120/5", "rule", "Alex", 1, APPROVED, "1", validator="Morgan (external reviewer)", last_validated=d("2026-09-14"), kill_switch="strategy halt: mom"))
    before = inv2.preopen_gate(TODAY, live_params={"M01": APPROVED})[0]
    errors = []
    for cr in (ChangeRequest("M01", dict(APPROVED, lookback=60), "Alex"), ChangeRequest("M01", dict(APPROVED, lookback=60), "Alex", reviewer="Alex", ticket="T-1"),
               ChangeRequest("M01", dict(APPROVED, lookback=60), "Alex", reviewer="Morgan", ticket="")):
        try:
            apply_change(inv2, cr, now)
        except PermissionError as e:
            errors.append(str(e))
    apply_change(inv2, ChangeRequest("M01", dict(APPROVED, lookback=60), "Alex", reviewer="Morgan", ticket="T-2"), now)
    after_code, after_f = inv2.preopen_gate(TODAY, live_params={"M01": dict(APPROVED, lookback=60)})
    inv2.entries["M01"].validator, inv2.entries["M01"].last_validated = "Morgan (external reviewer)", TODAY
    signed_code = inv2.preopen_gate(TODAY, live_params={"M01": dict(APPROVED, lookback=60)})[0]
    halt = StrategyHalt()
    retire(inv2, "M01", "validation failed: net Sharpe below the approved band", "Morgan", now, halt)
    summary = {
        "label": "ILLUSTRATIVE inventory (entries and dates are teaching inputs); Part 2 numbers are SIMULATED on the Ground-Truth Market",
        "today": TODAY.isoformat(), "findings": {"total": len(findings), "hard": sum(f.severity == "hard" for f in findings), "soft": sum(f.severity == "soft" for f in findings),
                                                "by_code": fdf["code"].value_counts().to_dict(), "pre_open_exit_code": code},
        "oneliners": [e.oneliner() for e in inv.entries.values()],
        "silent_change": sc.set_index("edit")[["net_sharpe", "turnover_x_per_year", "cost_drag_pct_per_year", "max_dd_pct"]].to_dict("index"),
        "change_control": {"exit_code_before_change": before, "refused_requests": errors, "exit_code_after_change_before_revalidation": after_code,
                           "blocking_findings_after_change": [f.code for f in after_f if f.severity == "hard"], "exit_code_after_independent_signoff": signed_code,
                           "retired_status": inv2.entries["M01"].status, "strategy_halted": halt.halted},
        "reused_from_course_1": "E8.4: a healthy strategy trips its red line 1 time in 9 within 3 years and a dead one 1 time in 3 (kill_calibration.json); sharpe_math: years for t=2 at Sharpe 0.5 = 16.0",
    }
    inv_json = {e.id: {"name": e.name, "kind": e.kind, "owner": e.owner, "tier": e.tier, "status": e.status, "validator": e.validator,
                       "last_validated": e.last_validated.isoformat() if e.last_validated else None, "kill_switch": e.kill_switch, "approved_hash": e.approved_hash}
                for e in inv.entries.values()}
    C.save_json("model_inventory", inv_json)
    C.save_json("model_summary", summary)
    print(fdf.to_string(index=False)); print(summary["change_control"]); print(summary["oneliners"])


if __name__ == "__main__":
    main()
