"""E6.6 lab: one honest evaluation function for every strategy.

Run (system Python is enough: numpy + pandas only, about 30 seconds):
    python3 course_lab/experiments/e6_evaluate.py
Tests (pytest is not in the system Python; this is the course's pinned command, as in lesson E2.6):
    uv run --no-project --python 3.12 --with pandas==3.0.5 --with numpy --with pytest \
        python -m pytest course_lab/experiments/test_e6_evaluate.py -q

What this file is
  * Strategies are plain functions  weights(g) -> W  where W[t, i] is the target weight decided with data up to the close of day t.
    Nothing else about a strategy is allowed to leak into the scorecard: no private tear sheet, no private Sharpe.
  * evaluate(name, weights_fn, g, n_tried=...) is the ONLY door. For every strategy it always does the same things:
      1. trades at the next open (the T+1 rule) and scores gross and net with course_lab/toolkit/quantkit.py
      2. re-scores at 0x / 1x / 2x / 3x costs
      3. delays the trade (T+1 close, T+1 open, T+2 open) and flags a cliff
      4. compares with buy-and-hold: alpha, beta, t-stat of the net returns against the market
      5. runs the TRUNCATION TEST: recompute the weights from data cut off at day t and demand the same weights at t
      6. refuses to run without n_tried (how many variants you ran before this one) and appends a line to a trial log, then flags a claimed
         N that is smaller than the number of runs the log has already seen for that strategy family
  * Same-bar execution (the bug) is only available with allow_bug=True, to reproduce the first line of the Lie Ledger and for canary tests.
    It is deliberately not in the default lag list; lesson E7.2 uses it as a canary across strategies.

Outputs go to course_lab/outputs/L1/e6/ :
  evaluate_scorecard.json       the scorecard rows for Strategy Zero (point-in-time), the trend rule (E6.1), the 5-day reversal (E6.2), the 120/5 momentum book (E6.3)
  evaluate_ledger.json          Strategy Zero through evaluate(): 2.47 -> 0.60 -> 0.46 -> 0.01 and the market's 0.50
  evaluate_truncation.json      the truncation test on honest strategies and on two planted look-ahead bugs (survivors-only universe; centred moving average)
  evaluate_trial_log.jsonl      the log that evaluate() wrote during this run (rewritten on every run)

Nothing here is a real-world number.
"""
from __future__ import annotations

import dataclasses
import json
import os

import numpy as np
import pandas as pd

from e6_common import (OUT, START, S, alpha_beta, gtm, hold_between_rebalances, load_l1, momentum_signal, reversal_signal, save_json,
                       setup, tear)
from e6_trend import trend_weights

HONEST = ("t+1_close", "t+1_open", "t+2_open")
LAGS = ("t+1_close", "t+1_open", "t+2_open")
TRUNCATION_DAYS = (300, 900, 1500, 2100, 2800)
LOG_PATH = os.path.join(OUT, "evaluate_trial_log.jsonl")


# ---------------------------------------------------------------------------
# strategies: pure functions of the market, nothing else
# ---------------------------------------------------------------------------
def strategy_zero_survivors(g):
    """The AI's version: today's survivors, pushed back in time (look-ahead through the universe)."""
    return S.breakout(g, 20, 10, g.survivors_mask() & (g.age >= 1))


def strategy_zero(g):
    """Trend (breakout) as it should be built: the stocks that really traded on each day."""
    return S.breakout(g, 20, 10, (g.sid >= 0) & (g.age >= 1))


def trend_ma200(g):
    """E6.1: hold a stock while its price is above its 200-day average; 1/N each; rebalance every 21 days."""
    return trend_weights(g)[0]


def reversal_5d(g):
    """E6.2: long the 10% biggest 5-day losers, short the 10% biggest winners, rebalanced daily."""
    pit = (g.sid >= 0) & (g.age >= 1)
    sig, uni = reversal_signal(g, pit)
    return S.decile_long_short(sig, uni, 0.1, 1)


def momentum_120_5(g):
    """E6.3: rank on the return from t-125 to t-5; long the top 10%, short the bottom 10%; rebalance weekly."""
    pit = (g.sid >= 0) & (g.age >= 1)
    mom, elig = momentum_signal(g, pit)
    return S.decile_long_short(mom, elig, 0.1, 5)


def trend_centred_bug(g):
    """A planted bug (field guide, lesson E1.2): the 200-day average is CENTRED, so it averages in 100 days of the future."""
    pit = (g.sid >= 0) & (g.age >= 1)
    px = pd.DataFrame(g.adjusted_index())
    on = (px > px.rolling(200, center=True).mean()).to_numpy() & pit & (g.age >= 200)
    target = np.where(on, 1.0 / np.maximum(pit.sum(axis=1, keepdims=True), 1), 0.0)
    return hold_between_rebalances(g, target, every=21)


# ---------------------------------------------------------------------------
# the harness
# ---------------------------------------------------------------------------
def truncate(g, t: int):
    """The market as it looked at the close of day t: every array cut at t, the event ledger cut at t."""
    T = g.r.shape[0]
    cut = {f.name: getattr(g, f.name)[: t + 1] for f in dataclasses.fields(g)
           if isinstance(getattr(g, f.name), (np.ndarray, pd.DatetimeIndex)) and len(getattr(g, f.name)) == T}
    return dataclasses.replace(g, events=g.events[g.events.day <= t].copy(), **cut)


def truncation_gap(weights_fn, g, W, days=TRUNCATION_DAYS) -> float:
    """Largest absolute difference between the weights decided on day t with ALL the data and with data cut off at t."""
    return max(float(np.abs(weights_fn(truncate(g, t))[t] - W[t]).max()) for t in days)


def _log(path: str | None, row: dict) -> int:
    """Append one line to the trial log; return how many runs of this family the log has now seen."""
    if path is None:
        return 1
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
    with open(path) as f:
        return sum(json.loads(line)["family"] == row["family"] for line in f if line.strip())


def evaluate(name, weights_fn, g, *, n_tried, family=None, execution="t+1_open", allow_bug=False,
             trial_log=LOG_PATH, check_truncation=True, truncation_days=TRUNCATION_DAYS):
    """Score ANY strategy the same way. n_tried is required: how many variants of this idea you ran before this one (>= 1)."""
    if not isinstance(n_tried, int) or isinstance(n_tried, bool) or n_tried < 1:
        raise ValueError("n_tried is required (an integer >= 1): how many variants did you run before this one?")
    if execution not in HONEST and not allow_bug:
        raise ValueError(f"execution={execution!r} is the look-ahead bug; pass allow_bug=True only to reproduce or canary it")
    family = family or name
    W = np.nan_to_num(weights_fn(g))
    m = g.mkt
    p = gtm.pnl_from_weights(g, W, execution)
    mk = tear(m)
    res = {"name": name, "family": family, "execution": execution, "honest": execution in HONEST, "n_tried": n_tried,
           "gross": tear(p["gross"]), "net": tear(p["net"]),
           "gross_exposure_avg": round(float(np.abs(W[START:]).sum(axis=1).mean()), 2),
           "turnover_x_per_year": round(float(p["turnover"][START:].mean() * 252), 1),
           "cost_drag_pct_per_year": round(float(p["cost"][START:].mean() * 252 * 100), 2)}
    flags = []
    if not res["honest"]:
        flags.append("NOT_HONEST_EXECUTION")
    else:
        res["cost_sensitivity_net_sharpe"] = {f"{cm}x": tear(gtm.pnl_from_weights(g, W, execution, cost_mult=cm)["net"])["sharpe"] for cm in (0, 1, 2, 3)}
        res["lag_gross_sharpe"] = {ex: tear(gtm.pnl_from_weights(g, W, ex)["gross"])["sharpe"] for ex in LAGS}
        ab = alpha_beta(p["net"][START:], m[START:])
        res["vs_market"] = {"market_sharpe": mk["sharpe"], "market_cagr_pct": mk["cagr_pct"], "net_sharpe_minus_market": round(res["net"]["sharpe"] - mk["sharpe"], 2),
                            "alpha_pct_per_year": ab["alpha_pct_per_year"], "beta": ab["beta"], "t_alpha": ab["t_alpha"]}
        if res["cost_sensitivity_net_sharpe"]["2x"] <= 0:
            flags.append("DIES_AT_2X_COSTS")
        lag1, lag2 = res["lag_gross_sharpe"]["t+1_open"], res["lag_gross_sharpe"]["t+2_open"]
        if lag1 > 0.2 and lag2 < 0.5 * lag1:
            flags.append("LAG_CLIFF")
        if res["net"]["sharpe"] < mk["sharpe"]:
            flags.append("BELOW_BUY_AND_HOLD")
        if abs(ab["t_alpha"]) < 2:
            flags.append("ALPHA_NOT_SIGNIFICANT")
    if check_truncation:
        gap = truncation_gap(weights_fn, g, W, truncation_days)
        res["truncation"] = {"days_checked": list(truncation_days), "max_abs_weight_difference": gap, "passed": gap < 1e-12}
        if gap >= 1e-12:
            flags.append("TRUNCATION_FAIL")
    seen = _log(trial_log, {"name": name, "family": family, "execution": execution, "n_tried": n_tried,
                            "gross_sharpe": res["gross"]["sharpe"], "net_sharpe": res["net"]["sharpe"]})
    res["logged_runs_of_this_family"] = seen
    if n_tried < seen:
        flags.append("N_BELOW_LOGGED_RUNS")
    res["flags"] = flags
    return res


def scorecard_row(r) -> str:
    cs = r.get("cost_sensitivity_net_sharpe", {})
    vm = r.get("vs_market", {})
    tr = r.get("truncation", {})
    return (f"{r['name']:<26} N={r['n_tried']:<3} gross {r['gross']['sharpe']:>6} net {r['net']['sharpe']:>6} "
            f"@2x {cs.get('2x', '-'):>6} maxDD {r['net']['max_dd_pct']:>6}% turn {r['turnover_x_per_year']:>6}x "
            f"t(alpha) {vm.get('t_alpha', '-'):>5} trunc {'PASS' if tr.get('passed') else ('FAIL' if tr else '-'):<4} {','.join(r['flags']) or 'clean'}")


def main():
    g, _ = setup()
    if os.path.exists(LOG_PATH):
        os.remove(LOG_PATH)

    with open(os.path.join(OUT, "trend_rule_card.json")) as f:
        n_trend = json.load(f)["window_check"]["n_variants"]
    with open(os.path.join(OUT, "reversion_dip_rule.json")) as f:
        n_rev = json.load(f)["fix_ladder"]["n_variants"]

    rows = [evaluate("Strategy Zero (PIT)", strategy_zero, g, n_tried=1, family="breakout"),
            evaluate("Trend: 200-day sleeve", trend_ma200, g, n_tried=n_trend, family="trend"),
            evaluate("Reversal: 5-day L/S", reversal_5d, g, n_tried=n_rev, family="reversal"),
            evaluate("Ranking: 120/5 momentum", momentum_120_5, g, n_tried=1, family="momentum")]

    # --- reproduce the targets from existing outputs -----------------------------------------------
    sz_ref, rm_ref, cs_ref = load_l1("strategy_zero.json"), load_l1("real_edge_momentum.json"), load_l1("cost_sensitivity.json")["rows"]
    assert rows[0]["gross"] == sz_ref["stages"]["C_fix_survivorship_PIT"] and rows[0]["net"] == sz_ref["stages"]["D_add_costs"]
    assert rows[3]["gross"] == rm_ref["gross"] and rows[3]["net"] == rm_ref["net"]
    assert (rows[2]["gross"]["sharpe"], rows[2]["net"]["sharpe"]) == (cs_ref["reversal_5d_daily"]["0x"]["sharpe"], cs_ref["reversal_5d_daily"]["1x"]["sharpe"])
    for r, key in ((rows[0], "strategy_zero_breakout"), (rows[3], "momentum_120_5_weekly"), (rows[2], "reversal_5d_daily")):
        assert {k: v for k, v in r["cost_sensitivity_net_sharpe"].items()} == {k: cs_ref[key][k]["sharpe"] for k in ("0x", "1x", "2x", "3x")}, key
    with open(os.path.join(OUT, "trend_rule_card.json")) as f:
        tcard = json.load(f)["headline_pre_registered_rule"]
    assert rows[1]["gross"] == tcard["trend_gross"] and rows[1]["net"] == tcard["trend_net"]

    # --- Strategy Zero's Lie Ledger through the ONE function ----------------------------------------
    a = evaluate("Strategy Zero as built", strategy_zero_survivors, g, n_tried=1, family="ledger_A", execution="same_bar", allow_bug=True, check_truncation=False)
    b = evaluate("Strategy Zero, T+1 open", strategy_zero_survivors, g, n_tried=1, family="ledger_B")
    c = evaluate("Strategy Zero, PIT", strategy_zero, g, n_tried=1, family="ledger_C")
    ledger = [("As built: same-bar fills, survivors, no costs", a["gross"]["sharpe"]), ("Lie #1 removed: next open", b["gross"]["sharpe"]),
              ("Lie #2 removed: point-in-time universe", c["gross"]["sharpe"]), ("Lie #3 removed: costs", c["net"]["sharpe"])]
    assert [x[1] for x in ledger] == [x[1] for x in sz_ref["lie_ledger_sharpe"]] == [2.47, 0.6, 0.46, 0.01]

    # --- the truncation test on honest strategies and on two planted bugs ------------------------------
    trunc = {}
    for label, fn in (("trend_ma200", trend_ma200), ("momentum_120_5", momentum_120_5), ("reversal_5d", reversal_5d), ("strategy_zero_pit", strategy_zero),
                      ("strategy_zero_survivors (Lie #2)", strategy_zero_survivors), ("trend_centred_window (bug)", trend_centred_bug)):
        W = fn(g)
        gaps = [float(np.abs(fn(truncate(g, t))[t] - W[t]).max()) for t in TRUNCATION_DAYS]
        trunc[label] = {"max_abs_weight_difference_by_day": dict(zip(map(str, TRUNCATION_DAYS), [round(x, 6) for x in gaps])), "passed": bool(max(gaps) < 1e-12),
                        "days_failed": int(sum(x >= 1e-12 for x in gaps))}
    bug = evaluate("Trend with centred window", trend_centred_bug, g, n_tried=1, family="trend_bug")

    # --- the trial-log guard: claim N = 1 after the log has seen several runs ---------------------------
    liar = evaluate("Trend: claims N=1", trend_ma200, g, n_tried=1, family="trend", check_truncation=False)

    save_json("evaluate_scorecard", {"rows": rows, "bug_row": bug, "liar_row": liar,
                                     "n_tried_sources": {"trend": "trend_rule_card.json window_check.n_variants", "reversal": "reversion_dip_rule.json fix_ladder.n_variants",
                                                         "breakout": "the AI's single pick (20/10)", "momentum": "ranking_book.json n_variants_tried"}})
    save_json("evaluate_ledger", {"ledger": [{"line": l, "sharpe": s} for l, s in ledger], "market_sharpe": rows[0]["vs_market"]["market_sharpe"],
                                  "strategy_zero_truncation_on_survivor_universe": b["truncation"], "strategy_zero_truncation_on_pit_universe": c["truncation"]})
    save_json("evaluate_truncation", trunc)

    print("\n".join(scorecard_row(r) for r in rows))
    print("lag (gross):", {r["name"]: r["lag_gross_sharpe"] for r in rows})
    print("ledger:", ledger)
    print("truncation:", {k: v["passed"] for k, v in trunc.items()})
    print(scorecard_row(bug))
    print(scorecard_row(liar))
    print(f"trial log: {LOG_PATH}")


if __name__ == "__main__":
    main()
