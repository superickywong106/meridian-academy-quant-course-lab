"""I9.6 experiment: log the I3.6 lab candidate's decisions as JSON lines, write a run manifest, and answer 'why did we hold stock X on day t?' from the logs alone.

Run (about 1 minute; deterministic; needs uv-resolved numpy, pandas, duckdb, pyarrow):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with duckdb==2.0.0 --with pyarrow==26.0.0 \
        python course_lab/experiments/i9_observability.py

THE RUNS (all the lab candidate lab_mom_21d_neutral_tradable, weights decided at the close, T+1 open, costs 1x; Ground-Truth Market seed 3)
  A  Monday   the original data, universe 'pit'
  B  Friday   the same run on data where the final-day return of every distress delisting is restated from -50% to -30% (the I1.3 scenario, rebuilt here)
  C  survivors the original data, but universe 'survivors': stocks still listed on the LAST day (today's list projected backwards; lesson E5.2's look-ahead universe)

Outputs (course_lab/outputs/L2/i9/):
  obs_decisions.parquet   run A's decision log (one row per decision; the JSON lines are rebuilt from it byte for byte)
  obs_decisions_C.parquet run C's (survivors universe) decision log, for the two-log diff query in the demo
  obs_metrics.parquet     run A's daily metrics: exposures, positions, turnover, cost, net P&L
  obs_manifest_A.json / _B.json / _C.json   what each run_id means
  obs_why.json            the 'why did we hold X on day t' answer, built from the log only, and the cross-checks against a recomputation
  obs_diff.json           run A against B (same decisions? what moved?) and run A against C (which decisions differ, on which stocks)
  obs_summary.json        headline numbers: log size, lines per decision, completeness test, determinism test
*** Everything is the Ground-Truth Market: no real decisions, no real orders. The run manifest has no wall-clock time on purpose (it would make two identical runs differ).
"""
from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import os
import sys
import warnings

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i9_common as C  # noqa: E402
import i9_obs_lib as O  # noqa: E402
import quantkit as qk  # noqa: E402
from factory import FactoryConfig, GTMData, GTMExecution, code_version, panel_from_gtm  # noqa: E402
from factory.contracts import Context  # noqa: E402
from i3_lab_ship import make_strategy  # noqa: E402

warnings.filterwarnings("ignore")
EVERY = 21
LOCK = os.path.join(C.LAB, "demos", "e10_2_project", "uv.lock")


def friday_panel(panel):
    """I1.3's scenario, rebuilt: the vendor restates every distress delisting's final-day return from -50% to -30%."""
    g = panel.g
    ev = g.events[g.events.event == "delist_distress"]
    r, r_id = g.r.copy(), g.r_id.copy()
    for day, stock in zip(ev.day.to_numpy(), ev.stock_id.to_numpy()):
        slot = np.flatnonzero(g.sid[int(day)] == stock)
        if len(slot):
            i = int(slot[0])
            new_total = (1.0 + r[int(day), i]) / 0.5 * 0.7
            r_id[int(day), i] = new_total / (1.0 + g.r_on[int(day), i]) - 1.0
            r[int(day), i] = new_total - 1.0
    return panel_from_gtm(dataclasses.replace(g, r=r, r_id=r_id))


def run_book(tag: str, panel, cfg, strat):
    ctx = Context(panel, cfg, cfg.rng())
    feat = strat.features[0]
    feats = {feat.name: np.asarray(feat.compute(panel))}
    scores = strat.signal.score(ctx, feats)
    W = strat.portfolio.weights(ctx, scores)
    fills = GTMExecution().run(panel, W, cfg)
    g = panel.g
    eligible = ctx.universe & np.isfinite(scores)
    run_id = O.run_id_from({"config": cfg.hash(), "data": panel.version, "code": code_version(), "lock": C.sha256_file(LOCK)[:12], "seed": cfg.seed, "strategy": strat.name})
    log = O.RunLogger(run_id)
    log.event("run_start", strategy=strat.name, config_hash=cfg.hash(), data_version=panel.version, code_version=code_version(), lock_sha256_12=C.sha256_file(LOCK)[:12], seed=cfg.seed, universe=cfg.universe)
    n = O.log_decisions(log, g, W, scores, feats[feat.name], eligible, EVERY)
    net = fills.net
    sh = qk.tear_sheet(net, start=C.START)["sharpe"]
    log.event("run_end", decisions=n, net_sharpe=sh)
    text = log.text()
    log.close()
    metrics = pd.DataFrame({"day": np.arange(len(net)), "gross_exposure": np.abs(W).sum(axis=1), "net_exposure": W.sum(axis=1), "n_long": (W > 0).sum(axis=1), "n_short": (W < 0).sum(axis=1),
                            "turnover": fills.turnover, "cost_bps": fills.cost * 1e4, "net_pnl_bps": net * 1e4})
    return {"tag": tag, "run_id": run_id, "W": W, "scores": scores, "feature": feats[feat.name], "eligible": eligible, "text": text, "decisions": n, "net_sharpe": sh, "metrics": metrics,
            "panel": panel, "cfg": cfg, "fills": fills}


def write_parquet(df: pd.DataFrame, path: str) -> str:
    t = pa.Table.from_pandas(df, preserve_index=False).replace_schema_metadata(None)
    pq.write_table(t, path, compression="zstd", compression_level=3, use_dictionary=False, row_group_size=1 << 20)
    return C.sha256_file(path)


def manifest(run: dict, decisions_sha: str) -> dict:
    cfg, panel = run["cfg"], run["panel"]
    return {"run_id": run["run_id"], "strategy": "lab_mom_21d_neutral_tradable", "config_hash": cfg.hash(), "config": cfg.to_dict(), "data_version": panel.version, "code_version": code_version(),
            "lock_sha256_12": C.sha256_file(LOCK)[:12], "seed": cfg.seed, "universe": cfg.universe, "versions": C.versions(), "decisions_logged": run["decisions"],
            "decision_log_sha256_16": hashlib.sha256(run["text"].encode()).hexdigest()[:16], "net_sharpe": run["net_sharpe"], "wall_clock": "not recorded here: it would make two identical runs differ"}


def main():
    cfg = FactoryConfig(cost_mult=1.0)
    panel = GTMData().load(cfg)
    g = panel.g
    strat = make_strategy(EVERY, True, True)
    A = run_book("A", panel, cfg, strat)
    A2 = run_book("A", panel, cfg, strat)                                              # the same run again: the log must be byte-identical
    B = run_book("B", friday_panel(panel), cfg, strat)
    C_ = run_book("C", panel, dataclasses.replace(cfg, universe="survivors"), strat)
    dec = O.to_frame(A["text"])
    dec = dec[dec.event == "decision"].drop(columns=["event", "run_id"]).reset_index(drop=True).astype({"day": "int64", "symbol": "int64", "sector": "int64"})
    # --- completeness: replaying the decisions rebuilds the real weights --------------------------------------------------------
    rebuilt = O.rebuild_weights(dec, g)
    complete = bool(np.array_equal(rebuilt, A["W"]))
    # --- files ----------------------------------------------------------------------------------------------------------------
    os.makedirs(C.OUT, exist_ok=True)
    p_dec, p_met = os.path.join(C.OUT, "obs_decisions.parquet"), os.path.join(C.OUT, "obs_metrics.parquet")
    h_dec = write_parquet(dec, p_dec)
    h_met = write_parquet(A["metrics"], p_met)
    for run in (A, B, C_):
        C.save_json(f"obs_manifest_{run['tag']}", manifest(run, h_dec if run["tag"] == "A" else ""))
    # --- the 'why' query: DuckDB over the log Parquet, as-of join ------------------------------------------------------------
    con = duckdb.connect()
    con.execute(f"CREATE VIEW decisions AS SELECT * FROM read_parquet('{p_dec}')")
    streak = {}
    cand = []
    for t in range(1500, 2600):
        if t % EVERY != 10:
            continue
        for i in np.flatnonzero(A["W"][t] != 0):
            sym = int(g.sid[t, i])
            n_prior = int(((dec.symbol == sym) & (dec.day <= t) & dec.reason.str.startswith(("ENTER", "KEEP")) ).sum())
            cand.append((n_prior, -t, -sym, t, sym, int(i)))
    _, _, _, t_q, sym_q, slot_q = max(cand)
    why = con.execute(f"""
        WITH q AS (SELECT {sym_q}::INTEGER AS symbol, {t_q}::INTEGER AS day)
        SELECT d.symbol, q.day AS asked_on_day, d.day AS decided_on_day, d.t AS decided_on_date, q.day - d.day AS days_since_decision, d.sector, d.signal, d.feature, d.prev_w, d.target_w, d.reason
        FROM q ASOF JOIN decisions d ON q.symbol = d.symbol AND q.day >= d.day""").df().iloc[0]
    history = con.execute(f"SELECT day, t, signal, feature, prev_w, target_w, reason FROM decisions WHERE symbol = {sym_q} AND day <= {t_q} ORDER BY day").df()
    # recompute from the strategy (NOT from the log) and compare
    recomputed = {"target_w_on_asked_day": float(A["W"][t_q, slot_q]), "signal_on_decision_day": float(round(A["scores"][int(why.decided_on_day), slot_q], 6)),
                  "feature_on_decision_day": float(round(A["feature"][int(why.decided_on_day), slot_q], 6))}
    checks = {"target_weight_matches": abs(float(why.target_w) - recomputed["target_w_on_asked_day"]) == 0.0, "signal_matches": float(why.signal) == recomputed["signal_on_decision_day"],
              "feature_matches": float(why.feature) == recomputed["feature_on_decision_day"]}
    why_out = {"asked": {"symbol": sym_q, "day": t_q, "date": g.dates[t_q].strftime("%Y-%m-%d")}, "answer_from_the_log_only": {k: (v.item() if hasattr(v, "item") else v) for k, v in why.to_dict().items()},
               "decision_history": history.to_dict("records"), "recomputed_from_the_strategy": recomputed, "checks": checks, "run_id": A["run_id"]}
    C.save_json("obs_why", why_out)
    # --- the diffs ---------------------------------------------------------------------------------------------------------
    def decisions_of(run):
        d = O.to_frame(run["text"])
        return d[d.event == "decision"].drop(columns=["event", "run_id"]).reset_index(drop=True).astype({"day": "int64", "symbol": "int64", "sector": "int64"})
    decB, decC = decisions_of(B), decisions_of(C_)
    write_parquet(decC, os.path.join(C.OUT, "obs_decisions_C.parquet"))                  # run C's log too, so the demo can diff two logs with SQL
    keyc = ["day", "symbol", "target_w", "reason"]
    mB = dec[keyc].merge(decB[keyc], how="outer", indicator=True)
    mC = dec[keyc].merge(decC[keyc], how="outer", indicator=True)
    pnl_diff = (A["metrics"].net_pnl_bps - B["metrics"].net_pnl_bps).abs()
    days_moved = np.flatnonzero(pnl_diff.to_numpy() > 1e-9)
    ev = g.events[g.events.event == "delist_distress"]
    diff = {"A_vs_B": {"manifest_fields_that_differ": [k for k in ("config_hash", "data_version", "code_version", "lock_sha256_12", "seed", "universe") if json.load(open(os.path.join(C.OUT, "obs_manifest_A.json")))[k] != json.load(open(os.path.join(C.OUT, "obs_manifest_B.json")))[k]],
                       "decision_logs_identical": bool(dec.equals(decB)),                        "decisions_A": int(len(dec)), "decisions_B": int(len(decB)), "days_where_daily_net_pnl_differs": int(len(days_moved)), "of_which_are_a_restated_delisting_day": int(np.isin(days_moved, ev.day.to_numpy()).sum()), "largest_one_day_pnl_difference_bps": round(float(pnl_diff.max()), 1),
                       "net_sharpe_A": A["net_sharpe"], "net_sharpe_B": B["net_sharpe"], "restated_cells": int(len(ev))},
            "A_vs_C": {"manifest_fields_that_differ": [k for k in ("config_hash", "data_version", "universe") if json.load(open(os.path.join(C.OUT, "obs_manifest_A.json")))[k] != json.load(open(os.path.join(C.OUT, "obs_manifest_C.json")))[k]],
                       "decisions_A": int(len(dec)), "decisions_C": int(len(decC)), "decisions_only_in_A": int((mC["_merge"] == "left_only").sum()), "decisions_only_in_C": int((mC["_merge"] == "right_only").sum()),
                       "decisions_in_both": int((mC["_merge"] == "both").sum()), "symbols_ever_decided_A": int(dec.symbol.nunique()), "symbols_ever_decided_C": int(decC.symbol.nunique()),
                       "symbols_only_in_A": int(len(set(dec.symbol) - set(decC.symbol))), "symbols_only_in_C": int(len(set(decC.symbol) - set(dec.symbol))),
                       "net_sharpe_A": A["net_sharpe"], "net_sharpe_C": C_["net_sharpe"]}}
    C.save_json("obs_diff", diff)
    # --- sizes and determinism ---------------------------------------------------------------------------------------------
    lines = A["text"].count("\n")
    summary = {"versions": C.versions(), "run_id_A": A["run_id"], "run_id_B": B["run_id"], "run_id_C": C_["run_id"], "log_lines": lines, "decision_lines": int(len(dec)),
               "log_bytes_jsonl": len(A["text"].encode()), "decisions_parquet_bytes": os.path.getsize(p_dec), "metrics_parquet_bytes": os.path.getsize(p_met),
               "same_run_twice_identical_log_bytes": A["text"] == A2["text"], "replaying_decisions_rebuilds_the_book_exactly": complete,
               "decisions_per_rebalance_median": float(dec[dec.day % EVERY == 0].groupby("day").size().median()), "rebalance_days": int(dec[dec.day % EVERY == 0].day.nunique()),
               "reason_counts": dec.reason.value_counts().to_dict(), "decisions_parquet_sha256_16": h_dec[:16],
               "metrics_rows": int(len(A["metrics"])), "net_sharpe_A": A["net_sharpe"]}
    C.save_json("obs_summary", summary)
    pd.set_option("display.width", 250, "display.max_colwidth", 80)
    print(json.dumps(summary, indent=1))
    print(json.dumps(why_out, indent=1, default=str)[:2800])
    print(json.dumps(diff, indent=1))
    print(A["text"].splitlines()[1])


if __name__ == "__main__":
    main()
