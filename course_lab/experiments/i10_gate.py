"""I10.2 experiment: adopt policy-v1.1 (cutoff gate + tail gate) as a dated, pre-registered amendment, THEN score the I8.6 book and its two sleeves.

Run (needs cvxpy; about 4 minutes; deterministic; run i10_freeze.py first):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with scipy==1.18.1 \
        --with scikit-learn==1.9.1 --with cvxpy==1.9.3 python course_lab/experiments/i10_gate.py

ORDER OF EVENTS (the point of the lesson)
  1  read the amendment course_lab/demos/i10_2_policy_v1_1.yaml (frozen_on 2026-10-27) and hash it, with policy-v1 and the freeze file
  2  write those hashes to preregistration.json and the first registry row, BEFORE any candidate is scored (candidates scored at that moment: 0)
  3  rebuild the I8.6 book (same code path as i8_book.py, read-only; the net Sharpe must come back as 1.63) and score the three candidates
  4  re-hash the policy files: if either changed, stop
  5  validate the gate on known cases (the I6.6 first draft, the I4.4 seller, Gaussian books) and write the dossier
Policy-v1's numbers for the sleeves are read from the I4.6 bake-off (same rules, same days); the book's v1 lines from the I8.6 summary and the rebuilt series.
Outputs (course_lab/outputs/L2/i10/): preregistration.json, trials_i10_2.jsonl, book_daily.csv, tail_stats.csv, dossier_table.csv, dossier.json, dossier.md,
  gate_validation.csv, gate_calibration.csv, excuse_preview.json
Simulated data. Not investment advice.
"""
from __future__ import annotations

import math
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i10_common as C  # noqa: E402
import gtm  # noqa: E402
import i4_momentum as MOM  # noqa: E402
import i4_events as EV  # noqa: E402
import i8_book as B  # noqa: E402
import i8_common as C8  # noqa: E402
from factory import Context, FactoryConfig, FeatureCache, evaluate, momentum_120_5, panel_from_gtm  # noqa: E402
from i8_constraints import LIMITS  # noqa: E402

warnings.filterwarnings("ignore")
START = C.START
DATE = "2026-10-27"


def rebuild_book():
    """Same steps as i8_book.main() steps 2-3, with the sizing (x = 10%) read from the I8.6 output instead of re-derived."""
    bs = C.load_json(os.path.join(C.L2, "i8", "book_summary.json"))
    x_star = bs["x_star_momentum_variance_share"]
    cfg = FactoryConfig(cost_mult=1.0)
    g0 = gtm.generate()
    g_ev, events = EV.build_world(g0)
    pw = panel_from_gtm(g_ev)
    cache = FeatureCache()
    mom_st, evt_st = momentum_120_5(), EV.event_strategy(events, g0.r.shape, "timestamp", EV.HOLD_HONEST)
    ts_m, ts_e = evaluate(mom_st, cfg, data=pw, cache=cache), evaluate(evt_st, cfg, data=pw, cache=cache)
    Wm, We = MOM.strategy_weights(mom_st, pw, cfg), MOM.strategy_weights(evt_st, pw, cfg)
    sig_m, sig_e = float(ts_m.net_returns.std(ddof=1)), float(ts_e.net_returns.std(ddof=1))
    v_m, v_e = B.BOOK_VOL / math.sqrt(252) * math.sqrt(x_star), B.BOOK_VOL / math.sqrt(252) * math.sqrt(1 - x_star)
    target = (v_m / sig_m) * Wm + (v_e / sig_e) * We
    naive = gtm.pnl_from_weights(g_ev, target, "t+1_open", 1.0)
    lim = {**LIMITS, "turnover": round(2 * float(naive["turnover"][START:].mean()), 2)}
    W, bind, fails, solves = B.project_book(g_ev, pw, target, lim, no_trade=0.001)
    fin = gtm.pnl_from_weights(g_ev, W, "t+1_open", 1.0)
    fin2 = gtm.pnl_from_weights(g_ev, W, "t+1_open", 2.0)
    return fin["net"][START:], fin2["net"][START:], g_ev.mkt[START:], bs, fails, solves


def lineage_scan() -> dict:
    """A name scan of every registry in the book's lineage for language-model components. Weak evidence: it reads names, not code."""
    words = ("llm", "language model", "sentiment", "embedding", "gpt", "prompt", "news")   # a first draft also had "headline" and falsely flagged "headline numbers"
    hits, rows_seen = [], 0
    from factory import TrialRegistry
    files = [os.path.join(C.L2, "i4", f"trials_i4_{k}.jsonl") for k in range(1, 7)] + [os.path.join(C.L2, "i8", f"trials_i8_{k}.jsonl") for k in range(1, 7)] + [os.path.join(C.L2, "i3", "lab_trials.jsonl")]
    for f in files:
        for r in TrialRegistry(f).rows():
            rows_seen += 1
            blob = f"{r.get('strategy', '')} {r.get('family', '')}".lower()
            if any(w in blob for w in words):
                hits.append(blob)
    return {"registries_scanned": len(files), "rows_scanned": rows_seen, "language_model_hits": len(hits), "hits": hits[:5]}


def evaluate_candidate(name, v1_lines, tail, scan):
    """lines: (kind, label, threshold, value, status) with status pass / FAIL / OPEN / n/a. Verdict rule of policy-v1, unchanged."""
    P11 = C.parse_flat_yaml(C.POLICY_V11)
    lines = list(v1_lines)
    lim = P11["tail_gate"]["promote_only_if_tail_ratio_at_most"]
    tr = tail["tail_ratio"]
    lines.append(("promote", f"tail ratio <= {lim} days (v1.1)", lim, None if math.isnan(tr) else round(tr, 1), "pass" if (not math.isnan(tr) and tr <= lim) else "FAIL"))
    if scan["language_model_hits"] == 0:
        lines.append(("kill", "cutoff gate: IC gap <= 3 standard errors (v1.1)", 3.0, None, "n/a: lineage scan found no language-model component"))
    killed = any(k == "kill" and s == "FAIL" for k, _, _, _, s in lines)
    blocked = [lab for k, lab, _, _, s in lines if k == "promote" and s != "pass"]
    verdict = "KILL" if killed else ("PROMOTE" if not blocked else "HOLD")
    return {"candidate": name, "verdict": verdict, "lines": [dict(kind=k, line=lab, threshold=th, value=v, status=s) for k, lab, th, v, s in lines], "blocking_lines": blocked}


def main():
    t0 = time.time()
    os.makedirs(C.OUT, exist_ok=True)
    P11 = C.parse_flat_yaml(C.POLICY_V11)
    assert P11["policy"] == "policy-v1.1" and P11["frozen_on"] == DATE and P11["amends"] == "policy-v1"
    freeze = C.load_json(os.path.join(C.OUT, "freeze_2026-10-27.json"))
    pre = {"adopted_on": DATE, "policy_v1_sha256": C.sha256_file(C.POLICY_V1), "policy_v1_1_sha256": C.sha256_file(C.POLICY_V11), "freeze_sha256_12": freeze["freeze_sha256_12"],
           "candidates_scored_at_this_moment": 0, "tail_limit_days": P11["tail_gate"]["promote_only_if_tail_ratio_at_most"], "cutoff_limit_standard_errors": P11["cutoff_gate"]["kill_if_ic_gap_standard_errors_above"]}
    C.save_json("preregistration", pre)
    reg = C.fresh_registry("trials_i10_2.jsonl")
    reg.append(strategy="policy-v1.1", family="preregistration", kind="preregistration", status="ok", **{k: v for k, v in pre.items() if k not in ("adopted_on",)}, counts_toward_n=False)

    book_net, book_net2, mkt, bs, fails, solves = rebuild_book()
    sh = C8.sharpe(book_net)
    assert round(sh, 2) == 1.63 and round(C8.sharpe(book_net2), 2) == 0.57 and fails == 0, (sh, fails)
    streams = pd.read_csv(os.path.join(C.L2, "i8", "streams_daily.csv"))
    daily = pd.DataFrame({"day": np.arange(START, START + len(book_net)), "book_net": book_net, "momentum_sleeve": streams.momentum.to_numpy(), "event_sleeve": streams.event_drift.to_numpy(), "market": mkt})
    C.save_csv("book_daily", daily, float_format="%.8g")

    # ---- tail statistics for the three candidates
    ts = {"I8.6 book": tail_b if (tail_b := C.tail_ratio(book_net)) else None, "momentum 120/5 sleeve": C.tail_ratio(daily.momentum_sleeve), "event drift sleeve": C.tail_ratio(daily.event_sleeve)}
    tdf = pd.DataFrame([{"candidate": k, **v, "net_sharpe": C8.sharpe(daily[c])} for (k, v), c in zip(ts.items(), ("book_net", "momentum_sleeve", "event_sleeve"))])
    C.save_csv("tail_stats", tdf, float_format="%.4f")

    # ---- v1 lines
    gates = pd.read_csv(os.path.join(C.L2, "i4", "bakeoff_gates.csv"))

    def sleeve_lines(key):
        out = []
        for r in gates[gates.contender == key].itertuples():
            out.append((r.kind, r.gate, r.threshold, None if pd.isna(r.value) else round(float(r.value), 4), "pass" if r.passed else "FAIL"))
        return out
    pl = bs["policy_lines"]
    book_v1 = [("kill", "headline net Sharpe >= 0.50", 0.5, round(sh, 2), "pass"),
               ("kill", "CPCV 5th-percentile path > 0; lag retention >= 0.75", None, None, "OPEN: not run for a book (no search family to cross-validate)"),
               ("promote", "CPCV median path >= 0.50; PBO <= 0.20", None, None, "OPEN: not defined for a book; sizing x was chosen on the same tape"),
               ("promote", "DSR >= 0.95 (N = 314)", 0.95, f"{pl['dsr_event_family_dispersion']:.2f} | {pl['dsr_momentum_family_dispersion']:.2f}", "OPEN: depends on the spread assumed; policy-v1 has no book rule"),
               ("promote", "95% interval lower bound > 0", 0, round(pl["ci_95"][0], 2), "pass"), ("promote", "net Sharpe at 2x costs > 0", 0, round(C8.sharpe(book_net2), 2), "pass"),
               ("promote", "t-statistic >= 3.0", 3.0, round(pl["t_stat"], 2), "pass"), ("promote", "pre-registered confirmation on 10 fresh markets", 1, None, "OPEN: not run for the book")]
    scan = lineage_scan()
    cands = [evaluate_candidate("I8.6 book", book_v1, ts["I8.6 book"], scan), evaluate_candidate("momentum 120/5 sleeve", sleeve_lines("momentum 120/5"), ts["momentum 120/5 sleeve"], scan),
             evaluate_candidate("event drift sleeve", sleeve_lines("event drift (timestamp join)"), ts["event drift sleeve"], scan)]
    for c in cands:
        reg.append(strategy=c["candidate"], family="dossier", kind="evaluation", status="ok", verdict=c["verdict"], blocking=len(c["blocking_lines"]), counts_toward_n=False,
                   note="the same candidate scored under a new line: not a new variant, so N stays 314")
    # ---- step 4: the files did not move
    assert C.sha256_file(C.POLICY_V1) == pre["policy_v1_sha256"] and C.sha256_file(C.POLICY_V11) == pre["policy_v1_1_sha256"], "policy changed during the run"
    ok, msg = reg.verify()

    # ---- gate validation on known cases + calibration
    lv = C.load_json(os.path.join(C.L2, "i6", "lab_verdict.json"))["cutoff_audit"]
    se = lv["ic_standard_error"]
    val = []
    for k, lab in (("first_draft", "I6.6 first draft (hosted, names visible)"), ("candidate_A", "I6.6 candidate A (hosted, masked)"), ("candidate_B", "I6.6 candidate B (time-restricted)")):
        gap = (lv[k]["ic_before"] - lv[k]["ic_after"]) / se
        val.append({"case": lab, "gate": "cutoff", "value": round(gap, 1), "limit": 3.0, "result": "FAIL (kill)" if gap > 3.0 else "pass", "policy_v1_verdict_on_record": {"first_draft": "PROMOTE", "candidate_A": "KILL", "candidate_B": "KILL"}[k]})
    vs = C.load_json(os.path.join(C.L2, "i4", "vol_sleeve.json"))
    seller = -vs["worst_day_pct"] * 100 / vs["mean_daily_bps"]
    val.append({"case": "I4.4 short-variance seller", "gate": "tail", "value": round(seller, 0), "limit": 150, "result": "FAIL" if seller > 150 else "pass", "policy_v1_verdict_on_record": "KILL (other lines)"})
    gref = C.gaussian_ratio(0.5, 3024)
    val.append({"case": "Gaussian book at the market's Sharpe 0.50 (expected)", "gate": "tail", "value": round(gref, 0), "limit": 150, "result": "pass" if gref <= 150 else "FAIL", "policy_v1_verdict_on_record": "n/a"})
    C.save_csv("gate_validation", pd.DataFrame(val))
    cal = pd.DataFrame([{"gaussian_sharpe": s, "expected_ratio": round(C.gaussian_ratio(s, 3024), 0), "share_of_draws_failing_150": C.gaussian_false_fail(s, 3024, 150)} for s in (0.5, 1.0, 1.5, 2.0)])
    C.save_csv("gate_calibration", cal, float_format="%.3f")

    # ---- the excuse: what moving PBO from 0.20 to 0.25 would have bought event drift under policy-v1
    ev_v1 = gates[gates.contender == "event drift (timestamp join)"]
    other_fail = ev_v1[(~ev_v1.passed) & (~ev_v1.gate.str.startswith("PBO"))].shape[0]
    excuse = {"event_drift_pbo": float(ev_v1[ev_v1.gate.str.startswith("PBO")].value.iloc[0]), "pbo_limit": 0.20, "other_v1_lines_failing": int(other_fail),
              "verdict_under_policy_v1_if_limit_moved_to_0_25": "PROMOTE" if other_fail == 0 else "HOLD", "verdict_on_record": "HOLD"}
    C.save_json("excuse_preview", excuse)

    out = {"policy": "policy-v1.1", "adopted_on": DATE, "preregistration": pre, "registry": msg, "n_for_dsr": 314, "lineage_scan": scan, "candidates": cands, "tail": tdf.to_dict("records"),
           "solves": solves, "failed_solves": fails, "book_net_sharpe": round(sh, 4), "policy_files_unchanged_after_scoring": True}
    C.save_json("dossier", out)
    pd.DataFrame([{"candidate": c["candidate"], "verdict": c["verdict"], **l} for c in cands for l in c["lines"]]).to_csv(os.path.join(C.OUT, "dossier_table.csv"), index=False)
    md = [f"# Promotion dossier under policy-v1.1 (adopted {DATE}, before scoring)", "", f"Hypothetical backtest on simulated data. Not investment advice. N = 314. Registry: {msg}.", ""]
    for c in cands:
        md += [f"## {c['candidate']}: {c['verdict']}", "", "| kind | line | threshold | value | status |", "|---|---|---|---|---|"]
        md += [f"| {l['kind']} | {l['line']} | {l['threshold']} | {l['value']} | {l['status']} |" for l in c["lines"]]
        md += ["", f"Blocking: {len(c['blocking_lines'])} line(s). Borrow and financing: not modelled. Capital: paper only, band US$0.65m to US$1.30m (synthetic).", ""]
    open(os.path.join(C.OUT, "dossier.md"), "w").write("\n".join(md) + "\n")
    pd.set_option("display.width", 240, "display.max_colwidth", 80)
    print(tdf.round(2).to_string(index=False)); print(pd.DataFrame(val).to_string(index=False)); print(cal.to_string(index=False)); print(excuse)
    for c in cands:
        print("\n", c["candidate"], c["verdict"], "blocking:", c["blocking_lines"])
        for l in c["lines"]:
            print("   ", l["kind"], "|", l["line"], "|", l["value"], "|", l["status"])
    print(scan, msg, f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
