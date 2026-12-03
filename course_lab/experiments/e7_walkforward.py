"""E7.5 + E7.6 experiment: walk-forward on the real edge, then the costed walk-forward re-run of Strategy Zero.

Run:  python3 course_lab/experiments/e7_walkforward.py        (numpy + pandas only; about 30 seconds)
Everything is written to course_lab/outputs/L1/e7/ :
  momentum_walkforward.json        E7.5  walk-forward on the 120/5 momentum family: per-fold chosen parameters, in-sample vs
                                   out-of-sample Sharpe, the stitched out-of-sample result, and seven single train/test splits
  momentum_wf_variants.csv         E7.5  the 24 variants (the trial count N) with their run IDs
  momentum_wf_curves_monthly.csv   E7.5  growth of $1 over the out-of-sample years: walk-forward, fixed 120/5, market
  strategy_zero_walkforward.json   E7.6  the same protocol on the Strategy Zero (breakout) family, net of costs
  strategy_zero_variants.csv       E7.6  the 60 variants (N = 60) with run IDs, gates and verdicts
  strategy_zero_wf_curves_monthly.csv   E7.6  growth of $1 over the out-of-sample years: walk-forward, as built 20/10, market
  kill_gates.json                  E7.6  the kill gates (written before the run), their results, and the post-mortem table
  registry.csv                     E7.6  all 84 variants in one file, each filed against its run ID

DESIGN (fixed in this docstring BEFORE the first run; the grids, windows and gates below were not changed after seeing results):
  * Market and calendar: Ground-Truth Market, seed 3. Warm-up year Y00; evaluation Y01-Y12 (3,024 days), as everywhere in the course.
  * Execution and costs: decide at the close, trade at the next open (T+1 open), point-in-time universe, half-spread costs at 1x.
    Every selection and every score below is NET of costs.
  * Folds: expanding window. Train on Y01-Y03, test on Y04; then train Y01-Y04, test Y05; ... test Y12. Nine folds, one test year each.
    The first parameter choice is therefore made with 3 years of data, the last with 11.
  * Selection rule: in each fold pick the variant with the highest net Sharpe in the TRAINING window only.
  * Switching cost: the walk-forward book is stitched together from the chosen variants' own executed books, so the cost of moving
    from one variant's holdings to another's at each fold boundary is paid, not ignored.
  * Momentum family (E7.5): rank on the return from t-(W+skip) to t-skip; long top 10%, short bottom 10%, rebalance weekly.
    W in {20, 40, 60, 90, 120, 180}, skip in {1, 5, 10, 21}: 24 variants. The planted edge is W=120, skip=5.
  * Strategy Zero family (E7.6): buy a new L-day high, hold H days, equal weight, long-only. L in 10..120 step 10, H in {1, 2, 5, 10, 20}:
    60 variants, the same grid as outputs/L1/parameter_mining.json.
  * Kill gates (applied to every variant over Y01-Y12, net, and to each family's stitched out-of-sample result):
      A  survives double costs:    net Sharpe at 2x costs > 0                    (lesson E1.4: a strategy that cannot is a hope)
      B  beats the baseline:       net Sharpe at 1x costs > buy-and-hold Sharpe   (lesson E6.4)
      W  walk-forward gate (family): stitched out-of-sample net Sharpe > 0 AND > buy-and-hold Sharpe over the same dates
    A variant is KILLED if it fails A or B. A family is KILLED if it fails W or its stitched result fails A.
  * Run ID = first 8 hex characters of the SHA-256 of the canonical JSON of the variant's configuration.
KNOWN LIMITS OF THE GATES (left visible on purpose, not patched after the run):
  * Gate B compares with buy-and-hold. That is the right baseline for a long-only book (Strategy Zero) and a mismatched one for a
    dollar-neutral long-short book (momentum), whose natural baselines are cash and random books (lesson E6.4). It is applied to both anyway.
  * Gate A has no margin: "net Sharpe at 2x > 0" passes at +0.01. A 12-year Sharpe has a standard error near 0.3, so a pass by 0.01 is a coin flip.
  * Nine out-of-sample years cannot tell a true Sharpe of 0.5 from 0 (standard error about 0.33). The protocol gives an honest number, not a precise one.
Deterministic: no randomness anywhere.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
import gtm  # noqa: E402
import strategies as S  # noqa: E402

START = 252
YEAR = 252
FIRST_TEST_YEAR = 4          # test years Y04..Y12 -> 9 folds; first training window is Y01-Y03
OUT = LAB / "outputs" / "L1" / "e7"
OUT.mkdir(parents=True, exist_ok=True)

MOM_W, MOM_SKIP = [20, 40, 60, 90, 120, 180], [1, 5, 10, 21]
SZ_L, SZ_H = list(range(10, 121, 10)), [1, 2, 5, 10, 20]


def save_json(name, obj):
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=2, default=float) + "\n")


def run_id(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]


def sharpe(x):
    x = np.asarray(x)
    sd = x.std(ddof=1)
    return round(float(x.mean() / sd * np.sqrt(252)), 2) if sd > 0 else float("nan")


def monthly(series: dict, lo: int) -> pd.DataFrame:
    """Growth of $1 from day `lo`, sampled every 21 trading days; labels count evaluation years from Y01 at START."""
    df = pd.DataFrame({k: np.cumprod(1 + np.asarray(v)[lo:]) for k, v in series.items()})
    ends = np.arange(20, len(df), 21)
    df = df.iloc[ends].reset_index(drop=True)
    first_year = (lo - START) // YEAR + 1
    df.index = [f"Y{first_year + i // 12:02d}-M{(i % 12) + 1:02d}" for i in range(len(df))]
    df.index.name = "month"
    return df


class Variant:
    """One backtest: its configuration, run ID and the daily gross and cost series (cost at 1x; cost at m x is m times it)."""

    def __init__(self, family, params, gross, cost, turnover, seed):
        self.family, self.params = family, params
        self.cfg = {"family": family, "params": list(params), "universe": "point_in_time", "execution": "t+1_open", "cost_mult": 1,
                    "gtm_seed": seed, "eval_start_day": START}
        self.run_id = run_id(self.cfg)
        self.gross, self.cost, self.turnover = gross, cost, turnover

    def net(self, mult=1.0):
        return self.gross - mult * self.cost


def weights(g, idx, pit, family, params):
    a, b = params
    if family == "breakout":
        return S.breakout(g, a, b, pit)
    far = a + b                                          # momentum: rank on the return from t-(W+skip) to t-skip
    N = idx.shape[1]
    elig = pit & (g.age >= far + 5)                      # same eligibility rule as l1_experiments.exp_real_edge (130 days for 120/5)
    past = np.vstack([np.full((far, N), np.nan), idx[:-far]])
    near = np.vstack([np.full((b, N), np.nan), idx[:-b]])
    return S.decile_long_short(np.where(elig, near / past - 1, np.nan), elig, 0.1, 5)


def build_family(g, idx, pit, family):
    grid = [(W, k) for W in MOM_W for k in MOM_SKIP] if family == "momentum" else [(L, H) for L in SZ_L for H in SZ_H]
    out = []
    for params in grid:
        p = gtm.pnl_from_weights(g, weights(g, idx, pit, family, params), "t+1_open")
        out.append(Variant(family, params, p["gross"], p["cost"], float(p["turnover"][START:].mean() * 252), g.cfg.seed))
    return out


def stitched(g, idx, pit, family, chosen):
    """Rebuild each chosen variant's executed book, stitch the books fold by fold, and account the whole book once.
    Same accounting as gtm.pnl_from_weights(..., 't+1_open'); the cost of switching holdings at a fold boundary is therefore paid."""
    T, N = g.r.shape
    book, cache = np.zeros((T, N)), {}
    for (lo, hi), params in chosen:
        if params not in cache:
            cache[params] = gtm.pnl_from_weights(g, weights(g, idx, pit, family, params), "t+1_open")["exec_w"]
        book[lo:hi] = cache[params][lo:hi]
    prev = np.vstack([np.zeros((1, N)), book[:-1]])
    gross = (prev * np.nan_to_num(g.r_on)).sum(1) + (book * np.nan_to_num(g.r_id)).sum(1)
    cost = (np.abs(book - prev) * np.nan_to_num(g.half_spread_bps)).sum(1) / 1e4
    return gross, cost


def walk_forward(g, idx, pit, family, variants, mkt):
    folds, chosen = [], []
    for y in range(FIRST_TEST_YEAR, 13):
        lo, hi = START + (y - 1) * YEAR, START + y * YEAR              # test window = evaluation year y
        is_scores = [sharpe(v.net()[START:lo]) for v in variants]       # TRAINING window only
        best = int(np.argmax(is_scores))
        v = variants[best]
        folds.append({"test_year": f"Y{y:02d}", "train_years": f"Y01-Y{y - 1:02d}", "chosen_params": list(v.params), "run_id": v.run_id,
                      "in_sample_net_sharpe": is_scores[best], "out_of_sample_net_sharpe": sharpe(v.net()[lo:hi]),
                      "median_in_sample_net_sharpe_of_all_variants": round(float(np.median(is_scores)), 2),
                      "market_sharpe_in_test_year": sharpe(mkt[lo:hi])})
        chosen.append(((lo, hi), v.params))
    gross, cost = stitched(g, idx, pit, family, chosen)
    lo0 = START + (FIRST_TEST_YEAR - 1) * YEAR
    n1, n2 = (gross - cost)[lo0:], (gross - 2 * cost)[lo0:]
    own_cost = sum(next(v for v in variants if v.params == p).cost[lo:hi].sum() for (lo, hi), p in chosen)
    years = (len(gross) - lo0) / YEAR
    best_hind = max((sharpe(v.net()[lo0:]), list(v.params)) for v in variants)
    summary = {
        "oos_window": f"Y{FIRST_TEST_YEAR:02d}-Y12 ({len(gross) - lo0} days)",
        "stitched_net_sharpe_1x": sharpe(n1), "stitched_net_sharpe_2x": sharpe(n2), "stitched_gross_sharpe": sharpe(gross[lo0:]),
        "stitched_net_cagr_pct_1x": gtm.stats(n1)["cagr_pct"], "stitched_net_max_dd_pct_1x": gtm.stats(n1)["max_dd_pct"],
        "mean_in_sample_net_sharpe_of_chosen": round(float(np.mean([f["in_sample_net_sharpe"] for f in folds])), 2),
        "mean_one_year_out_of_sample_sharpe": round(float(np.mean([f["out_of_sample_net_sharpe"] for f in folds])), 2),
        "folds_with_positive_out_of_sample_sharpe": int(sum(f["out_of_sample_net_sharpe"] > 0 for f in folds)),
        "distinct_parameter_sets_chosen": len({tuple(f["chosen_params"]) for f in folds}),
        "market_buy_hold_sharpe_same_window": sharpe(mkt[lo0:]),
        "median_variant_net_sharpe_same_window": round(float(np.median([sharpe(v.net()[lo0:]) for v in variants])), 2),
        "best_variant_in_hindsight_same_window": {"net_sharpe": best_hind[0], "params": best_hind[1]},
        "switching_cost_pct_of_capital_per_year": round(float((cost[lo0:].sum() - own_cost) / years * 100), 2),
    }
    return folds, summary, gross, cost, lo0


def single_splits(variants, mkt):
    """Seven ways to cut the same data once: train Y01-Yk, test the next three years."""
    rows = []
    for k in range(3, 10):
        lo, hi = START + k * YEAR, START + (k + 3) * YEAR
        is_scores = [sharpe(v.net()[START:lo]) for v in variants]
        best = int(np.argmax(is_scores))
        rows.append({"train_years": f"Y01-Y{k:02d}", "test_years": f"Y{k + 1:02d}-Y{k + 3:02d}", "chosen_params": list(variants[best].params),
                     "in_sample_net_sharpe": is_scores[best], "out_of_sample_net_sharpe": sharpe(variants[best].net()[lo:hi]),
                     "market_sharpe_same_test_years": sharpe(mkt[lo:hi])})
    return rows


def gate_row(v, mkt_full):
    s1, s2 = sharpe(v.net(1)[START:]), sharpe(v.net(2)[START:])
    A, B = s2 > 0, s1 > mkt_full
    reasons = [r for ok, r in [(A, "fails 2x costs"), (B, "does not beat buy-and-hold")] if not ok]
    st = gtm.stats(v.net(1), start=START)
    return {"run_id": v.run_id, "family": "strategy_zero" if v.family == "breakout" else "momentum", "param_1": v.params[0], "param_2": v.params[1],
            "gross_sharpe": sharpe(v.gross[START:]), "net_sharpe_1x": s1, "net_sharpe_2x": s2, "net_cagr_pct_1x": st["cagr_pct"],
            "net_max_dd_pct_1x": st["max_dd_pct"], "annual_turnover_x": round(v.turnover, 1), "gate_A_survives_2x": bool(A),
            "gate_B_beats_market": bool(B), "verdict": "KEEP-ON-WATCH" if (A and B) else "KILL",
            "reason": "; ".join(reasons) if reasons else "passes A and B (still needs W)"}


def family_verdict(summ):
    pos, beat, a2 = summ["stitched_net_sharpe_1x"] > 0, summ["stitched_net_sharpe_1x"] > summ["market_buy_hold_sharpe_same_window"], summ["stitched_net_sharpe_2x"] > 0
    reasons = [r for ok, r in [(pos, "stitched out-of-sample net Sharpe is not above zero"), (beat, "does not beat buy-and-hold on the same dates"),
                               (a2, "fails 2x costs out of sample")] if not ok]
    return {"W_out_of_sample_positive": bool(pos), "W_beats_market_same_dates": bool(beat), "A_survives_2x_out_of_sample": bool(a2),
            "verdict": "KEEP-ON-WATCH" if (pos and beat and a2) else "KILL", "reason": "; ".join(reasons) or "passes W and A"}


def main():
    t0 = time.time()
    g = gtm.generate()
    pit = (g.sid >= 0) & (g.age >= 1)
    idx = g.adjusted_index()
    mkt = g.mkt
    mkt_full = sharpe(mkt[START:])
    sz_pub = json.loads((LAB / "outputs" / "L1" / "strategy_zero.json").read_text())["stages"]
    mom_pub = json.loads((LAB / "outputs" / "L1" / "real_edge_momentum.json").read_text())
    assert mkt_full == sz_pub["baseline_market_buy_hold"]["sharpe"]

    # sanity check: a "stitched" book that never switches must reproduce the variant's own series exactly
    probe = next(iter(build_family(g, idx, pit, "momentum")[:1]))
    gx, cx = stitched(g, idx, pit, "momentum", [((START + 3 * YEAR, START + 12 * YEAR), probe.params)])
    lo_p, hi_p = START + 3 * YEAR, START + 12 * YEAR
    # (the stitched book starts FLAT on its first day and pays to build, so the first day is excluded from the comparison)
    assert np.allclose(gx[lo_p + 1:hi_p], probe.gross[lo_p + 1:hi_p], atol=1e-12) and np.allclose(cx[lo_p + 1:hi_p], probe.cost[lo_p + 1:hi_p], atol=1e-12)

    res, registry = {}, []
    for family, tag, csv_variants, csv_curves, json_name in [
            ("momentum", "momentum", "momentum_wf_variants.csv", "momentum_wf_curves_monthly.csv", "momentum_walkforward"),
            ("breakout", "strategy_zero", "strategy_zero_variants.csv", "strategy_zero_wf_curves_monthly.csv", "strategy_zero_walkforward")]:
        variants = build_family(g, idx, pit, family)
        print(f"{tag}: {len(variants)} variants built ({time.time() - t0:.0f}s)")
        folds, summ, gross, cost, lo0 = walk_forward(g, idx, pit, family, variants, mkt)
        fixed = next(v for v in variants if v.params == ((120, 5) if family == "momentum" else (20, 10)))
        summ["market_mean_one_year_sharpe_over_the_nine_folds"] = round(float(np.mean([f["market_sharpe_in_test_year"] for f in folds])), 2)
        summ[f"fixed_{fixed.params[0]}_{fixed.params[1]}_net_sharpe_1x_same_window"] = sharpe(fixed.net()[lo0:])
        summ[f"fixed_{fixed.params[0]}_{fixed.params[1]}_net_sharpe_2x_same_window"] = sharpe(fixed.net(2)[lo0:])
        if family == "momentum":
            assert sharpe(fixed.gross[START:]) == mom_pub["gross"]["sharpe"] and sharpe(fixed.net()[START:]) == mom_pub["net"]["sharpe"]
        else:
            assert sharpe(fixed.gross[START:]) == sz_pub["C_fix_survivorship_PIT"]["sharpe"] and sharpe(fixed.net()[START:]) == sz_pub["D_add_costs"]["sharpe"]
        rows = [gate_row(v, mkt_full) for v in variants]
        registry += rows
        fam_gate = family_verdict(summ)
        splits = single_splits(variants, mkt)
        df = pd.DataFrame(rows)
        df["net_sharpe_1x_y04_y12"] = [sharpe(v.net()[lo0:]) for v in variants]
        df.to_csv(OUT / csv_variants, index=False)
        label = f"fixed_{fixed.params[0]}_{fixed.params[1]}_net"
        curves = monthly({"walk_forward_net": (gross - cost)[lo0:], label: fixed.net()[lo0:], "market": mkt[lo0:]}, 0)
        curves.index = [f"Y{FIRST_TEST_YEAR + i // 12:02d}-M{(i % 12) + 1:02d}" for i in range(len(curves))]
        curves.index.name = "month"
        curves.to_csv(OUT / csv_curves, float_format="%.4f")
        grid = ({"window_W": MOM_W, "skip": MOM_SKIP, "planted_truth": [120, 5]} if family == "momentum"
                else {"lookback_L": SZ_L, "hold_H": SZ_H, "as_built": [20, 10]})
        save_json(json_name, {
            "design": "expanding window: train Y01-Y03 then grow, test one year at a time (Y04-Y12); choose on TRAINING net Sharpe at 1x costs; "
                      "T+1 open; point-in-time universe; switching cost paid",
            "grid": {**grid, "n_variants": len(variants)}, "market_buy_hold_sharpe_full_sample": mkt_full,
            f"fixed_{fixed.params[0]}_{fixed.params[1]}_net_sharpe_full_sample": sharpe(fixed.net()[START:]),
            "folds": folds, "summary": summ, "family_gates": fam_gate, "single_splits_3_year_tests": splits,
            "single_split_oos_range": [min(r["out_of_sample_net_sharpe"] for r in splits), max(r["out_of_sample_net_sharpe"] for r in splits)]})
        res[family] = dict(variants=variants, rows=rows, summ=summ, fam_gate=fam_gate, fixed=fixed, folds=folds)
        print(f"  {tag}: stitched OOS net Sharpe {summ['stitched_net_sharpe_1x']} (1x) / {summ['stitched_net_sharpe_2x']} (2x); "
              f"market {summ['market_buy_hold_sharpe_same_window']}; mean IS {summ['mean_in_sample_net_sharpe_of_chosen']} vs mean 1-year OOS "
              f"{summ['mean_one_year_out_of_sample_sharpe']} ({time.time() - t0:.0f}s)")

    # ---- E7.6: kill gates and the post-mortem table --------------------------------------------------------------------
    pd.DataFrame(registry).to_csv(OUT / "registry.csv", index=False)
    counts = {}
    for tag, rows in [("strategy_zero", res["breakout"]["rows"]), ("momentum", res["momentum"]["rows"])]:
        counts[tag] = {"variants": len(rows), "fail_gate_A_2x": int(sum(not r["gate_A_survives_2x"] for r in rows)),
                       "fail_gate_B_market": int(sum(not r["gate_B_beats_market"] for r in rows)),
                       "killed": int(sum(r["verdict"] == "KILL" for r in rows)), "kept_on_watch": int(sum(r["verdict"] != "KILL" for r in rows)),
                       "best_net_sharpe_1x": max(r["net_sharpe_1x"] for r in rows), "median_net_sharpe_1x": round(float(np.median([r["net_sharpe_1x"] for r in rows])), 2)}
    sz_rows = res["breakout"]["rows"]
    top5 = sorted(sz_rows, key=lambda r: -r["net_sharpe_1x"])[:5]
    as_built = next(r for r in sz_rows if (r["param_1"], r["param_2"]) == (20, 10))
    planted = next(r for r in res["momentum"]["rows"] if (r["param_1"], r["param_2"]) == (120, 5))
    post = [dict(name="Strategy Zero as built (breakout 20/10)", **{k: as_built[k] for k in ["run_id", "gross_sharpe", "net_sharpe_1x", "net_sharpe_2x", "verdict", "reason"]}),
            dict(name="Strategy Zero, best of 60 in hindsight", **{k: top5[0][k] for k in ["run_id", "param_1", "param_2", "gross_sharpe", "net_sharpe_1x", "net_sharpe_2x", "verdict", "reason"]}),
            dict(name="Strategy Zero family, walk-forward (stitched Y04-Y12)", net_sharpe_1x=res["breakout"]["summ"]["stitched_net_sharpe_1x"],
                 net_sharpe_2x=res["breakout"]["summ"]["stitched_net_sharpe_2x"], verdict=res["breakout"]["fam_gate"]["verdict"], reason=res["breakout"]["fam_gate"]["reason"]),
            dict(name="Momentum 120/5, fixed (the planted real edge)", **{k: planted[k] for k in ["run_id", "gross_sharpe", "net_sharpe_1x", "net_sharpe_2x", "verdict", "reason"]}),
            dict(name="Momentum family, walk-forward (stitched Y04-Y12)", net_sharpe_1x=res["momentum"]["summ"]["stitched_net_sharpe_1x"],
                 net_sharpe_2x=res["momentum"]["summ"]["stitched_net_sharpe_2x"], verdict=res["momentum"]["fam_gate"]["verdict"], reason=res["momentum"]["fam_gate"]["reason"])]
    save_json("kill_gates", {
        "gates_written_before_the_run": {
            "A": "net Sharpe at 2x costs > 0 (lesson E1.4)", "B": "net Sharpe at 1x costs > buy-and-hold Sharpe over the same dates (lesson E6.4)",
            "W": "family: stitched walk-forward out-of-sample net Sharpe > 0 and > buy-and-hold over the same dates, and > 0 at 2x costs",
            "rule": "a variant fails (KILL) if it fails A or B; a family fails (KILL) if it fails W"},
        "trial_count_N": {"strategy_zero": len(sz_rows), "momentum": len(res["momentum"]["rows"]), "total_variants_run": len(registry)},
        "market_buy_hold_sharpe": mkt_full, "counts": counts, "strategy_zero_top5_by_net_sharpe_1x": top5, "post_mortem_rows": post,
        "lie_ledger_inputs": {"as_built_same_bar": sz_pub["A_as_built_by_AI"]["sharpe"], "after_t1": sz_pub["B_fix_lookahead_T+1"]["sharpe"],
                              "after_point_in_time": sz_pub["C_fix_survivorship_PIT"]["sharpe"], "after_costs": sz_pub["D_add_costs"]["sharpe"],
                              "market": sz_pub["baseline_market_buy_hold"]["sharpe"]}})
    print(json.dumps(counts, indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
