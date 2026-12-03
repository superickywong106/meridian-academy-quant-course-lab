"""I4.6 lab: the strategy bake-off under identical cost and CV rules (policy-v1).

Run AFTER the five lesson experiments (it reads their registries and daily-return files). numpy + pandas only; about 8 minutes, deterministic:
    for f in momentum value_carry stat_arb volatility events; do python3 course_lab/experiments/i4_$f.py > /dev/null; done
    python3 course_lab/experiments/i4_bakeoff.py

THE FIELD (each family's representative was fixed in its own lesson, BEFORE this run; the 'family' is every variant that lesson tried):
  momentum        I4.1  momentum_120_5, long-short deciles, rebalance weekly              family: the 3 x 3 formation x skip grid (9 columns)
  residual rev.   I4.3  beta+sector residual 5-day reversal, large-cap half, every 2 days  family: its 9 reversal variants and 3 pairs books
  value           I4.2  B/P with the filing lag (SIMULATED extension, 'bleed' world)        family: value_bp, value_fresh_price, value_price_only
  event drift     I4.5  surprise at the announcement timestamp, hold 20 days (SIMULATED)    family: the 5 timestamp-join variants (the two leaky joins are bugs, not candidates)
  short variance  I4.4  variance-swap seller on the market factor (SIMULATED, ASSUMED costs) family: its 6 variants. It is a sleeve, not a stock book, so it does not run through factory.evaluate
  breakout        C1    Strategy Zero 20/10 (the comparator)                                family: 6 breakout settings run here
  raw reversal    C1    the 5-day reversal book (the comparator)                            family: raw / sector 5-day reversals from I4.3
IDENTICAL RULES, for every row: T+1 open, costs at 1x and 2x, one extra day of lag, the same 3,024 days, the same CPCV (10 groups, 3 test: 36 paths), PBO
(16 blocks), stationary-bootstrap 95% interval, deflated Sharpe with the SAME true N, and the same pre-registered confirmation on 10 fresh markets (seeds 101-110).
The gate logic is Module I2's `i2_rescore.evaluate`, reading the frozen file course_lab/demos/i2_6_policy_v1.yaml. Nothing in the policy is changed here.
TRUE N = Course 1 capstone registry (89) + the I3 momentum lineage (32) + every registry row written in I4.1-I4.6. Re-runs of one configuration count again: N is an upper bound.
Outputs (course_lab/outputs/L2/i4/): bakeoff_table.csv bakeoff_gates.csv bakeoff_rank_probs.csv bakeoff_confirmation.csv bakeoff_n_ledger.json bakeoff_memos.json
  bakeoff_curves_monthly.csv bakeoff_summary.json trials_i4_6.jsonl
Nothing here is a real-world number.
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i4_common as C  # noqa: E402
from i4_common import START, OUT  # noqa: E402
import i4_momentum as MOM  # noqa: E402
import i4_stat_arb as SA  # noqa: E402
import i4_value_carry as VAL  # noqa: E402
import i4_events as EV  # noqa: E402
import i4_volatility as VOL  # noqa: E402
import i2_rescore as R  # noqa: E402
import i2_common as C2  # noqa: E402
from evalkit import stationary_bootstrap_indices, sharpe_ratio  # noqa: E402
from factory import FactoryConfig, FeatureCache, TrialRegistry, evaluate, momentum_120_5, panel_from_gtm, reversal_5d, strategy_zero  # noqa: E402
from factory.data import GTMData  # noqa: E402
import quantkit as qk  # noqa: E402

warnings.filterwarnings("ignore")
CONFIRM_SEEDS = list(range(101, 111))
ORDER = ["momentum 120/5", "residual reversal (large-cap)", "value (B/P, filing lag)", "event drift (timestamp join)", "short variance sleeve", "breakout 20/10 (Strategy Zero)", "raw 5-day reversal"]
WORLD = {"momentum 120/5": "GTM", "residual reversal (large-cap)": "GTM", "breakout 20/10 (Strategy Zero)": "GTM", "raw 5-day reversal": "GTM",
         "value (B/P, filing lag)": "GTM + simulated value extension", "event drift (timestamp join)": "GTM + simulated event extension", "short variance sleeve": "GTM market factor + simulated variance swap"}
TRUTH = {"momentum 120/5": "planted slow momentum (thin; part of its P&L is the delisting rule)", "residual reversal (large-cap)": "planted 5-day reversal: real, fast, dies after costs",
         "value (B/P, filing lag)": "planted value premium with a 4-year bleed (simulated)", "event drift (timestamp join)": "planted post-event drift (simulated)",
         "short variance sleeve": "planted variance risk premium by ASSUMPTION m = 1.15 (simulated)", "breakout 20/10 (Strategy Zero)": "no edge planted", "raw 5-day reversal": "planted 5-day reversal: real, fast, dies after costs"}


def fam_cols(name: str, cols: list[str]) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(OUT, name))
    return df[cols]


def stress_runs(strategy, panel, cache):
    """Net returns at 2x costs and with one extra day of lag (t+2 open). Re-runs of the SAME configuration, so unregistered (not new variants)."""
    c2 = FactoryConfig(cost_mult=2.0, lags=(), cost_sweep=())
    cl = FactoryConfig(cost_mult=1.0, execution="t+2_open", lags=(), cost_sweep=())
    return evaluate(strategy, c2, data=panel, cache=cache).net_returns, evaluate(strategy, cl, data=panel, cache=cache).net_returns


def n_ledger(reg6: TrialRegistry) -> dict:
    led = {"Course 1 capstone registry (E10): 60 breakout + 28 momentum + 1 reversal": len(pd.read_csv(os.path.join(C.L1, "e10", "capstone_trials.csv")))}
    with open(os.path.join(C.L2, "i3", "lab_verdict.json")) as f:
        led["I3 momentum lineage (21 earlier variants + 11 lab runs)"] = int(json.load(f)["trial_counter"]["n_total"])
    for k, lesson in (("I4.1 momentum", "i4_1"), ("I4.2 value and carry", "i4_2"), ("I4.3 stat arb", "i4_3"), ("I4.4 volatility", "i4_4"), ("I4.5 events", "i4_5")):
        rg = TrialRegistry(os.path.join(OUT, f"trials_{lesson}.jsonl"))
        ok, msg = rg.verify()
        assert ok, msg
        led[f"{k} (registry rows, chain verified)"] = rg.n
    led["I4.6 this lab (registry rows)"] = reg6.n
    return led


def main() -> None:
    t0 = time.time()
    P = C2.parse_flat_yaml(R.POLICY_PATH)
    assert P["policy"] == "policy-v1" and P["frozen_on"] == "2026-10-26"
    reg6 = C.fresh_registry("i4_6")
    cache = FeatureCache()
    cfg = FactoryConfig(cost_mult=1.0)
    panel = GTMData().load(cfg)
    g = panel.g

    # ---------- the worlds ----------
    g_val, aux_val = VAL.build_world(g, "bleed")
    panel_val = panel_from_gtm(g_val)
    g_ev, events = EV.build_world(g)
    panel_ev = panel_from_gtm(g_ev)

    # ---------- registered, official bake-off runs (one row per contender) + the breakout family ----------
    official = {
        "momentum 120/5": (momentum_120_5(), panel),
        "residual reversal (large-cap)": (SA.FINALIST(), panel),
        "value (B/P, filing lag)": (VAL.make_strategies(aux_val, "bleed")[VAL.FINALIST_NAME], panel_val),
        "event drift (timestamp join)": (EV.event_strategy(events, g.r.shape, "timestamp", EV.HOLD_HONEST), panel_ev),
        "breakout 20/10 (Strategy Zero)": (strategy_zero(20, 10), panel),
        "raw 5-day reversal": (reversal_5d(), panel),
    }
    sheets, head, p2x, plag = {}, {}, {}, {}
    for name, (st, pw) in official.items():
        ts = evaluate(st, cfg, data=pw, registry=reg6, cache=cache)
        sheets[name] = ts
        head[name] = ts.net_returns
        p2x[name], plag[name] = stress_runs(st, pw, cache)
        print(name, "|", ts.headline(), flush=True)
    breakout_fam = {}
    for lb, hd in ((10, 10), (20, 5), (20, 20), (40, 10), (80, 10)):
        ts = evaluate(strategy_zero(lb, hd), cfg, data=panel, registry=reg6, cache=cache)
        breakout_fam[ts.strategy] = ts.net_returns
    breakout_fam["breakout_20_10"] = head["breakout 20/10 (Strategy Zero)"]
    # the sleeve
    vs = VOL.sleeve(g.mkt)
    head["short variance sleeve"] = vs["net"][START:]
    p2x["short variance sleeve"] = VOL.sleeve(g.mkt, cost_mult=2.0)["net"][START:]
    lagged = VOL.sleeve(g.mkt)
    ratio = g.mkt[2:] ** 2 / (VOL.M_PRIMARY * lagged["vol"][:-2]) ** 2 * 252 / 252                    # strike set one day earlier (staler forecast)
    plag["short variance sleeve"] = np.concatenate([[0.0, 0.0], VOL.THETA * (1 - ratio) - VOL.COST_SHARE * VOL.THETA])[START:]

    # ---------- family matrices (variants each lesson tried) ----------
    F = {
        "momentum 120/5": fam_cols("fam_momentum.csv", list(pd.read_csv(os.path.join(OUT, "fam_momentum.csv")).columns)),
        "residual reversal (large-cap)": pd.read_csv(os.path.join(OUT, "fam_statarb.csv")).filter(regex="^(rev_beta_sector|pairs)"),
        "value (B/P, filing lag)": fam_cols("fam_value.csv", ["value_bp", "value_fresh_price", "value_price_only"]),
        "event drift (timestamp join)": pd.read_csv(os.path.join(OUT, "fam_events.csv")).filter(regex="^event_timestamp"),
        "short variance sleeve": pd.read_csv(os.path.join(OUT, "fam_vol.csv")),
        "breakout 20/10 (Strategy Zero)": pd.DataFrame(breakout_fam),
        "raw 5-day reversal": fam_cols("fam_statarb.csv", ["rev_raw_5d_every1", "rev_sector_5d_every1", "rev_raw_5d_every3"]),
    }
    # internal consistency: each headline series is a column of its own family matrix
    own = {"momentum 120/5": "momentum_120_5", "residual reversal (large-cap)": SA.FINALIST().name, "value (B/P, filing lag)": "value_bp",
           "event drift (timestamp join)": EV.event_strategy(events, g.r.shape, "timestamp", EV.HOLD_HONEST).name, "short variance sleeve": "short_var_m1.15_lam0.94",
           "breakout 20/10 (Strategy Zero)": "breakout_20_10", "raw 5-day reversal": "rev_raw_5d_every1"}
    for k, col in own.items():
        assert np.allclose(F[k][col].to_numpy(), head[k], atol=2e-6), f"family column for {k} differs from the official run"
    assert round(qk.sharpe(head["raw 5-day reversal"]), 2) == -8.37 and round(qk.sharpe(head["breakout 20/10 (Strategy Zero)"]), 2) == 0.01 and round(qk.sharpe(head["momentum 120/5"]), 2) == 0.54

    # ---------- pre-registered confirmation: the same fixed finalists on 10 NEW markets ----------
    conf = {k: [] for k in ORDER}
    for s in CONFIRM_SEEDS:
        cs = dataclasses.replace(cfg, market_seed=s, lags=(), cost_sweep=())
        pw = GTMData().load(cs)
        gs = pw.g
        for name, st in (("momentum 120/5", momentum_120_5()), ("residual reversal (large-cap)", SA.FINALIST()), ("breakout 20/10 (Strategy Zero)", strategy_zero(20, 10)), ("raw 5-day reversal", reversal_5d())):
            conf[name].append(evaluate(st, cs, data=pw, cache=cache).net["sharpe"])
        gv, av = VAL.build_world(gs, "bleed", seed=VAL.PARAMS["seed"])
        conf["value (B/P, filing lag)"].append(evaluate(VAL.make_strategies(av, "bleed")[VAL.FINALIST_NAME], cs, data=panel_from_gtm(gv), cache=cache).net["sharpe"])
        ge, ee = EV.build_world(gs)
        conf["event drift (timestamp join)"].append(evaluate(EV.event_strategy(ee, gs.r.shape, "timestamp", EV.HOLD_HONEST, world=f"events_seed{s}"), cs, data=panel_from_gtm(ge), cache=cache).net["sharpe"])
        conf["short variance sleeve"].append(qk.sharpe(VOL.sleeve(gs.mkt)["net"][START:]))
        print("confirmation seed", s, {k: round(v[-1], 2) for k, v in conf.items()}, f"{time.time() - t0:.0f}s", flush=True)
    cdf = pd.DataFrame({"seed": CONFIRM_SEEDS, **{k: np.round(v, 2) for k, v in conf.items()}})
    C.save_csv("bakeoff_confirmation", cdf)

    # ---------- the true N and the policy gates ----------
    ledger = n_ledger(reg6)
    n_true = int(sum(ledger.values()))
    gate_rows, results = [], {}
    for name in ORDER:
        res = R.evaluate(name, head[name], F[name].to_numpy(), p2x[name], plag[name], np.array(conf[name]), n_true, P)
        results[name] = res
        for gt in res["gates"]:
            gate_rows.append({"contender": name, **gt})
    pd.DataFrame(gate_rows).to_csv(os.path.join(OUT, "bakeoff_gates.csv"), index=False, float_format="%.4f")

    # ---------- rank with uncertainty: ONE set of paired stationary-bootstrap resamples for every contender ----------
    M = np.column_stack([head[k] for k in ORDER])
    idx = stationary_bootstrap_indices(len(M), 14, 2000, seed=20261026)
    shp = np.stack([(M[i].mean(axis=0) / M[i].std(axis=0, ddof=1)) * np.sqrt(252) for i in idx])          # (2000, 7)
    rank = (-shp).argsort(axis=1).argsort(axis=1) + 1
    rp = pd.DataFrame({"contender": ORDER, "net_sharpe": [round(qk.sharpe(head[k]), 2) for k in ORDER], "ci_lo": np.round(np.percentile(shp, 2.5, axis=0), 2),
                       "ci_hi": np.round(np.percentile(shp, 97.5, axis=0), 2), "p_rank_1_pct": np.round(100 * (rank == 1).mean(axis=0), 1),
                       "p_top_3_pct": np.round(100 * (rank <= 3).mean(axis=0), 1), "median_rank": np.median(rank, axis=0), "p_last_pct": np.round(100 * (rank == len(ORDER)).mean(axis=0), 1)})
    C.save_csv("bakeoff_rank_probs", rp)

    # ---------- the table ----------
    trows = []
    for name in ORDER:
        e = results[name]["evidence"]
        trows.append({"contender": name, "world": WORLD[name], "truth": TRUTH[name], "net_sharpe": round(e["headline_net_sharpe"], 2), "ci_lo": round(e["ci_lo"], 2), "ci_hi": round(e["ci_hi"], 2),
                      "net_sharpe_2x": round(e["net_sharpe_2x_costs"], 2), "lag_retention": round(e["lag_retention"], 2), "t_stat": round(e["t_stat"], 2), "dsr": round(e["dsr"], 3), "pbo": round(e["pbo"], 2),
                      "cpcv_median": round(e["cpcv_median"], 2), "cpcv_p5": round(e["cpcv_p5"], 2), "confirmation_median": round(e["confirmation_median"], 2),
                      "confirmation_share_positive": e["confirmation_share_positive"], "family_size": F[name].shape[1], "verdict": results[name]["verdict"],
                      "gates_failed": len(results[name]["failed_gates"]), "failed": "; ".join(results[name]["failed_gates"])})
    table = pd.DataFrame(trows)
    C.save_csv("bakeoff_table", table)
    C.save_csv("bakeoff_curves_monthly", C.monthly_growth({k: head[k] for k in ORDER}), index=True)

    # ---------- retirement memos: idea, test, N, verdict, what would change my mind ----------
    change = {"momentum 120/5": "a positive net Sharpe in at least 7 of 10 fresh markets AND a net edge that survives removing the delisting days",
              "residual reversal (large-cap)": "costs below about half of today's per-unit cost, or a faster execution venue; nothing in the signal itself",
              "value (B/P, filing lag)": "a pre-registered second world in which the same premium survives, and a drawdown rule decided before the next bleed",
              "event drift (timestamp join)": "real announcement timestamps, with the drift still there after costs on out-of-sample quarters",
              "short variance sleeve": "a tail gate in the policy (worst day against average earnings) and a payoff test on real option data",
              "breakout 20/10 (Strategy Zero)": "nothing: killed in Course 1 and again here",
              "raw 5-day reversal": "nothing at these costs: real but too fast"}
    memos = {}
    for name in ORDER:
        e = results[name]["evidence"]
        memos[name] = {"idea": f"{name}: {TRUTH[name]}", "test": f"policy-v1 at identical costs; net Sharpe {e['headline_net_sharpe']:.2f} (95% CI {e['ci_lo']:.2f} to {e['ci_hi']:.2f}), 2x costs {e['net_sharpe_2x_costs']:.2f}, 10 fresh markets: median {e['confirmation_median']:.2f}",
                       "N": n_true, "verdict": results[name]["verdict"], "what_would_change_my_mind": change[name]}
    with open(os.path.join(OUT, "bakeoff_memos.json"), "w") as f:
        json.dump(memos, f, indent=2)

    ok, msg = reg6.verify()
    summary = {"policy": P["policy"], "frozen_on": P["frozen_on"], "n_true": n_true, "n_ledger": ledger, "verdicts": {k: results[k]["verdict"] for k in ORDER},
               "registry_i4_6": {"rows": reg6.n, "verify": msg}, "table": trows, "rank_probs": rp.to_dict("records"), "confirmation_seeds": f"{CONFIRM_SEEDS[0]}-{CONFIRM_SEEDS[-1]}",
               "momentum_sr0_expected_best": round(results["momentum 120/5"]["evidence"]["sr0"], 2), "event_sr0": round(results["event drift (timestamp join)"]["evidence"]["sr0"], 2)}
    C.save_json("bakeoff_summary", summary)
    C.save_json("bakeoff_n_ledger", {"n_true": n_true, "parts": ledger, "note": "upper bound: a re-run of one configuration counts again"})
    pd.set_option("display.width", 280, "display.max_columns", 40)
    print(table.drop(columns=["truth", "failed"]).to_string(index=False))
    print(rp.to_string(index=False))
    print(cdf.to_string(index=False))
    print(json.dumps(ledger, indent=1), n_true, f"| {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
