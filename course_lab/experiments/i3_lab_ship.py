"""I3.6 lab: ship one cross-sectional strategy through the factory (course_lab/factory, Module I1) and the evaluation kit (course_lab/evalkit, Module I2).

Run (system Python is enough: numpy + pandas only; about 35 seconds):
    python3 course_lab/experiments/i3_lab_ship.py

The factory and evalkit are imported READ-ONLY. Everything defined here (one Signal class) lives in this file.

THE STRATEGY (pre-registered before the grid was run, from lessons I3.1-I3.5): the Course 1 momentum edge, shipped properly.
    feature   factory Momentum(120, 5): the return from t-125 to t-5, point-in-time
    universe  market cap >= US$0.5bn on the decision date, applied BEFORE ranking (I3.3: universe, then neutralise, then rank)
    signal    percentile rank WITHIN sector, per date (neutralise first; every statistic uses only that date)
    portfolio factory DecileLongShort: long the top 10%, short the bottom 10%, equal weight, gross 2.0, rebalance every 21 days (I3.1: match the
              rebalance to the signal's slow decay)
    execution next open (T+1), costs at 1x, evaluated by factory.evaluate with a TrialRegistry
THE GRID (what 'N' counts here): rebalance {5, 21 days} x neutral {no, yes} x tradable universe {no, yes} = 8 variants, plus 2 extra rebalance intervals
for the full pipeline (10 and 42 days) and 1 'AI-written' variant with a seeded leak = 11 factory runs, every one in the registry. The shipped
candidate was fixed in advance; the other ten are ablations and controls. Earlier lessons already ran 21 variants of this same idea (7 rebalance
intervals in I3.1, 7 pipelines in I3.3, 7 mappings in I3.4; read from their trial_counter fields), so the N used for deflation is 21 + 11 = 32.

POLICY: the real policy-v1 of lesson I2.6 (course_lab/demos/i2_6_policy_v1.yaml, frozen 2026-10-26), run through the SAME gate engine as the I2.6 lab
(course_lab/experiments/i2_rescore.py, function evaluate, imported read-only). Nothing is retyped here: every threshold is read from the policy file.
    kill lines     headline net Sharpe >= 0.50 (the market) | CPCV 5th-percentile path Sharpe > 0 | one more day of lag keeps >= 75% of the net Sharpe
    promote lines  CPCV median path >= 0.50 | DSR >= 0.95 (N counted below) | PBO <= 0.20 | bootstrap 95% CI lower bound > 0 | net Sharpe at 2x costs > 0
                   | t >= 3.0 | pre-registered confirmation on 10 NEW markets (seeds 101-110): median net Sharpe > 0 and >= 70% positive
    verdict        KILL if any kill line trips; PROMOTE only if every promote line passes; otherwise HOLD
The 'family' the policy searches over (CPCV, PBO, the spread of Sharpe ratios in the DSR) is the ten honest grid variants (trials 1-10); the seeded-leak
control (trial 11) is excluded from the family but counted in N. Lab audits that are NOT part of policy-v1 and are reported beside it: exposures
(largest net sector bet < 5% of capital, |beta| < 0.15), the feature perturbation test, the whole-pipeline truncation test, and 40 random 20-stock books.

Outputs go to course_lab/outputs/L2/i3/ :
  lab_ladder.csv        one row per factory run: net and gross Sharpe, net at 2x and 3x, turnover, the lag test, exposures, trial number
  lab_verdict.json      the candidate under policy-v1 (ten gates, verdict, evidence), the confirmation markets, random-book comparison, audits, N
  lab_confirmation.csv  the candidate's net Sharpe on the ten fresh markets (seeds 101-110)
  lab_trials.jsonl      the registry written by the factory during this run (rewritten on every run)
  lab_curves_monthly.csv growth of $1: the shipped candidate (net), the naive Course 1 book (net) and the market
Nothing here is a real-world number.
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from i3_common import OUT, START, rebalance_rows, save_csv, save_json, sector_net, tear, within_sector_rank
from evalkit import sharpe_ci
from factory import FactoryConfig, FeatureCache, Strategy, TrialRegistry, evaluate, momentum_120_5
from factory.contracts import Context
from factory.data import GTMData
from factory.execution import GTMExecution
from factory.parts import DecileLongShort, Momentum, PassThrough
from factory.testing import perturbation_gap, truncate_panel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i2_common as C2  # noqa: E402  (Module I2's helpers, read-only: the policy-file reader)
import i2_rescore as R2  # noqa: E402  (Module I2's policy engine, read-only: evaluate() applies policy-v1 to one candidate)

warnings.filterwarnings("ignore")
CAP_FLOOR_BN = 0.5
SHIPPED = dict(every=21, neutral=True, tradable=True)
PRE_LAB_TRIALS = {"I3.1 rebalance intervals (momentum)": 7, "I3.3 order-of-operations pipelines": 7, "I3.4 score-to-weight mappings": 7}
AUDIT = {"sector_bet_max_pct": 5.0, "abs_beta_max": 0.15}
REGISTRY = os.path.join(OUT, "lab_trials.jsonl")
TRUNCATION_DAYS = (300, 900, 1500, 2100, 2800)


@dataclass(frozen=True)
class LabSignal:
    """Universe -> neutralise -> rank, all point-in-time. leak=True is the 'AI-written' version: it neutralises with each sector's
    average score over the WHOLE history (one pandas groupby away from looking right)."""
    feature_name: str
    neutral: bool = True
    cap_floor_bn: float | None = CAP_FLOOR_BN
    leak: bool = False

    def score(self, ctx: Context, features):
        x = features[self.feature_name]
        g = ctx.panel.g
        uni = ctx.universe & np.isfinite(x)
        if self.cap_floor_bn is not None:
            uni = uni & (g.cap_bn >= self.cap_floor_bn)
        if self.leak:
            out = np.full(x.shape, np.nan)
            for s in range(int(g.sector.max()) + 1):
                m = uni & (g.sector == s)
                out = np.where(m, x - np.nanmean(np.where(m, x, np.nan)), out)         # the mean of the sector's score over ALL dates
            return out
        if self.neutral:
            return within_sector_rank(x, g.sector, uni)
        return pd.DataFrame(np.where(uni, x, np.nan)).rank(axis=1, pct=True).to_numpy()


def make_strategy(every: int, neutral: bool, tradable: bool, leak: bool = False) -> Strategy:
    feat = Momentum(120, 5)
    name = f"lab_mom_{every}d_{'leaky_neutral' if leak else ('neutral' if neutral else 'raw')}_{'tradable' if tradable else 'all'}"
    return Strategy(name=name, family="momentum", features=(feat,),
                    signal=LabSignal(feat.name, neutral=neutral, cap_floor_bn=CAP_FLOOR_BN if tradable else None, leak=leak),
                    portfolio=DecileLongShort(0.1, every))


def pipeline_weights(strategy: Strategy, panel, config) -> np.ndarray:
    """features -> signal -> portfolio, exactly as evaluate() runs them, but returning the weights."""
    ctx = Context(panel, config, config.rng())
    feats = {f.name: np.asarray(f.compute(panel)) for f in strategy.features}
    return strategy.portfolio.weights(ctx, strategy.signal.score(ctx, feats))


def truncation_gap(strategy, panel, config, W) -> float:
    gaps = []
    for t in TRUNCATION_DAYS:
        Wt = pipeline_weights(strategy, truncate_panel(panel, t), config)
        gaps.append(float(np.abs(Wt[t] - W[t]).max()))
    return max(gaps)


def trailing_beta(g, window: int = 126) -> np.ndarray:
    R, m = pd.DataFrame(g.r), pd.Series(g.mkt)
    return (R.rolling(window, min_periods=100).cov(m) / m.rolling(window, min_periods=100).var().to_numpy()[:, None]).to_numpy()


def exposures(W, g, beta, size_z, mom_z):
    rows = [t for t in rebalance_rows(W, 1) if t >= START]            # every date with a book
    secs = sector_net(W, g.sector, rows)
    return {"largest_net_sector_bet_pct": round(100 * float(np.abs(secs).max(axis=1).mean()), 1),
            "beta": round(float(np.mean([np.nansum(W[t] * np.nan_to_num(beta[t])) for t in rows])), 3),
            "size_exposure_z": round(float(np.mean([np.nansum(W[t] * np.nan_to_num(size_z[t])) for t in rows])), 2),
            "momentum_exposure_z": round(float(np.mean([np.nansum(W[t] * np.nan_to_num(mom_z[t])) for t in rows])), 2)}


def monthly_growth(series: dict) -> pd.DataFrame:
    df = pd.DataFrame({k: np.cumprod(1 + np.asarray(v)) for k, v in series.items()})
    df = df.iloc[np.arange(20, len(df), 21)].reset_index(drop=True)
    df.index = [f"Y{(i // 12) + 1:02d}-M{(i % 12) + 1:02d}" for i in range(len(df))]
    df.index.name = "month"
    return df


def main():
    if os.path.exists(REGISTRY):
        os.remove(REGISTRY)
    reg = TrialRegistry(REGISTRY, clock=lambda: "2026-10-26T00:00:00Z")   # fixed clock: reruns write an identical log
    cache = FeatureCache()
    cfg = FactoryConfig(cost_mult=1.0)
    cfg_shipped = FactoryConfig(cost_mult=1.0, monkeys=40)
    panel = GTMData().load(cfg)
    g = panel.g
    pre_lab = sum(PRE_LAB_TRIALS.values())
    with open(os.path.join(OUT, "horizons.json")) as f:
        assert json.load(f)["trial_counter"]["per_signal"] == 7
    with open(os.path.join(OUT, "neutral.json")) as f:
        assert len(json.load(f)["pipelines"]) == 7
    with open(os.path.join(OUT, "construct.json")) as f:
        assert len(json.load(f)["maps"]) == 7

    # ---- the grid: every variant goes through the one door ----
    grid = [(5, False, False), (5, False, True), (5, True, False), (5, True, True), (21, False, False), (21, False, True), (21, True, False), (21, True, True),
            (10, True, True), (42, True, True)]
    strategies = {}
    for every, neutral, tradable in grid:
        strategies[(every, neutral, tradable, False)] = momentum_120_5() if (every, neutral, tradable) == (5, False, False) else make_strategy(every, neutral, tradable)
    strategies[(21, True, True, True)] = make_strategy(21, True, True, leak=True)

    sheets, weights = {}, {}
    for key, st in strategies.items():
        c = cfg_shipped if key == (21, True, True, False) else cfg
        sheets[key] = evaluate(st, c, data=panel, registry=reg, cache=cache)
        weights[key] = pipeline_weights(st, panel, c)
        print(sheets[key].headline(), flush=True)

    # ---- exposures, audits ----
    beta = trailing_beta(g)
    elig = panel.pit & (g.age >= 130)
    from i3_common import cs_z, momentum_signal
    mom, _ = momentum_signal(g, panel.pit)
    size_z, mom_z = cs_z(np.where(elig, np.log(g.cap_bn), np.nan), elig), cs_z(mom, elig)
    feat_gap = perturbation_gap(Momentum(120, 5), panel)

    rows = []
    for key, ts in sheets.items():
        every, neutral, tradable, leak = key
        W = weights[key]
        ex = exposures(W, g, beta, size_z, mom_z)
        row = {"strategy": ts.strategy, "rebalance_every_days": every, "neutral": neutral, "tradable_universe": tradable, "seeded_leak": leak,
               "trial_number": ts.run["trial"], "gross_sharpe": ts.gross["sharpe"], "net_sharpe": ts.net["sharpe"], "net_sharpe_2x": ts.cost_net_sharpe["2x"],
               "net_sharpe_3x": ts.cost_net_sharpe["3x"], "lag_gross_t1_open": ts.lag_gross_sharpe["t+1_open"], "lag_gross_t2_open": ts.lag_gross_sharpe["t+2_open"],
               "turnover_x_per_year": ts.turnover_x, "cost_drag_pct_per_year": ts.cost_drag_pct, "max_dd_pct": ts.net["max_dd_pct"], **ex}
        rows.append(row)
    ladder = pd.DataFrame(rows)

    audits = {}
    for key in ((5, False, False, False), (21, True, True, False), (21, True, True, True)):
        st = strategies[key]
        c = cfg_shipped if key == (21, True, True, False) else cfg
        audits[st.name] = {"feature_perturbation_gap": feat_gap, "pipeline_truncation_gap": truncation_gap(st, panel, c, weights[key])}
        audits[st.name]["pipeline_truncation_passed"] = bool(audits[st.name]["pipeline_truncation_gap"] < 1e-12)
    ladder["pipeline_truncation_gap"] = [audits.get(n, {}).get("pipeline_truncation_gap", np.nan) for n in ladder.strategy]
    save_csv("lab_ladder", ladder, index=False)

    # ---- the verdict on the pre-registered candidate: policy-v1, through the I2.6 gate engine ----
    key = (21, True, True, False)
    ts = sheets[key]
    row = ladder[ladder.strategy == ts.strategy].iloc[0]
    n_lab = reg.n
    n_total = pre_lab + n_lab
    P = C2.parse_flat_yaml(R2.POLICY_PATH)
    assert P["policy"] == "policy-v1" and P["frozen_on"] == "2026-10-26"
    sim = GTMExecution()
    W = weights[key]
    p2x = sim.run(panel, W, dataclasses.replace(cfg, cost_mult=2.0)).net[START:]                  # the same weights, double costs
    plag = sim.run(panel, W, dataclasses.replace(cfg, execution="t+2_open")).net[START:]          # the same weights, one more day of delay
    honest_keys = [k for k in sheets if not k[3]]                                                 # the family: trials 1-10 (the seeded leak is a control)
    family = np.column_stack([sheets[k].net_returns for k in honest_keys])
    cf = P["confirmation"]
    fresh_rows = []
    for seed in range(cf["first_seed"], cf["first_seed"] + cf["n_markets"]):                    # the SAME fixed strategy on 10 NEW markets
        cfg_s = FactoryConfig(cost_mult=1.0, market_seed=seed)
        panel_s = GTMData().load(cfg_s)
        net_s = sim.run(panel_s, pipeline_weights(strategies[key], panel_s, cfg_s), cfg_s).net[START:]
        fresh_rows.append({"seed": seed, "net_sharpe": R2.sr(net_s), "market_sharpe": R2.sr(panel_s.g.mkt[START:])})
    conf = pd.DataFrame(fresh_rows)
    save_csv("lab_confirmation", conf.round(4), index=False)
    res = R2.evaluate(ts.strategy, ts.net_returns, family, p2x, plag, conf.net_sharpe.to_numpy(), n_total, P)
    ev = res["evidence"]
    ci = sharpe_ci(ts.net_returns, n_boot=P["bootstrap"]["n_boot"], seed=P["bootstrap"]["seed"])      # the policy's own bootstrap: same interval as in the gates
    assert abs(ci["lo"] - ev["ci_lo"]) < 1e-12
    mk = ts.random_net_sharpe
    naive = sheets[(5, False, False, False)]
    lab_audits = {
        "exposures": {"largest_net_sector_bet_pct": row.largest_net_sector_bet_pct, "beta": row.beta, "size_exposure_z": row.size_exposure_z,
                      "momentum_exposure_z": row.momentum_exposure_z, "threshold": f"sector bet < {AUDIT['sector_bet_max_pct']}% and |beta| < {AUDIT['abs_beta_max']}",
                      "passed": bool(row.largest_net_sector_bet_pct < AUDIT["sector_bet_max_pct"] and abs(row.beta) < AUDIT["abs_beta_max"])},
        "leakage": {**audits[ts.strategy], "passed": bool(feat_gap == 0.0 and audits[ts.strategy]["pipeline_truncation_passed"])},
        "random_books": {**mk, "candidate_net_sharpe": ts.net["sharpe"], "passed": bool(ts.net["sharpe"] > mk["p95"])},
    }
    verdict = {
        "candidate": ts.strategy, "pre_registered": "yes: fixed before the grid ran (see the docstring)", "headline": ts.headline(),
        "policy": {"name": P["policy"], "frozen_on": P["frozen_on"], "file": "course_lab/demos/i2_6_policy_v1.yaml"},
        "verdict": res["verdict"], "failed_gates": res["failed_gates"], "n_gates_passed": int(sum(g_["passed"] for g_ in res["gates"])), "n_gates": len(res["gates"]),
        "gates": [{**g_, "threshold": round(float(g_["threshold"]), 4), "value": round(float(g_["value"]), 4)} for g_ in res["gates"]],
        "evidence": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in ev.items()},
        "bootstrap": {"se": round(ci["se"], 3), "block_len": ci["block_len"], "n_boot": ci["n_boot"], "p_below_zero": round(ci["p_below_zero"], 4)},
        "cpcv_path_sharpes_min_max": [round(float(res["paths"].min()), 3), round(float(res["paths"].max()), 3)],
        "confirmation_markets": {"seeds": f"{cf['first_seed']}-{cf['first_seed'] + cf['n_markets'] - 1}", "net_sharpes": [round(float(x), 2) for x in conf.net_sharpe],
                                 "market_sharpe_median": round(float(conf.market_sharpe.median()), 2)},
        "gross": ts.gross, "net": ts.net, "market": ts.market, "naive_course1_book": {"net_sharpe": naive.net["sharpe"], "gross_sharpe": naive.gross["sharpe"], "turnover_x": naive.turnover_x},
        "lab_audits": lab_audits, "audits": audits,
        "trial_counter": {"pre_lab": PRE_LAB_TRIALS, "pre_lab_total": pre_lab, "lab_factory_runs": n_lab, "n_total": n_total, "registry_rows": reg.n,
                          "registry_verify": reg.verify(expected_n=n_lab)[1], "rows_anchor": reg.anchor()[0]},                   # the head hash holds timestamps, so it is not saved: the output stays deterministic
        "seeded_leak": {"strategy": "lab_mom_21d_leaky_neutral_tradable", **audits["lab_mom_21d_leaky_neutral_tradable"],
                        "gross_sharpe": sheets[(21, True, True, True)].gross["sharpe"], "net_sharpe": sheets[(21, True, True, True)].net["sharpe"],
                        "clean_twin_gross_sharpe": ts.gross["sharpe"], "clean_twin_net_sharpe": ts.net["sharpe"]},
        "ablation_note": "the 2 x 2 x 2 factorial at 5 and 21 days is in lab_ladder.csv",
    }
    save_json("lab_verdict", verdict)
    curves = monthly_growth({"lab_candidate_net": ts.net_returns, "naive_momentum_net": naive.net_returns, "market": g.mkt[START:]})
    save_csv("lab_curves_monthly", curves)

    pd.set_option("display.width", 260)
    print(ladder.drop(columns=["seeded_leak"]).to_string())
    print(f"\n== policy-v1 on {ts.strategy}: {res['verdict']}   (N = {n_total})")
    for g_ in verdict["gates"]:
        print(f"  [{'pass' if g_['passed'] else 'FAIL'}] {g_['kind']:7s} {g_['gate']:42s} value {g_['value']:>8}  threshold {g_['threshold']}")
    print("evidence:", verdict["evidence"])
    print("confirmation:", verdict["confirmation_markets"])
    print("lab audits:", json.dumps(lab_audits, default=str))
    print("trial counter:", verdict["trial_counter"])


if __name__ == "__main__":
    main()
