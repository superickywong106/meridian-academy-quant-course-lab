"""I6.6 lab: build an LLM-derived signal end to end, and put it on trial under the Factory's policy.

Run (numpy + pandas only; about 3 minutes, deterministic):
    python3 course_lab/experiments/i6_llm_signal_lab.py

EVERYTHING HERE IS SIMULATED: a synthetic headline corpus with publication timestamps and vendor latency (i6_common.make_news), and a "hosted model" that is a
seeded function with planted reading skill, a training cutoff at the start of Y09 and a memory of every outcome before it (i6_common.sim_llm_scores). No model is
called. The factory (course_lab/factory) and the evaluation kit (course_lab/evalkit) are imported READ-ONLY; the policy engine is Module I2's
(course_lab/experiments/i2_rescore.py, function evaluate), which reads the FROZEN policy-v1 file course_lab/demos/i2_6_policy_v1.yaml. Nothing is retyped here.

THE PIPELINE (text -> LLM score -> signal -> portfolio, every step with a clock)
  corpus      80,659 headlines. published_at, vendor latency, known_at = published_at + latency, decision row = the first 20:00 run at or after known_at.
  model card  provider, model id, training cutoff (start of Y09), prompt versions, tokens per signal, data policy: written to lab_model_card.json.
  score       three paraphrased prompts, averaged (I6.2). Names hidden (I6.3). Cached by (text hash, model id, prompt version).
  feature     LLMNewsFeature: the in-force book of scores (T x N), a factory Feature. It reads an EXTERNAL corpus (it is not generated from prices), keeps
              stocks with market cap >= US$3bn, and trades items more than 1 sd from zero (sd of the scores known at each item's own decision row).
  signal      PassThrough.
  portfolio   long positive / short negative, dollar-neutral, gross 2, hold 20 days. T+1 open, 1x costs.

PRE-REGISTERED BEFORE THE GRID RAN (I6.2 and I6.3 chose the shape; the grid below only ablates it)
  Candidate A  the practitioner path: HOSTED model, entity-masked, 3-prompt average, hold 20, judged on the YEARS AFTER ITS CUTOFF ONLY (Y09-Y12, 4.0 years).
  Candidate B  the time-restricted path: same reading skill, no memory by construction (retrained yearly; equal skill is an assumption), 3-prompt average,
               hold 20, judged on all twelve years.
  First draft  what I6.2 showed: hosted, names visible, all twelve years. It is on trial too, as the control that shows what the policy alone would have said.
THE GRID (every run is one evaluate() call and one registry row; failures are rows too): hosted-masked x {prompt 1, prompt 2, prompt 3 @ hold 20; avg3 @ hold 10, 20, 40}
  and time-restricted x the same six = 12 runs; plus the lexicon baseline, the first draft and a seeded-leak control (the date-join bug: items used one row early) = 15 runs.
N for deflation = 15 lab runs + 11 earlier variants of this idea (6 scorers in I6.2, 5 model variants in I6.3) = 26.

POLICY: policy-v1 exactly as frozen (3 kill lines, 7 promote lines). Its confirmation runs on 10 NEW markets (seeds 101-110). A new market is a history the model cannot
have memorised, so the simulated model has NO memory there. That is the point: it is the one test in policy-v1 that a leaked model fails by itself.
Lab audits beside the policy (not part of it): the cutoff audit (pre/post gap in Sharpe and in item-level IC), the feature perturbation test (rewrite prices after t),
the FEED truncation test (cut the corpus at t; rows up to t must not change) for the honest join and for the date-join control, harness parity, and the inference bill.

OUTPUTS (course_lab/outputs/L2/i6/)
  lab_trials.jsonl        the registry the factory wrote (15 rows, hash-chained, fixed clock)
  lab_ladder.csv          one row per run: net and gross Sharpe, 2x costs, turnover, pre/post cutoff Sharpe and IC, inference passes
  lab_verdict.json        three candidates under policy-v1 (ten gates each), the audits, N, the inference bill
  lab_confirmation.csv    net Sharpe of the pre-registered pipeline on the ten new markets
  lab_curves_monthly.csv  growth of $1 (net): first draft, candidate A, candidate B, the market
  lab_model_card.json     the one-page card for candidate A
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i6_common as C  # noqa: E402
import i2_common as C2  # noqa: E402  (Module I2's helpers, read-only: the policy-file reader)
import i2_rescore as R2  # noqa: E402  (Module I2's policy engine, read-only: evaluate() applies policy-v1 to one candidate)
from i6_llm_sentiment import MEMORY, OUT_TOK, OVERHEAD_TOK, rank_ic  # noqa: E402
from factory import FactoryConfig, Strategy, TrialRegistry, evaluate  # noqa: E402
from factory.contracts import Context  # noqa: E402
from factory.data import GTMData  # noqa: E402
from factory.execution import GTMExecution  # noqa: E402
from factory.parts import PassThrough  # noqa: E402
from factory.testing import perturbation_gap  # noqa: E402

warnings.filterwarnings("ignore")
MASK_LEAK = 0.25
POLICY_PATH = os.path.join(C.LAB, "demos", "i2_6_policy_v1.yaml")
REGISTRY = os.path.join(C.OUT, "lab_trials.jsonl")
PRIOR_TRIALS = {"I6.2 scorers": 6, "I6.3 model variants": 5}
MODEL_ID, MODEL_VERSION_NOTE = "sim-hosted-1", "SIMULATED; no real model"
PROMPT_VERSIONS = {"p1": "headline-tone-v1", "p2": "headline-tone-v2", "p3": "headline-tone-v3"}
CUT = C.CUTOFF - C.START                       # index of the first post-cutoff day inside series that start at START


# ------------------------------------------------------------------------------------------------ factory parts
@dataclass(frozen=True)
class LLMNewsFeature:
    """A factory Feature. Row t is the mean score of the news items in force at the close-of-day-t decision run (known by 20:00 on day t or earlier).
    The corpus and the scores are EXTERNAL inputs (a feed and a model), so rewriting prices after t cannot change a row <= t."""
    name: str
    hold: int
    corpus: Any = field(repr=False, compare=False)       # DataFrame of items (row, slot, stock_id, day)
    scores: Any = field(repr=False, compare=False)       # one score per item
    row_shift: int = 0                                   # -1 is the date-join bug
    version: str = "1"
    cap_floor: float = C.CAP_FLOOR_BN
    z_cut: float = C.Z_CUT
    lookback: int = 0

    @property
    def params(self) -> Mapping[str, Any]:
        return {"hold": self.hold, "row_shift": self.row_shift, "cap_floor_bn": self.cap_floor, "z_cut": self.z_cut, "n_items": int(len(self.corpus))}

    def compute(self, panel) -> np.ndarray:
        g, df = panel.g, self.corpus
        cap = g.cap_bn[df.day.to_numpy(), df.slot.to_numpy()]
        m = np.isfinite(cap) & (cap >= self.cap_floor)
        return C.item_book(g, panel.pit, df.row.to_numpy()[m] + self.row_shift, df.slot.to_numpy()[m], df.stock_id.to_numpy()[m], np.asarray(self.scores)[m], self.hold, z_cut=self.z_cut)


@dataclass(frozen=True)
class LongShortBook:
    """Portfolio: long the positive in-force scores, short the negative ones, dollar-neutral, gross 2."""
    gross: float = 2.0

    @property
    def gross_cap(self) -> float:
        return self.gross

    def weights(self, ctx: Context, scores: np.ndarray) -> np.ndarray:
        return C.book_to_weights(scores, ctx.universe, self.gross)


def make_strategy(name: str, corpus, scores, hold: int, row_shift: int = 0) -> Strategy:
    feat = LLMNewsFeature(name=f"llmnews_{name}__asof_2000_t", hold=hold, corpus=corpus, scores=scores, row_shift=row_shift)
    return Strategy(name=name, family="llm_news", features=(feat,), signal=PassThrough(feat.name), portfolio=LongShortBook())


def pipeline_weights(st: Strategy, panel, config) -> np.ndarray:
    ctx = Context(panel, config, config.rng())
    feats = {f.name: np.asarray(f.compute(panel)) for f in st.features}
    return st.portfolio.weights(ctx, st.signal.score(ctx, feats))


def feed_truncation_gap(st: Strategy, panel, config, cuts=(700, 1500, 2300, 3000)) -> float:
    """Cut the FEED (not the prices) at day t: only items whose decision row is <= t exist. Rows up to t of the feature must be identical.
    The honest join passes. The date-join control, which uses items one row early, fails: its row t holds items that do not exist yet at t."""
    f = st.features[0]
    full = f.compute(panel)
    gap = 0.0
    for t in cuts:
        keep = f.corpus.row.to_numpy() <= t
        cut = dataclasses.replace(f, corpus=f.corpus[keep].reset_index(drop=True), scores=np.asarray(f.scores)[keep])
        a, b = full[: t + 1], cut.compute(panel)[: t + 1]
        gap = max(gap, float(np.abs(a - b).max()))
    return gap


# ------------------------------------------------------------------------------------------------ the model variants
def model_scores(df, which: str, prompt: str, memory_on: bool = True) -> np.ndarray:
    """SIMULATED scores for one model variant. which in {hosted_visible, hosted_masked, time_restricted}; prompt in p1, p2, p3, avg3."""
    masked = which != "hosted_visible"
    memory = MEMORY if (which != "time_restricted" and memory_on) else 0.0
    ks = [0, 1, 2] if prompt == "avg3" else [int(prompt[1]) - 1]
    return np.mean([C.sim_llm_scores(df, prompt=k, masked=masked, memory=memory, cutoff_day=C.CUTOFF, mask_leak=MASK_LEAK) for k in ks], axis=0)


def window_sharpe(x, lo=0, hi=None):
    x = np.asarray(x)[lo:hi]
    return float(x.mean() / x.std(ddof=1) * math.sqrt(252))


def confirm_market(seed: int, spec: dict) -> dict:
    """One new market (a history the model has never seen: no memory). Returns net Sharpe of each pre-registered pipeline over its own window."""
    gs, pits = C.setup(seed)
    dfs = C.make_news(gs, pits, seed=61)
    out = {}
    for key, (which, hold, window) in spec.items():
        sc = model_scores(dfs, which, "avg3", memory_on=False)
        p = C.news_pnl(gs, pits, dfs, sc, hold=hold)
        net = p["net"][C.START:]
        out[key] = window_sharpe(net, CUT if window == "post" else 0)
    out["market_sharpe"] = window_sharpe(gs.mkt[C.START:], 0)
    return out


def main():
    t_start = time.time()
    C.ensure_out()
    P = C2.parse_flat_yaml(POLICY_PATH)
    assert P["policy"] == "policy-v1" and P["frozen_on"] == "2026-10-26"
    if os.path.exists(REGISTRY):
        os.remove(REGISTRY)
    reg = TrialRegistry(REGISTRY, clock=C.FIXED_CLOCK)
    cfg = FactoryConfig(cost_mult=1.0)
    panel = GTMData().load(cfg)
    g, pit = panel.g, panel.pit
    df = C.make_news(g, pit)
    m = C.cap_mask(g, df)
    d = df[m]
    pre_m, post_m = d.day.to_numpy() < C.CUTOFF, d.day.to_numpy() >= C.CUTOFF
    drift = d.drift.to_numpy()

    # earlier variants of this idea, counted into N (read from the files those lessons wrote)
    with open(os.path.join(C.OUT, "sentiment_summary.json")) as f:
        assert len(json.load(f)["scorers"]) == PRIOR_TRIALS["I6.2 scorers"]
    ladder3 = pd.read_csv(os.path.join(C.OUT, "lookahead_ladder.csv"))
    assert int((ladder3.world == "headline corpus").sum()) == PRIOR_TRIALS["I6.3 model variants"]
    n_prior = sum(PRIOR_TRIALS.values())

    # ---------- the grid ----------
    variants = []   # (name, which, prompt, hold, shift, family_tag)
    for which, tag in (("hosted_masked", "A"), ("time_restricted", "B")):
        for prompt, hold in (("p1", 20), ("p2", 20), ("p3", 20), ("avg3", 10), ("avg3", 20), ("avg3", 40)):
            variants.append((f"llm_{which}_{prompt}_h{hold}", which, prompt, hold, 0, tag))
    variants.append(("lexicon_h20", "lexicon", "lex", 20, 0, "base"))
    variants.append(("llm_hosted_visible_avg3_h20", "hosted_visible", "avg3", 20, 0, "draft"))
    variants.append(("llm_hosted_masked_avg3_h20_DATEJOIN", "hosted_masked", "avg3", 20, -1, "leak"))
    assert len(variants) == 15

    sheets, weights, scores_of, meta = {}, {}, {}, {}
    for name, which, prompt, hold, shift, tag in variants:
        sc = df.lexicon.to_numpy() + 0.0 if which == "lexicon" else model_scores(df, which, prompt)
        st = make_strategy(name, df, sc, hold, shift)
        ts = evaluate(st, cfg, data=panel, registry=reg)
        sheets[name], scores_of[name], meta[name] = ts, sc, (which, prompt, hold, shift, tag)
        weights[name] = pipeline_weights(st, panel, cfg)
        print(ts.headline(), flush=True)
    ok, msg = TrialRegistry(REGISTRY).verify(expected_n=15)
    assert ok, msg
    n_lab = reg.n
    n_total = n_lab + n_prior

    # ---------- harness parity: the factory pipeline equals the plain pipeline of I6.2 / I6.3 ----------
    ref = C.news_pnl(g, pit, df, scores_of["llm_hosted_masked_avg3_h20"])
    parity = float(np.abs(ref["net"][C.START:] - sheets["llm_hosted_masked_avg3_h20"].net_returns).max())
    assert parity < 1e-12, parity

    # ---------- the ladder ----------
    def passes(prompt):
        return 0 if prompt == "lex" else (3 if prompt == "avg3" else 1)
    rows = []
    for name, which, prompt, hold, shift, tag in variants:
        ts = sheets[name]
        gs_ = C.split_sharpes(np.concatenate([np.zeros(C.START), ts.gross_returns]))
        ns_ = C.split_sharpes(np.concatenate([np.zeros(C.START), ts.net_returns]))
        sc = scores_of[name]
        rows.append({"trial": ts.run["trial"], "strategy": name, "role": tag, "model": which, "prompt": prompt, "hold_days": hold,
                     "net_sharpe": ts.net["sharpe"], "gross_sharpe": ts.gross["sharpe"], "net_sharpe_2x": ts.cost_net_sharpe["2x"], "turnover_x_per_year": ts.turnover_x,
                     "gross_before_cutoff": gs_["sharpe_before"], "gross_after_cutoff": gs_["sharpe_after"], "net_before_cutoff": ns_["sharpe_before"], "net_after_cutoff": ns_["sharpe_after"],
                     "se_after": ns_["se_after"], "ic_before": round(rank_ic(sc[m][pre_m], drift[pre_m]), 4), "ic_after": round(rank_ic(sc[m][post_m], drift[post_m]), 4),
                     "inference_passes": passes(prompt)})
    lad = pd.DataFrame(rows)
    C.save_csv("lab_ladder.csv", lad)

    # ---------- audits ----------
    audits = {"harness_parity_max_abs_diff_net_returns": parity}
    for nm in ("llm_hosted_masked_avg3_h20", "llm_hosted_masked_avg3_h20_DATEJOIN"):
        st = make_strategy(nm, df, scores_of[nm], meta[nm][2], meta[nm][3])
        audits[nm] = {"feature_perturbation_gap": perturbation_gap(st.features[0], panel), "feed_truncation_gap": feed_truncation_gap(st, panel, cfg)}
        audits[nm]["feed_truncation_passed"] = bool(audits[nm]["feed_truncation_gap"] < 1e-12)
    dupes = float(df.text_hash.duplicated().mean())
    audits["cache"] = {"key": "sha256(text)[:12] + model id + prompt version", "duplicate_text_share_pct": round(100 * dupes, 1)}

    # ---------- the three candidates under policy-v1 ----------
    fam_names = {"A": [n for n, w, p, h, s, t in variants if t == "A"], "B": [n for n, w, p, h, s, t in variants if t == "B"]}
    sim = GTMExecution()

    def series(name, window):
        w = weights[name]
        base = sim.run(panel, w, cfg).net[C.START:]
        c2 = sim.run(panel, w, dataclasses.replace(cfg, cost_mult=2.0)).net[C.START:]
        lag = sim.run(panel, w, dataclasses.replace(cfg, execution="t+2_open")).net[C.START:]
        sl = slice(CUT, None) if window == "post" else slice(0, None)
        return base[sl], c2[sl], lag[sl]

    # new markets (no memory: the model has never seen them)
    spec = {"draft": ("hosted_visible", 20, "all"), "A": ("hosted_masked", 20, "post"), "B": ("time_restricted", 20, "all")}
    conf_rows = []
    for seed in range(101, 111):
        r = confirm_market(seed, spec)
        conf_rows.append({"seed": seed, "first_draft_net_sharpe": r["draft"], "candidate_A_net_sharpe_post_cutoff_years": r["A"], "candidate_B_net_sharpe": r["B"], "market_sharpe": r["market_sharpe"]})
        print("confirmation market", seed, flush=True)
    conf = pd.DataFrame(conf_rows)
    C.save_csv("lab_confirmation.csv", conf)

    cands = {"A": ("Candidate A: hosted, masked, post-cutoff years", "llm_hosted_masked_avg3_h20", "post", "candidate_A_net_sharpe_post_cutoff_years"),
             "B": ("Candidate B: time-restricted, all years", "llm_time_restricted_avg3_h20", "all", "candidate_B_net_sharpe"),
             "draft": ("First draft: hosted, names visible, all years", "llm_hosted_visible_avg3_h20", "all", "first_draft_net_sharpe")}
    results, evid = {}, {}
    for key, (label, name, window, col) in cands.items():
        head, p2x, plag = series(name, window)
        fam_cols = fam_names["A" if key in ("A",) else "B"] if key != "draft" else fam_names["B"] + [name]
        fam = np.array([series(n, window)[0] for n in fam_cols]).T
        r = R2.evaluate(label, head, fam, p2x, plag, conf[col].to_numpy(), n_total, P)
        results[key] = r
        e = r["evidence"]
        yrs_t3 = round((3.0 / e["headline_net_sharpe"]) ** 2, 1) if e["headline_net_sharpe"] > 0 else None
        evid[key] = {"window": "Y09-Y12 (after the cutoff)" if window == "post" else "Y01-Y12", "years": round(len(head) / 252, 1), "years_needed_for_t3_at_this_sharpe": yrs_t3,
                     "se_of_sharpe": round(C.sharpe_se(head), 2)}

    # ---------- inference bill ----------
    toks = np.ceil(1.3 * df.headline.str.split().str.len().to_numpy()) + OVERHEAD_TOK + OUT_TOK
    tok_item = float(toks[m].mean())
    items_per_year = float(m.sum()) / (g.r.shape[0] / 252)
    bill = []
    for key in ("draft", "A", "B"):
        name, window = cands[key][1], cands[key][2]
        head, _, _ = series(name, window)
        ann_ret = float(head.mean() * 252)
        pnl50k = ann_ret * 50_000
        per_1000 = pnl50k / (items_per_year / 1000)
        bill.append({"candidate": key, "passes": 3, "tokens_per_item": round(tok_item * 3, 0), "million_tokens_per_year": round(items_per_year * tok_item * 3 / 1e6, 2),
                     "net_return_pct_per_year": round(100 * ann_ret, 1), "net_pnl_usd_per_year_at_50k": round(pnl50k, 0), "breakeven_usd_per_1000_items_at_50k": round(per_1000, 0) if per_1000 > 0 else None,
                     "breakeven_usd_per_million_tokens_at_50k": round(pnl50k / (items_per_year * tok_item * 3 / 1e6), 0) if pnl50k > 0 else None})

    # ---------- monthly curves ----------
    def monthly(x):
        out = {}
        w = np.cumprod(1 + np.asarray(x))
        for i in range(0, len(w), 21):
            out[f"Y{i // 252 + 1:02d}-M{(i % 252) // 21 + 1:02d}"] = float(w[min(i + 20, len(w) - 1)])
        return out
    curves = {"first_draft_hosted_visible": monthly(sheets["llm_hosted_visible_avg3_h20"].net_returns), "candidate_A_hosted_masked": monthly(sheets["llm_hosted_masked_avg3_h20"].net_returns),
              "candidate_B_time_restricted": monthly(sheets["llm_time_restricted_avg3_h20"].net_returns), "market": monthly(g.mkt[C.START:])}
    cur = pd.DataFrame(curves)
    cur.insert(0, "month", cur.index)
    C.save_csv("lab_curves_monthly.csv", cur)

    # ---------- the model card (the desk trick) ----------
    card = {"name": "llm_news_tone", "provider": "simulated (the course never calls a real model in a lab)", "model_id": MODEL_ID, "model_version_pinned": MODEL_VERSION_NOTE,
            "training_cutoff": "start of Y09", "prompt_versions": PROMPT_VERSIONS, "prompt_aggregation": "mean of 3 paraphrased prompts; disagreement logged",
            "entity_masking": "company name replaced by [COMPANY] before scoring", "sample_start": "Y09", "sample_end": "Y12",
            "cost_per_signal": f"{round(tok_item * 3, 0):.0f} tokens per item (3 passes); price per million tokens = the desk's own contract price, never typed here",
            "items_scored_per_year": round(items_per_year, 0), "cache_key": "sha256(text) + model_id + prompt_version", "data_policy": "headlines are synthetic; production text goes only to vendors on the approved list",
            "third_party_components": ["hosted LLM API", "feed vendor", "prompt store (git)", "factory harness", "trial registry"], "owner": "research lead", "policy": "policy-v1 (frozen 2026-10-26)"}
    C.save_json("lab_model_card.json", card)

    # ---------- the verdict file ----------
    def num(v):
        return None if isinstance(v, float) and not math.isfinite(v) else (round(v, 4) if isinstance(v, float) else v)       # NaN (no lag retention for a negative Sharpe) -> null

    def pack(key):
        r = results[key]
        e = r["evidence"]
        return {"candidate": r["name"], "verdict": r["verdict"], "failed_gates": r["failed_gates"], "n_gates_passed": sum(gt["passed"] for gt in r["gates"]), "n_gates": len(r["gates"]),
                "evidence": {k: num(v) for k, v in e.items()}, "window": evid[key],
                "gates": [{**gt, "threshold": num(gt["threshold"]), "value": num(gt["value"])} for gt in r["gates"]]}
    sA, sB, sD = (sheets["llm_hosted_masked_avg3_h20"], sheets["llm_time_restricted_avg3_h20"], sheets["llm_hosted_visible_avg3_h20"])
    rowA = lad[lad.strategy == "llm_hosted_masked_avg3_h20"].iloc[0]
    rowB = lad[lad.strategy == "llm_time_restricted_avg3_h20"].iloc[0]
    rowD = lad[lad.strategy == "llm_hosted_visible_avg3_h20"].iloc[0]
    out = {"policy": {"name": "policy-v1", "frozen_on": P["frozen_on"], "file": "course_lab/demos/i2_6_policy_v1.yaml"},
           "N": {"lab_runs": n_lab, "earlier_variants": PRIOR_TRIALS, "n_for_deflation": n_total, "registry_verify": msg, "anchor": list(TrialRegistry(REGISTRY).anchor())},
           "candidates": {k: pack(k) for k in ("draft", "A", "B")},
           "cutoff_audit": {"first_draft": {"net_sharpe_before": float(rowD.net_before_cutoff), "net_sharpe_after": float(rowD.net_after_cutoff), "ic_before": float(rowD.ic_before), "ic_after": float(rowD.ic_after)},
                            "candidate_A": {"net_sharpe_before": float(rowA.net_before_cutoff), "net_sharpe_after": float(rowA.net_after_cutoff), "ic_before": float(rowA.ic_before), "ic_after": float(rowA.ic_after)},
                            "candidate_B": {"net_sharpe_before": float(rowB.net_before_cutoff), "net_sharpe_after": float(rowB.net_after_cutoff), "ic_before": float(rowB.ic_before), "ic_after": float(rowB.ic_after)},
                            "ic_standard_error": round(1 / math.sqrt(min(pre_m.sum(), post_m.sum())), 4)},
           "audits": audits, "inference_bill": bill, "confirmation": {"seeds": "101-110", "market_sharpe_median": round(float(conf.market_sharpe.median()), 2), "note": "new histories: the simulated model has no memory of them"},
           "full_sample_net_sharpe": {"first_draft": float(rowD.net_sharpe), "candidate_A_all_years": float(rowA.net_sharpe), "candidate_B": float(rowB.net_sharpe)},
           "seconds": round(time.time() - t_start)}
    C.save_json("lab_verdict.json", out)
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print(f"done in {time.time() - t_start:.0f}s")
    print(lad.drop(columns=["role", "model", "prompt"]).to_string())
    for key in ("draft", "A", "B"):
        r = out["candidates"][key]
        print("\n==", r["candidate"], "->", r["verdict"], "| window", r["window"])
        for gt in r["gates"]:
            print(f"  [{'pass' if gt['passed'] else 'FAIL'}] {gt['kind']:7s} {gt['gate']:42s} value {str(gt['value']):>8}  threshold {gt['threshold']}")
        print("  evidence:", {k: r["evidence"][k] for k in ("headline_net_sharpe", "ci_lo", "ci_hi", "t_stat", "dsr", "pbo", "cpcv_median", "cpcv_p5", "net_sharpe_2x_costs", "lag_retention", "confirmation_median", "confirmation_share_positive")})
    print(conf.round(2).to_string(index=False)); print(json.dumps(out["audits"], indent=1)); print(pd.DataFrame(bill).to_string()); print(out["cutoff_audit"]); print("N", out["N"])


if __name__ == "__main__":
    main()
