"""I6.3: look-ahead bias inside LLMs. The memorising model of Course 1 (lesson E9.6), extended with entity masking and a rolling-cutoff
(time-restricted) model, and then run on the synthetic headline corpus of this module.

Run (numpy + pandas only; about 40 seconds, deterministic):
    python3 course_lab/experiments/i6_llm_lookahead.py

EVERYTHING HERE IS SIMULATED. No model is called. A "memorising model" is a seeded function that adds a copy of the realised outcome to its score for
every item dated before its training cutoff (the start of Y09, as in Course 1). That is a teaching device, not a measurement of any real model. The
published research is LESS dramatic and mixed; see the lesson's Sources block.

PART 1  reproduce Course 1's stylised memorising model (course_lab/outputs/L1/llm_lookahead_sim.json: Sharpe 1.43 before the cutoff, 0.38 after) with the
        same seed (21) and the same arithmetic, then attach standard errors.
PART 2  extend it, on the same noise draw, with
          entity masking   the name is hidden, so the memory shrinks to MASK_LEAK = 25% of itself (dates, products and amounts still leak) [assumption]
          rolling cutoff   a model retrained every year on text up to the start of that year: it has no memory of the year it is scored on [by construction]
        and a sensitivity table over the masking leak (0%, 25%, 50%, 100%).
PART 3  the same questions on the headline corpus, where the model has REAL weak skill plus memory. Sharpe is too noisy to see the leak (four clean years
        have a standard error of about 0.5), so the cutoff test is also run on the item-level rank IC, which has a standard error near 1/sqrt(n).
        Variants: hosted model with names visible | entity-masked | time-restricted (same skill, no memory). And one more, to be fair to the literature:
        a model with NO memory but a "distraction" by what it knows about a named firm (published work found anonymised headlines did BETTER in sample).
PART 3b the same three variants on twelve different corpus draws (seeds 61-72): one draw can show a gap by luck, so how often does a CLEAN model show one?
PART 4  the cutoff calendar: how many clean years you have, and how many you would need.

OUTPUTS (course_lab/outputs/L2/i6/)
  lookahead_l1_reproduction.json   Part 1: before/after Sharpe with standard errors, asserted equal to the Course 1 file
  lookahead_ladder.csv             Parts 2 and 3: one row per variant: gross Sharpe before/after (+SE), gap, net Sharpe before/after (news corpus), item-level IC before/after (+SE)
  lookahead_mask_sensitivity.csv   Sharpe before the cutoff against how much memory survives masking
  lookahead_seeds.csv              Part 3b: Sharpe and IC before/after the cutoff for each variant on each of twelve corpus draws
  lookahead_by_year.csv            Part 3: net Sharpe by year for the hosted model, the masked model and the time-restricted model
  lookahead_calendar.json          Part 4
  lookahead_summary.json           the headline numbers
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i6_common as C  # noqa: E402
from i6_llm_sentiment import MEMORY, rank_ic  # noqa: E402

warnings.filterwarnings("ignore")
MASK_LEAK = 0.25
DISTRACTION = 1.0
SEEDS = list(range(61, 73))          # twelve different corpus draws for the robustness check in Part 3b


# ------------------------------------------------------------------------------------------------ parts 1 and 2: the Course 1 model
def l1_setup(g, pit):
    T, N = g.r.shape
    nxt = np.vstack([np.nan_to_num(g.r[1:]), np.zeros((1, N))])
    z = np.zeros_like(nxt)
    for t in range(T):
        ok = pit[t]
        if ok.sum() > 10:
            v = nxt[t, ok]
            z[t, ok] = (v - v.mean()) / (v.std() + 1e-12)
    return z


def l1_pnl(g, pit, z, memory_scale: float, rho: float = 0.006, cutoff: int = C.CUTOFF) -> np.ndarray:
    """Course 1's arithmetic: score = noise (+ memory_scale x rho x z for dates before the cutoff); decile long-short, t+1_close, gross."""
    T, N = g.r.shape
    rng = np.random.default_rng(21)
    score = rng.standard_normal((T, N))
    score[:cutoff] += memory_scale * rho * z[:cutoff] / math.sqrt(1 - rho ** 2)
    score = np.where(pit, score, np.nan)
    w = C.S.decile_long_short(score, pit, 0.1, 1)
    return C.gtm.pnl_from_weights(g, w, "t+1_close")["gross"]


def rolling_cutoff_pnl(g, pit, z) -> np.ndarray:
    """A model retrained each year: for each evaluation year the model's training data ends at that year's start, so it has no memory of it."""
    return l1_pnl(g, pit, z, memory_scale=0.0)


def main():
    t0 = time.time()
    C.ensure_out()
    g, pit = C.setup()
    z = l1_setup(g, pit)

    # ---------- PART 1 ----------
    base = l1_pnl(g, pit, z, 1.0)
    gold = json.load(open(os.path.join(C.L1, "llm_lookahead_sim.json")))
    rep = C.split_sharpes(base)
    assert rep["sharpe_before"] == gold["before_cutoff"]["sharpe"] and rep["sharpe_after"] == gold["after_cutoff"]["sharpe"], rep
    part1 = {**rep, "matches_outputs_L1_llm_lookahead_sim_json": True, "course1_before_sharpe": gold["before_cutoff"]["sharpe"], "course1_after_sharpe": gold["after_cutoff"]["sharpe"],
             "after_over_se": round(rep["sharpe_after"] / rep["se_after"], 2), "gap": round(rep["sharpe_before"] - rep["sharpe_after"], 2)}
    C.save_json("lookahead_l1_reproduction.json", part1)

    # ---------- PART 2 ----------
    rows = []

    def add(model, pnl, note):
        s = C.split_sharpes(pnl)
        rows.append({"model": model, "world": "Course 1 stylised model", **s, "gap": round(s["sharpe_before"] - s["sharpe_after"], 2), "net_before": np.nan, "net_after": np.nan,
                     "ic_before": np.nan, "ic_after": np.nan, "ic_se": np.nan, "note": note})

    add("unmasked, fixed cutoff", base, "Course 1: noise + memorised outcome before the cutoff")
    add("entity-masked", l1_pnl(g, pit, z, MASK_LEAK), f"names hidden: {int(MASK_LEAK * 100)}% of the memory still leaks [assumption]")
    add("rolling cutoff (retrained yearly)", rolling_cutoff_pnl(g, pit, z), "no memory of the year being scored; by construction")
    sens = []
    for leak in (0.0, 0.25, 0.5, 1.0):
        s = C.split_sharpes(l1_pnl(g, pit, z, leak))
        sens.append({"memory_that_survives_masking": leak, "sharpe_before": s["sharpe_before"], "se_before": s["se_before"], "sharpe_after": s["sharpe_after"], "se_after": s["se_after"]})
    C.save_csv("lookahead_mask_sensitivity.csv", pd.DataFrame(sens))

    # ---------- PART 3 ----------
    df = C.make_news(g, pit)
    m = C.cap_mask(g, df)
    d = df[m]
    pre_m, post_m = (d.day.to_numpy() < C.CUTOFF), (d.day.to_numpy() >= C.CUTOFF)

    def variant(name, masked, memory, distraction=0.0, note=""):
        prompts = [C.sim_llm_scores(df, prompt=k, masked=masked, memory=memory, cutoff_day=C.CUTOFF, mask_leak=MASK_LEAK, distraction=distraction) for k in range(3)]
        sc = np.mean(prompts, axis=0)
        p = C.news_pnl(g, pit, df, sc)
        gs, ns = C.split_sharpes(p["gross"]), C.split_sharpes(p["net"])
        y = d.drift.to_numpy()
        ic_b, ic_a = rank_ic(sc[m][pre_m], y[pre_m]), rank_ic(sc[m][post_m], y[post_m])
        se = 1 / math.sqrt(min(pre_m.sum(), post_m.sum()))
        rows.append({"model": name, "world": "headline corpus", **gs, "gap": round(gs["sharpe_before"] - gs["sharpe_after"], 2), "net_before": ns["sharpe_before"], "net_after": ns["sharpe_after"],
                     "ic_before": round(ic_b, 4), "ic_after": round(ic_a, 4),
                     "ic_se": round(se, 4), "note": note})
        return sc, p, ns, ic_b, ic_a

    sc_u, p_u, ns_u, icb_u, ica_u = variant("hosted model, names visible", False, MEMORY, note="memory of every headline before the cutoff")
    sc_m, p_m, ns_m, icb_m, ica_m = variant("hosted model, entity-masked", True, MEMORY, note="names hidden; part of the memory still leaks")
    sc_t, p_t, ns_t, icb_t, ica_t = variant("time-restricted model (rolling cutoff)", False, 0.0, note="same reading skill, no memory (equal skill is an assumption)")
    sc_dn, p_dn, ns_dn, icb_dn, ica_dn = variant("distracted model, names visible (no memory)", False, 0.0, DISTRACTION, note="pulled by what it 'knows' about the firm; no memory")
    sc_dm, p_dm, ns_dm, icb_dm, ica_dm = variant("distracted model, entity-masked (no memory)", True, 0.0, DISTRACTION, note="masking removes the distraction: the masked version does better")
    lad = pd.DataFrame(rows)
    C.save_csv("lookahead_ladder.csv", lad)

    # by year (net Sharpe), hosted vs masked vs time-restricted
    def by_year(p):
        x = p["net"][C.START:]
        return [C.sharpe(x[i * 252:(i + 1) * 252]) for i in range(12)]
    yy = pd.DataFrame({"year": [f"Y{i + 1:02d}" for i in range(12)], "hosted_names_visible": by_year(p_u), "hosted_entity_masked": by_year(p_m), "time_restricted": by_year(p_t)})
    yy["after_cutoff"] = [i >= 8 for i in range(12)]
    C.save_csv("lookahead_by_year.csv", yy)

    # ---------- PART 3b: twelve corpus draws ----------
    srows = []
    for seed in SEEDS:
        dfs = df if seed == 61 else C.make_news(g, pit, seed=seed)
        ms = C.cap_mask(g, dfs)
        ds = dfs[ms]
        pre, post = ds.day.to_numpy() < C.CUTOFF, ds.day.to_numpy() >= C.CUTOFF
        ys = ds.drift.to_numpy()
        for name, masked, memory in (("hosted_names_visible", False, MEMORY), ("hosted_entity_masked", True, MEMORY), ("time_restricted", False, 0.0)):
            sc = np.mean([C.sim_llm_scores(dfs, prompt=k, masked=masked, memory=memory, cutoff_day=C.CUTOFF, mask_leak=MASK_LEAK) for k in range(3)], axis=0)
            gs = C.split_sharpes(C.news_pnl(g, pit, dfs, sc)["gross"])
            srows.append({"seed": seed, "variant": name, "sharpe_before": gs["sharpe_before"], "sharpe_after": gs["sharpe_after"], "sharpe_gap": round(gs["sharpe_before"] - gs["sharpe_after"], 2),
                          "ic_before": round(rank_ic(sc[ms][pre], ys[pre]), 4), "ic_after": round(rank_ic(sc[ms][post], ys[post]), 4)})
    sd = pd.DataFrame(srows)
    sd["ic_gap"] = (sd.ic_before - sd.ic_after).round(4)
    C.save_csv("lookahead_seeds.csv", sd)
    seeds_sum = {v: {"median_sharpe_gap": round(float(x.sharpe_gap.median()), 2), "min_sharpe_gap": round(float(x.sharpe_gap.min()), 2), "max_sharpe_gap": round(float(x.sharpe_gap.max()), 2),
                     "share_of_draws_sharpe_gap_over_1": round(float((x.sharpe_gap > 1).mean()), 2), "median_ic_gap": round(float(x.ic_gap.median()), 4),
                     "min_ic_gap": round(float(x.ic_gap.min()), 4), "max_ic_gap": round(float(x.ic_gap.max()), 4)} for v, x in sd.groupby("variant")}

    # ---------- PART 4: the calendar ----------
    clean_years = (g.r.shape[0] - C.CUTOFF) / 252
    sr_true = 0.5
    cal = {"training_cutoff": "start of Y09", "clean_years_after_cutoff": round(clean_years, 1), "standard_error_of_sharpe_over_clean_years": round(math.sqrt((1 + 0.5 * sr_true ** 2) / clean_years), 2),
           "years_needed_for_t2_at_sharpe_0_5": round((2 / sr_true) ** 2, 1), "years_needed_for_t2_at_sharpe_1_0": round((2 / 1.0) ** 2, 1),
           "formula": "t = Sharpe x sqrt(years)  ->  years = (t / Sharpe)^2  [MATH]"}
    C.save_json("lookahead_calendar.json", cal)

    u, mk, tr = lad[lad.model == "hosted model, names visible"].iloc[0], lad[lad.model == "hosted model, entity-masked"].iloc[0], lad[lad.model.str.startswith("time-restricted")].iloc[0]
    out = {"label": "SIMULATED; no model is called", "mask_leak_assumption": MASK_LEAK, "memory_strength": MEMORY, "distraction_strength": DISTRACTION,
           "part1_course1_model": part1, "part2_sensitivity": sens,
           "part3": {"hosted_names_visible": {"sharpe_before": float(u.sharpe_before), "sharpe_after": float(u.sharpe_after), "ic_before": float(u.ic_before), "ic_after": float(u.ic_after)},
                     "hosted_entity_masked": {"sharpe_before": float(mk.sharpe_before), "sharpe_after": float(mk.sharpe_after), "ic_before": float(mk.ic_before), "ic_after": float(mk.ic_after)},
                     "time_restricted": {"sharpe_before": float(tr.sharpe_before), "sharpe_after": float(tr.sharpe_after), "ic_before": float(tr.ic_before), "ic_after": float(tr.ic_after)},
                     "ic_standard_error": float(u.ic_se)},
           "part3b_twelve_draws": seeds_sum, "calendar": cal}
    C.save_json("lookahead_summary.json", out)
    print(f"done in {time.time() - t0:.0f}s")
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print(part1); print(pd.DataFrame(sens).to_string()); print(lad.drop(columns=["note"]).to_string()); print(yy.round(2).to_string()); print(cal); print(json.dumps(seeds_sum, indent=1))


if __name__ == "__main__":
    main()
