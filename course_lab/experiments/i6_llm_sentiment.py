"""I6.2: LLM headline scores. Does a structured LLM score beat a dictionary, how stable is it under paraphrase, and what does each signal cost?

Run (numpy + pandas only; about 30 seconds, deterministic):
    python3 course_lab/experiments/i6_llm_sentiment.py

EVERYTHING HERE IS SIMULATED (see i6_common.py). The corpus is 80,000 synthetic headlines with publication timestamps and vendor latency. The "LLM" is a
seeded function with a planted skill level and NO real model is called. It is the SAME hosted model used in I6.3 and I6.6: it reads the headline
better than a dictionary does, and it has seen how the story ended for every headline published before its training cutoff (the start of Y09).
Lesson I6.2 does not split at the cutoff yet. That is the next lesson's job. Here the backtest is the whole of Y01-Y12, exactly as a first draft
would run it, and every honest check except memory is applied.

Pipeline for every scorer (identical rules, so the comparison is fair):
  items known by the 20:00 run -> score -> keep stocks with market cap >= US$3bn -> trade items whose score is more than 1 sd from zero
  -> long positive / short negative, dollar-neutral, gross 2, hold 20 days -> T+1 open, costs 1x.

Scorers
  lexicon      a general-purpose dictionary on the real headline string (it misses finance jargon and is fooled by mixed headlines)
  llm_p1..p3   the simulated model under three paraphrased prompts (shared reading noise + prompt-specific noise)
  llm_avg3     the mean of the three
  llm_agree3   avg3, but only where all three prompts agree on the sign (disagreement = uncertainty = no trade)

Inference cost [MATH]. tokens per item = 1.3 x words + 160 (instructions and JSON schema, illustrative) + 30 (the JSON answer). The course never states a
price: cost per 1,000 items = 1,000 x tokens per item x (your price per million tokens) / 1e6. The break-even price is the price at which the strategy's
net P&L (after trading costs) is used up by scoring. Capital is a labelled input: US$50k (Alex) and US$50m (a sleeve of Morgan's book; capacity is I7.3).

OUTPUTS (course_lab/outputs/L2/i6/)
  sentiment_scorers.csv       per scorer: item-level rank IC with the tradable drift and the untradable reaction, gross and net Sharpe (+SE), turnover
  sentiment_paraphrase.csv    pairwise rank correlation between prompts, share of items where all three agree, IC by agreement
  sentiment_mixed.csv         IC on clean vs mixed headlines (where the dictionary is fooled)
  sentiment_cost.csv          tokens per item, items per year, break-even price per million tokens, by scorer and capital
  sentiment_cost_curve.csv    net Sharpe after inference cost against cost per 1,000 items, at US$50k and US$50m
  sentiment_summary.json      the headline numbers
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

warnings.filterwarnings("ignore")
MEMORY = 0.15                      # how much of the outcome the hosted model has memorised (I6.3 and I6.6 use the same value)
OVERHEAD_TOK, OUT_TOK = 160, 30    # illustrative prompt overhead and answer length
CAPITAL = {"alex_50k": 50_000, "sleeve_50m": 50_000_000}


def rank_ic(a, b) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    ra, rb = np.argsort(np.argsort(a[ok])), np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    t0 = time.time()
    C.ensure_out()
    g, pit = C.setup()
    df = C.make_news(g, pit)
    m = C.cap_mask(g, df)
    d = df[m]
    prompts = [C.sim_llm_scores(df, prompt=k, masked=False, memory=MEMORY, cutoff_day=C.CUTOFF) for k in range(3)]
    avg3 = np.mean(prompts, axis=0)
    agree = (np.sign(prompts[0]) == np.sign(prompts[1])) & (np.sign(prompts[1]) == np.sign(prompts[2]))
    scorers = {"lexicon": df.lexicon.to_numpy() + 0.0, "llm_p1": prompts[0], "llm_p2": prompts[1], "llm_p3": prompts[2], "llm_avg3": avg3,
               "llm_agree3": np.where(agree, avg3, 0.0)}
    n_tokens = np.ceil(1.3 * df.headline.str.split().str.len().to_numpy()) + OVERHEAD_TOK + OUT_TOK
    years = (g.r.shape[0] - C.START) / 252
    items_per_year = float(m.sum()) / (g.r.shape[0] / 252)

    rows, pnls = [], {}
    for name, sc in scorers.items():
        p = C.news_pnl(g, pit, df, sc, sd_scores=avg3 if name == "llm_agree3" else None)
        pnls[name] = p
        gx, nx = p["gross"][C.START:], p["net"][C.START:]
        rows.append({"scorer": name, "ic_tradable_drift": round(rank_ic(sc[m], d.drift.to_numpy()), 4), "ic_untradable_reaction": round(rank_ic(sc[m], d.react.to_numpy()), 4),
                     "gross_sharpe": round(C.sharpe(gx), 2), "net_sharpe": round(C.sharpe(nx), 2), "se": round(C.sharpe_se(nx), 2),
                     "net_cagr_pct": C.tear(p["net"])["cagr_pct"], "turnover_x_per_year": round(float(p["turnover"][C.START:].mean() * 252), 1),
                     "items_traded_share_pct": round(100 * float((np.abs(sc[m]) > np.std(sc[m] if name != "llm_agree3" else avg3[m])).mean() * (1 if name != "llm_agree3" else agree[m].mean())), 1)})
    scor = pd.DataFrame(rows)
    C.save_csv("sentiment_scorers.csv", scor)

    # ---------- paraphrase test ----------
    pm = np.array([rank_ic(prompts[i][m], prompts[j][m]) for i, j in ((0, 1), (0, 2), (1, 2))])
    ag = agree[m]
    y = d.drift.to_numpy()
    para = pd.DataFrame([
        {"stat": "rank correlation p1-p2", "value": round(float(pm[0]), 3)}, {"stat": "rank correlation p1-p3", "value": round(float(pm[1]), 3)},
        {"stat": "rank correlation p2-p3", "value": round(float(pm[2]), 3)}, {"stat": "share of items where all 3 prompts agree on the sign (%)", "value": round(100 * float(ag.mean()), 1)},
        {"stat": "IC with tradable drift, items where all agree", "value": round(rank_ic(avg3[m][ag], y[ag]), 4)},
        {"stat": "IC with tradable drift, items where they disagree", "value": round(rank_ic(avg3[m][~ag], y[~ag]), 4)}])
    C.save_csv("sentiment_paraphrase.csv", para)

    # ---------- where the model adds value: mixed headlines ----------
    mixed = d.mixed.to_numpy()
    mix = pd.DataFrame([{"headlines": "clean", "share_pct": round(100 * float((~mixed).mean()), 1), "ic_lexicon": round(rank_ic(df.lexicon.to_numpy()[m][~mixed], y[~mixed]), 4),
                         "ic_llm_avg3": round(rank_ic(avg3[m][~mixed], y[~mixed]), 4)},
                        {"headlines": "mixed (a cue of the opposite sign in a minor clause)", "share_pct": round(100 * float(mixed.mean()), 1),
                         "ic_lexicon": round(rank_ic(df.lexicon.to_numpy()[m][mixed], y[mixed]), 4), "ic_llm_avg3": round(rank_ic(avg3[m][mixed], y[mixed]), 4)}])
    C.save_csv("sentiment_mixed.csv", mix)

    # ---------- inference cost ----------
    tok_item = float(n_tokens[m].mean())
    cost_rows = []
    for name in ("lexicon", "llm_p1", "llm_avg3"):
        passes = 0 if name == "lexicon" else (3 if name == "llm_avg3" else 1)
        tokens_per_item = tok_item * passes
        tokens_per_year_m = items_per_year * tokens_per_item / 1e6
        net_ret = pnls[name]["net"][C.START:]
        ann_ret = float(net_ret.mean() * 252)
        for cap_name, K in CAPITAL.items():
            pnl_year = ann_ret * K
            be_per_1000 = pnl_year / (items_per_year / 1000)
            be_price = pnl_year / tokens_per_year_m if tokens_per_year_m > 0 else float("nan")
            cost_rows.append({"scorer": name, "capital": cap_name, "tokens_per_item": round(tokens_per_item, 0), "items_scored_per_year": round(items_per_year, 0),
                              "million_tokens_per_year": round(tokens_per_year_m, 2), "net_return_pct_per_year": round(100 * ann_ret, 1), "net_pnl_usd_per_year": round(pnl_year, 0),
                              "pnl_usd_per_1000_items": round(be_per_1000, 0), "breakeven_usd_per_million_tokens": round(be_price, 1) if np.isfinite(be_price) else None})
    cost = pd.DataFrame(cost_rows)
    C.save_csv("sentiment_cost.csv", cost)

    # net Sharpe after inference cost, as a function of cost per 1,000 items (avg3 pipeline)
    net = pnls["llm_avg3"]["net"][C.START:]
    curve = []
    for c1000 in (0, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000):
        row = {"cost_usd_per_1000_items": c1000}
        for cap_name, K in CAPITAL.items():
            daily_cost = c1000 * (items_per_year / 1000) / 252 / K
            x = net - daily_cost
            row[f"net_sharpe_{cap_name}"] = round(C.sharpe(x), 2)
        curve.append(row)
    C.save_csv("sentiment_cost_curve.csv", pd.DataFrame(curve))

    # ---------- caching ----------
    dup = float(df.text_hash.duplicated().mean())

    sc_idx = scor.set_index("scorer")
    out = {"setup": {"label": "SIMULATED headlines and a SIMULATED model; no real model is called", "n_items": int(len(df)), "n_items_tradable_cap_ge_3bn": int(m.sum()),
                     "items_per_year_tradable": round(items_per_year, 0), "memory_strength_hosted_model": MEMORY, "cutoff": "start of Y09 (not used in this lesson)",
                     "share_mixed_headlines_pct": round(100 * float(df.mixed.mean()), 1), "tokens_per_item_one_pass": round(tok_item, 0)},
           "scorers": scor.to_dict(orient="records"), "paraphrase": para.to_dict(orient="records"), "mixed": mix.to_dict(orient="records"),
           "cost": cost.to_dict(orient="records"), "cost_curve": curve,
           "cache": {"duplicate_text_share_pct": round(100 * dup, 1), "key": "sha256(text)[:12] + model id + prompt version"},
           "read_me": {"llm_avg3_net_sharpe": float(sc_idx.loc["llm_avg3", "net_sharpe"]), "lexicon_net_sharpe": float(sc_idx.loc["lexicon", "net_sharpe"]),
                       "single_prompt_net_sharpe_range": [float(sc_idx.loc[["llm_p1", "llm_p2", "llm_p3"], "net_sharpe"].min()), float(sc_idx.loc[["llm_p1", "llm_p2", "llm_p3"], "net_sharpe"].max())]}}
    C.save_json("sentiment_summary.json", out)
    print(f"done in {time.time() - t0:.0f}s")
    pd.set_option("display.width", 250)
    print(scor.to_string()); print(para.to_string()); print(mix.to_string()); print(cost.to_string()); print(pd.DataFrame(curve).to_string()); print("dup", dup)


if __name__ == "__main__":
    main()
